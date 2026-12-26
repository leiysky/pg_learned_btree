/*-------------------------------------------------------------------------
 *
 * lbt_policy.c
 *	  Shared-memory page-dynamics sliding window, per-index weight slots,
 *	  mode registry, lock-free MPSC sample ring, and online trainer
 *	  background worker for pg_learned_btree.
 *
 *-------------------------------------------------------------------------
 */
#include "postgres.h"

#include <stdlib.h>

#include "access/nbtree.h"
#include "access/xloginsert.h"
#include "miscadmin.h"
#include "pgstat.h"
#include "port/atomics.h"
#include "postmaster/bgworker.h"
#include "postmaster/interrupt.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/procnumber.h"
#include "storage/shmem.h"
#include "storage/spin.h"
#include "utils/rel.h"
#include "utils/wait_classes.h"

#include "lbt_internal.h"

#define LBT_PAGE_DYN_SLOTS			65536U
#define LBT_PAGE_DYN_MASK			(LBT_PAGE_DYN_SLOTS - 1U)
#define LBT_PAGE_DYN_LOCKS			1024U
#define LBT_PAGE_DYN_LOCK_MASK		(LBT_PAGE_DYN_LOCKS - 1U)
#define LBT_MAX_TABLE_OVERRIDES		256

typedef struct LbtTableOverride
{
	uint32		in_use;
	Oid			db_oid;
	Oid			table_oid;
	uint32		mode;			/* LbtPolicyMode */
} LbtTableOverride;

typedef struct LbtShmemData
{
	LWLock	   *registry_lock;
	pg_atomic_uint64 config_epoch;
	pg_atomic_uint32 global_full_seq;
	pg_atomic_uint32 bgw_procno;	/* (uint32) ProcNumber or UINT32_MAX */

	LbtTableOverride table_overrides[LBT_MAX_TABLE_OVERRIDES];
	uint8		slot_explicit_mode[LBT_MAX_SLOTS];
	LbtIndexSlot slots[LBT_MAX_SLOTS];
	LbtEventRing ring;

	slock_t		dyn_locks[LBT_PAGE_DYN_LOCKS];
	LearnedNbtreePageDyn dyn_slots[LBT_PAGE_DYN_SLOTS];
} LbtShmemData;

StaticAssertDecl(LEARNED_NBTREE_ABI_VERSION == 2,
				 "pg_learned_btree requires LEARNED_NBTREE_ABI_VERSION == 2");
StaticAssertDecl(sizeof(LearnedNbtreePageDyn) == 24,
				 "LearnedNbtreePageDyn must remain 24 bytes");

static LbtShmemData *lbt_shmem = NULL;
static volatile sig_atomic_t lbt_got_sigterm = false;

Size
lbt_shmem_size(void)
{
	return MAXALIGN(sizeof(LbtShmemData));
}

bool
lbt_shmem_ready(void)
{
	return (lbt_shmem != NULL);
}

void
lbt_shmem_startup(void)
{
	bool		found;

	LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);

	lbt_shmem = (LbtShmemData *) ShmemInitStruct("pg_learned_btree_shmem",
												 lbt_shmem_size(),
												 &found);

	if (!found)
	{
		uint32		i;

		memset(lbt_shmem, 0, sizeof(LbtShmemData));
		lbt_shmem->registry_lock = &(GetNamedLWLockTranche("pg_learned_btree"))->lock;
		pg_atomic_init_u64(&lbt_shmem->config_epoch, 1);
		pg_atomic_init_u32(&lbt_shmem->global_full_seq, 0);
		pg_atomic_init_u32(&lbt_shmem->bgw_procno, UINT32_MAX);
		lbt_ring_init(&lbt_shmem->ring);
		for (i = 0; i < LBT_PAGE_DYN_LOCKS; i++)
			SpinLockInit(&lbt_shmem->dyn_locks[i]);
	}

	LWLockRelease(AddinShmemInitLock);
}

uint64
lbt_get_config_epoch(void)
{
	if (unlikely(lbt_shmem == NULL))
		return 0;
	return pg_atomic_read_u64(&lbt_shmem->config_epoch);
}

void
lbt_bump_config_epoch(void)
{
	if (unlikely(lbt_shmem == NULL))
		return;
	pg_atomic_fetch_add_u64(&lbt_shmem->config_epoch, 1);
}

void
lbt_wake_bgworker(void)
{
	uint32		raw;
	ProcNumber	procno;

	if (unlikely(lbt_shmem == NULL))
		return;

	raw = pg_atomic_read_u32(&lbt_shmem->bgw_procno);
	if (raw == UINT32_MAX)
		return;

	procno = (ProcNumber) raw;
	if (procno >= 0 && procno < ProcGlobal->allProcCount)
		SetLatch(&GetPGProcByNumber(procno)->procLatch);
}

LbtIndexSlot *
lbt_get_slot_ptr(uint32 slot_idx)
{
	if (unlikely(lbt_shmem == NULL || slot_idx >= LBT_MAX_SLOTS))
		return NULL;
	return &lbt_shmem->slots[slot_idx];
}

/*
 * Find existing slot index for (db_oid, index_oid). Caller holds registry_lock
 * (shared or exclusive).
 */
static uint32
lbt_find_slot_locked(Oid db_oid, Oid index_oid)
{
	for (uint32 i = 0; i < LBT_MAX_SLOTS; i++)
	{
		if (lbt_shmem->slots[i].in_use &&
			lbt_shmem->slots[i].db_oid == (uint32) db_oid &&
			lbt_shmem->slots[i].index_oid == (uint32) index_oid)
			return i;
	}
	return LBT_INVALID_SLOT_IDX;
}

static int
lbt_find_table_override_locked(Oid db_oid, Oid table_oid)
{
	for (int i = 0; i < LBT_MAX_TABLE_OVERRIDES; i++)
	{
		if (lbt_shmem->table_overrides[i].in_use &&
			lbt_shmem->table_overrides[i].db_oid == db_oid &&
			lbt_shmem->table_overrides[i].table_oid == table_oid)
			return i;
	}
	return -1;
}

LbtPolicyMode
lbt_resolve_index_mode(Oid db_oid, Oid table_oid, Oid index_oid,
					   uint32 *slot_idx_out)
{
	LbtPolicyMode mode = (LbtPolicyMode) lbt_default_mode;
	uint32		sidx = LBT_INVALID_SLOT_IDX;
	int			tidx;

	if (unlikely(lbt_shmem == NULL))
	{
		if (slot_idx_out)
			*slot_idx_out = LBT_INVALID_SLOT_IDX;
		return LBT_MODE_OFF;
	}

	LWLockAcquire(lbt_shmem->registry_lock, LW_SHARED);

	sidx = lbt_find_slot_locked(db_oid, index_oid);
	if (sidx != LBT_INVALID_SLOT_IDX && lbt_shmem->slot_explicit_mode[sidx])
	{
		mode = (LbtPolicyMode) __atomic_load_n(&lbt_shmem->slots[sidx].mode,
											   __ATOMIC_ACQUIRE);
	}
	else
	{
		tidx = lbt_find_table_override_locked(db_oid, table_oid);
		if (tidx >= 0)
			mode = (LbtPolicyMode) lbt_shmem->table_overrides[tidx].mode;
		else
			mode = (LbtPolicyMode) lbt_default_mode;
	}

	LWLockRelease(lbt_shmem->registry_lock);

	if (slot_idx_out)
		*slot_idx_out = sidx;
	return mode;
}

uint32
lbt_ensure_index_slot(Oid db_oid, Oid table_oid, Oid index_oid,
					  LbtPolicyMode mode, bool is_explicit)
{
	uint32		sidx;

	if (unlikely(lbt_shmem == NULL))
		return LBT_INVALID_SLOT_IDX;

	LWLockAcquire(lbt_shmem->registry_lock, LW_EXCLUSIVE);

	sidx = lbt_find_slot_locked(db_oid, index_oid);
	if (sidx != LBT_INVALID_SLOT_IDX)
	{
		lbt_shmem->slots[sidx].table_oid = (uint32) table_oid;
		if (is_explicit)
		{
			lbt_shmem->slot_explicit_mode[sidx] = 1;
			lbt_slot_set_mode(&lbt_shmem->slots[sidx], mode);
		}
		else if (!lbt_shmem->slot_explicit_mode[sidx])
		{
			lbt_slot_set_mode(&lbt_shmem->slots[sidx], mode);
		}
	}
	else
	{
		for (uint32 i = 0; i < LBT_MAX_SLOTS; i++)
		{
			if (!lbt_shmem->slots[i].in_use)
			{
				sidx = i;
				lbt_shmem->slot_explicit_mode[i] = is_explicit ? 1 : 0;
				lbt_slot_init(&lbt_shmem->slots[i],
							  (uint32) db_oid,
							  (uint32) table_oid,
							  (uint32) index_oid,
							  mode);
				break;
			}
		}
	}

	LWLockRelease(lbt_shmem->registry_lock);
	return sidx;
}

void
lbt_set_table_mode_shmem(Oid db_oid, Oid table_oid, LbtPolicyMode mode)
{
	int			tidx;

	if (unlikely(lbt_shmem == NULL))
		return;

	LWLockAcquire(lbt_shmem->registry_lock, LW_EXCLUSIVE);

	tidx = lbt_find_table_override_locked(db_oid, table_oid);
	if (tidx < 0)
	{
		for (int i = 0; i < LBT_MAX_TABLE_OVERRIDES; i++)
		{
			if (!lbt_shmem->table_overrides[i].in_use)
			{
				tidx = i;
				lbt_shmem->table_overrides[i].in_use = 1;
				lbt_shmem->table_overrides[i].db_oid = db_oid;
				lbt_shmem->table_overrides[i].table_oid = table_oid;
				break;
			}
		}
	}
	if (tidx >= 0)
		lbt_shmem->table_overrides[tidx].mode = (uint32) mode;

	/*
	 * Setting a table's mode applies to all btree indexes on that table,
	 * clearing any prior index-level override so hot switching works cleanly.
	 */
	for (uint32 i = 0; i < LBT_MAX_SLOTS; i++)
	{
		if (lbt_shmem->slots[i].in_use &&
			lbt_shmem->slots[i].db_oid == (uint32) db_oid &&
			lbt_shmem->slots[i].table_oid == (uint32) table_oid)
		{
			lbt_shmem->slot_explicit_mode[i] = 0;
			lbt_slot_set_mode(&lbt_shmem->slots[i], mode);
		}
	}

	LWLockRelease(lbt_shmem->registry_lock);
	lbt_bump_config_epoch();
}

void
lbt_set_index_mode_shmem(Oid db_oid, Oid table_oid, Oid index_oid,
						 LbtPolicyMode mode, bool is_explicit)
{
	if (unlikely(lbt_shmem == NULL))
		return;

	(void) lbt_ensure_index_slot(db_oid, table_oid, index_oid, mode, is_explicit);
	lbt_bump_config_epoch();
}

bool
lbt_reset_index_slot_shmem(Oid db_oid, Oid index_oid)
{
	uint32		sidx;
	bool		found = false;

	if (unlikely(lbt_shmem == NULL))
		return false;

	LWLockAcquire(lbt_shmem->registry_lock, LW_EXCLUSIVE);
	sidx = lbt_find_slot_locked(db_oid, index_oid);
	if (sidx != LBT_INVALID_SLOT_IDX)
	{
		lbt_slot_reset(&lbt_shmem->slots[sidx]);
		found = true;
	}
	LWLockRelease(lbt_shmem->registry_lock);

	if (found)
		lbt_wake_bgworker();

	return found;
}

/* ============================================================================
 * Per-Page Local Dynamics Sliding Window (64K striped slots, 24B each)
 * ============================================================================ */

static inline uint64
lbt_page_tag(Relation rel, BlockNumber blkno)
{
	uint64		h;

	h = ((uint64) rel->rd_locator.relNumber << 32) | (uint64) blkno;
	h ^= (uint64) rel->rd_locator.dbOid * UINT64CONST(0x9e3779b97f4a7c15);
	h ^= (uint64) rel->rd_locator.spcOid * UINT64CONST(0xbf58476d1ce4e5b9);
	h ^= h >> 30;
	h *= UINT64CONST(0xbf58476d1ce4e5b9);
	h ^= h >> 27;
	h *= UINT64CONST(0x94d049bb133111eb);
	h ^= h >> 31;
	return h | UINT64CONST(1);
}

static inline uint32
lbt_dyn_idx(uint64 tag)
{
	return (uint32) ((tag >> 16) & LBT_PAGE_DYN_MASK);
}

static inline int16
lbt_norm_byte_off(Page page, OffsetNumber firstdata, OffsetNumber maxoff,
				  OffsetNumber newitemoff)
{
	uint32		bytes_before = 0;
	uint32		used_data_bytes = 0;
	OffsetNumber off;

	if (maxoff < firstdata || newitemoff <= firstdata)
		return 0;
	if (newitemoff > maxoff)
		return 128;

	for (off = firstdata; off <= maxoff; off = OffsetNumberNext(off))
	{
		ItemId		itemid = PageGetItemId(page, off);
		uint32		sz = (uint32) (MAXALIGN(ItemIdGetLength(itemid)) + sizeof(ItemIdData));

		if (off < newitemoff)
			bytes_before += sz;
		used_data_bytes += sz;
	}

	return learned_nbtree_norm_byte_off_q7(bytes_before, used_data_bytes);
}

static inline uint32
lbt_next_full_seq(void)
{
	uint32		seq = pg_atomic_fetch_add_u32(&lbt_shmem->global_full_seq, 1) + 1;

	if (unlikely(seq == 0))
		seq = pg_atomic_fetch_add_u32(&lbt_shmem->global_full_seq, 1) + 1;
	return seq;
}

void
lbt_policy_record_insert(Relation rel, BlockNumber blkno, Page page,
						 OffsetNumber newitemoff, bool indexUnchanged)
{
	BTPageOpaque opaque;
	OffsetNumber firstdata;
	OffsetNumber maxoff;
	int16		norm_off_q7;
	int16		unchanged_q7;
	uint64		tag;
	uint32		idx;
	slock_t	   *lock;
	LearnedNbtreePageDyn *slot;

	if (unlikely(lbt_shmem == NULL || !IsNormalProcessingMode()))
		return;

	opaque = BTPageGetOpaque(page);
	if (unlikely(!P_ISLEAF(opaque)))
		return;

	firstdata = P_FIRSTDATAKEY(opaque);
	maxoff = PageGetMaxOffsetNumber(page);
	norm_off_q7 = lbt_norm_byte_off(page, firstdata, maxoff, newitemoff);
	unchanged_q7 = indexUnchanged ? 128 : 0;

	tag = lbt_page_tag(rel, blkno);
	idx = lbt_dyn_idx(tag);
	lock = &lbt_shmem->dyn_locks[idx & LBT_PAGE_DYN_LOCK_MASK];
	slot = &lbt_shmem->dyn_slots[idx];

	SpinLockAcquire(lock);
	if (slot->tag_hash != tag)
		learned_nbtree_dyn_init(slot, tag);
	learned_nbtree_dyn_on_insert(slot, (uint16_t) newitemoff,
								 norm_off_q7, unchanged_q7);
	SpinLockRelease(lock);
}

void
lbt_policy_capture_lp_dead(Page page, int16 *pre_lp_dead_ratio,
						   int16 *pre_dead_skew)
{
	BTPageOpaque opaque = BTPageGetOpaque(page);
	OffsetNumber firstdata = P_FIRSTDATAKEY(opaque);
	OffsetNumber maxoff = PageGetMaxOffsetNumber(page);
	int			n_items = (maxoff >= firstdata) ? (int) (maxoff - firstdata + 1) : 1;
	OffsetNumber mid = firstdata + (OffsetNumber) (n_items / 2);
	OffsetNumber offnum;
	int			left_dead = 0;
	int			right_dead = 0;
	int			total_dead;

	for (offnum = firstdata;
		 offnum <= maxoff;
		 offnum = OffsetNumberNext(offnum))
	{
		if (ItemIdIsDead(PageGetItemId(page, offnum)))
		{
			if (offnum < mid)
				left_dead++;
			else
				right_dead++;
		}
	}

	total_dead = left_dead + right_dead;
	*pre_lp_dead_ratio = (int16) Min(128, (128 * total_dead) / n_items);
	if (total_dead == 0)
		*pre_dead_skew = 0;
	else
	{
		int			skew = (128 * (left_dead - right_dead)) / total_dead;

		if (skew < -128)
			skew = -128;
		else if (skew > 128)
			skew = 128;
		*pre_dead_skew = (int16) skew;
	}
}

void
lbt_policy_mark_full_seq(Relation rel, BlockNumber blkno)
{
	uint32		cur_seq;
	uint64		tag;
	uint32		idx;
	slock_t	   *lock;
	LearnedNbtreePageDyn *slot;

	if (unlikely(lbt_shmem == NULL || !IsNormalProcessingMode()))
		return;

	cur_seq = lbt_next_full_seq();
	tag = lbt_page_tag(rel, blkno);
	idx = lbt_dyn_idx(tag);
	lock = &lbt_shmem->dyn_locks[idx & LBT_PAGE_DYN_LOCK_MASK];
	slot = &lbt_shmem->dyn_slots[idx];

	SpinLockAcquire(lock);
	if (slot->tag_hash != tag)
		learned_nbtree_dyn_init(slot, tag);
	slot->last_full_seq = cur_seq;
	SpinLockRelease(lock);
}

void
lbt_policy_evaluate_full_page(Relation rel, Buffer buf,
							  OffsetNumber newitemoff, Size newitemsz,
							  bool indexUnchanged,
							  int16 pre_lp_dead_ratio, int16 pre_dead_skew,
							  LbtInsertPolicyState *pstate,
							  int *gc_max_blocks, int *split_pct)
{
	Page		page = BufferGetPage(buf);
	BTPageOpaque opaque = BTPageGetOpaque(page);
	BlockNumber blkno = BufferGetBlockNumber(buf);
	OffsetNumber firstdata = P_FIRSTDATAKEY(opaque);
	OffsetNumber maxoff = PageGetMaxOffsetNumber(page);
	int			n_items = (maxoff >= firstdata) ? (int) (maxoff - firstdata + 1) : 1;
	int			nkeyatts = IndexRelationGetNumberOfKeyAttributes(rel);
	OffsetNumber offnum;
	IndexTuple	prev_itup = NULL;
	BlockNumber prev_blk = InvalidBlockNumber;
	bool		have_prev_blk = false;
	int			dup_items = 0;
	uint32		bytes_before = 0;
	uint32		used_data_bytes = 0;
	int			same_blk = 0;
	int16_t		feat[LEARNED_NBTREE_IN_DIM];
	LearnedNbtreePageDyn snap;
	uint32		cur_seq = 0;
	uint32_t	used_gen = 0;
	uint8_t		flags = LBT_SAMPLE_FLAG_NONE;
	LbtIndexSlot *islot = NULL;

	Assert(P_ISLEAF(opaque));

	for (offnum = firstdata;
		 offnum <= maxoff;
		 offnum = OffsetNumberNext(offnum))
	{
		ItemId		itemid = PageGetItemId(page, offnum);
		IndexTuple	itup = (IndexTuple) PageGetItem(page, itemid);
		ItemPointer htid;
		uint32		sz = (uint32) (MAXALIGN(ItemIdGetLength(itemid)) + sizeof(ItemIdData));

		if (offnum < newitemoff)
			bytes_before += sz;
		used_data_bytes += sz;

		if (BTreeTupleIsPosting(itup) ||
			(prev_itup != NULL &&
			 _bt_keep_natts_fast(rel, prev_itup, itup) > nkeyatts))
		{
			dup_items++;
		}
		prev_itup = itup;

		htid = BTreeTupleGetHeapTID(itup);
		if (htid != NULL)
		{
			BlockNumber cur_blk = ItemPointerGetBlockNumber(htid);

			if (have_prev_blk && cur_blk == prev_blk)
				same_blk++;
			prev_blk = cur_blk;
			have_prev_blk = true;
		}
		else
		{
			have_prev_blk = false;
		}
	}

	if (maxoff < firstdata || newitemoff <= firstdata)
		feat[LEARNED_FEAT_NORM_BYTE_OFF] = 0;
	else if (newitemoff > maxoff)
		feat[LEARNED_FEAT_NORM_BYTE_OFF] = 128;
	else
		feat[LEARNED_FEAT_NORM_BYTE_OFF] =
			learned_nbtree_norm_byte_off_q7(bytes_before, used_data_bytes);

	feat[LEARNED_FEAT_INDEX_UNCHANGED_FLAG] = indexUnchanged ? 128 : 0;

	if (likely(lbt_shmem != NULL && IsNormalProcessingMode()))
	{
		uint64		tag = lbt_page_tag(rel, blkno);
		uint32		idx = lbt_dyn_idx(tag);
		slock_t	   *lock = &lbt_shmem->dyn_locks[idx & LBT_PAGE_DYN_LOCK_MASK];
		LearnedNbtreePageDyn *dslot = &lbt_shmem->dyn_slots[idx];

		cur_seq = lbt_next_full_seq();

		SpinLockAcquire(lock);
		if (dslot->tag_hash != tag)
			learned_nbtree_dyn_init(dslot, tag);
		snap = *dslot;
		dslot->last_full_seq = cur_seq;
		SpinLockRelease(lock);
	}
	else
	{
		learned_nbtree_dyn_init(&snap, 0);
	}

	if (snap.last_off == 0U)
	{
		feat[LEARNED_FEAT_EMA_INSERT_OFF] = feat[LEARNED_FEAT_NORM_BYTE_OFF];
		feat[LEARNED_FEAT_EMA_INSERT_VAR] = 0;
		feat[LEARNED_FEAT_SIGNED_MONO_STREAK] = 0;
		feat[LEARNED_FEAT_EMA_UNCHANGED_RATE] = feat[LEARNED_FEAT_INDEX_UNCHANGED_FLAG];
	}
	else
	{
		feat[LEARNED_FEAT_EMA_INSERT_OFF] = (int16_t) (snap.ema_off_q11 >> 4);
		feat[LEARNED_FEAT_EMA_INSERT_VAR] = (int16_t) (snap.ema_var_q11 >> 4);
		feat[LEARNED_FEAT_SIGNED_MONO_STREAK] = snap.streak;
		feat[LEARNED_FEAT_EMA_UNCHANGED_RATE] = (int16_t) (snap.ema_unch_q11 >> 4);
	}

	feat[LEARNED_FEAT_IS_RIGHTMOST] = P_RIGHTMOST(opaque) ? 128 : 0;
	feat[LEARNED_FEAT_IS_LEFTMOST] = P_LEFTMOST(opaque) ? 128 : 0;
	feat[LEARNED_FEAT_DUP_OR_POSTING_RATIO] =
		(int16_t) Min(128, (128 * dup_items) / n_items);
	feat[LEARNED_FEAT_NEWITEM_SIZE_NORM] =
		learned_nbtree_newitem_size_q7((uint32) newitemsz);
	feat[LEARNED_FEAT_LP_DEAD_RATIO] = pre_lp_dead_ratio;
	feat[LEARNED_FEAT_EMA_GC_BYTE_YIELD] = (int16_t) (snap.ema_gc_q11 >> 4);
	feat[LEARNED_FEAT_LEFT_RIGHT_DEAD_SKEW] = pre_dead_skew;
	feat[LEARNED_FEAT_HEAP_BLK_CLUSTERING] = (n_items <= 1) ? 0 :
		(int16_t) Min(128, (128 * same_blk) / (n_items - 1));
	feat[LEARNED_FEAT_PAGE_SPLIT_CADENCE] =
		(cur_seq == 0U) ? 0 : learned_nbtree_cadence_q7(cur_seq, snap.last_full_seq);
	feat[LEARNED_FEAT_FPI_RISK_AFTER_CKPT] =
		(RelationNeedsWAL(rel) && XLogCheckBufferNeedsBackup(buf)) ? 128 : 0;

	if (pstate->slot_idx != LBT_INVALID_SLOT_IDX)
		islot = lbt_get_slot_ptr(pstate->slot_idx);

	if (islot != NULL)
	{
		lbt_slot_infer_fast(islot, feat, gc_max_blocks, split_pct,
							&used_gen, &flags);
	}
	else
	{
		learned_nbtree_infer_bank(LEARNED_NBTREE_BANK_ITER3, feat,
								  gc_max_blocks, split_pct);
	}

	/* Snapshot full-page decision into pstate for post-outcome ring emit */
	memcpy(pstate->feat, feat, sizeof(feat));
	pstate->have_full_event = true;
	pstate->need_bytes = (uint16_t) Min(newitemsz, (Size) UINT16_MAX);
	pstate->action_gc_bucket = lbt_gc_blocks_to_bucket(*gc_max_blocks);
	pstate->action_split_pct = (uint8_t) Max(10, Min(90, *split_pct));
	pstate->fpi_risk = (feat[LEARNED_FEAT_FPI_RISK_AFTER_CKPT] > 0) ? 1U : 0U;
	pstate->flags = flags;
	pstate->used_gen = used_gen;
	pstate->blocks_probed = 0;
	pstate->bytes_reclaimed = 0;
	pstate->dead_tuples_reclaimed = 0;
	pstate->free_after_gc = 0;
}

void
lbt_policy_record_gc(Relation rel, BlockNumber blkno,
					 uint32 blocks_probed, uint32 reclaimed_bytes)
{
	uint64		tag;
	uint32		idx;
	slock_t	   *lock;
	LearnedNbtreePageDyn *slot;

	if (blocks_probed == 0 || unlikely(lbt_shmem == NULL || !IsNormalProcessingMode()))
		return;

	tag = lbt_page_tag(rel, blkno);
	idx = lbt_dyn_idx(tag);
	lock = &lbt_shmem->dyn_locks[idx & LBT_PAGE_DYN_LOCK_MASK];
	slot = &lbt_shmem->dyn_slots[idx];

	SpinLockAcquire(lock);
	if (slot->tag_hash != tag)
		learned_nbtree_dyn_init(slot, tag);
	learned_nbtree_dyn_on_gc(slot, blocks_probed, reclaimed_bytes);
	SpinLockRelease(lock);
}

void
lbt_policy_record_split(Relation rel, BlockNumber left_blkno,
						BlockNumber right_blkno, bool gc_was_skipped)
{
	uint64		left_tag;
	uint64		right_tag;
	uint32		left_idx;
	uint32		right_idx;
	slock_t	   *left_lock;
	slock_t	   *right_lock;
	LearnedNbtreePageDyn left_copy;
	LearnedNbtreePageDyn dummy_right;

	if (unlikely(lbt_shmem == NULL || !IsNormalProcessingMode()))
		return;

	left_tag = lbt_page_tag(rel, left_blkno);
	right_tag = lbt_page_tag(rel, right_blkno);
	left_idx = lbt_dyn_idx(left_tag);
	right_idx = lbt_dyn_idx(right_tag);
	left_lock = &lbt_shmem->dyn_locks[left_idx & LBT_PAGE_DYN_LOCK_MASK];
	right_lock = &lbt_shmem->dyn_locks[right_idx & LBT_PAGE_DYN_LOCK_MASK];

	SpinLockAcquire(left_lock);
	if (lbt_shmem->dyn_slots[left_idx].tag_hash != left_tag)
		learned_nbtree_dyn_init(&lbt_shmem->dyn_slots[left_idx], left_tag);
	learned_nbtree_dyn_on_split(&lbt_shmem->dyn_slots[left_idx],
								&dummy_right,
								right_tag,
								gc_was_skipped ? 1 : 0);
	left_copy = dummy_right;
	SpinLockRelease(left_lock);

	SpinLockAcquire(right_lock);
	lbt_shmem->dyn_slots[right_idx] = left_copy;
	SpinLockRelease(right_lock);
}

void
lbt_policy_emit_sample(const LbtInsertPolicyState *pstate,
					   bool did_split, uint8 post_fill_pct)
{
	LbtIndexSlot *slot;
	LbtSample	s;
	uint64		ev;

	if (unlikely(lbt_shmem == NULL || !pstate->have_full_event ||
				 pstate->slot_idx >= LBT_MAX_SLOTS))
		return;

	slot = &lbt_shmem->slots[pstate->slot_idx];
	memset(&s, 0, sizeof(s));
	memcpy(s.feat, pstate->feat, sizeof(s.feat));
	s.slot_idx = (uint16_t) pstate->slot_idx;
	s.need_bytes = pstate->need_bytes;
	s.blocks_probed = pstate->blocks_probed;
	s.bytes_reclaimed = pstate->bytes_reclaimed;
	s.dead_tuples_reclaimed = pstate->dead_tuples_reclaimed;
	s.free_after_gc = pstate->free_after_gc;
	s.action_gc_bucket = pstate->action_gc_bucket;
	s.action_split_pct = pstate->action_split_pct;
	s.did_split = did_split ? 1U : 0U;
	s.fpi_risk = pstate->fpi_risk;
	s.post_fill_pct = post_fill_pct;
	s.flags = pstate->flags;
	if (pstate->blocks_probed > 0 && pstate->bytes_reclaimed == 0)
		s.flags |= LBT_SAMPLE_FLAG_ZERO_DEAD;
	s.active_gen = pstate->used_gen;

	lbt_slot_record_event(slot, &lbt_shmem->ring, (uint16_t) pstate->slot_idx, &s);

	if (pstate->mode == LBT_MODE_ONLINE)
	{
		ev = __atomic_load_n(&slot->full_page_events, __ATOMIC_RELAXED);
		if ((ev & 15U) == 0U)
			lbt_wake_bgworker();
	}
}

/*
 * Record a full-page event where bottom-up GC did NOT free enough space,
 * and subsequent _bt_dedup_pass() avoided the split instead.
 * Must NOT increment gc_splits_avoided or feed a false "GC succeeded"
 * sample to the online counterfactual trainer.
 */
void
lbt_policy_record_dedup_avoided(const LbtInsertPolicyState *pstate)
{
	LbtIndexSlot *slot;

	if (unlikely(lbt_shmem == NULL || !pstate->have_full_event ||
				 pstate->slot_idx >= LBT_MAX_SLOTS))
		return;

	slot = &lbt_shmem->slots[pstate->slot_idx];
	__atomic_fetch_add(&slot->full_page_events, 1U, __ATOMIC_RELAXED);
	if (pstate->blocks_probed > 0U)
	{
		__atomic_fetch_add(&slot->gc_blocks_probed,
						   (uint64) pstate->blocks_probed, __ATOMIC_RELAXED);
		__atomic_fetch_add(&slot->gc_bytes_reclaimed,
						   (uint64) pstate->bytes_reclaimed, __ATOMIC_RELAXED);
	}
}

/* ============================================================================
 * Background Worker: Zero-xmin-holdback Online Counterfactual Trainer
 * ============================================================================ */

static void
lbt_bgw_sigterm(SIGNAL_ARGS)
{
	int			save_errno = errno;

	lbt_got_sigterm = true;
	SetLatch(MyLatch);
	errno = save_errno;
}

void
lbt_bgworker_main(Datum main_arg)
{
	LbtTrainerWindow **windows;
	bool	   *touched;

	pqsignal(SIGTERM, lbt_bgw_sigterm);
	BackgroundWorkerUnblockSignals();

	if (lbt_shmem == NULL)
	{
		ereport(LOG,
				(errmsg("pg_learned_btree bgworker exiting: shared memory not initialized")));
		proc_exit(0);
	}

	windows = (LbtTrainerWindow **) calloc(LBT_MAX_SLOTS, sizeof(LbtTrainerWindow *));
	touched = (bool *) calloc(LBT_MAX_SLOTS, sizeof(bool));
	if (windows == NULL || touched == NULL)
		ereport(ERROR, (errmsg("pg_learned_btree bgworker out of memory")));

	pg_atomic_write_u32(&lbt_shmem->bgw_procno, (uint32) MyProcNumber);

	ereport(LOG,
			(errmsg("pg_learned_btree online trainer bgworker started (naptime=%dms)",
					lbt_bgworker_naptime_ms)));

	while (!lbt_got_sigterm)
	{
		LbtSample	s;
		int			popped = 0;
		int			rc;
		int			interval = Max(50, Min(10000, lbt_bgworker_naptime_ms));

		memset(touched, 0, LBT_MAX_SLOTS * sizeof(bool));

		/* Drain up to 4096 samples per wake-up cycle */
		while (popped < LBT_RING_CAP && lbt_ring_pop(&lbt_shmem->ring, &s))
		{
			uint32		sidx = s.slot_idx;

			popped++;
			if (sidx >= LBT_MAX_SLOTS)
				continue;
			if (!__atomic_load_n(&lbt_shmem->slots[sidx].in_use, __ATOMIC_ACQUIRE))
				continue;

			if (windows[sidx] == NULL)
			{
				windows[sidx] = (LbtTrainerWindow *) malloc(sizeof(LbtTrainerWindow));
				if (windows[sidx] == NULL)
					continue;
				lbt_trainer_window_init(windows[sidx]);
			}

			lbt_trainer_ingest_sample(&lbt_shmem->slots[sidx], windows[sidx], &s);
			touched[sidx] = true;
		}

		if (popped == 0)
			lbt_ring_tick_recover(&lbt_shmem->ring, 8U);

		/* Run shadow-guardrail & counterfactual training step on active ONLINE slots */
		for (uint32 i = 0; i < LBT_MAX_SLOTS; i++)
		{
			LbtIndexSlot *slot = &lbt_shmem->slots[i];

			if (windows[i] == NULL)
				continue;
			if (!__atomic_load_n(&slot->in_use, __ATOMIC_ACQUIRE))
				continue;

			/* Keep reset_epoch synced even when no new sample arrived */
			{
				uint32		ep = __atomic_load_n(&slot->reset_epoch, __ATOMIC_ACQUIRE);

				if (windows[i]->last_reset_epoch != ep)
					lbt_trainer_window_reset(windows[i], ep);
			}

			if (!touched[i] && windows[i]->new_since_step < 16U)
				continue;

			if (__atomic_load_n(&slot->mode, __ATOMIC_ACQUIRE) == (uint32) LBT_MODE_ONLINE)
			{
				LbtTrainStepResult step_res;
				LbtTrainStepStatus st;

				st = lbt_online_train_step(slot, windows[i], &step_res);
				if (st == LBT_STEP_UPDATED)
				{
					ereport(DEBUG1,
							(errmsg("pg_learned_btree slot %u (idx=%u) updated -> gen=%u cost %.3f->%.3f (iter3=%.3f, n=%u)",
									i, slot->index_oid, step_res.new_active_gen,
									step_res.cost_before, step_res.cost_after,
									step_res.cost_iter3, step_res.samples_used)));
				}
				else if (st == LBT_STEP_ROLLBACK)
				{
					ereport(LOG,
							(errmsg("pg_learned_btree slot %u (idx=%u) ROLLBACK -> gen=%u (fresh=%.3f vs iter3=%.3f, ewma=%.3f)",
									i, slot->index_oid, step_res.new_active_gen,
									step_res.cost_before, step_res.cost_iter3,
									step_res.ewma_cost)));
				}
			}
		}

		if (lbt_got_sigterm)
			break;

		rc = WaitLatch(MyLatch,
					   WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH,
					   interval,
					   PG_WAIT_EXTENSION);
		ResetLatch(MyLatch);

		if (rc & WL_POSTMASTER_DEATH)
			break;
	}

	pg_atomic_write_u32(&lbt_shmem->bgw_procno, UINT32_MAX);

	for (uint32 i = 0; i < LBT_MAX_SLOTS; i++)
		free(windows[i]);
	free(windows);
	free(touched);

	proc_exit(0);
}
