/*-------------------------------------------------------------------------
 *
 * lbt_dedup.c
 *	  Zero-kernel-patch batched bottom-up index deletion for pg_learned_btree.
 *
 * Adapted from PostgreSQL 18 src/backend/access/nbtree/nbtdedup.c and
 * src/backend/access/nbtree/nbtpage.c.
 *
 * Portions Copyright (c) 1996-2025, PostgreSQL Global Development Group
 * Portions Copyright (c) 1994, Regents of the University of California
 *
 * Implements policy-budgeted heap probing up to gc_max_blocks in
 * {4, 16, 64, 128} WITHOUT modifying heapam.c:
 *   1. Collects all leaf-page candidate TIDs and duplicate-interval hints.
 *   2. Groups candidates by heap BlockNumber and ranks block groups using
 *      stock PostgreSQL's promising/density power-of-two bucketing.
 *   3. Probes blocks in bounded batches (<= 8 blocks per batch with
 *      delstate.bottomup = false on production builds, or 1 block with
 *      bottomup = true under USE_ASSERT_CHECKING) via exported
 *      table_index_delete_tuples(), tracking per-block empty streaks and
 *      stopping early once target free space or empty_streak is reached.
 *   4. Emits a SINGLE XLOG_BTREE_DELETE WAL record covering all reclaimed
 *      TIDs across all batches with the merged snapshotConflictHorizon.
 *
 *-------------------------------------------------------------------------
 */
#include "postgres.h"

#include "access/nbtree.h"
#include "access/nbtxlog.h"
#include "access/tableam.h"
#include "access/transam.h"
#include "access/xloginsert.h"
#include "common/int.h"
#include "miscadmin.h"
#include "port/pg_bitutils.h"
#include "storage/bufmgr.h"
#include "utils/rel.h"

#include "lbt_internal.h"

typedef struct LbtBlockGroup
{
	BlockNumber blkno;
	int			first;			/* index into sorted_deltids */
	int			ntids;
	uint32		npromising_bucket;
	uint32		ntids_bucket;
} LbtBlockGroup;

/*
 * Finalize a duplicate interval into master delstate (identical contract to
 * core nbtdedup.c::_bt_bottomupdel_finish_pending).
 */
static void
lbt_bottomupdel_finish_pending(Page page, BTDedupState state,
							   TM_IndexDeleteOp *delstate)
{
	bool		dupinterval = (state->nitems > 1);

	Assert(state->nitems > 0);
	Assert(state->nitems <= state->nhtids);

	for (int i = 0; i < state->nitems; i++)
	{
		OffsetNumber offnum = state->baseoff + i;
		ItemId		itemid = PageGetItemId(page, offnum);
		IndexTuple	itup = (IndexTuple) PageGetItem(page, itemid);
		TM_IndexDelete *ideltid = &delstate->deltids[delstate->ndeltids];
		TM_IndexStatus *istatus = &delstate->status[delstate->ndeltids];

		if (!BTreeTupleIsPosting(itup))
		{
			ideltid->tid = itup->t_tid;
			ideltid->id = delstate->ndeltids;
			istatus->idxoffnum = offnum;
			istatus->knowndeletable = false;
			istatus->promising = dupinterval;
			istatus->freespace = ItemIdGetLength(itemid) + sizeof(ItemIdData);

			delstate->ndeltids++;
		}
		else
		{
			int			nitem = BTreeTupleGetNPosting(itup);
			bool		firstpromising = false;
			bool		lastpromising = false;

			if (dupinterval)
			{
				BlockNumber minblocklist,
							midblocklist,
							maxblocklist;

				minblocklist = ItemPointerGetBlockNumber(BTreeTupleGetHeapTID(itup));
				midblocklist = ItemPointerGetBlockNumber(BTreeTupleGetPostingN(itup, nitem / 2));
				maxblocklist = ItemPointerGetBlockNumber(BTreeTupleGetMaxHeapTID(itup));

				firstpromising = (minblocklist == midblocklist);
				lastpromising = (!firstpromising && midblocklist == maxblocklist);
			}

			for (int p = 0; p < nitem; p++)
			{
				ItemPointer htid = BTreeTupleGetPostingN(itup, p);

				ideltid->tid = *htid;
				ideltid->id = delstate->ndeltids;
				istatus->idxoffnum = offnum;
				istatus->knowndeletable = false;
				istatus->promising = ((firstpromising && p == 0) ||
									  (lastpromising && p == nitem - 1));
				istatus->freespace = sizeof(ItemPointerData);

				ideltid++;
				istatus++;
				delstate->ndeltids++;
			}
		}
	}

	if (dupinterval)
	{
		state->intervals[state->nintervals].nitems = state->nitems;
		state->nintervals++;
	}

	state->nhtids = 0;
	state->nitems = 0;
	state->phystupsize = 0;
}

static int
lbt_tid_cmp(const void *a, const void *b)
{
	TM_IndexDelete *d1 = (TM_IndexDelete *) a;
	TM_IndexDelete *d2 = (TM_IndexDelete *) b;

	return ItemPointerCompare(&d1->tid, &d2->tid);
}

static int
lbt_blockgroup_cmp(const void *a, const void *b)
{
	const LbtBlockGroup *g1 = (const LbtBlockGroup *) a;
	const LbtBlockGroup *g2 = (const LbtBlockGroup *) b;

	if (g1->npromising_bucket > g2->npromising_bucket)
		return -1;
	if (g1->npromising_bucket < g2->npromising_bucket)
		return 1;

	if (g1->ntids_bucket > g2->ntids_bucket)
		return -1;
	if (g1->ntids_bucket < g2->ntids_bucket)
		return 1;

	if (g1->blkno < g2->blkno)
		return -1;
	if (g1->blkno > g2->blkno)
		return 1;

	return 0;
}

static char *
lbt_delitems_update(BTVacuumPosting *updatable, int nupdatable,
					OffsetNumber *updatedoffsets, Size *updatedbuflen,
					bool needswal)
{
	char	   *updatedbuf = NULL;
	Size		buflen = 0;

	Assert(nupdatable > 0);

	for (int i = 0; i < nupdatable; i++)
	{
		BTVacuumPosting vacposting = updatable[i];
		Size		itemsz;

		_bt_update_posting(vacposting);

		itemsz = SizeOfBtreeUpdate + vacposting->ndeletedtids * sizeof(uint16);
		buflen += itemsz;
		updatedoffsets[i] = vacposting->updatedoffset;
	}

	if (needswal)
	{
		Size		offset = 0;

		updatedbuf = palloc(buflen);
		*updatedbuflen = buflen;
		for (int i = 0; i < nupdatable; i++)
		{
			BTVacuumPosting vacposting = updatable[i];
			Size		itemsz;
			xl_btree_update update;

			update.ndeletedtids = vacposting->ndeletedtids;
			memcpy(updatedbuf + offset, &update.ndeletedtids,
				   SizeOfBtreeUpdate);
			offset += SizeOfBtreeUpdate;

			itemsz = update.ndeletedtids * sizeof(uint16);
			memcpy(updatedbuf + offset, vacposting->deletetids, itemsz);
			offset += itemsz;
		}
	}

	return updatedbuf;
}

static void
lbt_delitems_delete(Relation rel, Buffer buf,
					TransactionId snapshotConflictHorizon, bool isCatalogRel,
					OffsetNumber *deletable, int ndeletable,
					BTVacuumPosting *updatable, int nupdatable)
{
	Page		page = BufferGetPage(buf);
	BTPageOpaque opaque;
	bool		needswal = RelationNeedsWAL(rel);
	char	   *updatedbuf = NULL;
	Size		updatedbuflen = 0;
	OffsetNumber updatedoffsets[MaxIndexTuplesPerPage];

	Assert(ndeletable > 0 || nupdatable > 0);

	if (nupdatable > 0)
		updatedbuf = lbt_delitems_update(updatable, nupdatable,
										 updatedoffsets, &updatedbuflen,
										 needswal);

	START_CRIT_SECTION();

	for (int i = 0; i < nupdatable; i++)
	{
		OffsetNumber updatedoffset = updatedoffsets[i];
		IndexTuple	itup = updatable[i]->itup;
		Size		itemsz = MAXALIGN(IndexTupleSize(itup));

		if (!PageIndexTupleOverwrite(page, updatedoffset, (Item) itup, itemsz))
			elog(PANIC, "failed to update partially dead item in block %u of index \"%s\"",
				 BufferGetBlockNumber(buf), RelationGetRelationName(rel));
	}

	if (ndeletable > 0)
		PageIndexMultiDelete(page, deletable, ndeletable);

	opaque = BTPageGetOpaque(page);
	opaque->btpo_flags &= ~BTP_HAS_GARBAGE;

	MarkBufferDirty(buf);

	if (needswal)
	{
		XLogRecPtr	recptr;
		xl_btree_delete xlrec_delete;

		xlrec_delete.snapshotConflictHorizon = snapshotConflictHorizon;
		xlrec_delete.ndeleted = ndeletable;
		xlrec_delete.nupdated = nupdatable;
		xlrec_delete.isCatalogRel = isCatalogRel;

		XLogBeginInsert();
		XLogRegisterBuffer(0, buf, REGBUF_STANDARD);
		XLogRegisterData(&xlrec_delete, SizeOfBtreeDelete);

		if (ndeletable > 0)
			XLogRegisterBufData(0, deletable,
								ndeletable * sizeof(OffsetNumber));

		if (nupdatable > 0)
		{
			XLogRegisterBufData(0, updatedoffsets,
								nupdatable * sizeof(OffsetNumber));
			XLogRegisterBufData(0, updatedbuf, updatedbuflen);
		}

		recptr = XLogInsert(RM_BTREE_ID, XLOG_BTREE_DELETE);
		PageSetLSN(page, recptr);
	}

	END_CRIT_SECTION();

	if (updatedbuf != NULL)
		pfree(updatedbuf);
	for (int i = 0; i < nupdatable; i++)
		pfree(updatable[i]->itup);
}

/*
 * Policy-budgeted bottom-up deletion pass on a full leaf page without any
 * changes to PostgreSQL's heapam.c.
 */
bool
lbt_bottomupdel_pass_policy(Relation rel, Buffer buf, Relation heapRel,
							Size newitemsz, int max_blocks,
							uint32 *blocks_probed,
							uint32 *reclaimed_bytes,
							uint32 *dead_tuples_out,
							bool *early_exit_out)
{
	OffsetNumber offnum,
				minoff,
				maxoff;
	Page		page = BufferGetPage(buf);
	BTPageOpaque opaque = BTPageGetOpaque(page);
	BTDedupState state;
	TM_IndexDeleteOp master;
	bool		neverdedup;
	int			nkeyatts = IndexRelationGetNumberOfKeyAttributes(rel);
	Size		free_before;
	Size		free_after;
	uint32		probed_total = 0;
	uint32		dead_reclaimed_total = 0;
	bool		early_exit = false;

	if (blocks_probed)
		*blocks_probed = 0;
	if (reclaimed_bytes)
		*reclaimed_bytes = 0;
	if (dead_tuples_out)
		*dead_tuples_out = 0;
	if (early_exit_out)
		*early_exit_out = false;

	if (max_blocks <= 0)
		return false;

	/* Passed-in newitemsz is MAXALIGNED but does not include line pointer */
	newitemsz += sizeof(ItemIdData);
	free_before = PageGetExactFreeSpace(page);

	/* Collect all leaf TIDs + duplicate-interval hints */
	state = (BTDedupState) palloc(sizeof(BTDedupStateData));
	state->deduplicate = true;
	state->nmaxitems = 0;
	state->maxpostingsize = BLCKSZ;
	state->base = NULL;
	state->baseoff = InvalidOffsetNumber;
	state->basetupsize = 0;
	state->htids = palloc(state->maxpostingsize);
	state->nhtids = 0;
	state->nitems = 0;
	state->phystupsize = 0;
	state->nintervals = 0;

	master.irel = rel;
	master.iblknum = BufferGetBlockNumber(buf);
	master.bottomup = false;
	master.bottomupfreespace = 0;
	master.ndeltids = 0;
	master.deltids = palloc(MaxTIDsPerBTreePage * sizeof(TM_IndexDelete));
	master.status = palloc(MaxTIDsPerBTreePage * sizeof(TM_IndexStatus));

	minoff = P_FIRSTDATAKEY(opaque);
	maxoff = PageGetMaxOffsetNumber(page);
	for (offnum = minoff;
		 offnum <= maxoff;
		 offnum = OffsetNumberNext(offnum))
	{
		ItemId		itemid = PageGetItemId(page, offnum);
		IndexTuple	itup = (IndexTuple) PageGetItem(page, itemid);

		Assert(!ItemIdIsDead(itemid));

		if (offnum == minoff)
		{
			_bt_dedup_start_pending(state, itup, offnum);
		}
		else if (_bt_keep_natts_fast(rel, state->base, itup) > nkeyatts &&
				 _bt_dedup_save_htid(state, itup))
		{
			/* Added to pending duplicate interval */
		}
		else
		{
			lbt_bottomupdel_finish_pending(page, state, &master);
			_bt_dedup_start_pending(state, itup, offnum);
		}
	}
	if (maxoff >= minoff)
		lbt_bottomupdel_finish_pending(page, state, &master);

	neverdedup = (state->nintervals == 0);

	pfree(state->htids);
	pfree(state);

	if (master.ndeltids > 0)
	{
		TM_IndexDelete *sorted_deltids;
		LbtBlockGroup *groups;
		int			ngroups = 0;
		int			limit_blocks;
		int			batch_max_blocks;
		int			max_empty_streak;
		int			target_freespace;
		int			empty_streak = 0;
		int			est_reclaimed = 0;
		int			total_deletable = 0;
		TransactionId max_horizon = InvalidTransactionId;
		TM_IndexDelete *batch_deltids;
		TM_IndexStatus *batch_status;
		int16	   *orig_id_map;
		int			b = 0;

		sorted_deltids = palloc(master.ndeltids * sizeof(TM_IndexDelete));
		memcpy(sorted_deltids, master.deltids,
			   master.ndeltids * sizeof(TM_IndexDelete));
		qsort(sorted_deltids, master.ndeltids, sizeof(TM_IndexDelete),
			  lbt_tid_cmp);

		groups = palloc(master.ndeltids * sizeof(LbtBlockGroup));
		{
			BlockNumber curblk = InvalidBlockNumber;

			for (int i = 0; i < master.ndeltids; i++)
			{
				BlockNumber blk = ItemPointerGetBlockNumber(&sorted_deltids[i].tid);
				bool		prom = master.status[sorted_deltids[i].id].promising;

				if (ngroups == 0 || blk != curblk)
				{
					groups[ngroups].blkno = blk;
					groups[ngroups].first = i;
					groups[ngroups].ntids = 1;
					groups[ngroups].npromising_bucket = prom ? 1U : 0U;
					groups[ngroups].ntids_bucket = 0;
					curblk = blk;
					ngroups++;
				}
				else
				{
					groups[ngroups - 1].ntids++;
					if (prom)
						groups[ngroups - 1].npromising_bucket++;
				}
			}

			for (int g = 0; g < ngroups; g++)
			{
				uint32		p = groups[g].npromising_bucket;
				uint32		n = (uint32) groups[g].ntids;

				groups[g].npromising_bucket = (p <= 4U) ? 4U : pg_nextpower2_32(p);
				groups[g].ntids_bucket = (n <= 4U) ? 4U : pg_nextpower2_32(n);
			}
		}

		qsort(groups, ngroups, sizeof(LbtBlockGroup), lbt_blockgroup_cmp);

		limit_blocks = Min(ngroups, max_blocks);
		target_freespace = (max_blocks >= 16) ?
			Max(BLCKSZ / 8, (int) newitemsz) :
			Max(BLCKSZ / 16, (int) newitemsz);
		max_empty_streak = (max_blocks <= 4) ? 2 :
			((max_blocks <= 16) ? 4 : 8);

#ifdef USE_ASSERT_CHECKING
		/*
		 * Stock heap_index_delete_tuples() has Assert(finalndeltids > 0 ||
		 * delstate->bottomup).  On assert-enabled builds, probing 1 block at
		 * a time with bottomup = true inspects the entire block safely and
		 * never trips the assertion even when zero tuples are dead.
		 */
		batch_max_blocks = 1;
#else
		batch_max_blocks = (max_blocks <= 4) ? 2 :
			((max_blocks <= 16) ? 4 : 8);
#endif

		batch_deltids = palloc(master.ndeltids * sizeof(TM_IndexDelete));
		batch_status = palloc(master.ndeltids * sizeof(TM_IndexStatus));
		orig_id_map = palloc(master.ndeltids * sizeof(int16));

		while (b < limit_blocks)
		{
			int			nb = Min(batch_max_blocks, limit_blocks - b);
			int			batch_n = 0;
			int			block_hits[8];
			TM_IndexDeleteOp batch_op;
			TransactionId h;

			Assert(nb <= 8);
			memset(block_hits, 0, sizeof(block_hits));

			for (int k = 0; k < nb; k++)
			{
				LbtBlockGroup *grp = &groups[b + k];

				for (int j = 0; j < grp->ntids; j++)
				{
					TM_IndexDelete *src = &sorted_deltids[grp->first + j];
					int16		oid = src->id;

					batch_deltids[batch_n].tid = src->tid;
					batch_deltids[batch_n].id = (int16) batch_n;
					batch_status[batch_n] = master.status[oid];
					batch_status[batch_n].knowndeletable = false;
					orig_id_map[batch_n] = oid;
					batch_n++;
				}
			}

			batch_op.irel = rel;
			batch_op.iblknum = BufferGetBlockNumber(buf);
#ifdef USE_ASSERT_CHECKING
			batch_op.bottomup = true;
			batch_op.bottomupfreespace = BLCKSZ;
#else
			batch_op.bottomup = false;
			batch_op.bottomupfreespace = 0;
#endif
			batch_op.ndeltids = batch_n;
			batch_op.deltids = batch_deltids;
			batch_op.status = batch_status;

			h = table_index_delete_tuples(heapRel, &batch_op);
			if (TransactionIdIsValid(h) &&
				(!TransactionIdIsValid(max_horizon) ||
				 TransactionIdPrecedes(max_horizon, h)))
			{
				max_horizon = h;
			}

			probed_total += (uint32) nb;

			for (int i = 0; i < batch_op.ndeltids; i++)
			{
				int16		bid = batch_op.deltids[i].id;

				if (batch_status[bid].knowndeletable)
				{
					int16		oid = orig_id_map[bid];
					BlockNumber hitblk = ItemPointerGetBlockNumber(&batch_op.deltids[i].tid);

					if (!master.status[oid].knowndeletable)
					{
						master.status[oid].knowndeletable = true;
						total_deletable++;
						est_reclaimed += master.status[oid].freespace;
					}

					for (int k = 0; k < nb; k++)
					{
						if (groups[b + k].blkno == hitblk)
						{
							block_hits[k]++;
							break;
						}
					}
				}
			}

			for (int k = 0; k < nb; k++)
			{
				if (block_hits[k] > 0)
					empty_streak = 0;
				else
					empty_streak++;
			}

			b += nb;

			if ((int) free_before + est_reclaimed >= (int) newitemsz &&
				est_reclaimed >= target_freespace)
			{
				early_exit = (b < limit_blocks);
				break;
			}

			if (empty_streak >= max_empty_streak)
			{
				early_exit = (b < limit_blocks);
				break;
			}
		}

		dead_reclaimed_total = (uint32) total_deletable;

		pfree(orig_id_map);
		pfree(batch_status);
		pfree(batch_deltids);
		pfree(groups);
		pfree(sorted_deltids);

		if (total_deletable > 0)
		{
			bool		isCatalogRel = RelationIsAccessibleInLogicalDecoding(heapRel);
			OffsetNumber postingidxoffnum = InvalidOffsetNumber;
			int			ndeletable = 0;
			int			nupdatable = 0;
			OffsetNumber deletable[MaxIndexTuplesPerPage];
			BTVacuumPosting updatable[MaxIndexTuplesPerPage];

			if (!XLogStandbyInfoActive())
				max_horizon = InvalidTransactionId;

			/*
			 * master.deltids is already in exact original leaf-page-wise order.
			 * Build deletable[] and updatable[] matching _bt_delitems_delete_check.
			 */
			for (int i = 0; i < master.ndeltids; i++)
			{
				TM_IndexStatus *dstatus = &master.status[master.deltids[i].id];
				OffsetNumber idxoffnum = dstatus->idxoffnum;
				ItemId		itemid = PageGetItemId(page, idxoffnum);
				IndexTuple	itup = (IndexTuple) PageGetItem(page, itemid);
				int			nestedi,
							nitem;
				BTVacuumPosting vacposting;

				if (idxoffnum == postingidxoffnum)
					continue;

				if (!BTreeTupleIsPosting(itup))
				{
					if (dstatus->knowndeletable)
						deletable[ndeletable++] = idxoffnum;
					continue;
				}

				postingidxoffnum = idxoffnum;
				nestedi = i;
				vacposting = NULL;
				nitem = BTreeTupleGetNPosting(itup);

				for (int p = 0; p < nitem; p++)
				{
					ItemPointer ptid = BTreeTupleGetPostingN(itup, p);
					int			ptidcmp = -1;

					for (; nestedi < master.ndeltids; nestedi++)
					{
						TM_IndexDelete *tcdeltid = &master.deltids[nestedi];
						TM_IndexStatus *tdstatus = &master.status[tcdeltid->id];

						if (tdstatus->idxoffnum != idxoffnum)
							break;
						if (!tdstatus->knowndeletable)
							continue;

						ptidcmp = ItemPointerCompare(&tcdeltid->tid, ptid);
						if (ptidcmp >= 0)
							break;
					}

					if (ptidcmp != 0)
						continue;

					if (vacposting == NULL)
					{
						vacposting = palloc(offsetof(BTVacuumPostingData, deletetids) +
											nitem * sizeof(uint16));
						vacposting->itup = itup;
						vacposting->updatedoffset = idxoffnum;
						vacposting->ndeletedtids = 0;
					}
					vacposting->deletetids[vacposting->ndeletedtids++] = p;
				}

				if (vacposting == NULL)
				{
					/* nothing deletable in this posting list */
				}
				else if (vacposting->ndeletedtids == nitem)
				{
					deletable[ndeletable++] = idxoffnum;
					pfree(vacposting);
				}
				else
				{
					updatable[nupdatable++] = vacposting;
				}
			}

			if (ndeletable > 0 || nupdatable > 0)
			{
				lbt_delitems_delete(rel, buf, max_horizon, isCatalogRel,
									deletable, ndeletable,
									updatable, nupdatable);
			}

			for (int i = 0; i < nupdatable; i++)
				pfree(updatable[i]);
		}
	}

	free_after = PageGetExactFreeSpace(page);
	if (blocks_probed)
		*blocks_probed = probed_total;
	if (reclaimed_bytes)
		*reclaimed_bytes = (free_after > free_before) ?
			(uint32) (free_after - free_before) : 0;
	if (dead_tuples_out)
		*dead_tuples_out = dead_reclaimed_total;
	if (early_exit_out)
		*early_exit_out = early_exit;

	pfree(master.deltids);
	pfree(master.status);

	if (neverdedup)
		return true;

	return PageGetExactFreeSpace(page) >= newitemsz;
}
