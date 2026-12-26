/*-------------------------------------------------------------------------
 *
 * lbt_internal.h
 *	  Internal declarations for zero-kernel-patch pg_learned_btree PGXS
 *	  extension.
 *
 * Keeps PostgreSQL's BTInsertStateData 100% unmodified so calls into
 * exported core symbols (_bt_binsrch_insert, _bt_search, etc.) have
 * zero ABI mismatch.
 *
 *-------------------------------------------------------------------------
 */
#ifndef LBT_INTERNAL_H
#define LBT_INTERNAL_H

#include "postgres.h"

#include "access/nbtree.h"
#include "storage/block.h"
#include "storage/buf.h"
#include "storage/bufpage.h"
#include "utils/relcache.h"

#include "learned_nbtree_weights.h"
#include "lbt_online_trainer.h"

#define LBT_INVALID_SLOT_IDX	UINT32_MAX

/*
 * Per-insert stack-allocated policy & telemetry carrier passed internally
 * through lbt_doinsert -> lbt_findinsertloc -> lbt_insertonpg -> lbt_split.
 */
typedef struct LbtInsertPolicyState
{
	LbtPolicyMode mode;
	uint32		slot_idx;

	bool		decided;
	bool		gc_skipped;
	bool		gc_avoided_split;
	bool		insert_recorded;
	int			split_pct;

	/* Captured full-page event data for LbtEventRing / pg_stat_learned_btree */
	bool		have_full_event;
	int16_t		feat[LEARNED_NBTREE_IN_DIM];
	uint16_t	need_bytes;
	uint16_t	blocks_probed;
	uint16_t	bytes_reclaimed;
	uint16_t	dead_tuples_reclaimed;
	uint16_t	free_after_gc;
	uint8_t		action_gc_bucket;
	uint8_t		action_split_pct;
	uint8_t		fpi_risk;
	uint8_t		flags;
	uint32_t	used_gen;
} LbtInsertPolicyState;

/* GUC variables (defined in pg_learned_btree.c) */
extern int	lbt_default_mode;
extern int	lbt_bgworker_naptime_ms;

/* Shared-memory lifecycle (lbt_policy.c) */
extern Size lbt_shmem_size(void);
extern void lbt_shmem_startup(void);
extern bool lbt_shmem_ready(void);

/* Mode registry & slot management (lbt_policy.c) */
extern uint64 lbt_get_config_epoch(void);
extern LbtPolicyMode lbt_resolve_index_mode(Oid db_oid, Oid table_oid,
											Oid index_oid, uint32 *slot_idx_out);
extern uint32 lbt_ensure_index_slot(Oid db_oid, Oid table_oid, Oid index_oid,
									LbtPolicyMode mode, bool is_explicit);
extern void lbt_set_table_mode_shmem(Oid db_oid, Oid table_oid,
									 LbtPolicyMode mode);
extern void lbt_set_index_mode_shmem(Oid db_oid, Oid table_oid, Oid index_oid,
									 LbtPolicyMode mode, bool is_explicit);
extern bool lbt_reset_index_slot_shmem(Oid db_oid, Oid index_oid);
extern LbtIndexSlot *lbt_get_slot_ptr(uint32 slot_idx);
extern void lbt_bump_config_epoch(void);
extern void lbt_wake_bgworker(void);

/* Foreground page-dynamics & policy hooks (lbt_policy.c) */
extern void lbt_policy_record_insert(Relation rel, BlockNumber blkno,
									 Page page, OffsetNumber newitemoff,
									 bool indexUnchanged);
extern void lbt_policy_capture_lp_dead(Page page,
									   int16 *pre_lp_dead_ratio,
									   int16 *pre_dead_skew);
extern void lbt_policy_mark_full_seq(Relation rel, BlockNumber blkno);
extern void lbt_policy_evaluate_full_page(Relation rel, Buffer buf,
										  OffsetNumber newitemoff,
										  Size newitemsz,
										  bool indexUnchanged,
										  int16 pre_lp_dead_ratio,
										  int16 pre_dead_skew,
										  LbtInsertPolicyState *pstate,
										  int *gc_max_blocks,
										  int *split_pct);
extern void lbt_policy_record_gc(Relation rel, BlockNumber blkno,
								 uint32 blocks_probed, uint32 reclaimed_bytes);
extern void lbt_policy_record_split(Relation rel, BlockNumber left_blkno,
									BlockNumber right_blkno, bool gc_was_skipped);
extern void lbt_policy_emit_sample(const LbtInsertPolicyState *pstate,
								   bool did_split, uint8 post_fill_pct);
extern void lbt_policy_record_dedup_avoided(const LbtInsertPolicyState *pstate);

/* Background worker entrypoint (lbt_policy.c) */
extern PGDLLEXPORT void lbt_bgworker_main(Datum main_arg);

/* Isolated nbtree write path (lbt_insert.c, lbt_dedup.c, lbt_splitloc.c) */
extern bool lbtinsert(Relation rel, Datum *values, bool *isnull,
					  ItemPointer ht_ctid, Relation heapRel,
					  IndexUniqueCheck checkUnique,
					  bool indexUnchanged,
					  struct IndexInfo *indexInfo);
extern bool lbt_doinsert(Relation rel, IndexTuple itup,
						 IndexUniqueCheck checkUnique, bool indexUnchanged,
						 Relation heapRel, LbtPolicyMode mode,
						 uint32 slot_idx);
extern bool lbt_bottomupdel_pass_policy(Relation rel, Buffer buf,
										Relation heapRel, Size newitemsz,
										int max_blocks,
										uint32 *blocks_probed,
										uint32 *reclaimed_bytes,
										uint32 *dead_tuples_out,
										bool *early_exit_out);
extern OffsetNumber lbt_findsplitloc(Relation rel, Page origpage,
									 OffsetNumber newitemoff, Size newitemsz,
									 IndexTuple newitem, bool *newitemonleft,
									 int policy_split_pct);

#endif							/* LBT_INTERNAL_H */
