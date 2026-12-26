/*-------------------------------------------------------------------------
 *
 * pg_learned_btree.c
 *	  Zero-kernel-patch PGXS extension entrypoint:
 *	  - GUCs: pg_learned_btree.default_mode, bgworker_naptime_ms
 *	  - Shared memory & online trainer bgworker registration
 *	  - Runtime zero-DDL rd_indam->aminsert hot-swapping via
 *	    ExecutorStart_hook, ProcessUtility_hook & Relcache callback
 *	  - SQL API: learned_btree_set_mode(), learned_btree_reset(),
 *	    pg_stat_learned_btree
 *
 *-------------------------------------------------------------------------
 */
#include "postgres.h"

#include "access/amapi.h"
#include "access/nbtree.h"
#include "access/relation.h"
#include "catalog/index.h"
#include "catalog/namespace.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_class_d.h"
#include "catalog/pg_inherits.h"
#include "executor/executor.h"
#include "fmgr.h"
#include "funcapi.h"
#include "miscadmin.h"
#include "nodes/parsenodes.h"
#include "parser/parsetree.h"
#include "postmaster/bgworker.h"
#include "storage/ipc.h"
#include "storage/shmem.h"
#include "tcop/utility.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/inval.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"

#include "lbt_internal.h"

PG_MODULE_MAGIC;

/* GUCs */
int			lbt_default_mode = LBT_MODE_OFF;
int			lbt_bgworker_naptime_ms = 200;

static const struct config_enum_entry lbt_mode_options[] = {
	{"off", LBT_MODE_OFF, false},
	{"frozen", LBT_MODE_FROZEN, false},
	{"online", LBT_MODE_ONLINE, false},
	{NULL, 0, false}
};

/* Saved hook chain pointers */
static shmem_request_hook_type prev_shmem_request_hook = NULL;
static shmem_startup_hook_type prev_shmem_startup_hook = NULL;
static ExecutorStart_hook_type prev_ExecutorStart = NULL;
static ProcessUtility_hook_type prev_ProcessUtility = NULL;

/* Backend-local fast cache avoiding repeated relcache sync per statement */
#define LBT_LOCAL_CACHE_SIZE	64
#define LBT_LOCAL_CACHE_MASK	(LBT_LOCAL_CACHE_SIZE - 1)

typedef struct LbtLocalSyncEntry
{
	Oid			relid;
	uint64		epoch;
} LbtLocalSyncEntry;

static LbtLocalSyncEntry lbt_local_cache[LBT_LOCAL_CACHE_SIZE];
static uint64 lbt_local_relcache_epoch = 1;

static inline uint64
lbt_combined_epoch(void)
{
	uint64		cfg = lbt_get_config_epoch();

	return (cfg ^ (lbt_local_relcache_epoch * UINT64CONST(0x9e3779b97f4a7c15))) ^
		((uint64) (lbt_default_mode & 0x3) << 62);
}

static void
lbt_relcache_callback(Datum arg, Oid relid)
{
	lbt_local_relcache_epoch++;
	if (!OidIsValid(relid))
		memset(lbt_local_cache, 0, sizeof(lbt_local_cache));
	else
	{
		uint32		slot = (uint32) ((relid * 2654435761U) & LBT_LOCAL_CACHE_MASK);

		if (lbt_local_cache[slot].relid == relid)
			lbt_local_cache[slot].epoch = 0;
	}
}

/*
 * Sync a single index's private rd_indam->aminsert pointer to either
 * lbtinsert (frozen/online) or stock btinsert (off).
 */
static void
lbt_sync_single_index(Oid table_oid, Oid index_oid)
{
	Relation	idxrel;
	LbtPolicyMode mode;
	uint32		sidx = LBT_INVALID_SLOT_IDX;

	idxrel = index_open(index_oid, AccessShareLock);
	if (idxrel->rd_rel->relam == BTREE_AM_OID && idxrel->rd_indam != NULL)
	{
		mode = lbt_resolve_index_mode(MyDatabaseId, table_oid, index_oid, &sidx);
		if (mode == LBT_MODE_FROZEN || mode == LBT_MODE_ONLINE)
		{
			(void) lbt_ensure_index_slot(MyDatabaseId, table_oid,
										 index_oid, mode, false);
			idxrel->rd_indam->aminsert = lbtinsert;
		}
		else
		{
			if (sidx != LBT_INVALID_SLOT_IDX)
				(void) lbt_ensure_index_slot(MyDatabaseId, table_oid,
											 index_oid, LBT_MODE_OFF, false);
			idxrel->rd_indam->aminsert = btinsert;
		}
	}
	index_close(idxrel, AccessShareLock);
}

static void
lbt_sync_table_indexes_uncached(Oid relid)
{
	Relation	rel;
	List	   *indexlist;
	ListCell   *lc;

	if (!OidIsValid(relid) || !lbt_shmem_ready())
		return;

	rel = relation_open(relid, AccessShareLock);

	if (rel->rd_rel->relkind == RELKIND_PARTITIONED_TABLE)
	{
		List	   *parts = find_all_inheritors(relid, AccessShareLock, NULL);

		foreach(lc, parts)
		{
			Oid			part_oid = lfirst_oid(lc);

			if (part_oid != relid)
				lbt_sync_table_indexes_uncached(part_oid);
		}
		list_free(parts);
		relation_close(rel, AccessShareLock);
		return;
	}

	if (rel->rd_rel->relkind != RELKIND_RELATION &&
		rel->rd_rel->relkind != RELKIND_MATVIEW)
	{
		relation_close(rel, AccessShareLock);
		return;
	}

	indexlist = RelationGetIndexList(rel);
	foreach(lc, indexlist)
	{
		Oid			idxoid = lfirst_oid(lc);

		lbt_sync_single_index(relid, idxoid);
	}
	list_free(indexlist);

	relation_close(rel, AccessShareLock);
}

static void
lbt_ensure_table_synced(Oid relid)
{
	uint64		cur_epoch;
	uint32		cslot;

	if (!OidIsValid(relid) || !lbt_shmem_ready())
		return;

	cur_epoch = lbt_combined_epoch();
	cslot = (uint32) ((relid * 2654435761U) & LBT_LOCAL_CACHE_MASK);

	if (lbt_local_cache[cslot].relid == relid &&
		lbt_local_cache[cslot].epoch == cur_epoch)
		return;

	lbt_sync_table_indexes_uncached(relid);

	lbt_local_cache[cslot].relid = relid;
	lbt_local_cache[cslot].epoch = cur_epoch;
}

/* ============================================================================
 * Hooks: shmem, ExecutorStart (INSERT/UPDATE/MERGE), ProcessUtility (COPY)
 * ============================================================================ */

static void
lbt_shmem_request(void)
{
	if (prev_shmem_request_hook)
		prev_shmem_request_hook();

	RequestAddinShmemSpace(lbt_shmem_size());
	RequestNamedLWLockTranche("pg_learned_btree", 1);
}

static void
lbt_shmem_startup_hook(void)
{
	if (prev_shmem_startup_hook)
		prev_shmem_startup_hook();

	lbt_shmem_startup();
}

static void
lbt_ExecutorStart(QueryDesc *queryDesc, int eflags)
{
	if (prev_ExecutorStart)
		prev_ExecutorStart(queryDesc, eflags);
	else
		standard_ExecutorStart(queryDesc, eflags);

	if ((eflags & EXEC_FLAG_EXPLAIN_ONLY) != 0 ||
		queryDesc == NULL ||
		queryDesc->plannedstmt == NULL ||
		queryDesc->estate == NULL ||
		!lbt_shmem_ready())
		return;

	if (queryDesc->plannedstmt->resultRelations != NIL)
	{
		ListCell   *lc;

		foreach(lc, queryDesc->plannedstmt->resultRelations)
		{
			Index		rti = lfirst_int(lc);
			RangeTblEntry *rte = exec_rt_fetch(rti, queryDesc->estate);

			if (rte != NULL && rte->rtekind == RTE_RELATION &&
				OidIsValid(rte->relid))
			{
				lbt_ensure_table_synced(rte->relid);
			}
		}
	}
}

static void
lbt_ProcessUtility(PlannedStmt *pstmt, const char *queryString,
				   bool readOnlyTree, ProcessUtilityContext context,
				   ParamListInfo params, QueryEnvironment *queryEnv,
				   DestReceiver *dest, QueryCompletion *qc)
{
	if (lbt_shmem_ready() && pstmt != NULL && pstmt->utilityStmt != NULL &&
		IsA(pstmt->utilityStmt, CopyStmt))
	{
		CopyStmt   *cstmt = (CopyStmt *) pstmt->utilityStmt;

		if (cstmt->is_from && cstmt->relation != NULL)
		{
			Oid			relid = RangeVarGetRelid(cstmt->relation,
												 AccessShareLock, true);

			if (OidIsValid(relid))
				lbt_ensure_table_synced(relid);
		}
	}

	if (prev_ProcessUtility)
		prev_ProcessUtility(pstmt, queryString, readOnlyTree, context,
							params, queryEnv, dest, qc);
	else
		standard_ProcessUtility(pstmt, queryString, readOnlyTree, context,
								params, queryEnv, dest, qc);
}

void
_PG_init(void)
{
	BackgroundWorker worker;

	if (!process_shared_preload_libraries_in_progress)
	{
		ereport(ERROR,
				(errmsg("pg_learned_btree must be loaded via shared_preload_libraries")));
	}

	DefineCustomEnumVariable("pg_learned_btree.default_mode",
							 "Default nbtree policy mode for tables/indexes without explicit override.",
							 "Valid values are 'off', 'frozen', and 'online'.",
							 &lbt_default_mode,
							 LBT_MODE_OFF,
							 lbt_mode_options,
							 PGC_USERSET,
							 0,
							 NULL, NULL, NULL);

	DefineCustomIntVariable("pg_learned_btree.bgworker_naptime_ms",
							"Wake-up interval in milliseconds for pg_learned_btree online trainer.",
							NULL,
							&lbt_bgworker_naptime_ms,
							200,
							50,
							10000,
							PGC_SIGHUP,
							GUC_UNIT_MS,
							NULL, NULL, NULL);

	MarkGUCPrefixReserved("pg_learned_btree");

	/* Register shared-memory hooks */
	prev_shmem_request_hook = shmem_request_hook;
	shmem_request_hook = lbt_shmem_request;

	prev_shmem_startup_hook = shmem_startup_hook;
	shmem_startup_hook = lbt_shmem_startup_hook;

	/* Register executor, utility & relcache invalidation hooks */
	prev_ExecutorStart = ExecutorStart_hook;
	ExecutorStart_hook = lbt_ExecutorStart;

	prev_ProcessUtility = ProcessUtility_hook;
	ProcessUtility_hook = lbt_ProcessUtility;

	CacheRegisterRelcacheCallback(lbt_relcache_callback, (Datum) 0);

	/* Register zero-xmin-holdback shmem-only online trainer bgworker */
	memset(&worker, 0, sizeof(worker));
	snprintf(worker.bgw_name, BGW_MAXLEN, "pg_learned_btree online trainer");
	snprintf(worker.bgw_type, BGW_MAXLEN, "pg_learned_btree trainer");
	worker.bgw_flags = BGWORKER_SHMEM_ACCESS;
	worker.bgw_start_time = BgWorkerStart_ConsistentState;
	worker.bgw_restart_time = 2;
	snprintf(worker.bgw_library_name, MAXPGPATH, "pg_learned_btree");
	snprintf(worker.bgw_function_name, BGW_MAXLEN, "lbt_bgworker_main");
	worker.bgw_main_arg = (Datum) 0;
	worker.bgw_notify_pid = 0;

	RegisterBackgroundWorker(&worker);
}

/* ============================================================================
 * SQL Functions: learned_btree_set_mode, learned_btree_reset, pg_stat view
 * ============================================================================ */

static LbtPolicyMode
lbt_parse_mode_text(const char *s)
{
	if (pg_strcasecmp(s, "off") == 0)
		return LBT_MODE_OFF;
	if (pg_strcasecmp(s, "frozen") == 0)
		return LBT_MODE_FROZEN;
	if (pg_strcasecmp(s, "online") == 0)
		return LBT_MODE_ONLINE;

	ereport(ERROR,
			(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
			 errmsg("invalid pg_learned_btree mode \"%s\"", s),
			 errhint("Valid modes are 'off', 'frozen', and 'online'.")));
	return LBT_MODE_OFF;
}

static const char *
lbt_mode_to_string(LbtPolicyMode mode)
{
	switch (mode)
	{
		case LBT_MODE_FROZEN:
			return "frozen";
		case LBT_MODE_ONLINE:
			return "online";
		default:
			return "off";
	}
}

PG_FUNCTION_INFO_V1(learned_btree_set_mode);
Datum
learned_btree_set_mode(PG_FUNCTION_ARGS)
{
	Oid			target = PG_GETARG_OID(0);
	char	   *mode_str = text_to_cstring(PG_GETARG_TEXT_PP(1));
	LbtPolicyMode mode = lbt_parse_mode_text(mode_str);
	Relation	rel;
	char		relkind;
	int			updated = 0;

	if (!lbt_shmem_ready())
		ereport(ERROR,
				(errmsg("pg_learned_btree shared memory is not initialized")));

	rel = relation_open(target, AccessShareLock);
	relkind = rel->rd_rel->relkind;

	if (relkind == RELKIND_INDEX)
	{
		Oid			tbl_oid;

		if (rel->rd_rel->relam != BTREE_AM_OID)
		{
			relation_close(rel, AccessShareLock);
			ereport(ERROR,
					(errcode(ERRCODE_WRONG_OBJECT_TYPE),
					 errmsg("index \"%s\" is not a btree index",
							get_rel_name(target))));
		}

		tbl_oid = IndexGetRelation(target, false);
		relation_close(rel, AccessShareLock);

		lbt_set_index_mode_shmem(MyDatabaseId, tbl_oid, target, mode, true);
		lbt_sync_single_index(tbl_oid, target);
		memset(lbt_local_cache, 0, sizeof(lbt_local_cache));
		updated = 1;
	}
	else if (relkind == RELKIND_RELATION || relkind == RELKIND_MATVIEW)
	{
		List	   *indexlist = RelationGetIndexList(rel);
		ListCell   *lc;

		relation_close(rel, AccessShareLock);

		lbt_set_table_mode_shmem(MyDatabaseId, target, mode);

		foreach(lc, indexlist)
		{
			Oid			idxoid = lfirst_oid(lc);
			Relation	idxrel = index_open(idxoid, AccessShareLock);
			bool		is_btree = (idxrel->rd_rel->relam == BTREE_AM_OID);

			index_close(idxrel, AccessShareLock);

			if (is_btree)
			{
				(void) lbt_ensure_index_slot(MyDatabaseId, target, idxoid,
											 mode, false);
				lbt_sync_single_index(target, idxoid);
				updated++;
			}
		}
		list_free(indexlist);
		memset(lbt_local_cache, 0, sizeof(lbt_local_cache));
	}
	else if (relkind == RELKIND_PARTITIONED_TABLE)
	{
		List	   *parts = find_all_inheritors(target, AccessShareLock, NULL);
		ListCell   *lc;

		relation_close(rel, AccessShareLock);
		lbt_set_table_mode_shmem(MyDatabaseId, target, mode);

		foreach(lc, parts)
		{
			Oid			part_oid = lfirst_oid(lc);

			if (part_oid == target)
				continue;
			{
				Relation	prel = relation_open(part_oid, AccessShareLock);
				List	   *ilist = RelationGetIndexList(prel);
				ListCell   *ilc;

				relation_close(prel, AccessShareLock);
				lbt_set_table_mode_shmem(MyDatabaseId, part_oid, mode);

				foreach(ilc, ilist)
				{
					Oid			idxoid = lfirst_oid(ilc);
					Relation	idxrel = index_open(idxoid, AccessShareLock);
					bool		is_btree = (idxrel->rd_rel->relam == BTREE_AM_OID);

					index_close(idxrel, AccessShareLock);
					if (is_btree)
					{
						(void) lbt_ensure_index_slot(MyDatabaseId, part_oid,
													 idxoid, mode, false);
						lbt_sync_single_index(part_oid, idxoid);
						updated++;
					}
				}
				list_free(ilist);
			}
		}
		list_free(parts);
		memset(lbt_local_cache, 0, sizeof(lbt_local_cache));
	}
	else
	{
		relation_close(rel, AccessShareLock);
		ereport(ERROR,
				(errcode(ERRCODE_WRONG_OBJECT_TYPE),
				 errmsg("target OID %u must be a table or btree index", target)));
	}

	if (mode == LBT_MODE_ONLINE)
		lbt_wake_bgworker();

	PG_RETURN_INT32(updated);
}

PG_FUNCTION_INFO_V1(learned_btree_reset);
Datum
learned_btree_reset(PG_FUNCTION_ARGS)
{
	Oid			target = PG_GETARG_OID(0);
	Relation	rel;
	char		relkind;
	int			reset_cnt = 0;

	if (!lbt_shmem_ready())
		ereport(ERROR,
				(errmsg("pg_learned_btree shared memory is not initialized")));

	rel = relation_open(target, AccessShareLock);
	relkind = rel->rd_rel->relkind;

	if (relkind == RELKIND_INDEX)
	{
		relation_close(rel, AccessShareLock);
		if (lbt_reset_index_slot_shmem(MyDatabaseId, target))
			reset_cnt = 1;
	}
	else if (relkind == RELKIND_RELATION || relkind == RELKIND_MATVIEW)
	{
		List	   *indexlist = RelationGetIndexList(rel);
		ListCell   *lc;

		relation_close(rel, AccessShareLock);
		foreach(lc, indexlist)
		{
			if (lbt_reset_index_slot_shmem(MyDatabaseId, lfirst_oid(lc)))
				reset_cnt++;
		}
		list_free(indexlist);
	}
	else
	{
		relation_close(rel, AccessShareLock);
		ereport(ERROR,
				(errcode(ERRCODE_WRONG_OBJECT_TYPE),
				 errmsg("target OID %u must be a table or index", target)));
	}

	PG_RETURN_INT32(reset_cnt);
}

PG_FUNCTION_INFO_V1(pg_stat_learned_btree_rows);
Datum
pg_stat_learned_btree_rows(PG_FUNCTION_ARGS)
{
	ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
	TupleDesc	tupdesc;
	Tuplestorestate *tupstore;

	if (!lbt_shmem_ready())
		ereport(ERROR,
				(errmsg("pg_learned_btree shared memory is not initialized")));

	InitMaterializedSRF(fcinfo, 0);
	tupstore = rsinfo->setResult;
	tupdesc = rsinfo->setDesc;

	for (uint32 i = 0; i < LBT_MAX_SLOTS; i++)
	{
		LbtIndexSlot *slot = lbt_get_slot_ptr(i);
		Datum		values[13];
		bool		nulls[13];
		char	   *tname;
		char	   *iname;
		LbtPolicyMode mode;

		if (slot == NULL || !__atomic_load_n(&slot->in_use, __ATOMIC_ACQUIRE))
			continue;
		if ((Oid) slot->db_oid != MyDatabaseId)
			continue;

		tname = get_rel_name((Oid) slot->table_oid);
		iname = get_rel_name((Oid) slot->index_oid);
		if (iname == NULL)
			continue;			/* dropped index */

		mode = (LbtPolicyMode) __atomic_load_n(&slot->mode, __ATOMIC_ACQUIRE);

		memset(nulls, 0, sizeof(nulls));
		values[0] = ObjectIdGetDatum((Oid) slot->index_oid);
		if (tname != NULL)
			values[1] = CStringGetTextDatum(tname);
		else
			nulls[1] = true;
		values[2] = CStringGetTextDatum(iname);
		values[3] = CStringGetTextDatum(lbt_mode_to_string(mode));
		values[4] = Int64GetDatum((int64) __atomic_load_n(&slot->active_gen, __ATOMIC_ACQUIRE));
		values[5] = Int64GetDatum((int64) __atomic_load_n(&slot->full_page_events, __ATOMIC_RELAXED));
		values[6] = Int64GetDatum((int64) __atomic_load_n(&slot->gc_splits_avoided, __ATOMIC_RELAXED));
		values[7] = Int64GetDatum((int64) __atomic_load_n(&slot->gc_blocks_probed, __ATOMIC_RELAXED));
		values[8] = Int64GetDatum((int64) __atomic_load_n(&slot->gc_bytes_reclaimed, __ATOMIC_RELAXED));
		values[9] = Int64GetDatum((int64) __atomic_load_n(&slot->splits_total, __ATOMIC_RELAXED));
		values[10] = Int64GetDatum((int64) __atomic_load_n(&slot->online_updates, __ATOMIC_RELAXED));
		values[11] = Int64GetDatum((int64) __atomic_load_n(&slot->rollbacks, __ATOMIC_RELAXED));
		values[12] = Float8GetDatum(lbt_slot_ewma_cost(slot));

		tuplestore_putvalues(tupstore, tupdesc, values, nulls);
	}

	return (Datum) 0;
}
