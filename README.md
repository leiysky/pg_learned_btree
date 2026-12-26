# pg_learned_btree

> [!WARNING]
> **For entertainment and educational hacking only — NOT recommended for production use.**
> This extension monkey-patches cached `IndexAmRoutine` (`rd_indam->aminsert`) function pointers in memory to explore PostgreSQL 18 `nbtree` internals. Spin it up in a disposable scratch instance for fun, read the companion essay, and keep it far away from any production database.

`pg_learned_btree` is a zero-kernel-patch loadable extension for **PostgreSQL 18** (`USE_PGXS=1`) that replaces hardcoded `nbtree` leaf-split and pre-split heap-cleanup heuristics with a **1.7 KB (`842 × int16`) fixed-point neural policy** and an optional **per-index online background trainer**.

It requires **zero modifications to PostgreSQL source code, on-disk 8 KB B-Tree page formats, or WAL record layouts**. Indexes remain standard native `btree` (`relam = 403`), preserving out-of-the-box compatibility with `PRIMARY KEY`, `UNIQUE`, partitioned tables, planner `MIN`/`MAX` fast paths, `pg_upgrade`, physical replication, and `amcheck`.

Companion essay: *I Finally Learned B-Tree by Writing a Learned B-Tree*. Full architecture, fixed-point math, feature table, and training equations: [`docs/DESIGN.md`](docs/DESIGN.md).

---

## How It Works

See [`docs/DESIGN.md`](docs/DESIGN.md) for the complete 16-feature byte-space specification, Q8.7 integer MAC/decoding equations, 3-stage offline trainer (`sim-trainer`), and online counterfactual NLMS + shadow EWMA rollback formulas.

1. **In-Memory `IndexAmRoutine` Hot-Swapping (`0` DDL changes)**
   PostgreSQL allocates a private, non-`const` `IndexAmRoutine` (`rd_indam`) inside each cached index relation's `rd_indexcxt`. When loaded via `shared_preload_libraries`, `pg_learned_btree` hooks executor startup and `COPY` to swap `idxrel->rd_indam->aminsert` to `lbtinsert` on opted-in `btree` indexes, and snaps it directly back to stock `btinsert` when set to `'off'`.
2. **24-Byte Page Scratchpad + `16 → 24 → 16 → 2` Fixed-Point Policy (`~80–90 ns`)**
   A 65,536-slot shared-memory table (`1.5 MB`) tracks short-term byte-space insertion offsets, spread, monotonic streaks, and historical heap-probe byte yields per active leaf page. Only on the cold full-page slow path (when an 8 KB leaf page cannot fit an incoming tuple even after free `LP_DEAD` reclamation), the extension extracts 16 byte-normalized Q8.7 features and runs a pure integer `16 → 24 → 16 → 2` ReLU network (`0` floating-point instructions, `0` heap allocations) to choose:
   - **Pre-split heap-probe budget**: `{0, 4, 16, 64, 128}` heap blocks grouped by leaf `TID` cluster density and inspected via exported `table_index_delete_tuples` (`bottomup = false` in `<= 8`-block batches, emitting a single standard `XLOG_BTREE_DELETE` record) to reclaim dead versions across both `indexUnchanged` and key-mutating updates and cancel unnecessary splits.
   - **Fallback left-page split ratio**: `[10%, 90%]` in byte space when a split is still required, constrained strictly to legal candidates validated by PostgreSQL's own `_bt_findsplitloc` (free-space bounds, suffix truncation, Posting Lists, plus a `256 B` internal-fanout separator guard).
3. **Lock-Free Per-Index Online Counterfactual Trainer (`bgworker`)**
   In `'online'` mode, full-page events enqueue a 64-byte sample into a lock-free shared-memory ring buffer. A background worker holding zero transaction snapshots (`xmin` is never held back, so `VACUUM` is unaffected) wakes every `200 ms`, replays each opted-in index's recent 256 real full-page samples using its measured dead-bytes-per-block yield, nudges a private double-buffered weight bank (`~0.6 ms` per step) anchored around the offline prior, and atomically rolls back (`< 1 µs`) via a shadow EWMA guardrail if a sudden workload shift degrades cost.

---

## Repository Layout

- `docs/DESIGN.md` — full specification of the coupled 2D control policy, 24 B `LearnedNbtreePageDyn` layout, 16D byte-space features, offline 3-stage training pipeline, and online `bgworker` trainer.

- `pg_learned_btree.c`, `pg_learned_btree.control`, `pg_learned_btree--1.0.sql` — PGXS extension entry point, `rd_indam` hot-swap hooks, shared memory, GUCs, `bgworker`, and SQL views.
- `lbt_policy.c`, `lbt_online_trainer.h`, `include/learned_nbtree_weights.h` — 24 B page-state table, 16D byte-space feature extraction, Q8.7 `int16` inference, and pure C99 online counterfactual NLMS trainer with shadow rollback.
- `lbt_insert.c`, `lbt_splitloc.c`, `lbt_dedup.c`, `lbt_internal.h` — self-contained `nbtree` split/insert path adapted from PostgreSQL 18 (`src/backend/access/nbtree/`, retaining upstream PostgreSQL Global Development Group copyright notices).
- `sql/`, `expected/` — `pg_regress` regression suite (`installcheck`, including `amcheck` parent/heap verification).
- `tests/test_lbt_online_trainer.c` — standalone C99 unit & microbenchmark suite for inference, per-index online divergence, bimodal shock rollback, and seqlock safety.
- `sim-trainer/` — standalone Rust 8 KB page simulator and 3-stage offline trainer (STE quantized warm-start → drifting-rheostat `LM-CMA-ES` + CVaR → discrete `int16` coordinate polish) that produces `include/learned_nbtree_weights.h`.

---

## Build & Install (PostgreSQL 18)

Ensure PostgreSQL 18 development headers (`pg_config`) and `contrib/amcheck` are installed:

```bash
make PG_CONFIG=pg_config
make PG_CONFIG=pg_config install
```

Preload the shared library in `postgresql.conf`:

```ini
shared_preload_libraries = 'pg_learned_btree'
pg_learned_btree.default_mode = 'off'          # 'off' | 'frozen' | 'online'
pg_learned_btree.bgworker_naptime_ms = 200     # 50..10000 ms
```

Restart PostgreSQL and run the regression suite and standalone trainer tests:

```bash
make PG_CONFIG=pg_config installcheck
make test-trainer
```

---

## SQL Usage

Enable the extension in your database:

```sql
CREATE EXTENSION pg_learned_btree;
```

### Switch modes per table or per index at runtime (zero DDL changes)

- `'off'` — restores native `btinsert` in `rd_indam` (zero full-page interception, bit-exact stock PostgreSQL behavior).
- `'frozen'` — uses the offline-trained 1,684 B `int16` prior weights (`0` online updates).
- `'online'` — initializes from the offline prior and adapts a dedicated weight bank for each index in the background.

```sql
-- Apply to all btree indexes on a table (including PRIMARY KEY, UNIQUE, and partitions)
SELECT learned_btree_set_mode('orders'::regclass, 'online');

-- Override a single btree index
SELECT learned_btree_set_mode('orders_pkey'::regclass, 'frozen');

-- Revert to stock PostgreSQL btinsert immediately
SELECT learned_btree_set_mode('orders'::regclass, 'off');

-- Reset per-index telemetry and revert weights to the offline prior
SELECT learned_btree_reset('orders'::regclass);
```

### Inspect live per-index telemetry

```sql
SELECT
    table_name,
    index_name,
    mode,
    active_gen,
    full_page_events,
    gc_splits_avoided,
    gc_blocks_probed,
    gc_bytes_reclaimed,
    splits_total,
    online_updates,
    rollbacks,
    round(ewma_cost::numeric, 4) AS ewma_cost
FROM pg_stat_learned_btree;
```

---

## Reproducing Offline Weights (`sim-trainer`)

To run the standalone 8 KB continuous-rheostat simulator tests or regenerate `include/learned_nbtree_weights.h`:

```bash
cd sim-trainer
cargo test --release
```

---

## Attribution

`lbt_insert.c`, `lbt_splitloc.c`, and `lbt_dedup.c` are adapted from PostgreSQL 18 `src/backend/access/nbtree/` (`Portions Copyright (c) 1996-2025, PostgreSQL Global Development Group`, distributed under the PostgreSQL License).
