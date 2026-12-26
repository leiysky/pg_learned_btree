-- pg_learned_btree regression test (zero-kernel-patch PGXS extension on vanilla PG 18)
CREATE EXTENSION IF NOT EXISTS pg_learned_btree;
CREATE EXTENSION IF NOT EXISTS amcheck;

-- Verify GUCs
SHOW pg_learned_btree.default_mode;

-- Test table with PK, UNIQUE, secondary btree index, and non-btree (hash) index
CREATE TABLE lbt_reg_t (
    id bigint PRIMARY KEY,
    k bigint NOT NULL,
    u text UNIQUE,
    h int NOT NULL,
    pad text
);
CREATE INDEX lbt_reg_k_idx ON lbt_reg_t (k);
CREATE INDEX lbt_reg_h_hash ON lbt_reg_t USING hash (h);

-- Verify native disk relam = 403 (btree) for all btree indexes
SELECT relname, relam
FROM pg_class
WHERE relname IN ('lbt_reg_t_pkey', 'lbt_reg_k_idx', 'lbt_reg_t_u_key')
ORDER BY relname;

-- Table-level hot switch applies ONLY to btree indexes (3, ignoring hash index)
SELECT learned_btree_set_mode('lbt_reg_t', 'frozen') AS frozen_btree_cnt;

-- Invalid mode rejected cleanly
SELECT learned_btree_set_mode('lbt_reg_t', 'bogus_mode');

-- Non-btree index rejected cleanly
SELECT learned_btree_set_mode('lbt_reg_h_hash', 'online');

-- Bulk INSERT + ON CONFLICT + COPY + UPDATE in frozen mode
INSERT INTO lbt_reg_t
SELECT g, (g * 7919) % 4000, 'u_' || g, g % 100, repeat('a', 60)
FROM generate_series(1, 12000) g;

INSERT INTO lbt_reg_t VALUES (1, 42, 'u_1', 1, 'conflict_upd')
ON CONFLICT (id) DO UPDATE SET k = EXCLUDED.k, pad = EXCLUDED.pad;

COPY lbt_reg_t FROM STDIN;
12001	77	u_12001	1	copy1
12002	88	u_12002	2	copy2
\.

UPDATE lbt_reg_t SET k = k + 50000 WHERE id <= 6000;

-- Verify frozen mode intercepted full-page events with zero online updates
SELECT table_name, index_name, mode, active_gen = 0 AS is_prior,
       full_page_events > 0 AS saw_full_pages,
       online_updates = 0 AS zero_online_updates
FROM pg_stat_learned_btree
WHERE table_name = 'lbt_reg_t'
ORDER BY index_name;

-- Switch single index to online & verify per-index override
SELECT learned_btree_set_mode('lbt_reg_k_idx', 'online') AS single_idx_cnt;
SELECT index_name, mode
FROM pg_stat_learned_btree
WHERE table_name = 'lbt_reg_t'
ORDER BY index_name;

-- Reset single index and verify counters zeroed
SELECT learned_btree_reset('lbt_reg_k_idx') AS reset_cnt;
SELECT index_name, mode, full_page_events, splits_total, online_updates, rollbacks
FROM pg_stat_learned_btree
WHERE index_name = 'lbt_reg_k_idx';

-- Hot switch table OFF: verify rd_indam->aminsert reverts to stock btinsert (0 new events)
SELECT learned_btree_set_mode('lbt_reg_t', 'off') AS off_cnt;
SELECT learned_btree_reset('lbt_reg_t') AS reset_all_cnt;
INSERT INTO lbt_reg_t
SELECT g, g, 'u_' || g, g % 100, repeat('b', 60)
FROM generate_series(20001, 26000) g;
SELECT index_name, mode, full_page_events
FROM pg_stat_learned_btree
WHERE table_name = 'lbt_reg_t'
ORDER BY index_name;

-- Verify native planner MIN/MAX optimization works on btree index
ANALYZE lbt_reg_t;
EXPLAIN (COSTS OFF) SELECT min(k), max(k) FROM lbt_reg_t;

-- Partitioned table support
CREATE TABLE lbt_part (id bigint, k bigint) PARTITION BY RANGE (id);
CREATE TABLE lbt_part_1 PARTITION OF lbt_part FOR VALUES FROM (1) TO (5001);
CREATE TABLE lbt_part_2 PARTITION OF lbt_part FOR VALUES FROM (5001) TO (10001);
CREATE INDEX lbt_part_k_idx ON lbt_part (k);
SELECT learned_btree_set_mode('lbt_part', 'frozen') AS part_idx_cnt;
INSERT INTO lbt_part SELECT g, (g * 13) % 5000 FROM generate_series(1, 9000) g;
SELECT count(*) FROM lbt_part;

-- Strict amcheck verification on every btree index
SELECT bt_index_parent_check('lbt_reg_t_pkey'::regclass, true);
SELECT bt_index_parent_check('lbt_reg_k_idx'::regclass, true);
SELECT bt_index_parent_check('lbt_reg_t_u_key'::regclass, true);
SELECT bt_index_parent_check('lbt_part_1_k_idx'::regclass, true);
SELECT bt_index_parent_check('lbt_part_2_k_idx'::regclass, true);

DROP TABLE lbt_part;
DROP TABLE lbt_reg_t;
