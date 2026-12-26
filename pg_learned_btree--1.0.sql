/* pg_learned_btree--1.0.sql */

-- complain if script is sourced in psql, rather than via CREATE EXTENSION
\echo Use "CREATE EXTENSION pg_learned_btree" to load this file. \quit

CREATE FUNCTION learned_btree_set_mode(target regclass, mode text)
RETURNS integer
AS 'MODULE_PATHNAME', 'learned_btree_set_mode'
LANGUAGE C STRICT VOLATILE;

CREATE FUNCTION learned_btree_reset(target regclass)
RETURNS integer
AS 'MODULE_PATHNAME', 'learned_btree_reset'
LANGUAGE C STRICT VOLATILE;

CREATE FUNCTION pg_stat_learned_btree_rows(
    OUT indexrelid oid,
    OUT table_name text,
    OUT index_name text,
    OUT mode text,
    OUT active_gen bigint,
    OUT full_page_events bigint,
    OUT gc_splits_avoided bigint,
    OUT gc_blocks_probed bigint,
    OUT gc_bytes_reclaimed bigint,
    OUT splits_total bigint,
    OUT online_updates bigint,
    OUT rollbacks bigint,
    OUT ewma_cost double precision
)
RETURNS SETOF record
AS 'MODULE_PATHNAME', 'pg_stat_learned_btree_rows'
LANGUAGE C STRICT VOLATILE;

CREATE VIEW pg_stat_learned_btree AS
SELECT
    indexrelid,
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
    ewma_cost
FROM pg_stat_learned_btree_rows();
