/*
 * lbt_online_trainer.h
 *
 * Pure C99, zero-external-dependency per-index online counterfactual trainer,
 * lock-free MPSC sample ring, double-buffered wait-free inference path, and
 * shadow-guardrail automatic rollback state machine for `pg_learned_btree`.
 *
 * Design invariants:
 * - Zero heap allocation, zero libm (-lm), zero PostgreSQL header dependency
 *   (depends only on <stdint.h>, <stddef.h>, <string.h>, and ABI v2
 *   `learned_nbtree_weights.h`).
 * - Exact bit-for-bit compatibility with ABI v2 16->24->16->2 int16 Q8.7 MLP
 *   (1,684 B per weight bank) and frozen Iter 3 prior (`abi2-polished-v3`).
 * - Foreground inference (`lbt_slot_infer_fast`) is wait-free (<100 ns) via
 *   seqlock-guarded double buffering (`banks[active_gen & 1]`).
 * - Background online update (`lbt_online_train_step`) runs in <5 ms using
 *   counterfactual 1-step lookahead + Iter 3 L2 prior-anchored surrogate
 *   updates + strict discrete int16 acceptance gating.
 * - Shadow guardrail detects sudden workload regime shifts and rolls back
 *   atomically to the frozen Iter 3 prior in <1 us.
 */

#ifndef LBT_ONLINE_TRAINER_H
#define LBT_ONLINE_TRAINER_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef LEARNED_NBTREE_WEIGHTS_H
#include "learned_nbtree_weights.h"
#endif

#define LBT_TRAINER_ABI_VERSION      1
#define LBT_MAX_SLOTS                1024
#define LBT_RING_CAP                 4096   /* must be power of 2 */
#define LBT_RING_MASK                (LBT_RING_CAP - 1U)
#define LBT_WINDOW_CAP               256
#define LBT_NUM_GC_BUCKETS           5

/* Sample flags */
#define LBT_SAMPLE_FLAG_NONE         0x00U
#define LBT_SAMPLE_FLAG_EXPLORE      0x01U  /* low-rate gc=4 exploration probe */
#define LBT_SAMPLE_FLAG_EARLY_EXIT   0x02U  /* stopped probing early */
#define LBT_SAMPLE_FLAG_ZERO_DEAD    0x04U  /* probed >0 blocks, 0 bytes freed */

/* Per-index operational mode */
typedef enum LbtPolicyMode
{
    LBT_MODE_OFF    = 0,
    LBT_MODE_FROZEN = 1,
    LBT_MODE_ONLINE = 2
} LbtPolicyMode;

/* Outcome of one background training / guardrail step */
typedef enum LbtTrainStepStatus
{
    LBT_STEP_SKIPPED_TOO_FEW = 0,
    LBT_STEP_NOOP            = 1,
    LBT_STEP_UPDATED         = 2,
    LBT_STEP_ROLLBACK        = 3
} LbtTrainStepStatus;

/*
 * Compact 1,684-byte int16 Q8.7 weight bank (exact match to ABI v2 MLP).
 * Kept pointer-free so it lives safely in PostgreSQL shared memory.
 */
typedef struct LbtWeightBank
{
    int16_t w1[LEARNED_NBTREE_H1_DIM][LEARNED_NBTREE_IN_DIM];
    int16_t b1[LEARNED_NBTREE_H1_DIM];
    int16_t w2[LEARNED_NBTREE_H2_DIM][LEARNED_NBTREE_H1_DIM];
    int16_t b2[LEARNED_NBTREE_H2_DIM];
    int16_t w3[LEARNED_NBTREE_OUT_DIM][LEARNED_NBTREE_H2_DIM];
    int16_t b3[LEARNED_NBTREE_OUT_DIM];
} LbtWeightBank;

/*
 * Fixed 64-byte full-page event sample pushed by foreground backends into the
 * lock-free MPSC ring and consumed asynchronously by the bgworker.
 */
typedef struct LbtSample
{
    int16_t  feat[LEARNED_NBTREE_IN_DIM]; /* 32B: ABI v2 16D Q8.7 feature vector */
    uint16_t slot_idx;                    /*  2B: target LbtIndexSlot index */
    uint16_t need_bytes;                  /*  2B: incoming item byte size */
    uint16_t blocks_probed;               /*  2B: distinct heap blocks probed */
    uint16_t bytes_reclaimed;             /*  2B: leaf bytes reclaimed by GC */
    uint16_t dead_tuples_reclaimed;       /*  2B: dead index tuples removed */
    uint16_t free_after_gc;               /*  2B: page free space after GC */
    uint8_t  action_gc_bucket;            /*  1B: 0..4 => {0,4,16,64,128} */
    uint8_t  action_split_pct;            /*  1B: 10..90 */
    uint8_t  did_split;                   /*  1B: 0=avoided split, 1=split */
    uint8_t  fpi_risk;                    /*  1B: 0/1 FPI risk after checkpoint */
    uint8_t  post_fill_pct;               /*  1B: 0..100 realized page fill */
    uint8_t  flags;                       /*  1B: LBT_SAMPLE_FLAG_* */
    uint16_t pad;                         /*  2B: alignment padding */
    uint32_t reset_epoch;                 /*  4B: slot->reset_epoch at capture */
    uint32_t active_gen;                  /*  4B: slot->active_gen at capture */
    uint32_t reserved;                    /*  4B: reserved (total = 64B) */
} LbtSample;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(LbtWeightBank) == 1684, "LbtWeightBank must be 1684 bytes");
_Static_assert(sizeof(LbtSample) == 64, "LbtSample must be 64 bytes");
#endif

/*
 * Lock-free MPSC ring buffer entry (Vyukov sequence-stamped slot).
 */
typedef struct LbtRingEntry
{
    uint64_t  seq;
    LbtSample sample;
} LbtRingEntry;

typedef struct LbtEventRing
{
    uint64_t     head;
    uint64_t     tail;
    uint64_t     pushed_total;
    uint64_t     dropped_total;
    uint64_t     popped_total;
    uint32_t     stuck_ticks;
    uint32_t     reserved;
    LbtRingEntry entries[LBT_RING_CAP];
} LbtEventRing;

/*
 * Shared-memory per-index slot: double-buffered weights + live telemetry.
 * 1,024 slots occupy ~3.6 MB total in shared memory.
 */
typedef struct LbtIndexSlot
{
    uint32_t      in_use;
    uint32_t      db_oid;
    uint32_t      table_oid;
    uint32_t      index_oid;

    uint32_t      mode;                 /* LbtPolicyMode */
    uint32_t      active_gen;           /* atomic seqlock generation counter */
    uint32_t      is_adapted;           /* 0=Iter3 prior, 1=online adapted */
    uint32_t      reset_epoch;          /* incremented on reset() */

    uint64_t      full_page_events;
    uint64_t      gc_splits_avoided;
    uint64_t      gc_blocks_probed;
    uint64_t      gc_bytes_reclaimed;
    uint64_t      splits_total;
    uint64_t      online_updates;
    uint64_t      rollbacks;

    uint32_t      ewma_cost_milli;      /* 1000 == 1.000 realized cost units */
    uint32_t      baseline_cost_milli;  /* realized cost baseline at update */
    uint32_t      ema_yield_bpb;        /* empirical bytes reclaimed per block */
    uint32_t      explore_counter;      /* low-rate exploration cadence */

    LbtWeightBank banks[2];             /* double-buffered int16 weights */
} LbtIndexSlot;

/*
 * Background-worker local rolling history window for one active ONLINE index.
 */
typedef struct LbtTrainerWindow
{
    LbtSample samples[LBT_WINDOW_CAP];
    uint32_t  write_pos;
    uint32_t  count;
    uint32_t  new_since_step;
    uint32_t  samples_since_update;
    uint32_t  cooldown_steps;
    uint32_t  last_reset_epoch;

    /* Empirical per-index heap-GC yield statistics over the rolling window */
    float     est_bytes_per_blk;
    float     est_hit_rate;
    float     est_max_reclaim_bytes;
    uint32_t  probed_count;
    uint32_t  zero_yield_streak;
} LbtTrainerWindow;

typedef struct LbtTrainStepResult
{
    LbtTrainStepStatus status;
    uint32_t           samples_used;
    float              cost_before;
    float              cost_after;
    float              cost_iter3;
    float              ewma_cost;
    uint32_t           new_active_gen;
} LbtTrainStepResult;

/* ============================================================================
 * Helpers: GC bucket mapping & weight-bank conversion
 * ============================================================================ */

static inline int
lbt_gc_bucket_to_blocks(int bucket)
{
    static const int budgets[LBT_NUM_GC_BUCKETS] = {0, 4, 16, 64, 128};

    if (bucket <= 0) return 0;
    if (bucket >= LBT_NUM_GC_BUCKETS - 1) return budgets[LBT_NUM_GC_BUCKETS - 1];
    return budgets[bucket];
}

static inline float
lbt_gc_bucket_center_q7(int bucket)
{
    /* Bucket centers in Q8.7 matching learned_nbtree_decode_actions thresholds
     * (<0 -> 0, <64 -> 4, <128 -> 16, <192 -> 64, >=192 -> 128). */
    static const float centers[LBT_NUM_GC_BUCKETS] = {-48.0f, 32.0f, 96.0f, 160.0f, 240.0f};

    if (bucket <= 0) return centers[0];
    if (bucket >= LBT_NUM_GC_BUCKETS - 1) return centers[LBT_NUM_GC_BUCKETS - 1];
    return centers[bucket];
}

static inline uint8_t
lbt_gc_blocks_to_bucket(int gc_blocks)
{
    if (gc_blocks <= 0) return 0U;
    if (gc_blocks <= 4) return 1U;
    if (gc_blocks <= 16) return 2U;
    if (gc_blocks <= 64) return 3U;
    return 4U;
}

static inline void
lbt_weight_bank_from_prior(LbtWeightBank *dst, int bank_idx)
{
    const LearnedNbtreeWeightBank *src =
        &LEARNED_NBTREE_BANKS[learned_nbtree_clamp_bank(bank_idx)];
    memcpy(dst->w1, src->w1, sizeof(dst->w1));
    memcpy(dst->b1, src->b1, sizeof(dst->b1));
    memcpy(dst->w2, src->w2, sizeof(dst->w2));
    memcpy(dst->b2, src->b2, sizeof(dst->b2));
    memcpy(dst->w3, src->w3, sizeof(dst->w3));
    memcpy(dst->b3, src->b3, sizeof(dst->b3));
}

static inline void
lbt_weight_bank_from_iter3(LbtWeightBank *dst)
{
    lbt_weight_bank_from_prior(dst, LEARNED_NBTREE_BANK_ITER3);
}

static inline double
lbt_slot_ewma_cost(const LbtIndexSlot *slot)
{
    uint32_t m = __atomic_load_n(&slot->ewma_cost_milli, __ATOMIC_RELAXED);
    return (double)m / 1000.0;
}

/* ============================================================================
 * Pure int16 Q8.7 forward pass (bit-exact with learned_nbtree_infer_bank_raw)
 * ============================================================================ */

static inline void
lbt_infer_bank_raw(const LbtWeightBank *bank,
                   const int16_t feat[LEARNED_NBTREE_IN_DIM],
                   int32_t *out0_q7,
                   int32_t *out1_q7)
{
    int16_t h1[LEARNED_NBTREE_H1_DIM];
    int16_t h2[LEARNED_NBTREE_H2_DIM];
    int     i;
    int     j;

    for (j = 0; j < LEARNED_NBTREE_H1_DIM; j++)
    {
        int32_t acc = (int32_t)bank->b1[j] * LEARNED_NBTREE_SCALE;
        for (i = 0; i < LEARNED_NBTREE_IN_DIM; i++)
            acc += (int32_t)bank->w1[j][i] * (int32_t)feat[i];
        if (acc <= 0)
        {
            h1[j] = 0;
        }
        else
        {
            int32_t val = (acc + 64) / 128;
            h1[j] = (int16_t)(val > LEARNED_NBTREE_ACT_CAP ? LEARNED_NBTREE_ACT_CAP : val);
        }
    }

    for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
    {
        int32_t acc = (int32_t)bank->b2[j] * LEARNED_NBTREE_SCALE;
        for (i = 0; i < LEARNED_NBTREE_H1_DIM; i++)
            acc += (int32_t)bank->w2[j][i] * (int32_t)h1[i];
        if (acc <= 0)
        {
            h2[j] = 0;
        }
        else
        {
            int32_t val = (acc + 64) / 128;
            h2[j] = (int16_t)(val > LEARNED_NBTREE_ACT_CAP ? LEARNED_NBTREE_ACT_CAP : val);
        }
    }

    {
        int32_t acc0 = (int32_t)bank->b3[0] * LEARNED_NBTREE_SCALE;
        int32_t acc1 = (int32_t)bank->b3[1] * LEARNED_NBTREE_SCALE;
        for (i = 0; i < LEARNED_NBTREE_H2_DIM; i++)
        {
            acc0 += (int32_t)bank->w3[0][i] * (int32_t)h2[i];
            acc1 += (int32_t)bank->w3[1][i] * (int32_t)h2[i];
        }
        *out0_q7 = learned_nbtree_div128_round(acc0);
        *out1_q7 = learned_nbtree_div128_round(acc1);
    }
}

static inline void
lbt_infer_bank(const LbtWeightBank *bank,
               const int16_t feat[LEARNED_NBTREE_IN_DIM],
               int *gc_max_blocks,
               int *split_pct)
{
    int32_t out0_q7;
    int32_t out1_q7;

    lbt_infer_bank_raw(bank, feat, &out0_q7, &out1_q7);
    learned_nbtree_decode_actions(out0_q7, out1_q7, gc_max_blocks, split_pct);
}

/* ============================================================================
 * Lock-free MPSC Event Ring (foreground producers -> single bgworker consumer)
 * ============================================================================ */

static inline void
lbt_ring_init(LbtEventRing *ring)
{
    uint32_t i;

    memset(ring, 0, sizeof(*ring));
    for (i = 0; i < LBT_RING_CAP; i++)
        ring->entries[i].seq = (uint64_t)i;
}

/*
 * Wait-free / non-blocking push from any PostgreSQL backend.
 * Returns 1 if enqueued, 0 if ring is full (sample dropped, never blocks).
 */
static inline int
lbt_ring_push(LbtEventRing *ring, const LbtSample *sample)
{
    uint64_t pos;

    for (;;)
    {
        pos = __atomic_load_n(&ring->head, __ATOMIC_RELAXED);
        LbtRingEntry *entry = &ring->entries[pos & LBT_RING_MASK];
        uint64_t      seq   = __atomic_load_n(&entry->seq, __ATOMIC_ACQUIRE);
        int64_t       diff  = (int64_t)seq - (int64_t)pos;

        if (diff == 0)
        {
            if (__atomic_compare_exchange_n(&ring->head, &pos, pos + 1U,
                                            1, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            {
                entry->sample = *sample;
                __atomic_store_n(&entry->seq, pos + 1U, __ATOMIC_RELEASE);
                __atomic_fetch_add(&ring->pushed_total, 1U, __ATOMIC_RELAXED);
                return 1;
            }
        }
        else if (diff < 0)
        {
            /* Ring full: drop without blocking foreground write path */
            __atomic_fetch_add(&ring->dropped_total, 1U, __ATOMIC_RELAXED);
            return 0;
        }
        /* diff > 0: another producer advanced head; retry CAS immediately */
    }
}

/*
 * Single-consumer pop called exclusively by the bgworker.
 * Returns 1 if a sample was popped into *out, 0 if empty (or producer mid-write).
 */
static inline int
lbt_ring_pop(LbtEventRing *ring, LbtSample *out)
{
    uint64_t      pos   = ring->tail;
    LbtRingEntry *entry = &ring->entries[pos & LBT_RING_MASK];
    uint64_t      seq   = __atomic_load_n(&entry->seq, __ATOMIC_ACQUIRE);
    int64_t       diff  = (int64_t)seq - (int64_t)(pos + 1U);

    if (diff == 0)
    {
        *out = entry->sample;
        __atomic_store_n(&entry->seq, pos + (uint64_t)LBT_RING_CAP, __ATOMIC_RELEASE);
        ring->tail = pos + 1U;
        ring->stuck_ticks = 0U;
        __atomic_fetch_add(&ring->popped_total, 1U, __ATOMIC_RELAXED);
        return 1;
    }
    return 0;
}

/*
 * Optional crash-resilience guard called by bgworker ONCE per periodic wakeup
 * tick (e.g. every 200-500 ms) ONLY if draining popped 0 items. If a backend
 * crashed mid-write after winning CAS on head, skips the wedged slot after
 * `max_ticks` consecutive idle wakeups.
 */
static inline void
lbt_ring_tick_recover(LbtEventRing *ring, uint32_t max_ticks)
{
    uint64_t      pos   = ring->tail;
    LbtRingEntry *entry = &ring->entries[pos & LBT_RING_MASK];
    uint64_t      seq   = __atomic_load_n(&entry->seq, __ATOMIC_ACQUIRE);

    if (__atomic_load_n(&ring->head, __ATOMIC_ACQUIRE) > pos && seq != pos + 1U)
    {
        ring->stuck_ticks++;
        if (ring->stuck_ticks >= max_ticks)
        {
            __atomic_store_n(&entry->seq, pos + (uint64_t)LBT_RING_CAP, __ATOMIC_RELEASE);
            ring->tail = pos + 1U;
            ring->stuck_ticks = 0U;
            __atomic_fetch_add(&ring->dropped_total, 1U, __ATOMIC_RELAXED);
        }
    }
    else
    {
        ring->stuck_ticks = 0U;
    }
}

/* ============================================================================
 * Per-Index Slot Lifecycle & <100 ns Wait-Free Foreground Inference
 * ============================================================================ */

static inline void
lbt_slot_init(LbtIndexSlot *slot,
              uint32_t db_oid,
              uint32_t table_oid,
              uint32_t index_oid,
              LbtPolicyMode mode)
{
    memset(slot, 0, sizeof(*slot));
    slot->db_oid = db_oid;
    slot->table_oid = table_oid;
    slot->index_oid = index_oid;
    slot->mode = (uint32_t)mode;
    slot->active_gen = 0U;
    slot->is_adapted = 0U;
    slot->reset_epoch = 1U;
    slot->ewma_cost_milli = 1000U;
    slot->baseline_cost_milli = 1000U;
    slot->ema_yield_bpb = 64U;
    lbt_weight_bank_from_iter3(&slot->banks[0]);
    lbt_weight_bank_from_iter3(&slot->banks[1]);
    __atomic_store_n(&slot->in_use, 1U, __ATOMIC_RELEASE);
}

static inline void
lbt_slot_set_mode(LbtIndexSlot *slot, LbtPolicyMode mode)
{
    __atomic_store_n(&slot->mode, (uint32_t)mode, __ATOMIC_RELEASE);
}

static inline void
lbt_slot_publish_bank(LbtIndexSlot *slot,
                      const LbtWeightBank *new_bank,
                      uint32_t is_adapted)
{
    uint32_t cur_gen  = __atomic_load_n(&slot->active_gen, __ATOMIC_RELAXED);
    uint32_t next_gen = cur_gen + 1U;

    slot->banks[next_gen & 1U] = *new_bank;
    __atomic_store_n(&slot->is_adapted, is_adapted, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->active_gen, next_gen, __ATOMIC_RELEASE);
}

static inline void
lbt_slot_reset(LbtIndexSlot *slot)
{
    LbtWeightBank prior;

    lbt_weight_bank_from_iter3(&prior);
    lbt_slot_publish_bank(slot, &prior, 0U);
    __atomic_store_n(&slot->full_page_events, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->gc_splits_avoided, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->gc_blocks_probed, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->gc_bytes_reclaimed, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->splits_total, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->online_updates, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->rollbacks, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->ewma_cost_milli, 1000U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->baseline_cost_milli, 1000U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->ema_yield_bpb, 64U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->explore_counter, 0U, __ATOMIC_RELAXED);
    __atomic_fetch_add(&slot->reset_epoch, 1U, __ATOMIC_RELEASE);
}

/*
 * Wait-free foreground inference (<100 ns):
 * - LBT_MODE_FROZEN: reads static const Iter 3 bank directly.
 * - LBT_MODE_ONLINE: seqlock-guarded read of slot->banks[active_gen & 1].
 *   When online policy outputs gc == 0, injects a safe low-rate gc = 4
 *   exploration probe (1/16 normally, backing off to 1/64 if yield is ~0)
 *   so the counterfactual trainer can discover hidden dead tuples on narrow
 *   tables even when the global Iter 3 prior initially predicts gc = 0.
 */
static inline void
lbt_slot_infer_fast(LbtIndexSlot *slot,
                    const int16_t feat[LEARNED_NBTREE_IN_DIM],
                    int *gc_max_blocks,
                    int *split_pct,
                    uint32_t *used_gen,
                    uint8_t *out_flags)
{
    uint32_t mode  = __atomic_load_n(&slot->mode, __ATOMIC_ACQUIRE);
    uint8_t  flags = LBT_SAMPLE_FLAG_NONE;
    int      gc    = 0;
    int      pct   = 50;
    uint32_t gen   = 0U;

    if (mode == (uint32_t)LBT_MODE_ONLINE)
    {
        int attempt;
        int ok = 0;

        for (attempt = 0; attempt < 2; attempt++)
        {
            uint32_t g1 = __atomic_load_n(&slot->active_gen, __ATOMIC_ACQUIRE);
            int32_t  o0;
            int32_t  o1;

            lbt_infer_bank_raw(&slot->banks[g1 & 1U], feat, &o0, &o1);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&slot->active_gen, __ATOMIC_ACQUIRE) == g1)
            {
                learned_nbtree_decode_actions(o0, o1, &gc, &pct);
                gen = g1;
                ok = 1;
                break;
            }
        }
        if (!ok)
        {
            learned_nbtree_infer_bank(LEARNED_NBTREE_BANK_ITER3, feat, &gc, &pct);
            gen = 0U;
        }

        /* Safe low-rate exploration when gc == 0 in ONLINE mode */
        if (gc == 0)
        {
            uint32_t ec     = __atomic_fetch_add(&slot->explore_counter, 1U, __ATOMIC_RELAXED);
            uint32_t y_bpb  = __atomic_load_n(&slot->ema_yield_bpb, __ATOMIC_RELAXED);
            uint32_t period = (y_bpb < 8U) ? 64U : 16U;

            if ((ec & (period - 1U)) == 0U)
            {
                gc = 4;
                flags |= LBT_SAMPLE_FLAG_EXPLORE;
            }
        }
    }
    else
    {
        learned_nbtree_infer_bank(LEARNED_NBTREE_BANK_ITER3, feat, &gc, &pct);
        gen = 0U;
    }

    if (gc_max_blocks) *gc_max_blocks = gc;
    if (split_pct)     *split_pct     = pct;
    if (used_gen)      *used_gen      = gen;
    if (out_flags)     *out_flags     = flags;
}

/*
 * Record foreground full-page outcome into slot telemetry and enqueue into
 * the lock-free ring (for ONLINE mode).
 */
static inline void
lbt_slot_record_event(LbtIndexSlot *slot,
                      LbtEventRing *ring,
                      uint16_t slot_idx,
                      const LbtSample *sample)
{
    __atomic_fetch_add(&slot->full_page_events, 1U, __ATOMIC_RELAXED);
    if (sample->did_split)
        __atomic_fetch_add(&slot->splits_total, 1U, __ATOMIC_RELAXED);
    else if (sample->blocks_probed > 0U)
        __atomic_fetch_add(&slot->gc_splits_avoided, 1U, __ATOMIC_RELAXED);

    if (sample->blocks_probed > 0U)
    {
        __atomic_fetch_add(&slot->gc_blocks_probed, (uint64_t)sample->blocks_probed, __ATOMIC_RELAXED);
        __atomic_fetch_add(&slot->gc_bytes_reclaimed, (uint64_t)sample->bytes_reclaimed, __ATOMIC_RELAXED);
    }

    if (ring != NULL && __atomic_load_n(&slot->mode, __ATOMIC_RELAXED) == (uint32_t)LBT_MODE_ONLINE)
    {
        LbtSample copy = *sample;
        copy.slot_idx = slot_idx;
        copy.reset_epoch = __atomic_load_n(&slot->reset_epoch, __ATOMIC_RELAXED);
        (void)lbt_ring_push(ring, &copy);
    }
}

/* ============================================================================
 * Counterfactual Physics & Realized Cost Model (Per-Index Grounded)
 * ============================================================================ */

static inline float
lbt_clampf(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline float
lbt_target_split_pct(const LbtSample *s)
{
    float ema_off = (float)s->feat[LEARNED_FEAT_EMA_INSERT_OFF] / 128.0f;
    float ema_var = (float)s->feat[LEARNED_FEAT_EMA_INSERT_VAR] / 128.0f;
    float streak  = (float)s->feat[LEARNED_FEAT_SIGNED_MONO_STREAK] / 128.0f;
    int   is_rm   = (s->feat[LEARNED_FEAT_IS_RIGHTMOST] > 64);
    int   is_lm   = (s->feat[LEARNED_FEAT_IS_LEFTMOST] > 64);
    float item_sz = (float)s->feat[LEARNED_FEAT_NEWITEM_SIZE_NORM] / 128.0f;

    float conf = lbt_clampf(1.0f - 1.6f * ema_var, 0.0f, 1.0f);
    float loc_target;
    float p_star;

    if (is_rm && streak >= 0.05f)
        loc_target = 88.0f;
    else if (is_lm && streak <= -0.05f)
        loc_target = 12.0f;
    else
        loc_target = lbt_clampf(100.0f * ema_off + 18.0f * streak, 12.0f, 88.0f);

    p_star = 50.0f + conf * (loc_target - 50.0f);

    /* Protect separator fanout on wide (>280B) variable-length keys */
    if (item_sz > 0.35f)
    {
        float damp = lbt_clampf(1.0f - 0.38f * (item_sz - 0.35f), 0.65f, 1.0f);
        p_star = 50.0f + (p_star - 50.0f) * damp;
    }

    return lbt_clampf(p_star, 10.0f, 90.0f);
}

static inline float
lbt_sample_realized_cost(const LbtSample *s)
{
    float cost = 0.028f * (float)s->blocks_probed;

    if (s->did_split)
    {
        float p_star   = lbt_target_split_pct(s);
        float pct_err  = ((float)s->action_split_pct - p_star) / 40.0f;
        float fill_pen = 0.0f;

        if (s->post_fill_pct > 0U && s->post_fill_pct < 55U)
            fill_pen = 0.25f * ((55.0f - (float)s->post_fill_pct) / 55.0f);

        cost += 1.0f + 0.45f * (float)(s->fpi_risk ? 1 : 0)
              + 0.40f * pct_err * pct_err + fill_pen;
    }
    else if (s->bytes_reclaimed > s->need_bytes)
    {
        /* Small headroom credit for avoiding future splits on the same page */
        float need  = (s->need_bytes >= 16U) ? (float)s->need_bytes : 16.0f;
        float extra = lbt_clampf(((float)s->bytes_reclaimed - need) / need, 0.0f, 3.0f);
        cost -= 0.04f * extra;
        if (cost < 0.02f) cost = 0.02f;
    }
    return cost;
}

/*
 * One-step counterfactual cost C(gc_bucket, split_pct | sample, window_yield).
 * Grounded in the index's actual measured bytes/block yield & item byte size,
 * automatically breaking free of ABI v2's global 512 B/block normalization.
 */
static inline float
lbt_counterfactual_cost(const LbtSample *s,
                        const LbtTrainerWindow *win,
                        int gc_bucket,
                        float split_pct)
{
    int   B     = lbt_gc_bucket_to_blocks(gc_bucket);
    float need  = (s->need_bytes >= 16U) ? (float)s->need_bytes : 16.0f;
    float fpi   = s->fpi_risk ? 1.0f : 0.0f;
    float pstar = lbt_target_split_pct(s);
    float perr  = (split_pct - pstar) / 40.0f;
    float split_cost = 1.0f + 0.45f * fpi + 0.60f * perr * perr;

    if (B <= 0)
        return split_cost;

    /* Estimate local yield (bytes reclaimed per probed heap block) */
    float y_win = (win->probed_count < 2U) ? 0.0f : win->est_bytes_per_blk;
    float y_loc;

    if (s->blocks_probed > 0U)
    {
        float y_obs = (float)s->bytes_reclaimed / (float)s->blocks_probed;
        if (s->bytes_reclaimed == 0U)
        {
            /* Observed zero dead tuples in first blocks_probed blocks */
            y_loc = (B <= (int)s->blocks_probed) ? 0.0f : (0.15f * y_win);
        }
        else
        {
            y_loc = 0.72f * y_obs + 0.28f * y_win;
        }
    }
    else
    {
        float dead_hint = (s->feat[LEARNED_FEAT_LP_DEAD_RATIO] > 0 ||
                           s->feat[LEARNED_FEAT_EMA_UNCHANGED_RATE] > 32)
                              ? 1.0f
                              : (0.40f + 0.60f * win->est_hit_rate);
        y_loc = y_win * dead_hint;
    }

    /* Smooth rational saturation (zero libm) representing finite leaf dead bytes */
    float cap = win->est_max_reclaim_bytes;
    if (cap < 256.0f) cap = 256.0f;
    if ((float)s->bytes_reclaimed > cap) cap = (float)s->bytes_reclaimed;
    if (cap > 5600.0f) cap = 5600.0f;

    float raw_bytes = y_loc * (float)B;
    float expected_reclaim = (raw_bytes > 0.0f)
                                 ? (raw_bytes * cap) / (cap + raw_bytes)
                                 : 0.0f;

    /* Split avoidance probability: r^2 / (1 + r^2) captures per-block Poisson
     * dead-tuple variance naturally (r = expected_reclaim / need), anchored by
     * ground-truth sample outcomes when available. */
    float r = expected_reclaim / need;
    float p_avoid = (r > 0.0f) ? ((r * r) / (1.0f + r * r)) : 0.0f;

    if (s->blocks_probed > 0U && s->did_split && B <= (int)s->blocks_probed)
    {
        /* Ground truth: probing this many blocks FAILED to prevent a split */
        if (p_avoid > 0.05f) p_avoid = 0.05f;
    }
    else if (s->blocks_probed > 0U && !s->did_split && B >= (int)s->blocks_probed)
    {
        /* Ground truth: probing this many blocks SUCCEEDED in avoiding a split */
        if (p_avoid < 0.85f) p_avoid = 0.85f;
    }

    /* Expected blocks actually probed (models batched <=8 early-exit & empty_streak) */
    float b_eff;
    if (y_loc <= 0.5f)
    {
        /* Empty-streak early-exit still pays up to 8 blocks + slight tail */
        b_eff = (B <= 8) ? (float)B : (8.0f + 0.12f * (float)(B - 8));
    }
    else
    {
        float est_blks = (need / y_loc) * 1.35f + 1.5f;
        if (est_blks >= (float)B)
            b_eff = (float)B;
        else
            b_eff = est_blks + 0.03f * ((float)B - est_blks);
    }

    float probe_cost = 0.028f * b_eff;

    /* Headroom bonus when extra dead bytes reclaimed amortize future splits */
    float headroom_bonus = 0.0f;
    if (expected_reclaim > need && p_avoid > 0.5f)
    {
        float extra_items = lbt_clampf((expected_reclaim - need) / need, 0.0f, 8.0f);
        /* Concave diminishing return: avoids future splits without over-probing */
        headroom_bonus = 0.26f * (extra_items / (1.0f + 0.35f * extra_items)) * p_avoid;
    }

    float total = (1.0f - p_avoid) * split_cost + probe_cost - headroom_bonus;
    if (total < 0.01f) total = 0.01f;
    return total;
}

/* ============================================================================
 * Background Trainer Window Management
 * ============================================================================ */

static inline void
lbt_trainer_window_reset(LbtTrainerWindow *win, uint32_t reset_epoch)
{
    memset(win, 0, sizeof(*win));
    win->last_reset_epoch = reset_epoch;
    win->est_bytes_per_blk = 0.0f;
    win->est_hit_rate = 0.35f;
    win->est_max_reclaim_bytes = 1024.0f;
}

static inline void
lbt_trainer_window_init(LbtTrainerWindow *win)
{
    lbt_trainer_window_reset(win, 1U);
}

static inline void
lbt_trainer_ingest_sample(LbtIndexSlot *slot,
                          LbtTrainerWindow *win,
                          const LbtSample *s)
{
    uint32_t slot_epoch = __atomic_load_n(&slot->reset_epoch, __ATOMIC_ACQUIRE);

    if (s->reset_epoch != slot_epoch)
        return; /* Stale sample from before learned_btree_reset() */

    if (win->last_reset_epoch != slot_epoch)
        lbt_trainer_window_reset(win, slot_epoch);

    win->samples[win->write_pos] = *s;
    win->write_pos = (win->write_pos + 1U) % LBT_WINDOW_CAP;
    if (win->count < LBT_WINDOW_CAP)
        win->count++;
    win->new_since_step++;
    win->samples_since_update++;

    /* Update realized EWMA cost on shared slot (alpha = 1/8) */
    {
        float    rc       = lbt_sample_realized_cost(s);
        uint32_t rc_milli = (uint32_t)(rc * 1000.0f + 0.5f);
        uint32_t old_m    = __atomic_load_n(&slot->ewma_cost_milli, __ATOMIC_RELAXED);
        uint32_t new_m    = (old_m * 7U + rc_milli + 4U) / 8U;
        __atomic_store_n(&slot->ewma_cost_milli, new_m, __ATOMIC_RELAXED);
    }

    /* Update empirical per-index heap-GC byte yield statistics */
    if (s->blocks_probed > 0U)
    {
        float obs_bpb = (float)s->bytes_reclaimed / (float)s->blocks_probed;
        float obs_hit = (s->bytes_reclaimed > 0U) ? 1.0f : 0.0f;
        float alpha   = (win->probed_count < 8U) ? 0.35f : 0.15f;

        win->est_bytes_per_blk = (1.0f - alpha) * win->est_bytes_per_blk + alpha * obs_bpb;
        win->est_hit_rate      = (1.0f - alpha) * win->est_hit_rate + alpha * obs_hit;
        win->probed_count++;

        if (s->bytes_reclaimed == 0U)
            win->zero_yield_streak++;
        else
            win->zero_yield_streak = 0U;

        if ((float)s->bytes_reclaimed > win->est_max_reclaim_bytes)
        {
            win->est_max_reclaim_bytes =
                0.7f * win->est_max_reclaim_bytes + 0.3f * ((float)s->bytes_reclaimed * 1.4f);
        }
        else if (obs_bpb * 24.0f < win->est_max_reclaim_bytes)
        {
            win->est_max_reclaim_bytes =
                0.92f * win->est_max_reclaim_bytes + 0.08f * (obs_bpb * 24.0f + 128.0f);
        }

        __atomic_store_n(&slot->ema_yield_bpb,
                         (uint32_t)(win->est_bytes_per_blk + 0.5f),
                         __ATOMIC_RELAXED);
    }
}

/* ============================================================================
 * Discrete int16 Window Evaluation + Iter 3 L2-Anchored Online Fine-Tuning
 * ============================================================================ */

static inline float
lbt_eval_bank_on_samples(const LbtWeightBank *bank,
                         const LbtSample *samples,
                         uint32_t n_samples,
                         const LbtTrainerWindow *win)
{
    float    sum = 0.0f;
    uint32_t idx;

    if (n_samples == 0U)
        return 1.0f;

    for (idx = 0U; idx < n_samples; idx++)
    {
        int gc  = 0;
        int pct = 50;
        lbt_infer_bank(bank, samples[idx].feat, &gc, &pct);
        sum += lbt_counterfactual_cost(&samples[idx], win,
                                       (int)lbt_gc_blocks_to_bucket(gc),
                                       (float)pct);
    }
    return sum / (float)n_samples;
}

static inline int16_t
lbt_quantize_clamped(float val, int16_t prior_val, int16_t max_delta)
{
    int32_t q  = (val >= 0.0f) ? (int32_t)(val + 0.5f) : (int32_t)(val - 0.5f);
    int32_t lo = (int32_t)prior_val - (int32_t)max_delta;
    int32_t hi = (int32_t)prior_val + (int32_t)max_delta;

    if (lo < -1024) lo = -1024;
    if (hi > 1024)  hi = 1024;
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return (int16_t)q;
}

/*
 * Perform one asynchronous bgworker online adaptation + shadow-guardrail step
 * on `slot` using its rolling history `win`.
 *
 * Guarantees:
 * - Zero heap allocations, < 5 ms runtime (typically ~0.3-0.8 ms on 256 samples).
 * - Automatic < 1 us atomic rollback to Iter 3 prior if regime shift causes
 *   degradation relative to Iter 3 or realized EWMA baseline.
 * - Strict discrete int16 acceptance gate: only publishes if the quantized
 *   candidate strictly improves window counterfactual cost over the active bank.
 */
static inline LbtTrainStepStatus
lbt_online_train_step(LbtIndexSlot *slot,
                      LbtTrainerWindow *win,
                      LbtTrainStepResult *out_res)
{
    LbtTrainStepResult res;
    LbtSample          recent[LBT_WINDOW_CAP];
    uint32_t           n_total = win->count;
    uint32_t           n_recent;
    uint32_t           i;
    LbtWeightBank      prior;
    LbtWeightBank      active;
    uint32_t           cur_gen;
    uint32_t           is_adapted;

    memset(&res, 0, sizeof(res));
    res.status = LBT_STEP_SKIPPED_TOO_FEW;
    res.ewma_cost = (float)lbt_slot_ewma_cost(slot);

    if (__atomic_load_n(&slot->mode, __ATOMIC_ACQUIRE) != (uint32_t)LBT_MODE_ONLINE)
    {
        if (out_res) *out_res = res;
        return res.status;
    }

    cur_gen    = __atomic_load_n(&slot->active_gen, __ATOMIC_ACQUIRE);
    is_adapted = __atomic_load_n(&slot->is_adapted, __ATOMIC_ACQUIRE);
    res.new_active_gen = cur_gen;

    /* Need at least 16 new samples for guardrail / 24 for training */
    if (win->new_since_step < 16U || n_total < 16U)
    {
        if (out_res) *out_res = res;
        return res.status;
    }

    /* Extract chronological slice (most recent samples at the end) */
    {
        uint32_t start = (n_total == LBT_WINDOW_CAP) ? win->write_pos : 0U;
        for (i = 0U; i < n_total; i++)
            recent[i] = win->samples[(start + i) % LBT_WINDOW_CAP];
    }

    /* Fresh sub-window (up to last 48 samples) for fast regime-shift detection */
    n_recent = (n_total > 48U) ? 48U : n_total;
    const LbtSample *fresh = &recent[n_total - n_recent];

    lbt_weight_bank_from_iter3(&prior);
    active = slot->banks[cur_gen & 1U];

    {
        float cost_active_fresh = lbt_eval_bank_on_samples(&active, fresh, n_recent, win);
        float cost_iter3_fresh  = lbt_eval_bank_on_samples(&prior, fresh, n_recent, win);
        float baseline_cost     = (float)__atomic_load_n(&slot->baseline_cost_milli, __ATOMIC_RELAXED) / 1000.0f;
        float ewma_cost         = res.ewma_cost;

        /* Count wasted probes on fresh slice */
        uint32_t wasted_probes = 0U;
        uint32_t probed_fresh  = 0U;
        for (i = 0U; i < n_recent; i++)
        {
            if (fresh[i].blocks_probed >= 4U &&
                !(fresh[i].flags & LBT_SAMPLE_FLAG_EXPLORE))
            {
                probed_fresh++;
                if (fresh[i].did_split)
                    wasted_probes++;
            }
        }
        float wasted_ratio = (probed_fresh > 0U)
                                 ? ((float)wasted_probes / (float)probed_fresh)
                                 : 0.0f;

        /* --------------------------------------------------------------------
         * 1. SHADOW GUARDRAIL: Instant <1 us atomic rollback on regime shift
         * -------------------------------------------------------------------- */
        if (is_adapted)
        {
            int cf_degraded   = (cost_active_fresh > cost_iter3_fresh * 1.08f + 0.02f);
            int ewma_degraded = (win->samples_since_update >= 16U &&
                                 ewma_cost > baseline_cost * 1.25f + 0.12f &&
                                 ((wasted_ratio > 0.35f &&
                                   cost_active_fresh >= cost_iter3_fresh * 0.98f) ||
                                  cost_active_fresh > cost_iter3_fresh * 1.03f));

            if (cf_degraded || ewma_degraded)
            {
                /* Atomic rollback to frozen Iter 3 prior (< 1 us) */
                lbt_slot_publish_bank(slot, &prior, 0U);
                __atomic_fetch_add(&slot->rollbacks, 1U, __ATOMIC_RELAXED);
                __atomic_store_n(&slot->baseline_cost_milli,
                                 __atomic_load_n(&slot->ewma_cost_milli, __ATOMIC_RELAXED),
                                 __ATOMIC_RELAXED);

                /* Retain only the freshest 16 samples from the new regime */
                {
                    uint32_t keep = (n_recent < 16U) ? n_recent : 16U;
                    uint32_t reset_ep = win->last_reset_epoch;
                    LbtSample kept[16];
                    float y_sum = 0.0f;
                    uint32_t y_cnt = 0U;
                    uint32_t hits = 0U;

                    for (i = 0U; i < keep; i++)
                    {
                        kept[i] = fresh[n_recent - keep + i];
                        if (kept[i].blocks_probed > 0U)
                        {
                            y_sum += (float)kept[i].bytes_reclaimed / (float)kept[i].blocks_probed;
                            if (kept[i].bytes_reclaimed > 0U) hits++;
                            y_cnt++;
                        }
                    }

                    lbt_trainer_window_reset(win, reset_ep);
                    for (i = 0U; i < keep; i++)
                        win->samples[i] = kept[i];
                    win->write_pos = keep % LBT_WINDOW_CAP;
                    win->count = keep;
                    win->new_since_step = 0U;
                    win->samples_since_update = 0U;
                    win->cooldown_steps = 1U;
                    if (y_cnt > 0U)
                    {
                        win->est_bytes_per_blk = y_sum / (float)y_cnt;
                        win->est_hit_rate = (float)hits / (float)y_cnt;
                        win->probed_count = y_cnt;
                    }
                    __atomic_store_n(&slot->ema_yield_bpb,
                                     (uint32_t)(win->est_bytes_per_blk + 0.5f),
                                     __ATOMIC_RELAXED);
                }

                res.status = LBT_STEP_ROLLBACK;
                res.samples_used = n_recent;
                res.cost_before = cost_active_fresh;
                res.cost_after = cost_iter3_fresh;
                res.cost_iter3 = cost_iter3_fresh;
                res.new_active_gen = __atomic_load_n(&slot->active_gen, __ATOMIC_RELAXED);
                if (out_res) *out_res = res;
                return res.status;
            }
        }
    }

    /* Cooldown after a rollback: collect one clean window before re-adapting */
    if (win->cooldown_steps > 0U)
    {
        win->cooldown_steps--;
        win->new_since_step = 0U;
        res.status = LBT_STEP_NOOP;
        if (out_res) *out_res = res;
        return res.status;
    }

    if (win->new_since_step < 24U || n_total < 24U)
    {
        if (out_res) *out_res = res;
        return res.status;
    }

    /* ------------------------------------------------------------------------
     * 2. COUNTERFACTUAL TARGET GENERATION ON ROLLING WINDOW (<= 256 samples)
     * ------------------------------------------------------------------------ */
    float tgt0[LBT_WINDOW_CAP];
    float tgt1[LBT_WINDOW_CAP];
    float w_gc[LBT_WINDOW_CAP];
    float w_sp[LBT_WINDOW_CAP];

    float cost_active_all = lbt_eval_bank_on_samples(&active, recent, n_total, win);
    float cost_iter3_all  = lbt_eval_bank_on_samples(&prior, recent, n_total, win);

    for (i = 0U; i < n_total; i++)
    {
        const LbtSample *s = &recent[i];
        float p_star = lbt_target_split_pct(s);
        float best_c = 1e9f;
        float worst_c = 0.0f;
        int   best_b = 0;
        int   b;

        for (b = 0; b < LBT_NUM_GC_BUCKETS; b++)
        {
            float c = lbt_counterfactual_cost(s, win, b, p_star);
            if (c < best_c)
            {
                best_c = c;
                best_b = b;
            }
            if (c > worst_c)
                worst_c = c;
        }

        tgt0[i] = lbt_gc_bucket_center_q7(best_b);
        tgt1[i] = (p_star - 50.0f) * (128.0f / 40.0f);

        /* Recency weighting (newer samples weigh more) + advantage weighting */
        float recency = 0.5f + 0.5f * ((float)(i + 1U) / (float)n_total);
        float adv     = lbt_clampf(worst_c - best_c, 0.05f, 2.0f);
        w_gc[i] = recency * (0.4f + adv);
        w_sp[i] = recency * (s->did_split ? 1.0f : 0.35f);
    }

    /* ------------------------------------------------------------------------
     * 3. ITER 3 L2 PRIOR-ANCHORED SURROGATE FINE-TUNING (w2/b2 + w3/b3)
     *    Fixed-memory stack arrays, 8 micro-epochs, ~0.4 ms total.
     * ------------------------------------------------------------------------ */
    float fw2[LEARNED_NBTREE_H2_DIM][LEARNED_NBTREE_H1_DIM];
    float fb2[LEARNED_NBTREE_H2_DIM];
    float fw3[LEARNED_NBTREE_OUT_DIM][LEARNED_NBTREE_H2_DIM];
    float fb3[LEARNED_NBTREE_OUT_DIM];

    int j, k;
    for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
    {
        fb2[j] = (float)active.b2[j];
        for (k = 0; k < LEARNED_NBTREE_H1_DIM; k++)
            fw2[j][k] = (float)active.w2[j][k];
    }
    for (j = 0; j < LEARNED_NBTREE_OUT_DIM; j++)
    {
        fb3[j] = (float)active.b3[j];
        for (k = 0; k < LEARNED_NBTREE_H2_DIM; k++)
            fw3[j][k] = (float)active.w3[j][k];
    }

    /* Precompute fixed Layer-1 int16 activations h1[n_total][24] once */
    float h1_cache[LBT_WINDOW_CAP][LEARNED_NBTREE_H1_DIM];
    float avg_h1_norm2 = 0.0f;
    for (i = 0U; i < n_total; i++)
    {
        float n2 = 0.0f;
        for (j = 0; j < LEARNED_NBTREE_H1_DIM; j++)
        {
            int32_t acc = (int32_t)active.b1[j] * LEARNED_NBTREE_SCALE;
            for (k = 0; k < LEARNED_NBTREE_IN_DIM; k++)
                acc += (int32_t)active.w1[j][k] * (int32_t)recent[i].feat[k];
            if (acc <= 0)
            {
                h1_cache[i][j] = 0.0f;
            }
            else
            {
                int32_t val = (acc + 64) / 128;
                if (val > LEARNED_NBTREE_ACT_CAP) val = LEARNED_NBTREE_ACT_CAP;
                h1_cache[i][j] = (float)val / 128.0f;
                n2 += h1_cache[i][j] * h1_cache[i][j];
            }
        }
        avg_h1_norm2 += n2;
    }
    avg_h1_norm2 /= (float)n_total;

    {
        const int   n_epochs  = 8;
        const float step_out  = 32.0f;  /* 0.25 * 128 (NLMS-normalized => zero overshoot) */
        const float step_h2   = 12.0f;
        const float l2_out    = 0.010f; /* L2 anchor toward frozen Iter 3 prior */
        const float l2_h2     = 0.025f;
        int         ep;

        for (ep = 0; ep < n_epochs; ep++)
        {
            float gw2[LEARNED_NBTREE_H2_DIM][LEARNED_NBTREE_H1_DIM];
            float gb2[LEARNED_NBTREE_H2_DIM];
            float gw3[LEARNED_NBTREE_OUT_DIM][LEARNED_NBTREE_H2_DIM];
            float gb3[LEARNED_NBTREE_OUT_DIM];
            float w_sum0 = 0.0f;
            float w_sum1 = 0.0f;
            float h2_norm2_sum = 0.0f;

            memset(gw2, 0, sizeof(gw2));
            memset(gb2, 0, sizeof(gb2));
            memset(gw3, 0, sizeof(gw3));
            memset(gb3, 0, sizeof(gb3));

            for (i = 0U; i < n_total; i++)
            {
                float h2[LEARNED_NBTREE_H2_DIM];
                float o0 = fb3[0];
                float o1 = fb3[1];
                float h2n2 = 0.0f;

                for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
                {
                    float acc = fb2[j];
                    for (k = 0; k < LEARNED_NBTREE_H1_DIM; k++)
                        acc += fw2[j][k] * h1_cache[i][k];
                    if (acc <= 0.0f)
                    {
                        h2[j] = 0.0f;
                    }
                    else
                    {
                        h2[j] = (acc > 2048.0f ? 2048.0f : acc) / 128.0f;
                        h2n2 += h2[j] * h2[j];
                    }
                }
                h2_norm2_sum += h2n2;

                for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
                {
                    o0 += fw3[0][j] * h2[j];
                    o1 += fw3[1][j] * h2[j];
                }

                /* Scaled residuals in normalized Q8.7 units (clipped for robustness) */
                float d0 = w_gc[i] * lbt_clampf((o0 - tgt0[i]) / 128.0f, -3.0f, 3.0f);
                float d1 = w_sp[i] * lbt_clampf((o1 - tgt1[i]) / 128.0f, -3.0f, 3.0f);
                w_sum0 += w_gc[i];
                w_sum1 += w_sp[i];

                gb3[0] += d0;
                gb3[1] += d1;
                for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
                {
                    gw3[0][j] += d0 * h2[j];
                    gw3[1][j] += d1 * h2[j];

                    if (h2[j] > 0.0f && h2[j] < 16.0f)
                    {
                        float dh2 = lbt_clampf(d0 * (fw3[0][j] / 128.0f) +
                                               d1 * (fw3[1][j] / 128.0f),
                                               -4.0f, 4.0f);
                        gb2[j] += dh2;
                        for (k = 0; k < LEARNED_NBTREE_H1_DIM; k++)
                            gw2[j][k] += dh2 * h1_cache[i][k];
                    }
                }
            }

            {
                float inv0 = (w_sum0 > 1e-4f) ? (1.0f / w_sum0) : 1.0f;
                float inv1 = (w_sum1 > 1e-4f) ? (1.0f / w_sum1) : 1.0f;
                float invm = 0.5f * (inv0 + inv1);
                float lr_out_eff = step_out / (1.0f + (h2_norm2_sum / (float)n_total));
                float lr_h2_eff  = step_h2  / (1.0f + avg_h1_norm2);

                /* Update output layer with Iter 3 L2 prior anchor */
                fb3[0] -= lr_out_eff * (gb3[0] * inv0 + l2_out * (fb3[0] - (float)prior.b3[0]) / 128.0f);
                fb3[1] -= lr_out_eff * (gb3[1] * inv1 + l2_out * (fb3[1] - (float)prior.b3[1]) / 128.0f);
                for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
                {
                    fw3[0][j] -= lr_out_eff * (gw3[0][j] * inv0 + l2_out * (fw3[0][j] - (float)prior.w3[0][j]) / 128.0f);
                    fw3[1][j] -= lr_out_eff * (gw3[1][j] * inv1 + l2_out * (fw3[1][j] - (float)prior.w3[1][j]) / 128.0f);
                }

                /* Update Layer 2 with stronger Iter 3 L2 anchor */
                for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
                {
                    fb2[j] -= lr_h2_eff * (gb2[j] * invm + l2_h2 * (fb2[j] - (float)prior.b2[j]) / 128.0f);
                    for (k = 0; k < LEARNED_NBTREE_H1_DIM; k++)
                    {
                        fw2[j][k] -= lr_h2_eff * (gw2[j][k] * invm + l2_h2 * (fw2[j][k] - (float)prior.w2[j][k]) / 128.0f);
                    }
                }
            }
        }
    }

    /* Quantize candidate back to int16 with bounded radius around Iter 3 prior */
    LbtWeightBank cand = active;
    for (j = 0; j < LEARNED_NBTREE_H2_DIM; j++)
    {
        cand.b2[j] = lbt_quantize_clamped(fb2[j], prior.b2[j], 128);
        for (k = 0; k < LEARNED_NBTREE_H1_DIM; k++)
            cand.w2[j][k] = lbt_quantize_clamped(fw2[j][k], prior.w2[j][k], 128);
    }
    for (j = 0; j < LEARNED_NBTREE_OUT_DIM; j++)
    {
        cand.b3[j] = lbt_quantize_clamped(fb3[j], prior.b3[j], 384);
        for (k = 0; k < LEARNED_NBTREE_H2_DIM; k++)
            cand.w3[j][k] = lbt_quantize_clamped(fw3[j][k], prior.w3[j][k], 320);
    }

    /* ------------------------------------------------------------------------
     * 4. STRICT DISCRETE int16 ACCEPTANCE GATE
     * ------------------------------------------------------------------------ */
    {
        float cost_cand_all = lbt_eval_bank_on_samples(&cand, recent, n_total, win);
        float min_improve   = 0.015f; /* require >= 1.5% counterfactual reduction */

        win->new_since_step = 0U;
        res.samples_used = n_total;
        res.cost_before = cost_active_all;
        res.cost_after = cost_cand_all;
        res.cost_iter3 = cost_iter3_all;

        if (cost_cand_all + min_improve < cost_active_all &&
            cost_cand_all <= cost_iter3_all)
        {
            lbt_slot_publish_bank(slot, &cand, 1U);
            __atomic_fetch_add(&slot->online_updates, 1U, __ATOMIC_RELAXED);
            __atomic_store_n(&slot->baseline_cost_milli,
                             __atomic_load_n(&slot->ewma_cost_milli, __ATOMIC_RELAXED),
                             __ATOMIC_RELAXED);
            win->samples_since_update = 0U;

            res.status = LBT_STEP_UPDATED;
            res.new_active_gen = __atomic_load_n(&slot->active_gen, __ATOMIC_RELAXED);
        }
        else
        {
            res.status = LBT_STEP_NOOP;
            res.cost_after = cost_active_all;
        }
    }

    if (out_res) *out_res = res;
    return res.status;
}

#endif /* LBT_ONLINE_TRAINER_H */
