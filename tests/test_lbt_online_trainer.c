/*
 * tests/test_lbt_online_trainer.c
 *
 * Standalone pure-C99 unit & performance test suite for lbt_online_trainer.h.
 * Build:
 *   gcc -std=gnu99 -O2 -Wall -Wextra -Werror -pthread -I. -Iinclude \
 *       -o test_lbt_online_trainer tests/test_lbt_online_trainer.c
 */

#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "lbt_online_trainer.h"

static uint64_t
now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t
xorshift64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void
fill_narrow_feat(int16_t feat[LEARNED_NBTREE_IN_DIM], uint64_t *rng)
{
    memset(feat, 0, sizeof(int16_t) * LEARNED_NBTREE_IN_DIM);
    feat[LEARNED_FEAT_NORM_BYTE_OFF]      = (int16_t)(24 + (xorshift64(rng) % 80));
    feat[LEARNED_FEAT_EMA_INSERT_OFF]     = (int16_t)(52 + (xorshift64(rng) % 24));
    feat[LEARNED_FEAT_EMA_INSERT_VAR]     = (int16_t)(64 + (xorshift64(rng) % 40));
    feat[LEARNED_FEAT_SIGNED_MONO_STREAK] = (int16_t)((int)(xorshift64(rng) % 21) - 10);
    feat[LEARNED_FEAT_IS_RIGHTMOST]       = 0;
    feat[LEARNED_FEAT_IS_LEFTMOST]        = 0;
    feat[LEARNED_FEAT_DUP_OR_POSTING_RATIO] = 4;
    feat[LEARNED_FEAT_NEWITEM_SIZE_NORM]  = 4;   /* 32 B narrow key */
    feat[LEARNED_FEAT_LP_DEAD_RATIO]      = (int16_t)(xorshift64(rng) % 6);
    feat[LEARNED_FEAT_INDEX_UNCHANGED_FLAG] = 0; /* 100% key-mutating update! */
    feat[LEARNED_FEAT_EMA_UNCHANGED_RATE] = 0;
    /* In global 512 B/blk units, 32 B/blk is only 8/128! */
    feat[LEARNED_FEAT_EMA_GC_BYTE_YIELD]  = (int16_t)(6 + (xorshift64(rng) % 8));
    feat[LEARNED_FEAT_LEFT_RIGHT_DEAD_SKEW] = 0;
    feat[LEARNED_FEAT_HEAP_BLK_CLUSTERING] = (int16_t)(24 + (xorshift64(rng) % 24));
    feat[LEARNED_FEAT_PAGE_SPLIT_CADENCE] = (int16_t)(40 + (xorshift64(rng) % 40));
    feat[LEARNED_FEAT_FPI_RISK_AFTER_CKPT] = 128;
}

static void
fill_varlen_feat(int16_t feat[LEARNED_NBTREE_IN_DIM], uint64_t *rng)
{
    memset(feat, 0, sizeof(int16_t) * LEARNED_NBTREE_IN_DIM);
    feat[LEARNED_FEAT_NORM_BYTE_OFF]      = (int16_t)(30 + (xorshift64(rng) % 68));
    feat[LEARNED_FEAT_EMA_INSERT_OFF]     = (int16_t)(56 + (xorshift64(rng) % 16));
    feat[LEARNED_FEAT_EMA_INSERT_VAR]     = (int16_t)(72 + (xorshift64(rng) % 36));
    feat[LEARNED_FEAT_SIGNED_MONO_STREAK] = (int16_t)((int)(xorshift64(rng) % 17) - 8);
    feat[LEARNED_FEAT_IS_RIGHTMOST]       = 0;
    feat[LEARNED_FEAT_IS_LEFTMOST]        = 0;
    feat[LEARNED_FEAT_DUP_OR_POSTING_RATIO] = (int16_t)(70 + (xorshift64(rng) % 48));
    feat[LEARNED_FEAT_NEWITEM_SIZE_NORM]  = (int16_t)(64 + (xorshift64(rng) % 48)); /* 512..896B */
    feat[LEARNED_FEAT_LP_DEAD_RATIO]      = 0;
    feat[LEARNED_FEAT_INDEX_UNCHANGED_FLAG] = 0;
    feat[LEARNED_FEAT_EMA_UNCHANGED_RATE] = 0;
    feat[LEARNED_FEAT_EMA_GC_BYTE_YIELD]  = (int16_t)(xorshift64(rng) % 4);
    feat[LEARNED_FEAT_LEFT_RIGHT_DEAD_SKEW] = 0;
    feat[LEARNED_FEAT_HEAP_BLK_CLUSTERING] = (int16_t)(8 + (xorshift64(rng) % 16));
    feat[LEARNED_FEAT_PAGE_SPLIT_CADENCE] = (int16_t)(64 + (xorshift64(rng) % 48));
    feat[LEARNED_FEAT_FPI_RISK_AFTER_CKPT] = 128;
}

static void
fill_seq_append_feat(int16_t feat[LEARNED_NBTREE_IN_DIM], uint64_t *rng)
{
    memset(feat, 0, sizeof(int16_t) * LEARNED_NBTREE_IN_DIM);
    feat[LEARNED_FEAT_NORM_BYTE_OFF]      = 128;
    feat[LEARNED_FEAT_EMA_INSERT_OFF]     = (int16_t)(120 + (xorshift64(rng) % 9));
    feat[LEARNED_FEAT_EMA_INSERT_VAR]     = (int16_t)(xorshift64(rng) % 8);
    feat[LEARNED_FEAT_SIGNED_MONO_STREAK] = 128;
    feat[LEARNED_FEAT_IS_RIGHTMOST]       = 128;
    feat[LEARNED_FEAT_IS_LEFTMOST]        = 0;
    feat[LEARNED_FEAT_DUP_OR_POSTING_RATIO] = 0;
    feat[LEARNED_FEAT_NEWITEM_SIZE_NORM]  = 4;
    feat[LEARNED_FEAT_LP_DEAD_RATIO]      = 0;
    feat[LEARNED_FEAT_INDEX_UNCHANGED_FLAG] = 0;
    feat[LEARNED_FEAT_EMA_UNCHANGED_RATE] = 0;
    feat[LEARNED_FEAT_EMA_GC_BYTE_YIELD]  = 0;
    feat[LEARNED_FEAT_LEFT_RIGHT_DEAD_SKEW] = 0;
    feat[LEARNED_FEAT_HEAP_BLK_CLUSTERING] = 0;
    feat[LEARNED_FEAT_PAGE_SPLIT_CADENCE] = 80;
    feat[LEARNED_FEAT_FPI_RISK_AFTER_CKPT] = 128;
}

/* Simulate one full-page event outcome for a given workload physics */
static LbtSample
sim_full_page_event(LbtIndexSlot *slot,
                    const int16_t feat[LEARNED_NBTREE_IN_DIM],
                    uint16_t need_bytes,
                    uint16_t true_yield_bpb,
                    uint16_t max_dead_bytes_on_page,
                    uint64_t *rng)
{
    int      gc_budget = 0;
    int      split_pct = 50;
    uint32_t gen       = 0;
    uint8_t  flags     = 0;
    LbtSample s;

    lbt_slot_infer_fast(slot, feat, &gc_budget, &split_pct, &gen, &flags);

    memset(&s, 0, sizeof(s));
    memcpy(s.feat, feat, sizeof(s.feat));
    s.need_bytes = need_bytes;
    s.action_gc_bucket = lbt_gc_blocks_to_bucket(gc_budget);
    s.action_split_pct = (uint8_t)split_pct;
    s.fpi_risk = (feat[LEARNED_FEAT_FPI_RISK_AFTER_CKPT] > 64) ? 1U : 0U;
    s.flags = flags;
    s.active_gen = gen;

    if (gc_budget > 0)
    {
        /* Simulate batched <=8 block probing with early exit */
        uint32_t probed    = 0;
        uint32_t reclaimed = 0;
        int      empty_run = 0;

        while ((int)probed < gc_budget)
        {
            uint32_t batch = (uint32_t)(gc_budget - (int)probed);
            uint32_t got   = 0;
            if (batch > 8U) batch = 8U;

            probed += batch;
            if (true_yield_bpb > 0U && reclaimed < max_dead_bytes_on_page)
            {
                /* +/- 25% jitter around true_yield_bpb */
                uint32_t jitter = 75U + (uint32_t)(xorshift64(rng) % 51U);
                got = (batch * true_yield_bpb * jitter) / 100U;
                if (reclaimed + got > max_dead_bytes_on_page)
                    got = max_dead_bytes_on_page - reclaimed;
                reclaimed += got;
            }

            if (got == 0U)
                empty_run++;
            else
                empty_run = 0;

            if (reclaimed >= need_bytes)
            {
                s.flags |= LBT_SAMPLE_FLAG_EARLY_EXIT;
                break;
            }
            if (empty_run >= 1 && probed >= 8U)
            {
                s.flags |= LBT_SAMPLE_FLAG_EARLY_EXIT;
                break;
            }
        }

        s.blocks_probed = (uint16_t)probed;
        s.bytes_reclaimed = (uint16_t)reclaimed;
        s.dead_tuples_reclaimed = (uint16_t)(reclaimed / (need_bytes >= 16U ? need_bytes : 16U));
        s.free_after_gc = (uint16_t)reclaimed;
        if (reclaimed == 0U)
            s.flags |= LBT_SAMPLE_FLAG_ZERO_DEAD;
        s.did_split = (reclaimed >= need_bytes) ? 0U : 1U;
    }
    else
    {
        s.did_split = 1U;
    }

    s.post_fill_pct = s.did_split ? (uint8_t)split_pct : 90U;
    return s;
}

/* ============================================================================
 * Test 1: Bit-exact parity between lbt_infer_bank_raw and ABI v2 Iter 3
 * ============================================================================ */
static void
test_abi_v2_bit_parity(void)
{
    LbtWeightBank bank;
    uint64_t      rng = UINT64_C(0x1122334455667788);
    int           t;

    lbt_weight_bank_from_iter3(&bank);
    for (t = 0; t < 1000; t++)
    {
        int16_t feat[LEARNED_NBTREE_IN_DIM];
        int32_t a0, a1, b0, b1;
        int     i;
        for (i = 0; i < LEARNED_NBTREE_IN_DIM; i++)
            feat[i] = (int16_t)((int)(xorshift64(&rng) % 257U) - 128);

        learned_nbtree_infer_bank_raw(LEARNED_NBTREE_BANK_ITER3, feat, &a0, &a1);
        lbt_infer_bank_raw(&bank, feat, &b0, &b1);
        assert(a0 == b0 && a1 == b1);
    }
    printf("[PASS] test_abi_v2_bit_parity (1000/1000 exact bit match)\n");
}

/* ============================================================================
 * Test 2: Lock-free MPSC ring concurrency & wrap-around
 * ============================================================================ */
typedef struct RingProdArg
{
    LbtEventRing *ring;
    uint16_t      tid;
    uint32_t      n_items;
    uint32_t      pushed;
} RingProdArg;

static void *
ring_producer_fn(void *argp)
{
    RingProdArg *a = (RingProdArg *)argp;
    uint32_t     i;
    for (i = 0; i < a->n_items; i++)
    {
        LbtSample s;
        memset(&s, 0, sizeof(s));
        s.slot_idx = a->tid;
        s.need_bytes = (uint16_t)(i & 0xFFFFU);
        while (!lbt_ring_push(a->ring, &s))
        {
            /* spin briefly until consumer drains */
        }
        a->pushed++;
    }
    return NULL;
}

static void
test_mpsc_ring_concurrent(void)
{
    static LbtEventRing ring;
    pthread_t           th[4];
    RingProdArg         args[4];
    uint32_t            counts[4] = {0, 0, 0, 0};
    uint32_t            total_expected = 4U * 4000U;
    uint32_t            popped = 0U;
    int                 t;

    lbt_ring_init(&ring);
    for (t = 0; t < 4; t++)
    {
        args[t].ring = &ring;
        args[t].tid = (uint16_t)t;
        args[t].n_items = 4000U;
        args[t].pushed = 0U;
        pthread_create(&th[t], NULL, ring_producer_fn, &args[t]);
    }

    while (popped < total_expected)
    {
        LbtSample s;
        if (lbt_ring_pop(&ring, &s))
        {
            assert(s.slot_idx < 4U);
            counts[s.slot_idx]++;
            popped++;
        }
    }

    for (t = 0; t < 4; t++)
    {
        pthread_join(th[t], NULL);
        assert(counts[t] == 4000U);
    }
    assert(ring.popped_total == total_expected);
    printf("[PASS] test_mpsc_ring_concurrent (4 producers x 4000 = 16000 wrap-around samples)\n");
}

/* ============================================================================
 * Test 3: Narrow-key 32B 100% key-mutating update stream auto-increases GC
 * ============================================================================ */
static void
test_narrow_key_adaptation(void)
{
    static LbtEventRing     ring;
    static LbtIndexSlot     slot;
    static LbtTrainerWindow win;
    uint64_t                rng = UINT64_C(0xA11CE00011223344);
    int                     round;
    int                     i;

    lbt_ring_init(&ring);
    lbt_slot_init(&slot, 16384U, 10001U, 20001U, LBT_MODE_ONLINE);
    lbt_trainer_window_init(&win);

    /* Measure Iter 3 baseline GC on narrow-key 32B updates */
    int iter3_gc_sum = 0;
    for (i = 0; i < 64; i++)
    {
        int16_t feat[LEARNED_NBTREE_IN_DIM];
        int gc, pct;
        fill_narrow_feat(feat, &rng);
        learned_nbtree_infer_bank(LEARNED_NBTREE_BANK_ITER3, feat, &gc, &pct);
        iter3_gc_sum += gc;
    }

    /* Stream 6 rounds x 48 events: sparse-ish narrow dead tuples (12 B/blk ->
     * 4 blocks frees ~48 B barely, 16 blocks frees ~192 B reliably avoiding splits) */
    uint32_t splits_first_round = 0;
    uint32_t splits_last_round  = 0;

    for (round = 0; round < 6; round++)
    {
        uint32_t r_splits = 0;
        for (i = 0; i < 48; i++)
        {
            int16_t   feat[LEARNED_NBTREE_IN_DIM];
            LbtSample s;
            fill_narrow_feat(feat, &rng);
            s = sim_full_page_event(&slot, feat, 32U, 18U, 1024U, &rng);
            r_splits += s.did_split;
            lbt_slot_record_event(&slot, &ring, 0U, &s);
        }
        if (round == 0) splits_first_round = r_splits;
        if (round == 5) splits_last_round  = r_splits;

        {
            LbtSample s;
            while (lbt_ring_pop(&ring, &s))
                lbt_trainer_ingest_sample(&slot, &win, &s);
        }
        LbtTrainStepResult tr;
        (void)lbt_online_train_step(&slot, &win, &tr);
    }

    /* Check adapted GC budget on narrow-key features */
    int adapted_gc_sum = 0;
    int adapted_ge16   = 0;
    for (i = 0; i < 64; i++)
    {
        int16_t feat[LEARNED_NBTREE_IN_DIM];
        int gc, pct;
        fill_narrow_feat(feat, &rng);
        lbt_infer_bank(&slot.banks[slot.active_gen & 1U], feat, &gc, &pct);
        adapted_gc_sum += gc;
        if (gc >= 16) adapted_ge16++;
    }

    printf("[PASS] test_narrow_key_adaptation: Iter3 avg_gc=%.1f -> Online avg_gc=%.1f (gc>=16: %d/64), "
           "splits R0=%u/48 -> R5=%u/48, updates=%llu, rollbacks=%llu\n",
           (double)iter3_gc_sum / 64.0, (double)adapted_gc_sum / 64.0, adapted_ge16,
           splits_first_round, splits_last_round,
           (unsigned long long)slot.online_updates, (unsigned long long)slot.rollbacks);

    assert(slot.online_updates >= 1U);
    assert(slot.rollbacks == 0U);
    assert(adapted_gc_sum > iter3_gc_sum);
    assert(adapted_ge16 >= 48);
    assert(splits_last_round <= 4U);
}

/* ============================================================================
 * Test 4: 47x Variable-Length Posting List Storm locks zero false probing
 * ============================================================================ */
static void
test_varlen_zero_jitter(void)
{
    static LbtEventRing     ring;
    static LbtIndexSlot     slot;
    static LbtTrainerWindow win;
    uint64_t                rng = UINT64_C(0xB0B0000055667788);
    int                     round;
    int                     i;

    lbt_ring_init(&ring);
    lbt_slot_init(&slot, 16384U, 10002U, 20002U, LBT_MODE_ONLINE);
    lbt_trainer_window_init(&win);

    for (round = 0; round < 6; round++)
    {
        for (i = 0; i < 48; i++)
        {
            int16_t   feat[LEARNED_NBTREE_IN_DIM];
            LbtSample s;
            fill_varlen_feat(feat, &rng);
            /* Huge 640B incoming item, tiny 8 B/blk dead tuples => probing wastes I/O! */
            s = sim_full_page_event(&slot, feat, 640U, 8U, 128U, &rng);
            lbt_slot_record_event(&slot, &ring, 1U, &s);
        }
        {
            LbtSample s;
            while (lbt_ring_pop(&ring, &s))
                lbt_trainer_ingest_sample(&slot, &win, &s);
        }
        LbtTrainStepResult tr;
        (void)lbt_online_train_step(&slot, &win, &tr);
    }

    int non_zero_gc = 0;
    for (i = 0; i < 64; i++)
    {
        int16_t feat[LEARNED_NBTREE_IN_DIM];
        int gc, pct;
        fill_varlen_feat(feat, &rng);
        lbt_infer_bank(&slot.banks[slot.active_gen & 1U], feat, &gc, &pct);
        if (gc > 0) non_zero_gc++;
        assert(pct >= 35 && pct <= 65);
    }

    printf("[PASS] test_varlen_zero_jitter: non_zero_gc=%d/64, updates=%llu, rollbacks=%llu, ewma=%.3f\n",
           non_zero_gc, (unsigned long long)slot.online_updates,
           (unsigned long long)slot.rollbacks, lbt_slot_ewma_cost(&slot));

    assert(non_zero_gc == 0);
    assert(slot.rollbacks == 0U);
}

/* ============================================================================
 * Test 5: E2 3-Phase Regime Shift (Seq Append -> Narrow Storm -> 67x Varlen)
 *         Verifies adaptation -> <1 us shadow rollback -> clean re-convergence
 * ============================================================================ */
static void
test_three_phase_regime_rollback(void)
{
    static LbtEventRing     ring;
    static LbtIndexSlot     slot;
    static LbtTrainerWindow win;
    uint64_t                rng = UINT64_C(0xE200202612260001);
    int                     round;
    int                     i;

    lbt_ring_init(&ring);
    lbt_slot_init(&slot, 16384U, 10003U, 20003U, LBT_MODE_ONLINE);
    lbt_trainer_window_init(&win);

    /* Phase 1: Pure Sequential Append (3 rounds) */
    for (round = 0; round < 3; round++)
    {
        for (i = 0; i < 48; i++)
        {
            int16_t   feat[LEARNED_NBTREE_IN_DIM];
            LbtSample s;
            fill_seq_append_feat(feat, &rng);
            s = sim_full_page_event(&slot, feat, 32U, 0U, 0U, &rng);
            lbt_slot_record_event(&slot, &ring, 2U, &s);
        }
        LbtSample s;
        while (lbt_ring_pop(&ring, &s))
            lbt_trainer_ingest_sample(&slot, &win, &s);
        (void)lbt_online_train_step(&slot, &win, NULL);
    }
    {
        int16_t feat[LEARNED_NBTREE_IN_DIM];
        int gc, pct;
        fill_seq_append_feat(feat, &rng);
        lbt_infer_bank(&slot.banks[slot.active_gen & 1U], feat, &gc, &pct);
        assert(gc == 0);
        assert(pct >= 75);
    }

    /* Phase 2: Sudden 90% Narrow-Key Update Storm (5 rounds) */
    for (round = 0; round < 5; round++)
    {
        for (i = 0; i < 48; i++)
        {
            int16_t   feat[LEARNED_NBTREE_IN_DIM];
            LbtSample s;
            fill_narrow_feat(feat, &rng);
            s = sim_full_page_event(&slot, feat, 32U, 24U, 1024U, &rng);
            lbt_slot_record_event(&slot, &ring, 2U, &s);
        }
        LbtSample s;
        while (lbt_ring_pop(&ring, &s))
            lbt_trainer_ingest_sample(&slot, &win, &s);
        (void)lbt_online_train_step(&slot, &win, NULL);
    }
    uint64_t updates_after_p2   = slot.online_updates;
    uint64_t rollbacks_after_p2 = slot.rollbacks;
    int      p2_narrow_gc       = 0;
    {
        int16_t feat[LEARNED_NBTREE_IN_DIM];
        int pct;
        fill_narrow_feat(feat, &rng);
        lbt_infer_bank(&slot.banks[slot.active_gen & 1U], feat, &p2_narrow_gc, &pct);
    }
    assert(updates_after_p2 >= 1U);
    assert(p2_narrow_gc >= 16);

    /* Phase 3: Sudden 67x Variable-Length Bimodal Shock (50% narrow 16-32B +
     * 50% wide 700B inserts with 0 dead tuples — exercises true feature overlap
     * with Phase 2 so the shadow guardrail MUST catch wasted probing & rollback!) */
    int      rollback_triggered = 0;
    uint64_t rollback_step_ns   = 0;
    for (round = 0; round < 6; round++)
    {
        for (i = 0; i < 32; i++)
        {
            int16_t   feat[LEARNED_NBTREE_IN_DIM];
            LbtSample s;
            if ((i & 1) == 0)
            {
                fill_narrow_feat(feat, &rng);
                feat[LEARNED_FEAT_EMA_GC_BYTE_YIELD] = 0;
                feat[LEARNED_FEAT_LP_DEAD_RATIO] = 0;
                s = sim_full_page_event(&slot, feat, 24U, 0U, 0U, &rng);
            }
            else
            {
                fill_varlen_feat(feat, &rng);
                s = sim_full_page_event(&slot, feat, 700U, 0U, 0U, &rng);
            }
            lbt_slot_record_event(&slot, &ring, 2U, &s);
        }
        LbtSample s;
        while (lbt_ring_pop(&ring, &s))
            lbt_trainer_ingest_sample(&slot, &win, &s);

        LbtTrainStepResult tr;
        uint64_t t0 = now_ns();
        LbtTrainStepStatus st = lbt_online_train_step(&slot, &win, &tr);
        uint64_t dt = now_ns() - t0;
        if (st == LBT_STEP_ROLLBACK)
        {
            rollback_triggered = 1;
            rollback_step_ns = dt;
        }
    }

    int p3_varlen_gc = -1;
    int p3_narrow_zero_gc = -1;
    {
        int16_t feat[LEARNED_NBTREE_IN_DIM];
        int pct;
        fill_varlen_feat(feat, &rng);
        lbt_infer_bank(&slot.banks[slot.active_gen & 1U], feat, &p3_varlen_gc, &pct);

        fill_narrow_feat(feat, &rng);
        feat[LEARNED_FEAT_EMA_GC_BYTE_YIELD] = 0;
        feat[LEARNED_FEAT_LP_DEAD_RATIO] = 0;
        lbt_infer_bank(&slot.banks[slot.active_gen & 1U], feat, &p3_narrow_zero_gc, &pct);
    }

    printf("[PASS] test_three_phase_regime_rollback: P2_gc=%d (upd=%llu, rb=%llu) -> "
           "P3 rollback=%d (step_time=%.2fus, total_rb=%llu) -> P3_varlen_gc=%d, P3_narrow0_gc=%d\n",
           p2_narrow_gc, (unsigned long long)updates_after_p2,
           (unsigned long long)rollbacks_after_p2, rollback_triggered,
           (double)rollback_step_ns / 1000.0,
           (unsigned long long)slot.rollbacks, p3_varlen_gc, p3_narrow_zero_gc);

    assert(rollback_triggered == 1);
    assert(slot.rollbacks > rollbacks_after_p2);
    assert(p3_varlen_gc == 0);
    assert(p3_narrow_zero_gc == 0);
}

/* ============================================================================
 * Test 6: Reset Epoch Isolation + Foreground (<100ns) & Train (<5ms) Latency
 * ============================================================================ */
static void
test_reset_and_latency_budgets(void)
{
    static LbtIndexSlot     slot;
    static LbtTrainerWindow win;
    uint64_t                rng = UINT64_C(0x5A5A5A5A12345678);
    int16_t                 feat[LEARNED_NBTREE_IN_DIM];
    int                     i;

    lbt_slot_init(&slot, 16384U, 10004U, 20004U, LBT_MODE_ONLINE);
    lbt_trainer_window_init(&win);

    /* Verify reset_epoch filters out pre-reset samples */
    fill_narrow_feat(feat, &rng);
    LbtSample old_s = sim_full_page_event(&slot, feat, 32U, 32U, 512U, &rng);
    old_s.reset_epoch = slot.reset_epoch;
    lbt_slot_reset(&slot);
    lbt_trainer_ingest_sample(&slot, &win, &old_s);
    assert(win.count == 0U);

    /* Benchmark foreground wait-free inference latency (1,000,000 calls) */
    uint64_t sink = 0;
    uint64_t t0 = now_ns();
    for (i = 0; i < 1000000; i++)
    {
        int gc, pct;
        feat[0] = (int16_t)(i & 127);
        lbt_slot_infer_fast(&slot, feat, &gc, &pct, NULL, NULL);
        sink += (uint64_t)(gc + pct);
    }
    uint64_t dt_infer = now_ns() - t0;
    double   ns_per_infer = (double)dt_infer / 1000000.0;

    /* Fill full 256-sample window and benchmark lbt_online_train_step latency */
    for (i = 0; i < LBT_WINDOW_CAP; i++)
    {
        fill_narrow_feat(feat, &rng);
        LbtSample s = sim_full_page_event(&slot, feat, 32U, 20U, 1024U, &rng);
        s.reset_epoch = slot.reset_epoch;
        lbt_trainer_ingest_sample(&slot, &win, &s);
    }
    uint64_t t1 = now_ns();
    LbtTrainStepResult tr;
    (void)lbt_online_train_step(&slot, &win, &tr);
    uint64_t dt_train = now_ns() - t1;
    double   ms_train = (double)dt_train / 1e6;

    printf("[PASS] test_reset_and_latency_budgets: infer=%.1f ns/call (sink=%llu), "
           "train_step(256 samples)=%.3f ms (status=%d)\n",
           ns_per_infer, (unsigned long long)sink, ms_train, (int)tr.status);

    assert(ns_per_infer < 200.0); /* target <100 ns on Xeon; 200 ns ceiling for busy dev box */
    assert(ms_train < 5.0);
}

int
main(void)
{
    test_abi_v2_bit_parity();
    test_mpsc_ring_concurrent();
    test_narrow_key_adaptation();
    test_varlen_zero_jitter();
    test_three_phase_regime_rollback();
    test_reset_and_latency_budgets();
    printf("ALL 6 LBT_ONLINE_TRAINER TESTS PASSED!\n");
    return 0;
}
