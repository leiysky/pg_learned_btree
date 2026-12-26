/*
 * include/learned_nbtree_weights.h
 *
 * Narrow-waist C99 ABI v2 contract for PostgreSQL 18 learned nbtree 2D policy.
 * Zero external dependencies beyond <stdint.h>, zero floating-point ops,
 * zero heap allocation, <100 ns inference on a 16->24->16->2 int16 Q8.7 MLP.
 *
 * Embeds 3 static const weight banks (`iter1`, `iter2`, `iter3`, each 1,684 B)
 * for zero-recompile single-binary GUC ablation switching.
 *
 * ABI v2 3-Stage Training Ablation Weights (11D Continuous Variable-Length Rheostat):
 * - Bank 0 (iter1): abi2-sep-cmaes-v1 | unseen-64 mean=0.9121 cvar25=0.9835 worst10=0.9957
 * - Bank 1 (iter2): abi2-qat-lmcma-cvar-v2 | unseen-64 mean=0.9115 cvar25=0.9832 worst10=0.9935
 * - Bank 2 (iter3): abi2-polished-v3 | unseen-64 mean=0.9135 cvar25=0.9797 worst10=0.9880
 */

#ifndef LEARNED_NBTREE_WEIGHTS_H
#define LEARNED_NBTREE_WEIGHTS_H

#include <stdint.h>

#define LEARNED_NBTREE_ABI_VERSION 2
#define LEARNED_NBTREE_NUM_BANKS   3
#define LEARNED_NBTREE_BANK_ITER1  0
#define LEARNED_NBTREE_BANK_ITER2  1
#define LEARNED_NBTREE_BANK_ITER3  2

#define LEARNED_NBTREE_WEIGHTS_TAG "abi2-polished-v3"

#define LEARNED_NBTREE_SCALE       128
#define LEARNED_NBTREE_SHIFT       7
#define LEARNED_NBTREE_ACT_CAP     2048

#define LEARNED_NBTREE_IN_DIM      16
#define LEARNED_NBTREE_H1_DIM      24
#define LEARNED_NBTREE_H2_DIM      16
#define LEARNED_NBTREE_OUT_DIM     2

#define LEARNED_FEAT_NORM_BYTE_OFF         0
#define LEARNED_FEAT_NORM_NEWITEMOFF       0
#define LEARNED_FEAT_EMA_INSERT_OFF        1
#define LEARNED_FEAT_EMA_INSERT_VAR        2
#define LEARNED_FEAT_SIGNED_MONO_STREAK    3
#define LEARNED_FEAT_IS_RIGHTMOST          4
#define LEARNED_FEAT_IS_LEFTMOST           5
#define LEARNED_FEAT_DUP_OR_POSTING_RATIO  6
#define LEARNED_FEAT_NEWITEM_SIZE_NORM     7
#define LEARNED_FEAT_AVG_ITEM_SIZE_NORM    7
#define LEARNED_FEAT_LP_DEAD_RATIO         8
#define LEARNED_FEAT_INDEX_UNCHANGED_FLAG  9
#define LEARNED_FEAT_EMA_UNCHANGED_RATE   10
#define LEARNED_FEAT_EMA_GC_BYTE_YIELD    11
#define LEARNED_FEAT_EMA_GC_RECLAIM_YIELD 11
#define LEARNED_FEAT_LEFT_RIGHT_DEAD_SKEW 12
#define LEARNED_FEAT_HEAP_BLK_CLUSTERING  13
#define LEARNED_FEAT_PAGE_SPLIT_CADENCE   14
#define LEARNED_FEAT_FPI_RISK_AFTER_CKPT  15

typedef struct LearnedNbtreePageDyn
{
    uint64_t tag_hash;      /* 8B: hash of (spcOid, dbOid, relNumber, blkno) */
    uint16_t ema_off_q11;   /* 2B: [0..2048], byte-space offset EMA, feat[1] = >> 4 */
    uint16_t ema_var_q11;   /* 2B: [0..2048], byte-space dispersion EMA, feat[2] = >> 4 */
    uint16_t ema_unch_q11;  /* 2B: [0..2048], indexUnchanged EMA, feat[10] = >> 4 */
    uint16_t ema_gc_q11;    /* 2B: [0..2048], byte-yield EMA (init 1024 = 256B/blk), feat[11] = >> 4 */
    int16_t  streak;        /* 2B: [-128..128], feat[3] */
    uint16_t last_off;      /* 2B: last newitemoff (0 == cold / uninitialized) */
    uint32_t last_full_seq; /* 4B: global_full_seq at last full-page event (0 == unseen) */
} LearnedNbtreePageDyn;

typedef struct LearnedNbtreeWeightBank
{
    const char *tag;
    int16_t     w1[LEARNED_NBTREE_H1_DIM][LEARNED_NBTREE_IN_DIM];
    int16_t     b1[LEARNED_NBTREE_H1_DIM];
    int16_t     w2[LEARNED_NBTREE_H2_DIM][LEARNED_NBTREE_H1_DIM];
    int16_t     b2[LEARNED_NBTREE_H2_DIM];
    int16_t     w3[LEARNED_NBTREE_OUT_DIM][LEARNED_NBTREE_H2_DIM];
    int16_t     b3[LEARNED_NBTREE_OUT_DIM];
} LearnedNbtreeWeightBank;

static inline int16_t
learned_nbtree_norm_byte_off_q7(uint32_t bytes_before_newitem,
                                uint32_t used_data_bytes)
{
    uint32_t val;

    if (used_data_bytes == 0U || bytes_before_newitem == 0U)
        return 0;
    if (bytes_before_newitem >= used_data_bytes)
        return 128;

    val = (bytes_before_newitem * 128U) / used_data_bytes;
    if (val > 128U)
        val = 128U;
    return (int16_t)val;
}

static inline int16_t
learned_nbtree_newitem_size_q7(uint32_t newitemsz)
{
    uint32_t val = (newitemsz + 4U) / 8U;

    if (val > 128U)
        val = 128U;
    return (int16_t)val;
}

static inline void
learned_nbtree_dyn_init(LearnedNbtreePageDyn *slot, uint64_t tag_hash)
{
    slot->tag_hash = tag_hash;
    slot->ema_off_q11 = 1024U;
    slot->ema_var_q11 = 0U;
    slot->ema_unch_q11 = 0U;
    slot->ema_gc_q11 = 1024U;
    slot->streak = 0;
    slot->last_off = 0U;
    slot->last_full_seq = 0U;
}

static inline void
learned_nbtree_dyn_on_insert(LearnedNbtreePageDyn *slot,
                             uint16_t newitemoff,
                             int16_t norm_byte_off_q7,
                             int16_t unchanged_q7)
{
    int32_t off_q11;
    int32_t unch_q11;

    if (norm_byte_off_q7 < 0)
        norm_byte_off_q7 = 0;
    else if (norm_byte_off_q7 > 128)
        norm_byte_off_q7 = 128;

    if (unchanged_q7 < 0)
        unchanged_q7 = 0;
    else if (unchanged_q7 > 128)
        unchanged_q7 = 128;

    off_q11 = (int32_t)norm_byte_off_q7 * 16;
    unch_q11 = (int32_t)unchanged_q7 * 16;

    if (slot->last_off == 0U)
    {
        slot->ema_off_q11 = (uint16_t)off_q11;
        slot->ema_var_q11 = 0U;
        slot->ema_unch_q11 = (uint16_t)unch_q11;
        slot->ema_gc_q11 = 1024U;
        slot->streak = 0;
        slot->last_off = (newitemoff == 0U) ? 1U : newitemoff;
    }
    else
    {
        int32_t prev_off = (int32_t)slot->ema_off_q11;
        int32_t diff = off_q11 - prev_off;
        int32_t abs_diff = (diff >= 0) ? diff : -diff;
        int32_t dev_q11 = abs_diff * 2;
        int32_t next_off;
        int32_t next_var;
        int32_t next_unch;
        int32_t next_streak;

        if (dev_q11 > 2048)
            dev_q11 = 2048;

        next_var = (int32_t)slot->ema_var_q11 + ((dev_q11 - (int32_t)slot->ema_var_q11) / 8);
        next_off = prev_off + (diff / 8);
        next_unch = (int32_t)slot->ema_unch_q11 + ((unch_q11 - (int32_t)slot->ema_unch_q11) / 8);

        if (next_var < 0) next_var = 0;
        if (next_var > 2048) next_var = 2048;
        if (next_off < 0) next_off = 0;
        if (next_off > 2048) next_off = 2048;
        if (next_unch < 0) next_unch = 0;
        if (next_unch > 2048) next_unch = 2048;

        if (newitemoff > slot->last_off)
        {
            if (slot->streak >= 0)
                next_streak = (int32_t)slot->streak + 8;
            else
                next_streak = ((int32_t)slot->streak / 2) + 8;
        }
        else
        {
            if (slot->streak <= 0)
                next_streak = (int32_t)slot->streak - 8;
            else
                next_streak = ((int32_t)slot->streak / 2) - 8;
        }

        if (next_streak > 128) next_streak = 128;
        if (next_streak < -128) next_streak = -128;

        slot->ema_off_q11 = (uint16_t)next_off;
        slot->ema_var_q11 = (uint16_t)next_var;
        slot->ema_unch_q11 = (uint16_t)next_unch;
        slot->streak = (int16_t)next_streak;
        slot->last_off = (newitemoff == 0U) ? 1U : newitemoff;
    }
}

static inline void
learned_nbtree_dyn_on_gc(LearnedNbtreePageDyn *slot,
                         uint32_t blocks_probed,
                         uint32_t reclaimed_bytes)
{
    uint32_t bytes_per_block;
    uint32_t sample_q7;
    int32_t  sample_q11;
    int32_t  next_gc;

    if (blocks_probed == 0U)
        return;

    bytes_per_block = reclaimed_bytes / blocks_probed;
    if (bytes_per_block >= 512U)
        sample_q7 = 128U;
    else
        sample_q7 = bytes_per_block / 4U;

    sample_q11 = (int32_t)(sample_q7 * 16U);
    next_gc = (int32_t)slot->ema_gc_q11 + ((sample_q11 - (int32_t)slot->ema_gc_q11) / 2);
    if (next_gc < 0) next_gc = 0;
    if (next_gc > 2048) next_gc = 2048;
    slot->ema_gc_q11 = (uint16_t)next_gc;
}

static inline void
learned_nbtree_dyn_on_split(LearnedNbtreePageDyn *left_slot,
                            LearnedNbtreePageDyn *right_slot,
                            uint64_t right_tag_hash,
                            int gc_was_skipped)
{
    int32_t gc_q11;

    if (gc_was_skipped)
    {
        gc_q11 = (int32_t)left_slot->ema_gc_q11 + ((1024 - (int32_t)left_slot->ema_gc_q11) / 8);
        if (gc_q11 < 0) gc_q11 = 0;
        if (gc_q11 > 2048) gc_q11 = 2048;
        left_slot->ema_gc_q11 = (uint16_t)gc_q11;
    }

    right_slot->tag_hash = right_tag_hash;
    right_slot->ema_off_q11 = left_slot->ema_off_q11;
    right_slot->ema_var_q11 = left_slot->ema_var_q11;
    right_slot->ema_unch_q11 = left_slot->ema_unch_q11;
    right_slot->ema_gc_q11 = left_slot->ema_gc_q11;
    right_slot->streak = left_slot->streak;
    right_slot->last_off = 1U;
    right_slot->last_full_seq = left_slot->last_full_seq;
}

static inline int16_t
learned_nbtree_cadence_q7(uint32_t global_full_seq, uint32_t last_full_seq)
{
    uint32_t delta;
    int32_t  lg;
    int32_t  val;

    if (last_full_seq == 0U)
        return 0;

    delta = global_full_seq - last_full_seq;
    if (delta == 0U)
        delta = 1U;

    lg = 0;
    while (delta > 1U)
    {
        delta >>= 1;
        lg++;
    }

    val = 128 - 12 * lg;
    if (val < 0)
        val = 0;
    return (int16_t)val;
}

static const char *const LEARNED_NBTREE_ITER_TAGS[LEARNED_NBTREE_NUM_BANKS] = {
    "abi2-sep-cmaes-v1",
    "abi2-qat-lmcma-cvar-v2",
    "abi2-polished-v3"
};

static const LearnedNbtreeWeightBank LEARNED_NBTREE_BANKS[LEARNED_NBTREE_NUM_BANKS] = {
    /* Bank 0: abi2-sep-cmaes-v1 */
    {
        "abi2-sep-cmaes-v1",
        {
            {  -30,  -55,  -37,   14,   74,  -62,   76,   77,  -33,  -69,  -37,  -43,  -46,  -48,   -5,  -20 },
            {  -38,   -9,    9,  -36,  -71,   46,  -61,  -41,   18,   89,  103,   48,   79,   31,    1,  -65 },
            {   46,  183,  -74,   63,   -8,  -81,   -4,   -4,  -19,  -76,   -8,    8, -106,   41,  -13,  -35 },
            {  -32, -116, -119,  -23,  -90,   33,  -44,  -61,   14,  -87,   -3,  -13,   73,   40,   49,   -8 },
            {  -44,  -63,   32,  -58,  -24,   -8,   38,  -92,  184,   62,   43, -101,  -75,   -9,  -87,   36 },
            {  -78,  -47,   28,   77,   61, -112,  104, -265,  -35,   69,  -47,  179,   28, -124,  -28,   24 },
            {  -21,  100,   30,  -56,   -6,  -35,   32,  -93,  -72,  126,   89,  294,   73,   41,   81,    2 },
            { -123,  -32,   51,   44,   30,    6,  -35,   25, -110,  -36,  -40,  -56,   41,  -47,   29,    1 },
            { -104,  -95,  -12,    5,   12,   49,  -17,   11,   -4,  -12,  -92,  -73,  -29,  -19,  -48,  -75 },
            {   94, -150,  -38,  -24,  -10,   80,  -11,   15,  -39,  -15,  -64,   53,   70,   33,  -12,   30 },
            {  -30,   66,  -31,  -10,   -4,   -2,   -2,   63,  -22,  -57,  -17,   33,   39,  -63,  -84,   74 },
            {  -16,   52,   -3,  -44,  -79, -136,   41,   49,   77,   16,   29,  -53,   38,  -75,   -7,   70 },
            {  -12,   21,  -14,    6,   -6,  -15,  -86,   47, -106,   17,   28,  -44,  -62,  -56,   57,  -31 },
            {   -4,    1,  -34,  -42,  -75,  -86,   41,  -27,   88,  -45,   34,   45,  -15,  -53,  -60,  -21 },
            {  -46,   47,  -58,   -8,  -14,   -4,   35,   40,   84,  -16,  -49,   14,  -20,  -27,  -40,   33 },
            {   40,  -53,  -33,  -58,  -16,  -75,   26,   54,   42,   29,  -68,    9,    7,   15,   26,  -55 },
            {   13,  -26,   14, -108,   30, -113,   17,   38,  -53,  -88,    5,   23,   -1,  -52, -108,   60 },
            {  -62,   12,   10,  -10,  -45,   26,  -14,  -70,   -1,  -70,   21,  -41,  -50,   22,  -11,  -61 },
            {  -74,  -34,   26, -104,   19,   66,  -13,   59,  -18,   93,   77,   98,  -66,   79,    6,  -17 },
            {  102,  -12,   49,   -8,   11,  -30,   65,  -88,   56,   -1,   23,  -79,  -94,    8,  -24,  -67 },
            {   -8,  -25,   23,  -55,   44,   16,  -41,  -18,   53,   -2,    3,   51,   96,   58,  -21,   35 },
            {  -32,   20,   45,  -16,  -41,  -54,   30,  -45,  -80,   14,  -81,  -65,   -2,   -2,    9,   67 },
            {  106, -133,    4,  -43,  -74,   -4,  -62,   50,  -58,   58,  -52,  -68,  -36,  -29,   50,  -48 },
            {  -82,  -26, -125,  -82,   13,  -67,  -17,   57,   -3,  -52,  -51,  -59,   -8,   33,   54,  -22 }
        },
        {  -47, -171,  -33,   94,   24, -126, -172,   24,  -81,  -94,  -46,   47,  -46,  -12,    3,  -51,   66,   15,  -65,  -25,   12,  -14,  -21,   88 },
        {
            {  104, -119,   48,   16,  -68,   10,  -26,  -11,    6,   -7,  -34,   -4,  -36,  -42, -125,  -20,  -39,   -7,   -6,   66,   43,   -8,   -9,  -27 },
            {   12,  199,  -14,  -66,  -14,  -94, -114, -142,   -5,   32,  -12,    3,    9,   38,    5,  -63,  -59,  -53,  -30,   10,   69,   -1,  -52,  -88 },
            {  -19,  -11,  156,  -41,   13,   53,   -9,  -35,  -37,   23,   77,  -17, -118, -150,  -35,  -23, -114,   85,  -57,  -61,   48, -119,   52,   68 },
            {  -14,   10,  -63,  177,   42,  -29,   -6,  -67,  -72,  -89,   12,  -37,   20,   64,  -10,  -16,  -38,   23,   11,   66,  -38,    3,  -24,  112 },
            {   30,  -24,  -96,   37,   70,  -36,  -11,   13,  -51,   92,  -12,  -70,   -8,   10, -106,  -23,    8,  -39,   70,   80,   18,   -5,  -14,  -47 },
            {   85,  -73, -116,    3,  -40,  158,   55,   65,  -40,  107,   20,   14,   95,  -40,  -41,   -1,   43,   -1,   -6,   13,  -10,  -63,   89,   58 },
            {  -53,  -77,    6,  -22,  -40,    0,   71,  -42,  124,  -19,   13,  -23,  -85,  -38,   72,   88,  -14,  -51,   -1,   18,   -1,  -37,   90,   11 },
            {  120,  -50,    0,   68,  -66,  -55,   17,    7,   26,   51,  -58,  -23,    7,   27,   34,   41,  -23,  -51,  -56,   35,  -16,   13,  -20,  -51 },
            {   -3,  -19,   27,   -2,  -65,  -43,   13,   13,   36,  -16,   74,  -55,   45,   -8,  -60,  -77,    8,  -52, -103,   50,  -31,  -34,  -45,   22 },
            {   -2,  -59,  -15,  -33,  -39,   -6,  -51,   -1,  -96,    9,    9,  -22,   57, -115,   86,  -91,   28,  -56,  -87, -127,   20,  -17,  -37,   31 },
            { -171,    5,   98,  -34,   -2, -100, -107,   64,    6,   81,  -81,  -17,   42,   19,   48,   54,  -65,   20,   13,  -10,   24,   56,   49,  -24 },
            {   97,   -3,   68,   76,  -84,   16,   54,   -1,   34,  -28,   35,   39,    7,  126,  -32,  -29,  -61,  -71,   60,   19,   28,  140,   70,  -63 },
            {  -16,  -50,   25,  -29,   -7,   14,  -18,   60,  -60,  -45,   52,  -50,   95,   35,    1,  -19,   21,   94,  -64,  -10,   37,   47,  -16,   57 },
            {  -53,  -17,  -41, -102,  -10,   24,  -83,   49,  111,   41, -106,  -64,   -2,   57,   31,   53,   42,   38,   44,   48,    2,   44,  -39,  -89 },
            {  -89,  -73,  -21,   -7,   -7,  107,  -43,   33,    0,  152,   77,   38,   30,   41,  -23,  -58,   -9,   -2,   44,  -47,   35,   30,   26,   30 },
            {  -85,   33,  -27,   24,   19,   27,   -7,   60,   81,  -31,   48,   22,   32,   84,   21,  -79,   29,   74,  -11,  -19,  -14,    9,  -33,  -40 }
        },
        {  -41, -109,  -55,  -54,  -36, -103,    8,  -15,   29,    6,   64, -118,    6,   52,   45,  -30 },
        {
            {   -6,  168,  -91,  -73,  134,  125,  155,  -18,   -2,  -13,  -39,  -16,  -68,  -33,   52,   71 },
            {   12,    0,   77,  -72,    7,   -1,   -9,   -7,    8,   18,    2,   27,   -6,   26,    6,  -25 }
        },
        {   -43,     9 }
    },
    /* Bank 1: abi2-qat-lmcma-cvar-v2 */
    {
        "abi2-qat-lmcma-cvar-v2",
        {
            {  -13,  -45,    1,   26,   10,  -19,   83,   51,  -72,   -9, -122,  -43,  -14,   12,   10,  -10 },
            {   16,   25,    9,  -20,  -37,   21,  -63,  -12,    4,   28,   21,   22,   35,   27,  -24,  -21 },
            {   17,  135,  -98,   25,   16,  -16,  -26,  -25,    5,   -3,   12,    4,  -33,    7,  -20,  -23 },
            {   -8, -136,  -38,  -44,  -53,   16,    2,   -9,   -8,    6,  -26,    2,   20,   21,   34,   -7 },
            {  -28,  -20,   21,  -27,   18,   -9,   11,  -21,   84,    9,    5,  -43,  -10,   -9,  -13,    8 },
            {   -9,   15,    3,   29,   37,  -52,   18,  -65,  -17,   36,  -34,   73,    1,  -69,   10,   18 },
            {  -11,   64,   58,  -47,  -11,  -15,   49,  -19,  -56,   77,   -4,  113,   38,   43,   36,    1 },
            {  -46,  -36,   53,   15,   18,    5,    6,  -23,  -47,  -10,    7,  -84,   -7,  -60,   20,   -1 },
            {  -32,  -50,  -21,  -35,   14,   23,    6,   13,   14,  -15,  -31,   -5,  -12,   -2,  -27,  -28 },
            {   41,  -55,   31,  -17,    1,  101,  -80,   27,   -4,    0,  -15,   15,   25,   36,   13,  -18 },
            {  -23,   49,  -21,   -9,   66,    2,    9,   21,   -1,  -38,   30,   37,    9,  -30,   -4,   46 },
            {  -19,   52,   30,  -27,  -82,  -54,   56,  -44,   17,   58,  -23,  -69,  -15,  -53,   24,   69 },
            {  -33,   11,    7,    4,    1,    0,  -26,   87,  -22,  -25,   14,  -43,    0,  -41,   40,  -17 },
            {  -29,   41,  -19,  -24,    0,  -61,    8,   -5,   51,  -32,   -1,   42,  -41,  -63,   -4,   -4 },
            {  -34,   11,  -27,   36,  -44,    1,   65,   31,   20,   -4,   24,  -36,  -44,   17,  -49,   24 },
            {   13,    2,    0,  -37,  -22,  -30,   46,   26,   51,   15,   -1,  -15,   41,    9,   36,   -2 },
            {   -1,   -1,   -6,  -10,  -31,  -42,   31,   34,  -12,  -62,   57,   38,    0, -120,  -70,    5 },
            {  -44,   17,   37,   36,  -42,   13,   25,  -32,  -20,  -40,   -6,   -6,  -18,   -4,    1,   -6 },
            {  -26,  -32,   38,  -39,   27,  -14,  -43,   71,   27,  125,   53,    1,  -29,   14,   20,  -11 },
            {   30,   -8,   35,  -17,   -7,  -16,    9, -102,    1,   29,   44,  -35,  -12,   -2,  -15,  -19 },
            {  -46,  -13,  -15,    8,   72,   30,  -45,    5,   40,   -3,  -18,   21,   85,    0,  -17,   33 },
            {  -41,   12,    0,  -28,  -38,  -24,   31,  -51,  -13,  -21,  -35,  -31,   15,  -36,  -17,   -7 },
            {   -7,  -42,  -14,  -21,  -63,   -1,  -29,  -17,  -34,    9,   40,  -86,   -2,  -27,   24,  -23 },
            {  -37,  -50,  -40,    8,  -13,    9,  -28,   46,   -6,  -40,  -59,  -33,   -8,   46,   50,   55 }
        },
        {   10,  -70,    4,   75,   14,  -58, -117,   11,    1,  -27,  -13,  -59,  -40,  -22,  -35,  -18,   35,   22,  -33,   10,  -56,   16,   -7,   21 },
        {
            {   37,    3,   36,  -27,  -23,   -7,   -1,  -62,  -10,   -9,  -19,   72,   11,   -9,  -55,  -27,  -12,    1,   11,    4,   26,   -7,   12,  -54 },
            {    9,   79,  -16,  -26,   17,  -46,  -51,  -51,   10,   61,    9,   23,   -4,   26,  -26,  -17,  -30,    6,   -9,   -2,   43,  -24,  -42,  -74 },
            {   -8,  -12,  117,  -29,   35,    9,   38,  -48,   -7,    6,   34,   42,  -36,  -75,   -2,    7,  -59,   46,  -28,  -36,  -46,  -11,    8,   76 },
            {  -37,   34,  -49,  127,   14,  -17,  -21,  -69,  -12,  -22,   20,  -35,  -27,   -6,  -25,   16,  -22,   23,  -36,    1,  -41,   -7,  -21,   95 },
            {   24,   26,  -72,  -34,   -2,    5,  -20,  -24,  -26,   34,   -8,  -20,  -44,   25,  -43,  -54,   39,  -13,   14,   35,  -17,  -14,   -7,  -45 },
            {   52,  -54,  -74,   26,  -17,   -7,   26,   -8,  -34,   19,   38,  -11,   33,   20,   19,  -18,   19,   47,  -12,   -5,   18,  -37,   31,  -17 },
            {  -87,  -11,  -11,  -16,  -17,  -15,   53,   30,   22,  -34,  -52,   16,  -34,  -29,   41,   13,  -14,  -27,  -12,    1,   25,   -6,  -33,   44 },
            {  123,    5,   32,   19,  -38,    4,  -56,    5,  -10,   -2,  -15,   41,  -68,   30,  -40,   21,    5,  -34,   -8,  -23,   37,   23,   26,   18 },
            {   -2,   -4,   27,  -22,    2,  -38,  -48,   21,   -7,   20,   49,  -16,   10,   -1,   -5,    9,  -13,  -45,    8,   29,   14,  -29,  -16,   14 },
            {   37,  -54,  -40,  -68,  -20,    7,    9,  -60,  -60,   26,   -7,  -38,   34,  -62,   41,  -29,  -27,  -18,  -88,  -63,  -16,    3,  -33,    8 },
            {  -76,  -17,   76,  -16,   22,  -43,  -62,   23,   -2,   36,  -10,   42,   30,   24,  -15,   35,  -38,   -6,   -2,  -40,   25,   21,  -21,   -3 },
            {   41,   20,   73,   34,  -55,   25,   25,   19,   10,    4,   20,   36,    8,  -33,  -19,   -7, -109,  -45,   18,  -42,    8,   39,   79,  -70 },
            {   -6,  -69,    9,   -9,   25,  -13,  -59,   19,  -57,  -27,   13,  -31,   59,   19,   -9,    4,  -89,    5,  -11,  -33,   26,   45,  -11,   89 },
            {   35,  -18,    0,  -33,   -9,   23,  -97,   12,   11,   43,  -23,  -18,  -27,   18,  -42,  -13,   -6,   11,   11,   27,  -62,   11,  -24,   -7 },
            {  -62,  -62,  -27,  -28,  -21,   33,   14,   23,   11,   44,   34,    9,    5,   -9,   -4,  -19,  -47,    1,   27,  -11,  -26,   37,    9,  -21 },
            {  -83,    2,    5,   31,   47,   -3,    3,   60,   26,  -32,    7,   34,   28,   41,   -9,  -29,   16,   46,  -48,    6,   -9,   10,  -36,   38 }
        },
        {  -41,  -73,  -56,  -40,  -26,  -24,   18,  -12,   14,   -9,   22,  -61,  -13,   49,   27,  -41 },
        {
            {  -11,   60,   -7,  -15,   37,   25,  121, -137,  -64, -107,  -37, -122,  -56, -110,   70,   90 },
            {   76,  -36,  131, -133,    0,   17,    1,   28,   17,   25,   62,   23,  -29,  -43,   -5,  -23 }
        },
        {    23,    19 }
    },
    /* Bank 2: abi2-polished-v3 */
    {
        "abi2-polished-v3",
        {
            {  -13,  -45,    1,   26,   10,  -19,   83,   51,  -72,   -9, -122,  -43,  -14,   12,   10,  -10 },
            {   16,   25,    9,  -20,  -37,   21,  -63,  -12,    4,   28,   21,   22,   35,   27,  -24,  -21 },
            {   17,  135,  -98,   25,   16,  -16,  -26,  -25,    5,   -3,   12,    4,  -33,    7,  -20,  -23 },
            {   -8, -136,  -38,  -44,  -53,   16,    2,   -9,   -8,    6,  -26,    2,   20,   21,   34,   -7 },
            {  -28,  -20,   21,  -27,   18,   -9,   11,  -21,   84,    9,    5,  -43,  -10,   -9,  -13,    8 },
            {   -9,   15,    3,   29,   37,  -52,   18,  -65,  -17,   36,  -34,   73,    1,  -69,   10,   18 },
            {  -11,   64,   58,  -47,  -11,  -15,   49,  -19,  -56,   77,   -4,  113,   38,   43,   36,    1 },
            {  -46,  -36,   53,   15,   18,    5,    6,  -23,  -47,  -10,    7,  -84,   -7,  -60,   20,   -1 },
            {  -32,  -50,  -21,  -35,   14,   23,    6,   13,   14,  -15,  -31,   -5,  -12,   -2,  -27,  -28 },
            {   41,  -55,   31,  -17,    1,  101,  -80,   27,   -4,    0,  -15,   15,   25,   36,   13,  -18 },
            {  -23,   49,  -21,   -9,   66,    2,    9,   21,   -1,  -38,   30,   37,    9,  -30,   -4,   46 },
            {  -19,   52,   30,  -27,  -82,  -54,   56,  -44,   17,   58,  -23,  -69,  -15,  -53,   24,   69 },
            {  -33,   11,    7,    4,    1,    0,  -26,   87,  -22,  -25,   14,  -43,    0,  -41,   40,  -17 },
            {  -29,   41,  -19,  -24,    0,  -61,    8,   -5,   51,  -32,   -1,   42,  -41,  -63,   -4,   -4 },
            {  -34,   11,  -27,   36,  -44,    1,   65,   31,   20,   -4,   24,  -36,  -44,   17,  -49,   24 },
            {   13,    2,    0,  -37,  -22,  -30,   46,   26,   51,   15,   -1,  -15,   41,    9,   36,   -2 },
            {   -1,   -1,   -6,  -10,  -31,  -42,   31,   34,  -12,  -62,   57,   38,    0, -120,  -70,    5 },
            {  -44,   17,   37,   36,  -42,   13,   25,  -32,  -20,  -40,   -6,   -6,  -18,   -4,    1,   -6 },
            {  -26,  -32,   38,  -39,   27,  -14,  -43,   71,   27,  125,   53,    1,  -29,   14,   20,  -11 },
            {   30,   -8,   35,  -17,   -7,  -16,    9, -102,    1,   29,   44,  -35,  -12,   -2,  -15,  -19 },
            {  -46,  -13,  -15,    8,   72,   30,  -45,    5,   40,   -3,  -18,   21,   85,    0,  -17,   33 },
            {  -41,   12,    0,  -28,  -38,  -24,   31,  -51,  -13,  -21,  -35,  -31,   15,  -36,  -17,   -7 },
            {   -7,  -42,  -14,  -21,  -63,   -1,  -29,  -17,  -34,    9,   40,  -86,   -2,  -27,   24,  -23 },
            {  -37,  -50,  -40,    8,  -13,    9,  -28,   46,   -6,  -40,  -59,  -33,   -8,   46,   50,   55 }
        },
        {   10,  -70,    4,   75,   14,  -60, -117,   11,    1,  -31,  -13,  -52,  -40,  -22,  -35,  -18,   35,   22,  -33,   10,  -56,   16,  -13,   21 },
        {
            {   37,    3,   36,  -27,  -23,   -7,   -1,  -62,  -10,   -9,  -19,   72,   11,   -9,  -55,  -27,  -12,    1,   11,    4,   26,   -7,   12,  -54 },
            {    9,   79,  -16,  -26,   17,  -46,  -51,  -51,   10,   61,    9,   23,   -4,   26,  -26,  -17,  -30,    6,   -9,   -2,   43,  -24,  -42,  -74 },
            {   -8,  -12,  117,  -29,   35,    9,   38,  -48,   -7,    6,   34,   42,  -36,  -75,   -2,    7,  -59,   46,  -28,  -36,  -46,  -11,    8,   76 },
            {  -37,   34,  -49,  127,   14,  -17,  -21,  -69,  -12,  -22,   20,  -35,  -27,   -6,  -25,   16,  -22,   23,  -36,    1,  -41,   -7,  -21,   95 },
            {   24,   26,  -72,  -34,   -2,    5,  -20,  -24,  -26,   34,   -8,  -20,  -44,   25,  -43,  -54,   39,  -13,   14,   35,  -17,  -14,   -7,  -45 },
            {   52,  -54,  -74,   26,  -17,   -7,   26,   -8,  -34,   19,   38,  -11,   33,   20,   19,  -18,   19,   47,  -12,   -5,   18,  -37,   31,  -17 },
            {  -87,  -11,  -11,  -16,  -17,  -15,   53,   30,   22,  -34,  -52,   16,  -34,  -29,   41,   13,  -14,  -27,  -12,    1,   25,   -6,  -33,   44 },
            {  123,    5,   32,   19,  -38,    4,  -56,    5,  -10,   -2,  -15,   41,  -68,   30,  -40,   21,    5,  -34,   -8,  -23,   37,   23,   26,   18 },
            {   -2,   -4,   27,  -22,    2,  -38,  -48,   21,   -7,   20,   49,  -16,   10,   -1,   -5,    9,  -13,  -45,    8,   29,   14,  -29,  -16,   14 },
            {   37,  -54,  -40,  -68,  -20,    7,    9,  -60,  -60,   26,   -7,  -38,   34,  -62,   41,  -29,  -27,  -18,  -88,  -63,  -16,    3,  -33,    8 },
            {  -76,  -17,   76,  -16,   22,  -43,  -62,   23,   -2,   36,  -10,   42,   30,   24,  -15,   35,  -38,   -6,   -2,  -40,   25,   21,  -21,   -3 },
            {   41,   20,   73,   34,  -55,   25,   25,   19,   10,    4,   20,   36,    8,  -33,  -19,   -7, -109,  -45,   18,  -42,    8,   39,   79,  -70 },
            {   -6,  -69,    9,   -9,   25,  -13,  -59,   19,  -57,  -27,   13,  -31,   59,   19,   -9,    4,  -89,    5,  -11,  -33,   26,   45,  -11,   89 },
            {   35,  -18,    0,  -33,   -9,   23,  -97,   12,   11,   43,  -23,  -18,  -27,   18,  -42,  -13,   -6,   11,   11,   27,  -62,   11,  -24,   -7 },
            {  -62,  -62,  -27,  -28,  -21,   33,   14,   23,   11,   44,   34,    9,    5,   -9,   -4,  -19,  -47,    1,   27,  -11,  -26,   37,    9,  -21 },
            {  -83,    2,    5,   31,   47,   -3,    3,   60,   26,  -32,    7,   34,   28,   41,   -9,  -29,   16,   46,  -48,    6,   -9,   10,  -36,   38 }
        },
        {  -41,  -73,  -56,  -41,  -26,  -24,   18,  -12,   14,   -9,   22,  -61,  -13,   53,   27,  -42 },
        {
            {  -11,   60,   -7,  -15,   37,   29,  119, -136,  -64, -107,  -37, -122,  -56, -110,   72,   90 },
            {   76,  -36,  131, -133,    0,   17,    1,   29,   17,   25,   62,   23,  -27,  -43,   -5,  -23 }
        },
        {    23,    15 }
    }
};

static inline int32_t
learned_nbtree_div128_round(int32_t x)
{
    if (x >= 0)
        return (x + 64) / 128;
    return -((-x + 64) / 128);
}

static inline int
learned_nbtree_clamp_bank(int bank_idx)
{
    if (bank_idx < 0 || bank_idx >= LEARNED_NBTREE_NUM_BANKS)
        return LEARNED_NBTREE_BANK_ITER3;
    return bank_idx;
}

static inline const char *
learned_nbtree_bank_tag(int bank_idx)
{
    return LEARNED_NBTREE_BANKS[learned_nbtree_clamp_bank(bank_idx)].tag;
}

static inline void
learned_nbtree_infer_bank_raw(int bank_idx,
                              const int16_t feat[LEARNED_NBTREE_IN_DIM],
                              int32_t *out0_q7,
                              int32_t *out1_q7)
{
    const LearnedNbtreeWeightBank *bank = &LEARNED_NBTREE_BANKS[learned_nbtree_clamp_bank(bank_idx)];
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
learned_nbtree_decode_actions(int32_t out0_q7,
                              int32_t out1_q7,
                              int *gc_max_blocks,
                              int *split_pct)
{
    int     gc;
    int32_t pct;

    if (out0_q7 < 0)
        gc = 0;
    else if (out0_q7 < 64)
        gc = 4;
    else if (out0_q7 < 128)
        gc = 16;
    else if (out0_q7 < 192)
        gc = 64;
    else
        gc = 128;

    pct = 50 + learned_nbtree_div128_round(out1_q7 * 40);
    if (pct < 10)
        pct = 10;
    else if (pct > 90)
        pct = 90;

    if (gc_max_blocks)
        *gc_max_blocks = gc;
    if (split_pct)
        *split_pct = (int)pct;
}

static inline void
learned_nbtree_infer_bank(int bank_idx,
                          const int16_t feat[LEARNED_NBTREE_IN_DIM],
                          int *gc_max_blocks,
                          int *split_pct)
{
    int32_t out0_q7;
    int32_t out1_q7;

    learned_nbtree_infer_bank_raw(bank_idx, feat, &out0_q7, &out1_q7);
    learned_nbtree_decode_actions(out0_q7, out1_q7, gc_max_blocks, split_pct);
}

static inline void
learned_nbtree_infer_iter(int iter_idx,
                          const int16_t feat[LEARNED_NBTREE_IN_DIM],
                          int *gc_max_blocks,
                          int *split_pct)
{
    learned_nbtree_infer_bank(iter_idx, feat, gc_max_blocks, split_pct);
}

static inline void
learned_nbtree_infer_raw(const int16_t feat[LEARNED_NBTREE_IN_DIM],
                         int32_t *out0_q7,
                         int32_t *out1_q7)
{
    learned_nbtree_infer_bank_raw(LEARNED_NBTREE_BANK_ITER3, feat, out0_q7, out1_q7);
}

static inline void
learned_nbtree_infer(const int16_t feat[LEARNED_NBTREE_IN_DIM],
                     int *gc_max_blocks,
                     int *split_pct)
{
    learned_nbtree_infer_bank(LEARNED_NBTREE_BANK_ITER3, feat, gc_max_blocks, split_pct);
}

#endif /* LEARNED_NBTREE_WEIGHTS_H */
