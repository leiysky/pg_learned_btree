//! Bit-exact Rust mirror of `include/learned_nbtree_weights.h` (ABI v2, 3 weight banks).
//!
//! All fixed-point arithmetic, byte-space normalization, byte-yield GC EMA,
//! slot updates, and multi-bank inference match the C99 header bit-for-bit.

pub const ABI_VERSION: u32 = 2;
pub const NUM_BANKS: usize = 3;
pub const BANK_ITER1: usize = 0;
pub const BANK_ITER2: usize = 1;
pub const BANK_ITER3: usize = 2;

pub const SCALE: i32 = 128;
pub const ACT_CAP: i32 = 2048;

pub const IN_DIM: usize = 16;
pub const H1_DIM: usize = 24;
pub const H2_DIM: usize = 16;
pub const OUT_DIM: usize = 2;

pub const GENOME_DIM: usize =
    H1_DIM * IN_DIM + H1_DIM + H2_DIM * H1_DIM + H2_DIM + OUT_DIM * H2_DIM + OUT_DIM;

// Canonical ABI v2 feature indices
pub const FEAT_NORM_BYTE_OFF: usize = 0;
pub const FEAT_EMA_INSERT_OFF: usize = 1;
pub const FEAT_EMA_INSERT_VAR: usize = 2;
pub const FEAT_SIGNED_MONO_STREAK: usize = 3;
pub const FEAT_IS_RIGHTMOST: usize = 4;
pub const FEAT_IS_LEFTMOST: usize = 5;
pub const FEAT_DUP_OR_POSTING_RATIO: usize = 6;
pub const FEAT_NEWITEM_SIZE_NORM: usize = 7;
pub const FEAT_LP_DEAD_RATIO: usize = 8;
pub const FEAT_INDEX_UNCHANGED_FLAG: usize = 9;
pub const FEAT_EMA_UNCHANGED_RATE: usize = 10;
pub const FEAT_EMA_GC_BYTE_YIELD: usize = 11;
pub const FEAT_LEFT_RIGHT_DEAD_SKEW: usize = 12;
pub const FEAT_HEAP_BLK_CLUSTERING: usize = 13;
pub const FEAT_PAGE_SPLIT_CADENCE: usize = 14;
pub const FEAT_FPI_RISK_AFTER_CKPT: usize = 15;

#[inline]
pub fn norm_byte_off_q7(bytes_before_newitem: u32, used_data_bytes: u32) -> i16 {
    if used_data_bytes == 0 || bytes_before_newitem == 0 {
        return 0;
    }
    if bytes_before_newitem >= used_data_bytes {
        return 128;
    }
    ((bytes_before_newitem.saturating_mul(128)) / used_data_bytes).min(128) as i16
}

#[inline]
pub fn newitem_size_q7(newitemsz: u32) -> i16 {
    ((newitemsz.saturating_add(4)) / 8).min(128) as i16
}

/// Exact 24-byte per-page dynamics slot matching `LearnedNbtreePageDyn` in C.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PageDynSlot {
    pub tag_hash: u64,
    pub ema_off_q11: u16,
    pub ema_var_q11: u16,
    pub ema_unch_q11: u16,
    pub ema_gc_q11: u16,
    pub streak: i16,
    pub last_off: u16,
    pub last_full_seq: u32,
}

impl PageDynSlot {
    pub fn new(tag_hash: u64) -> Self {
        Self {
            tag_hash,
            ema_off_q11: 1024,
            ema_var_q11: 0,
            ema_unch_q11: 0,
            ema_gc_q11: 1024, // 64 in Q8.7 == 256 B/block cold prior
            streak: 0,
            last_off: 0,
            last_full_seq: 0,
        }
    }

    pub fn on_insert(&mut self, newitemoff: u16, norm_byte_off_q7: i16, unchanged_q7: i16) {
        let norm = norm_byte_off_q7.clamp(0, 128) as i32;
        let unch = unchanged_q7.clamp(0, 128) as i32;
        let off_q11 = norm * 16;
        let unch_q11 = unch * 16;

        if self.last_off == 0 {
            self.ema_off_q11 = off_q11 as u16;
            self.ema_var_q11 = 0;
            self.ema_unch_q11 = unch_q11 as u16;
            self.ema_gc_q11 = 1024;
            self.streak = 0;
            self.last_off = if newitemoff == 0 { 1 } else { newitemoff };
        } else {
            let prev_off = self.ema_off_q11 as i32;
            let diff = off_q11 - prev_off;
            let abs_diff = diff.abs();
            let dev_q11 = (abs_diff * 2).min(2048);

            let next_var =
                (self.ema_var_q11 as i32 + (dev_q11 - self.ema_var_q11 as i32) / 8).clamp(0, 2048);
            let next_off = (prev_off + diff / 8).clamp(0, 2048);
            let next_unch = (self.ema_unch_q11 as i32
                + (unch_q11 - self.ema_unch_q11 as i32) / 8)
                .clamp(0, 2048);

            let next_streak = if newitemoff > self.last_off {
                if self.streak >= 0 {
                    self.streak as i32 + 8
                } else {
                    (self.streak as i32 / 2) + 8
                }
            } else if self.streak <= 0 {
                self.streak as i32 - 8
            } else {
                (self.streak as i32 / 2) - 8
            }
            .clamp(-128, 128);

            self.ema_off_q11 = next_off as u16;
            self.ema_var_q11 = next_var as u16;
            self.ema_unch_q11 = next_unch as u16;
            self.streak = next_streak as i16;
            self.last_off = if newitemoff == 0 { 1 } else { newitemoff };
        }
    }

    /// ABI v2: updates `ema_gc_byte_yield` from `reclaimed_bytes / blocks_probed`
    /// (`512 B/block -> 128`, alpha = 1/2).
    pub fn on_gc(&mut self, blocks_probed: u32, reclaimed_bytes: u32) {
        if blocks_probed == 0 {
            return;
        }
        let bytes_per_block = reclaimed_bytes / blocks_probed;
        let sample_q7 = if bytes_per_block >= 512 {
            128u32
        } else {
            bytes_per_block / 4
        };
        let sample_q11 = (sample_q7 * 16) as i32;
        let next_gc =
            (self.ema_gc_q11 as i32 + (sample_q11 - self.ema_gc_q11 as i32) / 2).clamp(0, 2048);
        self.ema_gc_q11 = next_gc as u16;
    }

    pub fn on_split(&mut self, right_tag_hash: u64, gc_was_skipped: bool) -> PageDynSlot {
        if gc_was_skipped {
            let gc_q11 =
                (self.ema_gc_q11 as i32 + (1024 - self.ema_gc_q11 as i32) / 8).clamp(0, 2048);
            self.ema_gc_q11 = gc_q11 as u16;
        }
        PageDynSlot {
            tag_hash: right_tag_hash,
            ema_off_q11: self.ema_off_q11,
            ema_var_q11: self.ema_var_q11,
            ema_unch_q11: self.ema_unch_q11,
            ema_gc_q11: self.ema_gc_q11,
            streak: self.streak,
            last_off: 1,
            last_full_seq: self.last_full_seq,
        }
    }
}

#[inline]
pub fn cadence_q7(global_full_seq: u32, last_full_seq: u32) -> i16 {
    if last_full_seq == 0 {
        return 0;
    }
    let mut delta = global_full_seq.wrapping_sub(last_full_seq);
    if delta == 0 {
        delta = 1;
    }
    let mut lg: i32 = 0;
    while delta > 1 {
        delta >>= 1;
        lg += 1;
    }
    (128 - 12 * lg).max(0) as i16
}

#[inline]
pub fn div128_round(x: i32) -> i32 {
    if x >= 0 {
        (x + 64) / 128
    } else {
        -((-x + 64) / 128)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkWeights {
    pub tag: String,
    pub w1: [[i16; IN_DIM]; H1_DIM],
    pub b1: [i16; H1_DIM],
    pub w2: [[i16; H1_DIM]; H2_DIM],
    pub b2: [i16; H2_DIM],
    pub w3: [[i16; H2_DIM]; OUT_DIM],
    pub b3: [i16; OUT_DIM],
}

impl NetworkWeights {
    pub fn placeholder(tag: impl Into<String>) -> Self {
        let mut w1 = [[0i16; IN_DIM]; H1_DIM];
        let mut b1 = [0i16; H1_DIM];
        let mut w2 = [[0i16; H1_DIM]; H2_DIM];
        let b2 = [0i16; H2_DIM];
        let mut w3 = [[0i16; H2_DIM]; OUT_DIM];
        let b3 = [-16i16, 0i16];

        w1[0][FEAT_IS_RIGHTMOST] = 128;
        w1[1][FEAT_INDEX_UNCHANGED_FLAG] = 128;
        w1[2][FEAT_LP_DEAD_RATIO] = 128;
        b1[2] = -16;

        w2[0][0] = 128;
        w2[1][1] = 128;
        w2[2][2] = 128;

        w3[0][1] = 160;
        w3[0][2] = 160;
        w3[1][0] = 128;

        Self {
            tag: tag.into(),
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        }
    }

    pub fn from_genome(genome: &[f64], tag: impl Into<String>) -> Self {
        assert_eq!(genome.len(), GENOME_DIM);
        let q = |v: f64| -> i16 {
            let scaled = (v * (SCALE as f64)).round();
            scaled.clamp(-4096.0, 4096.0) as i16
        };
        let mut idx = 0usize;
        let mut w1 = [[0i16; IN_DIM]; H1_DIM];
        for row in &mut w1 {
            for cell in row.iter_mut() {
                *cell = q(genome[idx]);
                idx += 1;
            }
        }
        let mut b1 = [0i16; H1_DIM];
        for cell in &mut b1 {
            *cell = q(genome[idx]);
            idx += 1;
        }
        let mut w2 = [[0i16; H1_DIM]; H2_DIM];
        for row in &mut w2 {
            for cell in row.iter_mut() {
                *cell = q(genome[idx]);
                idx += 1;
            }
        }
        let mut b2 = [0i16; H2_DIM];
        for cell in &mut b2 {
            *cell = q(genome[idx]);
            idx += 1;
        }
        let mut w3 = [[0i16; H2_DIM]; OUT_DIM];
        for row in &mut w3 {
            for cell in row.iter_mut() {
                *cell = q(genome[idx]);
                idx += 1;
            }
        }
        let mut b3 = [0i16; OUT_DIM];
        for cell in &mut b3 {
            *cell = q(genome[idx]);
            idx += 1;
        }
        assert_eq!(idx, GENOME_DIM);
        Self {
            tag: tag.into(),
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        }
    }

    pub fn from_i16_slice(params: &[i16], tag: impl Into<String>) -> Self {
        assert_eq!(params.len(), GENOME_DIM);
        let mut idx = 0usize;
        let mut w1 = [[0i16; IN_DIM]; H1_DIM];
        for row in &mut w1 {
            for cell in row.iter_mut() {
                *cell = params[idx].clamp(-4096, 4096);
                idx += 1;
            }
        }
        let mut b1 = [0i16; H1_DIM];
        for cell in &mut b1 {
            *cell = params[idx].clamp(-4096, 4096);
            idx += 1;
        }
        let mut w2 = [[0i16; H1_DIM]; H2_DIM];
        for row in &mut w2 {
            for cell in row.iter_mut() {
                *cell = params[idx].clamp(-4096, 4096);
                idx += 1;
            }
        }
        let mut b2 = [0i16; H2_DIM];
        for cell in &mut b2 {
            *cell = params[idx].clamp(-4096, 4096);
            idx += 1;
        }
        let mut w3 = [[0i16; H2_DIM]; OUT_DIM];
        for row in &mut w3 {
            for cell in row.iter_mut() {
                *cell = params[idx].clamp(-4096, 4096);
                idx += 1;
            }
        }
        let mut b3 = [0i16; OUT_DIM];
        for cell in &mut b3 {
            *cell = params[idx].clamp(-4096, 4096);
            idx += 1;
        }
        Self {
            tag: tag.into(),
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        }
    }

    pub fn to_i16_vec(&self) -> Vec<i16> {
        let mut out = Vec::with_capacity(GENOME_DIM);
        for row in &self.w1 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.b1);
        for row in &self.w2 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.b2);
        for row in &self.w3 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.b3);
        out
    }

    pub fn to_genome(&self) -> Vec<f64> {
        self.to_i16_vec()
            .into_iter()
            .map(|v| (v as f64) / (SCALE as f64))
            .collect()
    }

    #[inline]
    pub fn infer_raw(&self, feat: &[i16; IN_DIM]) -> (i32, i32) {
        let mut h1 = [0i16; H1_DIM];
        for j in 0..H1_DIM {
            let mut acc: i32 = (self.b1[j] as i32) * SCALE;
            let row = &self.w1[j];
            for i in 0..IN_DIM {
                acc += (row[i] as i32) * (feat[i] as i32);
            }
            if acc <= 0 {
                h1[j] = 0;
            } else {
                let val = (acc + 64) / 128;
                h1[j] = val.min(ACT_CAP) as i16;
            }
        }

        let mut h2 = [0i16; H2_DIM];
        for j in 0..H2_DIM {
            let mut acc: i32 = (self.b2[j] as i32) * SCALE;
            let row = &self.w2[j];
            for i in 0..H1_DIM {
                acc += (row[i] as i32) * (h1[i] as i32);
            }
            if acc <= 0 {
                h2[j] = 0;
            } else {
                let val = (acc + 64) / 128;
                h2[j] = val.min(ACT_CAP) as i16;
            }
        }

        let mut acc0: i32 = (self.b3[0] as i32) * SCALE;
        let mut acc1: i32 = (self.b3[1] as i32) * SCALE;
        for i in 0..H2_DIM {
            let hv = h2[i] as i32;
            acc0 += (self.w3[0][i] as i32) * hv;
            acc1 += (self.w3[1][i] as i32) * hv;
        }
        (div128_round(acc0), div128_round(acc1))
    }

    #[inline]
    pub fn decode_actions(out0_q7: i32, out1_q7: i32) -> (i32, i32) {
        let gc = if out0_q7 < 0 {
            0
        } else if out0_q7 < 64 {
            4
        } else if out0_q7 < 128 {
            16
        } else if out0_q7 < 192 {
            64
        } else {
            128
        };
        let pct = (50 + div128_round(out1_q7 * 40)).clamp(10, 90);
        (gc, pct)
    }

    #[inline]
    pub fn infer(&self, feat: &[i16; IN_DIM]) -> (i32, i32) {
        let (o0, o1) = self.infer_raw(feat);
        Self::decode_actions(o0, o1)
    }

    /// Render the exact 3-bank C99 header `include/learned_nbtree_weights.h` (ABI v2).
    pub fn render_c_header_3banks(
        iter1: &NetworkWeights,
        iter2: &NetworkWeights,
        iter3: &NetworkWeights,
        comment_summary: &str,
    ) -> String {
        use std::fmt::Write;
        let mut s = String::with_capacity(48_000);
        writeln!(s, "/*").unwrap();
        writeln!(s, " * include/learned_nbtree_weights.h").unwrap();
        writeln!(s, " *").unwrap();
        writeln!(s, " * Narrow-waist C99 ABI v2 contract for PostgreSQL 18 learned nbtree 2D policy.").unwrap();
        writeln!(s, " * Zero external dependencies beyond <stdint.h>, zero floating-point ops,").unwrap();
        writeln!(s, " * zero heap allocation, <100 ns inference on a 16->24->16->2 int16 Q8.7 MLP.").unwrap();
        writeln!(s, " *").unwrap();
        writeln!(s, " * Embeds 3 static const weight banks (`iter1`, `iter2`, `iter3`, each 1,684 B)").unwrap();
        writeln!(s, " * for zero-recompile single-binary GUC ablation switching.").unwrap();
        writeln!(s, " *").unwrap();
        for line in comment_summary.lines() {
            writeln!(s, " * {line}").unwrap();
        }
        writeln!(s, " */").unwrap();
        writeln!(s).unwrap();
        writeln!(s, "#ifndef LEARNED_NBTREE_WEIGHTS_H").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_WEIGHTS_H").unwrap();
        writeln!(s).unwrap();
        writeln!(s, "#include <stdint.h>").unwrap();
        writeln!(s).unwrap();
        writeln!(s, "#define LEARNED_NBTREE_ABI_VERSION {ABI_VERSION}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_NUM_BANKS   {NUM_BANKS}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_BANK_ITER1  {BANK_ITER1}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_BANK_ITER2  {BANK_ITER2}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_BANK_ITER3  {BANK_ITER3}").unwrap();
        writeln!(s).unwrap();
        writeln!(s, "#define LEARNED_NBTREE_WEIGHTS_TAG \"{}\"", iter3.tag).unwrap();
        writeln!(s).unwrap();
        writeln!(s, "#define LEARNED_NBTREE_SCALE       {SCALE}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_SHIFT       7").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_ACT_CAP     {ACT_CAP}").unwrap();
        writeln!(s).unwrap();
        writeln!(s, "#define LEARNED_NBTREE_IN_DIM      {IN_DIM}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_H1_DIM      {H1_DIM}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_H2_DIM      {H2_DIM}").unwrap();
        writeln!(s, "#define LEARNED_NBTREE_OUT_DIM     {OUT_DIM}").unwrap();
        writeln!(s).unwrap();
        writeln!(s, "#define LEARNED_FEAT_NORM_BYTE_OFF         0").unwrap();
        writeln!(s, "#define LEARNED_FEAT_NORM_NEWITEMOFF       0").unwrap();
        writeln!(s, "#define LEARNED_FEAT_EMA_INSERT_OFF        1").unwrap();
        writeln!(s, "#define LEARNED_FEAT_EMA_INSERT_VAR        2").unwrap();
        writeln!(s, "#define LEARNED_FEAT_SIGNED_MONO_STREAK    3").unwrap();
        writeln!(s, "#define LEARNED_FEAT_IS_RIGHTMOST          4").unwrap();
        writeln!(s, "#define LEARNED_FEAT_IS_LEFTMOST           5").unwrap();
        writeln!(s, "#define LEARNED_FEAT_DUP_OR_POSTING_RATIO  6").unwrap();
        writeln!(s, "#define LEARNED_FEAT_NEWITEM_SIZE_NORM     7").unwrap();
        writeln!(s, "#define LEARNED_FEAT_AVG_ITEM_SIZE_NORM    7").unwrap();
        writeln!(s, "#define LEARNED_FEAT_LP_DEAD_RATIO         8").unwrap();
        writeln!(s, "#define LEARNED_FEAT_INDEX_UNCHANGED_FLAG  9").unwrap();
        writeln!(s, "#define LEARNED_FEAT_EMA_UNCHANGED_RATE   10").unwrap();
        writeln!(s, "#define LEARNED_FEAT_EMA_GC_BYTE_YIELD    11").unwrap();
        writeln!(s, "#define LEARNED_FEAT_EMA_GC_RECLAIM_YIELD 11").unwrap();
        writeln!(s, "#define LEARNED_FEAT_LEFT_RIGHT_DEAD_SKEW 12").unwrap();
        writeln!(s, "#define LEARNED_FEAT_HEAP_BLK_CLUSTERING  13").unwrap();
        writeln!(s, "#define LEARNED_FEAT_PAGE_SPLIT_CADENCE   14").unwrap();
        writeln!(s, "#define LEARNED_FEAT_FPI_RISK_AFTER_CKPT  15").unwrap();
        writeln!(s).unwrap();

        s.push_str(ABI_V2_SLOT_HELPERS_C);

        writeln!(s, "static const char *const LEARNED_NBTREE_ITER_TAGS[LEARNED_NBTREE_NUM_BANKS] = {{").unwrap();
        writeln!(s, "    \"{}\",", iter1.tag).unwrap();
        writeln!(s, "    \"{}\",", iter2.tag).unwrap();
        writeln!(s, "    \"{}\"", iter3.tag).unwrap();
        writeln!(s, "}};").unwrap();
        writeln!(s).unwrap();

        writeln!(s, "static const LearnedNbtreeWeightBank LEARNED_NBTREE_BANKS[LEARNED_NBTREE_NUM_BANKS] = {{").unwrap();
        let banks = [iter1, iter2, iter3];
        for (bi, bank) in banks.iter().enumerate() {
            writeln!(s, "    /* Bank {bi}: {} */", bank.tag).unwrap();
            writeln!(s, "    {{").unwrap();
            writeln!(s, "        \"{}\",", bank.tag).unwrap();
            // W1
            writeln!(s, "        {{").unwrap();
            for (r, row) in bank.w1.iter().enumerate() {
                write!(s, "            {{").unwrap();
                for (c, v) in row.iter().enumerate() {
                    if c > 0 { s.push(','); }
                    write!(s, "{:5}", v).unwrap();
                }
                writeln!(s, " }}{}", if r + 1 < H1_DIM { "," } else { "" }).unwrap();
            }
            writeln!(s, "        }},").unwrap();
            // B1
            write!(s, "        {{").unwrap();
            for (i, v) in bank.b1.iter().enumerate() {
                if i > 0 { s.push(','); }
                write!(s, "{:5}", v).unwrap();
            }
            writeln!(s, " }},").unwrap();
            // W2
            writeln!(s, "        {{").unwrap();
            for (r, row) in bank.w2.iter().enumerate() {
                write!(s, "            {{").unwrap();
                for (c, v) in row.iter().enumerate() {
                    if c > 0 { s.push(','); }
                    write!(s, "{:5}", v).unwrap();
                }
                writeln!(s, " }}{}", if r + 1 < H2_DIM { "," } else { "" }).unwrap();
            }
            writeln!(s, "        }},").unwrap();
            // B2
            write!(s, "        {{").unwrap();
            for (i, v) in bank.b2.iter().enumerate() {
                if i > 0 { s.push(','); }
                write!(s, "{:5}", v).unwrap();
            }
            writeln!(s, " }},").unwrap();
            // W3
            writeln!(s, "        {{").unwrap();
            for (r, row) in bank.w3.iter().enumerate() {
                write!(s, "            {{").unwrap();
                for (c, v) in row.iter().enumerate() {
                    if c > 0 { s.push(','); }
                    write!(s, "{:5}", v).unwrap();
                }
                writeln!(s, " }}{}", if r + 1 < OUT_DIM { "," } else { "" }).unwrap();
            }
            writeln!(s, "        }},").unwrap();
            // B3
            writeln!(s, "        {{ {:5}, {:5} }}", bank.b3[0], bank.b3[1]).unwrap();
            writeln!(s, "    }}{}", if bi + 1 < NUM_BANKS { "," } else { "" }).unwrap();
        }
        writeln!(s, "}};").unwrap();
        writeln!(s).unwrap();

        s.push_str(ABI_V2_INFER_FUNCTIONS_C);
        writeln!(s, "#endif /* LEARNED_NBTREE_WEIGHTS_H */").unwrap();
        s
    }
}

const ABI_V2_SLOT_HELPERS_C: &str = r#"typedef struct LearnedNbtreePageDyn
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

"#;

const ABI_V2_INFER_FUNCTIONS_C: &str = r#"static inline int32_t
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

"#;
