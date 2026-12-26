//! Policy abstraction and baseline implementations for PG 18 nbtree simulation (ABI v2).

use crate::abi::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyAction {
    pub gc_max_blocks: i32,
    pub split_pct: i32,
}

pub trait Policy: Sync {
    fn name(&self) -> &str;
    fn decide(&self, feat: &[i16; IN_DIM]) -> PolicyAction;
}

/// Vanilla PostgreSQL 18 default (`fillfactor=90`, bottom-up GC only on `indexUnchanged`).
pub struct DefaultPgPolicy;

impl Policy for DefaultPgPolicy {
    fn name(&self) -> &str {
        "default"
    }

    #[inline]
    fn decide(&self, feat: &[i16; IN_DIM]) -> PolicyAction {
        let gc = if feat[FEAT_INDEX_UNCHANGED_FLAG] > 0 {
            64
        } else {
            0
        };
        let split_pct = if feat[FEAT_IS_RIGHTMOST] > 0 { 90 } else { 50 };
        PolicyAction {
            gc_max_blocks: gc,
            split_pct,
        }
    }
}

/// PostgreSQL 18 with `fillfactor=70`.
pub struct Fillfactor70Policy;

impl Policy for Fillfactor70Policy {
    fn name(&self) -> &str {
        "fillfactor70"
    }

    #[inline]
    fn decide(&self, feat: &[i16; IN_DIM]) -> PolicyAction {
        let gc = if feat[FEAT_INDEX_UNCHANGED_FLAG] > 0 {
            64
        } else {
            0
        };
        let split_pct = if feat[FEAT_IS_RIGHTMOST] > 0 { 70 } else { 50 };
        PolicyAction {
            gc_max_blocks: gc,
            split_pct,
        }
    }
}

/// Strong non-learned 2D heuristic baseline (`heuristic_plus`) using ABI v2 byte-space features.
pub struct HeuristicPlusPolicy;

impl Policy for HeuristicPlusPolicy {
    fn name(&self) -> &str {
        "heuristic_plus"
    }

    #[inline]
    fn decide(&self, feat: &[i16; IN_DIM]) -> PolicyAction {
        let ema_off = feat[FEAT_EMA_INSERT_OFF];
        let ema_var = feat[FEAT_EMA_INSERT_VAR];
        let streak = feat[FEAT_SIGNED_MONO_STREAK];
        let is_rightmost = feat[FEAT_IS_RIGHTMOST];
        let dup_ratio = feat[FEAT_DUP_OR_POSTING_RATIO];
        let newitem_sz = feat[FEAT_NEWITEM_SIZE_NORM];
        let lp_dead = feat[FEAT_LP_DEAD_RATIO];
        let unchanged = feat[FEAT_INDEX_UNCHANGED_FLAG];
        let ema_unch = feat[FEAT_EMA_UNCHANGED_RATE];
        let gc_yield = feat[FEAT_EMA_GC_BYTE_YIELD];
        let dead_skew = feat[FEAT_LEFT_RIGHT_DEAD_SKEW];
        let blk_cluster = feat[FEAT_HEAP_BLK_CLUSTERING];
        let cadence = feat[FEAT_PAGE_SPLIT_CADENCE];

        let gc_max_blocks = if unchanged >= 64 || ema_unch >= 32 {
            if gc_yield >= 48 {
                64
            } else if gc_yield >= 16 {
                16
            } else {
                4
            }
        } else if lp_dead >= 16 && gc_yield * 2 >= newitem_sz {
            if gc_yield >= 32 { 64 } else { 16 }
        } else if dup_ratio >= 32 && gc_yield >= 32 && gc_yield * 2 >= newitem_sz {
            16
        } else if cadence >= 48 && gc_yield >= 48 && ema_var >= 20 && gc_yield * 2 >= newitem_sz {
            if blk_cluster >= 32 { 16 } else { 4 }
        } else {
            0
        };

        let mut pct: i32 = if is_rightmost >= 64 {
            if ema_off >= 96 && ema_var <= 32 {
                90
            } else if ema_off >= 80 && ema_var <= 48 {
                80
            } else {
                50
            }
        } else if streak >= 48 && ema_off >= 96 && ema_var <= 32 {
            88
        } else if streak <= -48 && ema_off <= 32 && ema_var <= 32 {
            12
        } else if ema_off >= 84 && ema_var <= 40 {
            75
        } else if ema_off <= 44 && ema_var <= 40 {
            25
        } else {
            50
        };

        if lp_dead >= 16 {
            pct += (dead_skew as i32) / 8;
        }
        let split_pct = pct.clamp(10, 90);

        PolicyAction {
            gc_max_blocks,
            split_pct,
        }
    }
}

/// Learned Q8.7 int16 16->24->16->2 MLP policy.
pub struct LearnedPolicy<'a> {
    pub weights: &'a NetworkWeights,
}

impl<'a> Policy for LearnedPolicy<'a> {
    fn name(&self) -> &str {
        &self.weights.tag
    }

    #[inline]
    fn decide(&self, feat: &[i16; IN_DIM]) -> PolicyAction {
        let (gc_max_blocks, split_pct) = self.weights.infer(feat);
        PolicyAction {
            gc_max_blocks,
            split_pct,
        }
    }
}
