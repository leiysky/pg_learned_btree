//! 11D Continuous Rheostat Continuum workload generator + strictly isolated Holdout Suite.
//!
//! Training NEVER uses discrete workload templates: every training trajectory
//! samples an 11-dimensional continuous parameter vector:
//!   theta(t) = (alpha_dir, sigma_jitter, K_frontiers, s_zipf, rho_upd, beta_key_mut,
//!               rho_del, tau_tail, kappa_varlen, pi_pfx, delta_dup)
//! and drifts theta(t) smoothly via Ornstein-Uhlenbeck + occasional regime jumps inside
//! each trajectory.

use std::collections::VecDeque;

use crate::rng::{Rng, ZipfSampler};
use crate::simulator::{SimOp, Trajectory};

#[derive(Clone, Copy, Debug)]
pub struct RheostatParams {
    pub alpha_dir: f64,        // [-1.0, 1.0]: -1=prepend, 0=random, +1=append
    pub sigma_jitter: f64,     // [0.0, 1e6]: key jitter around frontier cursor
    pub k_frontiers: usize,    // [1, 4096]: number of active keyspace frontiers
    pub s_zipf: f64,           // [0.0, 1.5]: skew across frontiers
    pub rho_upd: f64,          // [0.0, 0.9]: Non-HOT update rate
    pub beta_key_mut: f64,     // [0.0, 1.0]: fraction of updates mutating indexed key
    pub rho_del: f64,          // [0.0, 0.52]: delete rate
    pub tau_tail: f64,         // [0.0, 0.20]: long-tail straggler retention fraction
    pub kappa_varlen: f64,     // [1.0, 64.0]: heavy-tail bimodal varlen width span (NEW 9th dim)
    pub pi_pfx: f64,           // [0.0, 1.0]: shared-prefix suffix-truncation depth (NEW 10th dim)
    pub delta_dup: f64,        // [0.0, 0.50]: duplicate-key Posting List cluster density (NEW 11th dim)
    pub bimodal_skew_prob: f64, // [0.0, 1.0]: intra-band spatial tiny/giant separation
    pub queue_scan_prob: f64,
}

impl RheostatParams {
    pub fn sample_continuous(rng: &mut Rng) -> Self {
        let dir_u = rng.next_f64();
        let alpha_dir = if dir_u < 0.26 {
            rng.range_f64(0.85, 1.0)
        } else if dir_u < 0.52 {
            rng.range_f64(-1.0, -0.85)
        } else {
            rng.range_f64(-1.0, 1.0)
        };

        let jit_u = rng.next_f64();
        let sigma_jitter = if jit_u < 0.28 {
            0.0
        } else if jit_u < 0.80 {
            rng.log_uniform(0.5, 1500.0)
        } else {
            1e6
        };

        let k_u = rng.next_f64();
        let k_frontiers = if k_u < 0.30 {
            1
        } else {
            (rng.log_uniform(2.0, 4096.0).round() as usize).clamp(1, 4096)
        };

        let s_zipf = if k_frontiers == 1 || rng.next_f64() < 0.35 {
            0.0
        } else {
            rng.range_f64(0.3, 1.5)
        };

        let upd_u = rng.next_f64();
        let rho_upd = if upd_u < 0.42 {
            0.0
        } else {
            rng.range_f64(0.05, 0.88)
        };

        let beta_key_mut = if rho_upd <= 0.0 {
            0.0
        } else if rng.next_f64() < 0.25 {
            // Smoothly include pure indexUnchanged Non-HOT update regimes too
            rng.range_f64(0.0, 0.15)
        } else {
            rng.range_f64(0.0, 1.0)
        };

        let del_u = rng.next_f64();
        let rho_del = if del_u < 0.48 {
            0.0
        } else if del_u < 0.72 {
            rng.range_f64(0.05, 0.35)
        } else {
            rng.range_f64(0.42, 0.52)
        };

        let tau_tail = if rho_del <= 0.0 {
            0.0
        } else {
            rng.range_f64(0.0, 0.18)
        };

        // 9th dim: variable-length span kappa in [1x, 64x]
        let vl_u = rng.next_f64();
        let kappa_varlen = if vl_u < 0.40 {
            1.0 // fixed-width regime (BIGSERIAL, UUID, composite ints)
        } else {
            rng.log_uniform(1.5, 64.0)
        };

        // 10th dim: suffix-truncation depth pi_pfx in [0, 1]
        let pi_pfx = rng.range_f64(0.0, 1.0);

        // 11th dim: duplicate-key Posting List cluster density delta_dup in [0, 0.5]
        let delta_dup = if rng.next_f64() < 0.55 {
            0.0
        } else {
            rng.range_f64(0.05, 0.50)
        };

        let bimodal_skew_prob = if kappa_varlen > 4.0 && rng.next_f64() < 0.45 {
            rng.range_f64(0.4, 1.0)
        } else {
            0.0
        };

        let queue_scan_prob = if rho_del > 0.10 {
            rng.range_f64(0.2, 0.9)
        } else {
            0.05
        };

        Self {
            alpha_dir,
            sigma_jitter,
            k_frontiers,
            s_zipf,
            rho_upd,
            beta_key_mut,
            rho_del,
            tau_tail,
            kappa_varlen,
            pi_pfx,
            delta_dup,
            bimodal_skew_prob,
            queue_scan_prob,
        }
    }

    /// Mutate around a high-regret continuous parameter vector for adaptive hard-regime replay.
    pub fn mutate_hard(&self, rng: &mut Rng) -> Self {
        let mut p = *self;
        p.alpha_dir = (p.alpha_dir + 0.18 * rng.normal()).clamp(-1.0, 1.0);
        let log_s = ((p.sigma_jitter + 1.0).ln() + 0.5 * rng.normal()).clamp(0.0, (1e6_f64).ln());
        p.sigma_jitter = if log_s < 0.15 { 0.0 } else { log_s.exp() - 1.0 };
        p.rho_upd = (p.rho_upd + 0.10 * rng.normal()).clamp(0.0, 0.90);
        p.beta_key_mut = (p.beta_key_mut + 0.15 * rng.normal()).clamp(0.0, 1.0);
        p.rho_del = (p.rho_del + 0.08 * rng.normal()).clamp(0.0, 0.52);
        let log_k = (p.kappa_varlen.ln() + 0.35 * rng.normal()).clamp(0.0, 64.0_f64.ln());
        p.kappa_varlen = if log_k < 0.15 { 1.0 } else { log_k.exp() };
        p.pi_pfx = (p.pi_pfx + 0.18 * rng.normal()).clamp(0.0, 1.0);
        p.delta_dup = (p.delta_dup + 0.08 * rng.normal()).clamp(0.0, 0.50);
        p.bimodal_skew_prob = (p.bimodal_skew_prob + 0.15 * rng.normal()).clamp(0.0, 1.0);
        p
    }

    pub fn ou_step(&mut self, target: &RheostatParams, eta: f64, rng: &mut Rng) {
        self.alpha_dir =
            (self.alpha_dir + eta * (target.alpha_dir - self.alpha_dir) + 0.08 * rng.normal())
                .clamp(-1.0, 1.0);

        let log_cur = (self.sigma_jitter + 1.0).ln();
        let log_tgt = (target.sigma_jitter + 1.0).ln();
        let log_next = (log_cur + eta * (log_tgt - log_cur) + 0.20 * rng.normal())
            .clamp(0.0, (1e6_f64).ln());
        self.sigma_jitter = if log_next < 0.15 {
            0.0
        } else {
            log_next.exp() - 1.0
        };

        self.rho_upd =
            (self.rho_upd + eta * (target.rho_upd - self.rho_upd) + 0.04 * rng.normal())
                .clamp(0.0, 0.88);
        self.beta_key_mut = (self.beta_key_mut
            + eta * (target.beta_key_mut - self.beta_key_mut)
            + 0.06 * rng.normal())
        .clamp(0.0, 1.0);
        self.rho_del =
            (self.rho_del + eta * (target.rho_del - self.rho_del) + 0.03 * rng.normal())
                .clamp(0.0, 0.52);
        self.tau_tail =
            (self.tau_tail + eta * (target.tau_tail - self.tau_tail) + 0.015 * rng.normal())
                .clamp(0.0, 0.20);

        let lk_cur = self.kappa_varlen.ln();
        let lk_tgt = target.kappa_varlen.ln();
        let lk_next =
            (lk_cur + eta * (lk_tgt - lk_cur) + 0.15 * rng.normal()).clamp(0.0, 64.0_f64.ln());
        self.kappa_varlen = if lk_next < 0.12 { 1.0 } else { lk_next.exp() };

        self.pi_pfx =
            (self.pi_pfx + eta * (target.pi_pfx - self.pi_pfx) + 0.06 * rng.normal())
                .clamp(0.0, 1.0);
        self.delta_dup =
            (self.delta_dup + eta * (target.delta_dup - self.delta_dup) + 0.04 * rng.normal())
                .clamp(0.0, 0.50);
    }
}

/// Generate a continuous 11D drifting Rheostat training trajectory and return its seed params
/// (used by Iter 2 adaptive hard-regime replay without any discrete templates).
pub fn generate_training_trajectory_with_params(
    seed: u64,
    total_ops: usize,
    override_init: Option<RheostatParams>,
) -> (Trajectory, RheostatParams) {
    let mut rng = Rng::seed(seed);
    let init = override_init.unwrap_or_else(|| RheostatParams::sample_continuous(&mut rng));
    let mut cur = init;
    let mut target = RheostatParams::sample_continuous(&mut rng);
    target.k_frontiers = cur.k_frontiers;
    target.s_zipf = cur.s_zipf;

    let base_tuple_bytes: u16 = match rng.range_usize(4) {
        0 => 16,
        1 => 20,
        2 => 24,
        _ => 32,
    };
    let rows_per_heap_blk: u32 = match rng.range_usize(3) {
        0 => 64,
        1 => 96,
        _ => 128,
    };
    let ckpt_op_interval = (total_ops / 3).max(2000);
    let dedup_enabled = rng.next_f64() < 0.80;

    let regime_shift_at = if rng.next_f64() < 0.25 {
        Some(total_ops / 3 + rng.range_usize(total_ops / 3))
    } else {
        None
    };

    let traj = build_trajectory_from_schedule(
        format!("train_{seed}"),
        &mut rng,
        total_ops,
        base_tuple_bytes,
        rows_per_heap_blk,
        ckpt_op_interval,
        cur.k_frontiers,
        cur.s_zipf,
        cur.pi_pfx,
        dedup_enabled,
        |step, r| {
            if Some(step) == regime_shift_at {
                cur = RheostatParams::sample_continuous(r);
                target = RheostatParams::sample_continuous(r);
            } else if step > 0 && (step % 500) == 0 {
                cur.ou_step(&target, 0.22, r);
            }
            cur
        },
    );
    (traj, init)
}

pub fn generate_training_trajectory(seed: u64, total_ops: usize) -> Trajectory {
    generate_training_trajectory_with_params(seed, total_ops, None).0
}

#[inline]
fn sample_tuple_bytes(base: u16, p: &RheostatParams, force_giant: Option<bool>, rng: &mut Rng) -> u16 {
    if p.kappa_varlen <= 1.05 {
        return base;
    }
    let max_b = ((base as f64) * p.kappa_varlen).round().clamp(base as f64, 1120.0) as u16;
    let is_giant = force_giant.unwrap_or_else(|| rng.next_f64() < 0.24);
    if is_giant {
        let lo = (max_b / 2).max(base);
        let span = (max_b - lo).max(1) as usize;
        let b = lo + (rng.range_usize(span) as u16);
        (b + 7) & !7
    } else if rng.next_f64() < 0.72 {
        // Short mode near base
        let extra = (rng.range_usize(24) as u16) & !7;
        (base + extra).min(max_b)
    } else {
        // Medium log-normal bridge
        let mid = rng.log_uniform(base as f64, (max_b as f64).max(base as f64 + 1.0)) as u16;
        ((mid + 7) & !7).clamp(base, max_b)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_trajectory_from_schedule<F>(
    name: String,
    rng: &mut Rng,
    total_ops: usize,
    base_tuple_bytes: u16,
    rows_per_heap_blk: u32,
    ckpt_op_interval: usize,
    k_frontiers: usize,
    s_zipf: f64,
    prefix_trunc_depth: f64,
    dedup_enabled: bool,
    mut schedule: F,
) -> Trajectory
where
    F: FnMut(usize, &mut Rng) -> RheostatParams,
{
    let k = k_frontiers.clamp(1, 4096);
    let zipf = ZipfSampler::new(k, s_zipf);

    let band_width: u64 = (u64::MAX / 2) / (k as u64);
    let mid_offset: u64 = band_width / 2;
    let mut cursors: Vec<u64> = vec![mid_offset; k];
    // For bimodal byte-skew regimes, each frontier has a tiny sub-cursor and a giant sub-cursor.
    let mut giant_cursors: Vec<u64> = vec![mid_offset; k];

    // Pre-generate 64 duplicate-key cluster anchors for Posting List density `delta_dup`.
    let mut dup_clusters: Vec<(u64, u16, u16)> = Vec::with_capacity(64);
    let init_params = schedule(0, rng);
    for d in 0..64 {
        let f = d % k;
        let base = (f as u64).wrapping_mul(band_width);
        let key = base.wrapping_add(rng.next_u64() % band_width.max(1));
        let bytes = sample_tuple_bytes(base_tuple_bytes, &init_params, None, rng).min(384);
        dup_clusters.push((key, f as u16, bytes));
    }

    let mut ops = Vec::with_capacity(total_ops + total_ops / 40);
    let mut live_ring: VecDeque<(u32, u64, usize, u16, bool)> = VecDeque::with_capacity(total_ops / 2);
    let mut live_pool: Vec<(u32, u64, usize, u16)> = Vec::with_capacity(total_ops);
    let mut next_row_id: u32 = 1;

    let seed_rows = if init_params.rho_del >= 0.20 {
        48.min(total_ops / 10)
    } else {
        600.min(total_ops / 10)
    };
    for _ in 0..seed_rows {
        let f = zipf.sample(rng);
        let (key, tbytes) = sample_key_and_bytes(
            f,
            band_width,
            &mut cursors[f],
            &mut giant_cursors[f],
            base_tuple_bytes,
            &init_params,
            rng,
        );
        let rid = next_row_id;
        next_row_id += 1;
        let is_straggler = rng.next_f64() < init_params.tau_tail;
        live_ring.push_back((rid, key, f, tbytes, is_straggler));
        live_pool.push((rid, key, f, tbytes));
        ops.push(SimOp::Insert {
            key,
            row_id: rid,
            tuple_bytes: tbytes,
            prefix_group: (f & 0xFFFF) as u16,
            index_unchanged: false,
        });
    }

    let mut cur_params = init_params;
    for step in 0..total_ops {
        if (step % 100) == 0 {
            cur_params = schedule(step, rng);
        }

        if (step % 80) == 79 {
            if rng.next_f64() < cur_params.queue_scan_prob {
                ops.push(SimOp::QueueHeadScan { target_live: 64 });
            } else if !live_pool.is_empty() {
                let idx = rng.range_usize(live_pool.len());
                ops.push(SimOp::RangeScan {
                    start_key: live_pool[idx].1,
                    target_live: 64,
                });
            }
        }

        let u = rng.next_f64();
        let upd_cut = cur_params.rho_upd;
        let del_cut = (upd_cut + cur_params.rho_del).min(0.95);

        if u < upd_cut && !live_pool.is_empty() {
            let pool_len = live_pool.len();
            let idx = if rng.next_f64() < 0.80 && pool_len > 128 {
                pool_len - 1 - rng.range_usize(pool_len.min(1024))
            } else {
                rng.range_usize(pool_len)
            };
            let (old_rid, old_key, old_f, old_bytes) = live_pool.swap_remove(idx);
            let key_mut = rng.next_f64() < cur_params.beta_key_mut;
            let (new_key, new_bytes) = if key_mut {
                // In varlen mode, key-mutating updates can flip tiny <-> giant!
                let flip_giant = if cur_params.kappa_varlen > 2.0 {
                    Some(old_bytes < base_tuple_bytes * 4)
                } else {
                    None
                };
                let nb = sample_tuple_bytes(base_tuple_bytes, &cur_params, flip_giant, rng);
                let nk = if rng.next_f64() < 0.50 {
                    let delta = (rng.normal() * 80.0 * 16.0).round() as i64;
                    let base = (old_f as u64).wrapping_mul(band_width);
                    let rel = old_key.saturating_sub(base);
                    let next_rel = if delta >= 0 {
                        rel.saturating_add(delta as u64).min(band_width - 1)
                    } else {
                        rel.saturating_sub(delta.unsigned_abs())
                    };
                    base.wrapping_add(next_rel)
                } else {
                    advance_frontier_key(old_f, band_width, &mut cursors[old_f], &cur_params, rng)
                };
                (nk, nb)
            } else {
                (old_key, old_bytes)
            };

            let new_rid = next_row_id;
            next_row_id += 1;
            let is_straggler = rng.next_f64() < cur_params.tau_tail;
            live_ring.push_back((new_rid, new_key, old_f, new_bytes, is_straggler));
            live_pool.push((new_rid, new_key, old_f, new_bytes));
            ops.push(SimOp::Delete { row_id: old_rid });
            ops.push(SimOp::Insert {
                key: new_key,
                row_id: new_rid,
                tuple_bytes: new_bytes,
                prefix_group: (old_f & 0xFFFF) as u16,
                index_unchanged: !key_mut,
            });
        } else if u < del_cut && live_ring.len() > 16 {
            let mut deleted = false;
            if cur_params.rho_del >= 0.38 && rng.next_f64() < 0.45 && live_ring.len() > 32 {
                let idx = live_ring.len() - 1 - rng.range_usize(live_ring.len().min(64));
                if !live_ring[idx].4 {
                    let (rid, _, _, _, _) = live_ring.remove(idx).unwrap();
                    ops.push(SimOp::Delete { row_id: rid });
                    deleted = true;
                }
            }
            if !deleted {
                for _ in 0..8 {
                    if let Some((rid, key, f, tb, straggler)) = live_ring.pop_front() {
                        if straggler {
                            live_ring.push_back((rid, key, f, tb, true));
                        } else {
                            ops.push(SimOp::Delete { row_id: rid });
                            deleted = true;
                            break;
                        }
                    }
                }
            }
            if !deleted && !live_pool.is_empty() {
                let idx = rng.range_usize(live_pool.len());
                let (rid, _, _, _) = live_pool.swap_remove(idx);
                ops.push(SimOp::Delete { row_id: rid });
            }
        } else {
            // Fresh INSERT: either duplicate-key Posting List cluster (`delta_dup`) or frontier insert.
            let (f, key, tbytes) = if cur_params.delta_dup > 0.0
                && rng.next_f64() < cur_params.delta_dup
            {
                let (dk, df, db) = dup_clusters[rng.range_usize(dup_clusters.len())];
                (df as usize, dk, db)
            } else {
                let f = zipf.sample(rng);
                let (k_val, tb) = sample_key_and_bytes(
                    f,
                    band_width,
                    &mut cursors[f],
                    &mut giant_cursors[f],
                    base_tuple_bytes,
                    &cur_params,
                    rng,
                );
                (f, k_val, tb)
            };
            let rid = next_row_id;
            next_row_id += 1;
            let is_straggler = rng.next_f64() < cur_params.tau_tail;
            live_ring.push_back((rid, key, f, tbytes, is_straggler));
            live_pool.push((rid, key, f, tbytes));
            ops.push(SimOp::Insert {
                key,
                row_id: rid,
                tuple_bytes: tbytes,
                prefix_group: (f & 0xFFFF) as u16,
                index_unchanged: false,
            });
        }
    }

    Trajectory {
        name,
        rows_per_heap_blk,
        ckpt_op_interval,
        prefix_trunc_depth,
        dedup_enabled,
        max_row_id: next_row_id,
        ops,
    }
}

#[inline]
fn sample_key_and_bytes(
    frontier: usize,
    band_width: u64,
    cursor: &mut u64,
    giant_cursor: &mut u64,
    base_tuple_bytes: u16,
    p: &RheostatParams,
    rng: &mut Rng,
) -> (u64, u16) {
    // Spatial bimodal skew: when active, place tiny keys in one sub-half of the frontier band
    // and giant keys in the opposite sub-half (mirrored by frontier parity).
    if p.bimodal_skew_prob > 0.0 && p.kappa_varlen > 4.0 && rng.next_f64() < p.bimodal_skew_prob {
        let base = (frontier as u64).wrapping_mul(band_width);
        let half = band_width / 2;
        let is_giant = rng.next_f64() >= 0.84;
        let even = (frontier & 1) == 0;
        let tbytes = sample_tuple_bytes(base_tuple_bytes, p, Some(is_giant), rng);
        if !is_giant {
            let sub_base = if even { base } else { base.wrapping_add(half) };
            *cursor = if even {
                cursor.saturating_add(16).min(half.saturating_sub(1024))
            } else {
                cursor.saturating_sub(16).max(1024)
            };
            let off = (*cursor) % half.max(1);
            (sub_base.wrapping_add(off), tbytes)
        } else {
            let sub_base = if even { base.wrapping_add(half) } else { base };
            *giant_cursor = giant_cursor.saturating_add(16).min(half.saturating_sub(1024));
            let off = (*giant_cursor) % half.max(1);
            (sub_base.wrapping_add(off), tbytes)
        }
    } else {
        let key = advance_frontier_key(frontier, band_width, cursor, p, rng);
        let tbytes = sample_tuple_bytes(base_tuple_bytes, p, None, rng);
        (key, tbytes)
    }
}

#[inline]
fn advance_frontier_key(
    frontier: usize,
    band_width: u64,
    cursor: &mut u64,
    p: &RheostatParams,
    rng: &mut Rng,
) -> u64 {
    let base = (frontier as u64).wrapping_mul(band_width);
    if p.sigma_jitter >= 1e5 {
        let off = rng.next_u64() % band_width.max(1);
        return base.wrapping_add(off);
    }
    let step: u64 = 16;
    let p_fwd = 0.5 * (p.alpha_dir + 1.0);
    if rng.next_f64() < p_fwd {
        *cursor = cursor.saturating_add(step).min(band_width - 1024);
    } else {
        *cursor = cursor.saturating_sub(step).max(1024);
    }
    let jitter = if p.sigma_jitter <= 1e-6 {
        0i64
    } else {
        (rng.normal() * p.sigma_jitter * (step as f64)).round() as i64
    };
    let off = if jitter >= 0 {
        cursor.saturating_add(jitter as u64).min(band_width - 1)
    } else {
        cursor.saturating_sub(jitter.unsigned_abs())
    };
    base.wrapping_add(off)
}

/// Strictly isolated 11D continuous holdout evaluation suite (disjoint seeds >= 9_500_000)
/// for measuring Mean / CVaR_25% / Worst10% across Iter 1 / Iter 2 / Iter 3.
pub fn build_continuous_holdout_suite(seed_base: u64, count: usize, ops: usize) -> Vec<Trajectory> {
    (0..count)
        .map(|i| generate_training_trajectory(seed_base + i as u64, ops))
        .collect()
}
