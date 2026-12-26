//! Iter 2 trainer (`abi2-qat-lmcma-cvar-v2`):
//!   Stage 2A: Counterfactual 1-step lookahead dataset harvesting on 11D continuous Rheostat
//!             + Straight-Through Estimator Quantization-Aware Training (STE-QAT) Adam warm-start.
//!   Stage 2B: Rank-16 Limited-Memory CMA-ES (`LM-CMA-ES`) capturing off-diagonal cross-head
//!             weight coupling + `Mean + 0.35 * CVaR_25%` tail-regret objective
//!             + adaptive hard-regime continuous resampling (zero discrete templates).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::abi::*;
use crate::cmaes::{
    DistStats, GenLog, IterTrainResult, eval_weights_stats_parallel, precompute_baselines,
};
use crate::policy::{HeuristicPlusPolicy, LearnedPolicy};
use crate::rheostat::{RheostatParams, generate_training_trajectory_with_params};
use crate::rng::Rng;
use crate::simulator::{
    CounterfactualSample, SimMetrics, Trajectory, harvest_counterfactuals, run_simulation,
};

const LM_RANK: usize = 16;

#[derive(Clone, Debug)]
pub struct Iter2Config {
    pub cf_trajs: usize,
    pub cf_ops: usize,
    pub qat_epochs: usize,
    pub qat_lr: f64,
    pub generations: usize,
    pub pop_size: usize,
    pub batch_trajs: usize,
    pub traj_ops: usize,
    pub init_sigma: f64,
    pub l2_reg: f64,
    pub seed: u64,
    pub threads: usize,
    pub tag: String,
}

impl Default for Iter2Config {
    fn default() -> Self {
        Self {
            cf_trajs: 72,
            cf_ops: 14_000,
            qat_epochs: 140,
            qat_lr: 0.008,
            generations: 340,
            pop_size: 36,
            batch_trajs: 20,
            traj_ops: 14_000,
            init_sigma: 0.085,
            l2_reg: 1.5e-4,
            seed: 20261292,
            threads: 6,
            tag: "abi2-qat-lmcma-cvar-v2".to_string(),
        }
    }
}

/// Stage 2A: Harvest offline counterfactual 1-step lookahead samples on continuous 11D Rheostat
/// trajectories and warm-start the 16->24->16->2 Q8.7 network via STE-QAT + Adam.
fn run_ste_qat_warmstart(
    cfg: &Iter2Config,
    seed_weights: &NetworkWeights,
    rng: &mut Rng,
) -> Vec<f64> {
    let t0 = Instant::now();
    let threads = cfg.threads.clamp(1, 6);

    // Harvest counterfactual samples in parallel across diverse 11D continuous Rheostat trajectories.
    let next_t = AtomicUsize::new(0);
    let mut all_samples: Vec<CounterfactualSample> = Vec::with_capacity(20_000);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(s.spawn(|| {
                let mut local = Vec::with_capacity(4096);
                let learned_p = LearnedPolicy {
                    weights: seed_weights,
                };
                loop {
                    let i = next_t.fetch_add(1, Ordering::Relaxed);
                    if i >= cfg.cf_trajs {
                        break;
                    }
                    let (traj, _) = generate_training_trajectory_with_params(
                        200_000 + i as u64,
                        cfg.cf_ops,
                        None,
                    );
                    // Mix exploratory rollouts between Iter 1 learned and HeuristicPlus so all
                    // page states (dense, sparse, dead, bimodal) are covered.
                    if (i & 1) == 0 {
                        harvest_counterfactuals(&traj, &learned_p, &mut local);
                    } else {
                        harvest_counterfactuals(&traj, &HeuristicPlusPolicy, &mut local);
                    }
                }
                local
            }));
        }
        for h in handles {
            all_samples.extend(h.join().unwrap());
        }
    });

    // Cap to 18,000 shuffled samples for crisp fast STE-QAT training.
    for i in (1..all_samples.len()).rev() {
        let j = rng.range_usize(i + 1);
        all_samples.swap(i, j);
    }
    if all_samples.len() > 18_000 {
        all_samples.truncate(18_000);
    }
    let n_samples = all_samples.len().max(1);

    // Unpack flat continuous latent weights (initialized from clean Xavier + small Iter 1 blend).
    let mut g = seed_weights.to_genome();
    // Inject tiny jitter so all hidden units participate in STE-QAT gradients.
    for v in &mut g {
        *v += rng.normal() * 0.015;
    }

    let mut m_adam = vec![0.0f64; GENOME_DIM];
    let mut v_adam = vec![0.0f64; GENOME_DIM];
    let mut grad = vec![0.0f64; GENOME_DIM];
    let mut w_q = vec![0.0f64; GENOME_DIM];

    let batch_size = 128usize;
    let mut step_num: i32 = 0;
    let mut last_loss = 0.0;

    // Layout offsets inside flat genome
    let off_w1 = 0usize;
    let off_b1 = H1_DIM * IN_DIM;
    let off_w2 = off_b1 + H1_DIM;
    let off_b2 = off_w2 + H2_DIM * H1_DIM;
    let off_w3 = off_b2 + H2_DIM;
    let off_b3 = off_w3 + OUT_DIM * H2_DIM;

    for epoch in 0..cfg.qat_epochs {
        // Shuffle mini-batch order
        for i in (1..all_samples.len()).rev() {
            let j = rng.range_usize(i + 1);
            all_samples.swap(i, j);
        }
        let lr = cfg.qat_lr * (0.5 * (1.0 + (std::f64::consts::PI * (epoch as f64) / (cfg.qat_epochs as f64)).cos())).max(0.08);
        let mut epoch_loss = 0.0;

        for chunk in all_samples.chunks(batch_size) {
            step_num += 1;
            // Straight-Through Estimator quantization: forward uses exact Q8.7 grid!
            for i in 0..GENOME_DIM {
                w_q[i] = ((g[i] * 128.0).round().clamp(-4096.0, 4096.0)) / 128.0;
            }
            grad.fill(0.0);

            let inv_bs = 1.0 / (chunk.len() as f64);
            for sample in chunk {
                let mut x = [0.0f64; IN_DIM];
                for i in 0..IN_DIM {
                    x[i] = (sample.feat[i] as f64) / 128.0;
                }

                // Forward Layer 1 (clamped ReLU in [0, 16.0] matching Q8.7 ACT_CAP)
                let mut z1 = [0.0f64; H1_DIM];
                let mut h1 = [0.0f64; H1_DIM];
                for j in 0..H1_DIM {
                    let mut acc = w_q[off_b1 + j];
                    let row_off = off_w1 + j * IN_DIM;
                    for i in 0..IN_DIM {
                        acc += w_q[row_off + i] * x[i];
                    }
                    z1[j] = acc;
                    h1[j] = acc.clamp(0.0, 16.0);
                }

                // Forward Layer 2
                let mut z2 = [0.0f64; H2_DIM];
                let mut h2 = [0.0f64; H2_DIM];
                for j in 0..H2_DIM {
                    let mut acc = w_q[off_b2 + j];
                    let row_off = off_w2 + j * H1_DIM;
                    for i in 0..H1_DIM {
                        acc += w_q[row_off + i] * h1[i];
                    }
                    z2[j] = acc;
                    h2[j] = acc.clamp(0.0, 16.0);
                }

                // Forward Layer 3
                let mut o0 = w_q[off_b3];
                let mut o1 = w_q[off_b3 + 1];
                for i in 0..H2_DIM {
                    o0 += w_q[off_w3 + i] * h2[i];
                    o1 += w_q[off_w3 + H2_DIM + i] * h2[i];
                }

                // Smooth Huber loss on (out0, out1) weighted by sample importance
                let e0 = o0 - sample.target_out0;
                let e1 = o1 - sample.target_out1;
                let huber = |e: f64| -> (f64, f64) {
                    let delta = 0.5;
                    let ae = e.abs();
                    if ae <= delta {
                        (0.5 * e * e, e)
                    } else {
                        (delta * (ae - 0.5 * delta), delta * e.signum())
                    }
                };
                let (l0, d0) = huber(e0);
                let (l1, d1) = huber(e1);
                epoch_loss += sample.weight * (l0 + 1.2 * l1);

                let g_o0 = sample.weight * d0 * inv_bs;
                let g_o1 = sample.weight * 1.2 * d1 * inv_bs;

                // Backward Layer 3 (STE passes gradient directly to latent `g`)
                grad[off_b3] += g_o0;
                grad[off_b3 + 1] += g_o1;
                let mut d_h2 = [0.0f64; H2_DIM];
                for i in 0..H2_DIM {
                    grad[off_w3 + i] += g_o0 * h2[i];
                    grad[off_w3 + H2_DIM + i] += g_o1 * h2[i];
                    d_h2[i] = g_o0 * w_q[off_w3 + i] + g_o1 * w_q[off_w3 + H2_DIM + i];
                }

                // Backward Layer 2
                let mut d_h1 = [0.0f64; H1_DIM];
                for j in 0..H2_DIM {
                    if z2[j] > 0.0 && z2[j] < 16.0 {
                        let dz = d_h2[j];
                        grad[off_b2 + j] += dz;
                        let row_off = off_w2 + j * H1_DIM;
                        for i in 0..H1_DIM {
                            grad[row_off + i] += dz * h1[i];
                            d_h1[i] += dz * w_q[row_off + i];
                        }
                    }
                }

                // Backward Layer 1
                for j in 0..H1_DIM {
                    if z1[j] > 0.0 && z1[j] < 16.0 {
                        let dz = d_h1[j];
                        grad[off_b1 + j] += dz;
                        let row_off = off_w1 + j * IN_DIM;
                        for i in 0..IN_DIM {
                            grad[row_off + i] += dz * x[i];
                        }
                    }
                }
            }

            // Adam update with mild L2 weight decay
            let b1: f64 = 0.9;
            let b2: f64 = 0.999;
            let eps: f64 = 1e-8;
            let corr1 = 1.0 - b1.powi(step_num);
            let corr2 = 1.0 - b2.powi(step_num);
            for i in 0..GENOME_DIM {
                let gi = grad[i] + 3e-4 * g[i];
                m_adam[i] = b1 * m_adam[i] + (1.0 - b1) * gi;
                v_adam[i] = b2 * v_adam[i] + (1.0 - b2) * gi * gi;
                let mh = m_adam[i] / corr1;
                let vh = v_adam[i] / corr2;
                g[i] = (g[i] - lr * mh / (vh.sqrt() + eps)).clamp(-12.0, 12.0);
            }
        }
        last_loss = epoch_loss / (n_samples as f64);
    }

    println!(
        "[iter2:ste-qat] harvested {} counterfactual snapshots, {} epochs -> final Huber loss={:.4} in {:.1}s",
        all_samples.len(),
        cfg.qat_epochs,
        last_loss,
        t0.elapsed().as_secs_f64()
    );
    g
}

fn eval_batch_cvar(
    genome: &[f64],
    trajs: &[Trajectory],
    base_metrics: &[SimMetrics],
    l2_reg: f64,
    tag: &str,
) -> (f64, Vec<f64>) {
    let weights = NetworkWeights::from_genome(genome, tag);
    let policy = LearnedPolicy { weights: &weights };
    let mut costs = Vec::with_capacity(trajs.len());
    for (traj, base) in trajs.iter().zip(base_metrics.iter()) {
        costs.push(run_simulation(traj, &policy).normalized_cost(base));
    }
    let stats = DistStats::from_costs(&costs);
    let l2 = genome.iter().map(|&x| x * x).sum::<f64>() / (genome.len() as f64);
    (stats.cvar_objective() + l2_reg * l2, costs)
}

/// Stage 2A + 2B: STE-QAT Warm-Start -> Rank-16 `LM-CMA-ES` + `Mean + 0.35 * CVaR_25%`
/// + Adaptive Hard-Regime Continuous Replay.
pub fn train_iter2_qat_lmcma_cvar(
    cfg: &Iter2Config,
    iter1_weights: &NetworkWeights,
    val_trajs: &[Trajectory],
    val_bases: &[SimMetrics],
) -> IterTrainResult {
    let t_start = Instant::now();
    let threads = cfg.threads.clamp(1, 6);
    let mut rng = Rng::seed(cfg.seed);

    let qat_genome = run_ste_qat_warmstart(cfg, iter1_weights, &mut rng);
    let qat_w = NetworkWeights::from_genome(&qat_genome, &cfg.tag);
    let qat_val_stats = eval_weights_stats_parallel(&qat_w, val_trajs, val_bases, threads);
    let iter1_val_stats = eval_weights_stats_parallel(iter1_weights, val_trajs, val_bases, threads);
    println!(
        "[iter2:post-qat] iter1 obj={:.4} (mean={:.4} cvar25={:.4}) | qat_warm obj={:.4} (mean={:.4} cvar25={:.4})",
        iter1_val_stats.cvar_objective(),
        iter1_val_stats.mean,
        iter1_val_stats.cvar25,
        qat_val_stats.cvar_objective(),
        qat_val_stats.mean,
        qat_val_stats.cvar25
    );

    // Start LM-CMA-ES from the better of (QAT warm-start, 50/50 blend with Iter 1) so
    // end-to-end evolution always starts strictly inside a strong basin.
    let mut mean = if qat_val_stats.cvar_objective() <= iter1_val_stats.cvar_objective() + 0.03 {
        qat_genome.clone()
    } else {
        let g1 = iter1_weights.to_genome();
        qat_genome
            .iter()
            .zip(g1.iter())
            .map(|(&a, &b)| 0.65 * a + 0.35 * b)
            .collect()
    };

    let n = GENOME_DIM;
    let nf = n as f64;
    let lambda = (cfg.pop_size / 2).max(4) * 2;
    let mu = lambda / 2;

    let mut weights_raw = Vec::with_capacity(mu);
    for i in 0..mu {
        weights_raw.push(((mu as f64) + 0.5).ln() - ((i + 1) as f64).ln());
    }
    let w_sum: f64 = weights_raw.iter().sum();
    let weights: Vec<f64> = weights_raw.iter().map(|&w| w / w_sum).collect();
    let mu_eff: f64 = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();

    let c_sigma = (mu_eff + 2.0) / (nf + mu_eff + 3.0);
    let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let c_c = 4.0 / (nf + 4.0);
    let c_1_diag = (2.0 / (mu_eff * (nf + 2.0_f64.sqrt()).powi(2)) * (nf + 2.0) / 3.0).min(0.25);
    let c_mu_diag = ((1.0 - 1.0 / mu_eff)
        * ((2.0 * mu_eff - 1.0) / ((nf + 2.0).powi(2) + mu_eff)).min(1.0)
        * (nf + 2.0)
        / 3.0)
        .min(0.5);
    let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

    // Rank-16 LM-CMA-ES state: diagonal std `diag_d` + circular buffer of `LM_RANK` principal
    // evolution path vectors capturing off-diagonal cross-head correlations!
    let mut diag_d = vec![1.0f64; n];
    let mut p_sigma = vec![0.0f64; n];
    let mut p_c = vec![0.0f64; n];
    let mut lm_dirs: Vec<Vec<f64>> = Vec::with_capacity(LM_RANK);
    let lm_alpha = 0.28f64; // low-rank directional coupling weight
    let mut sigma = cfg.init_sigma;

    // Adaptive hard-regime replay buffer (stores continuous 11D RheostatParams where regret > 0).
    let mut hard_pool: Vec<(f64, RheostatParams)> = Vec::with_capacity(64);

    let init_w = NetworkWeights::from_genome(&mean, &cfg.tag);
    let initial_val_stats = eval_weights_stats_parallel(&init_w, val_trajs, val_bases, threads);
    let mut best_val_stats = if iter1_val_stats.cvar_objective() < initial_val_stats.cvar_objective()
    {
        iter1_val_stats
    } else {
        initial_val_stats
    };
    let mut best_genome = if iter1_val_stats.cvar_objective() < initial_val_stats.cvar_objective() {
        iter1_weights.to_genome()
    } else {
        mean.clone()
    };
    if qat_val_stats.cvar_objective() < best_val_stats.cvar_objective() {
        best_val_stats = qat_val_stats;
        best_genome = qat_genome;
    }

    let mut history = Vec::with_capacity(cfg.generations);

    for gen_idx in 0..cfg.generations {
        // 70% fresh continuous 11D Rheostat + 30% adaptive perturbations around high-regret regimes.
        let n_hard = if hard_pool.len() >= 4 {
            (cfg.batch_trajs * 3) / 10
        } else {
            0
        };
        let mut batch_trajs = Vec::with_capacity(cfg.batch_trajs);
        let mut batch_params = Vec::with_capacity(cfg.batch_trajs);

        for b in 0..cfg.batch_trajs {
            let override_p = if b < n_hard {
                let pick = rng.range_usize(hard_pool.len());
                Some(hard_pool[pick].1.mutate_hard(&mut rng))
            } else {
                None
            };
            let (traj, p) = generate_training_trajectory_with_params(
                300_000 + (gen_idx as u64) * 100 + (b as u64),
                cfg.traj_ops,
                override_p,
            );
            batch_trajs.push(traj);
            batch_params.push(p);
        }
        let batch_bases = precompute_baselines(&batch_trajs, threads);

        // Mirrored Rank-16 LM-CMA-ES sampling: y = (1 - a) * (diag_d * z) + sum_k c_k * v_k * eps_k
        let half = lambda / 2;
        let mut zs: Vec<Vec<f64>> = Vec::with_capacity(lambda);
        let mut ys: Vec<Vec<f64>> = Vec::with_capacity(lambda);
        let mut xs: Vec<Vec<f64>> = Vec::with_capacity(lambda);

        let m_active = lm_dirs.len();
        let diag_scale = if m_active > 0 {
            (1.0 - lm_alpha).sqrt()
        } else {
            1.0
        };
        let lr_scale = if m_active > 0 {
            (lm_alpha / (m_active as f64)).sqrt()
        } else {
            0.0
        };

        for _ in 0..half {
            let mut z_pos = vec![0.0f64; n];
            let mut z_neg = vec![0.0f64; n];
            let mut y_pos = vec![0.0f64; n];
            let mut y_neg = vec![0.0f64; n];
            let mut x_pos = vec![0.0f64; n];
            let mut x_neg = vec![0.0f64; n];

            let mut coeffs = [0.0f64; LM_RANK];
            for c in coeffs.iter_mut().take(m_active) {
                *c = rng.normal() * lr_scale;
            }

            for d in 0..n {
                let z = rng.normal();
                let mut y = diag_scale * diag_d[d] * z;
                for (k, dir) in lm_dirs.iter().enumerate() {
                    y += coeffs[k] * dir[d];
                }
                z_pos[d] = z;
                z_neg[d] = -z;
                y_pos[d] = y;
                y_neg[d] = -y;
                x_pos[d] = (mean[d] + sigma * y).clamp(-16.0, 16.0);
                x_neg[d] = (mean[d] - sigma * y).clamp(-16.0, 16.0);
            }
            zs.push(z_pos);
            zs.push(z_neg);
            ys.push(y_pos);
            ys.push(y_neg);
            xs.push(x_pos);
            xs.push(x_neg);
        }

        let next_cand = AtomicUsize::new(0);
        let mut fitness = vec![0.0f64; lambda];
        let mut per_cand_costs: Vec<Vec<f64>> = vec![Vec::new(); lambda];
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                handles.push(s.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let k = next_cand.fetch_add(1, Ordering::Relaxed);
                        if k >= lambda {
                            break;
                        }
                        let (f, cs) =
                            eval_batch_cvar(&xs[k], &batch_trajs, &batch_bases, cfg.l2_reg, &cfg.tag);
                        local.push((k, f, cs));
                    }
                    local
                }));
            }
            for h in handles {
                for (k, f, cs) in h.join().unwrap() {
                    fitness[k] = f;
                    per_cand_costs[k] = cs;
                }
            }
        });

        let mut order: Vec<usize> = (0..lambda).collect();
        order.sort_by(|&a, &b| fitness[a].total_cmp(&fitness[b]));

        let batch_best = fitness[order[0]];
        let batch_median = fitness[order[lambda / 2]];

        // Harvest worst-regret trajectories of the batch elite into the adaptive hard replay pool.
        for (b, &c) in per_cand_costs[order[0]].iter().enumerate() {
            if c > 1.005 {
                hard_pool.push((c, batch_params[b]));
            }
        }
        if hard_pool.len() > 48 {
            hard_pool.sort_by(|a, b| b.0.total_cmp(&a.0));
            hard_pool.truncate(48);
        }

        // Recombine top-mu parents in full correlated `y`-space.
        let mut z_w = vec![0.0f64; n];
        let mut y_w = vec![0.0f64; n];
        for (rank, &idx) in order.iter().take(mu).enumerate() {
            let w = weights[rank];
            for d in 0..n {
                z_w[d] += w * zs[idx][d];
                y_w[d] += w * ys[idx][d];
            }
        }
        for d in 0..n {
            mean[d] = (mean[d] + sigma * y_w[d]).clamp(-16.0, 16.0);
        }

        // CSA step-size path
        let coeff_s = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut ps_norm_sq = 0.0;
        for d in 0..n {
            // Normalize y_w back into isotropic coordinates using diag_d
            let iso = y_w[d] / diag_d[d].max(0.05);
            p_sigma[d] = (1.0 - c_sigma) * p_sigma[d] + coeff_s * iso;
            ps_norm_sq += p_sigma[d] * p_sigma[d];
        }
        let ps_norm = ps_norm_sq.sqrt();

        let h_sig = if (ps_norm
            / (1.0 - (1.0 - c_sigma).powi(2 * (gen_idx as i32 + 1))).sqrt())
            < (1.4 + 2.0 / (nf + 1.0)) * chi_n
        {
            1.0
        } else {
            0.0
        };
        let coeff_c = (c_c * (2.0 - c_c) * mu_eff).sqrt();
        for d in 0..n {
            p_c[d] = (1.0 - c_c) * p_c[d] + h_sig * coeff_c * y_w[d];
        }

        // Push updated anisotropic evolution direction `p_c` into Rank-16 low-rank memory every 4 gens.
        if (gen_idx + 1) % 4 == 0 {
            let norm_pc = p_c.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm_pc > 1e-8 {
                let scale = (nf.sqrt()) / norm_pc;
                let dir: Vec<f64> = p_c.iter().map(|&v| v * scale).collect();
                if lm_dirs.len() < LM_RANK {
                    lm_dirs.push(dir);
                } else {
                    let slot = ((gen_idx / 4) % LM_RANK) as usize;
                    lm_dirs[slot] = dir;
                }
            }
        }

        // Update diagonal covariance scale
        let delta_h = (1.0 - h_sig) * c_c * (2.0 - c_c);
        for d in 0..n {
            let mut rank_mu = 0.0;
            for (rank, &idx) in order.iter().take(mu).enumerate() {
                let yd = ys[idx][d];
                rank_mu += weights[rank] * yd * yd;
            }
            let c_old = diag_d[d] * diag_d[d];
            let c_new = (1.0 - c_1_diag - c_mu_diag) * c_old
                + c_1_diag * (p_c[d] * p_c[d] + delta_h * c_old)
                + c_mu_diag * rank_mu;
            diag_d[d] = c_new.sqrt().clamp(0.05, 4.0);
        }

        sigma = (sigma * ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp()).clamp(0.006, 0.45);

        let mut log = GenLog {
            generation: gen_idx + 1,
            batch_best,
            batch_median,
            val_mean: None,
            val_cvar25: None,
            val_worst10: None,
            sigma,
            elapsed_secs: t_start.elapsed().as_secs_f64(),
        };

        if (gen_idx + 1) % 20 == 0 || gen_idx + 1 == cfg.generations {
            let wm = NetworkWeights::from_genome(&mean, &cfg.tag);
            let wl = NetworkWeights::from_genome(&xs[order[0]], &cfg.tag);
            let sm = eval_weights_stats_parallel(&wm, val_trajs, val_bases, threads);
            let sl = eval_weights_stats_parallel(&wl, val_trajs, val_bases, threads);
            let (cur_s, cand) = if sl.cvar_objective() < sm.cvar_objective() {
                (sl, &xs[order[0]])
            } else {
                (sm, &mean)
            };
            if cur_s.cvar_objective() < best_val_stats.cvar_objective() {
                best_val_stats = cur_s;
                best_genome = cand.clone();
            }
            log.val_mean = Some(cur_s.mean);
            log.val_cvar25 = Some(cur_s.cvar25);
            log.val_worst10 = Some(cur_s.worst10);
            println!(
                "[iter2:lmcma+cvar] gen {:3}/{} | val obj={:.4} (mean={:.4} cvar25={:.4} w10={:.4}) best={:.4} | hard={} | sig={:.4} | {:.1}s",
                gen_idx + 1,
                cfg.generations,
                cur_s.cvar_objective(),
                cur_s.mean,
                cur_s.cvar25,
                cur_s.worst10,
                best_val_stats.cvar_objective(),
                hard_pool.len(),
                sigma,
                log.elapsed_secs
            );
        }
        history.push(log);
    }

    IterTrainResult {
        weights: NetworkWeights::from_genome(&best_genome, &cfg.tag),
        val_stats: best_val_stats,
        initial_val_stats,
        history,
    }
}
