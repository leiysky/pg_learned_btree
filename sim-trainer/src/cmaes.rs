//! Iter 1 trainer (`abi2-sep-cmaes-v1`): Mirrored diagonal `sep-CMA-ES` with pure Mean loss
//! on the ABI v2 + 11D continuous variable-length simulator, plus shared evaluation metrics
//! (`Mean`, `CVaR_25%`, `Worst10%`, `Max`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::abi::*;
use crate::policy::{DefaultPgPolicy, LearnedPolicy, Policy};
use crate::rheostat::generate_training_trajectory;
use crate::rng::Rng;
use crate::simulator::{SimMetrics, Trajectory, run_simulation};

#[derive(Clone, Copy, Debug, Default)]
pub struct DistStats {
    pub mean: f64,
    pub cvar25: f64,
    pub worst10: f64,
    pub max: f64,
}

impl DistStats {
    pub fn from_costs(costs: &[f64]) -> Self {
        if costs.is_empty() {
            return Self::default();
        }
        let mut sorted = costs.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let mean = sorted.iter().sum::<f64>() / (n as f64);

        let k25 = ((n as f64) * 0.25).ceil().max(1.0) as usize;
        let cvar25 = sorted[n - k25..].iter().sum::<f64>() / (k25 as f64);

        let k10 = ((n as f64) * 0.10).ceil().max(1.0) as usize;
        let worst10 = sorted[n - k10..].iter().sum::<f64>() / (k10 as f64);

        let max = sorted[n - 1];
        Self {
            mean,
            cvar25,
            worst10,
            max,
        }
    }

    #[inline]
    pub fn cvar_objective(&self) -> f64 {
        self.mean + 0.35 * self.cvar25
    }
}

#[derive(Clone, Debug)]
pub struct GenLog {
    pub generation: usize,
    pub batch_best: f64,
    pub batch_median: f64,
    pub val_mean: Option<f64>,
    pub val_cvar25: Option<f64>,
    pub val_worst10: Option<f64>,
    pub sigma: f64,
    pub elapsed_secs: f64,
}

#[derive(Clone, Debug)]
pub struct IterTrainResult {
    pub weights: NetworkWeights,
    pub val_stats: DistStats,
    pub initial_val_stats: DistStats,
    pub history: Vec<GenLog>,
}

#[derive(Clone, Debug)]
pub struct SepCmaConfig {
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

impl Default for SepCmaConfig {
    fn default() -> Self {
        Self {
            generations: 320,
            pop_size: 36,
            batch_trajs: 16,
            traj_ops: 14_000,
            init_sigma: 0.16,
            l2_reg: 1.5e-4,
            seed: 20261291,
            threads: 6,
            tag: "abi2-sep-cmaes-v1".to_string(),
        }
    }
}

/// Active symmetric warm-start genome for ABI v2 (byte-space offset + byte-yield vs newitemsz).
pub fn build_initial_genome_v2(rng: &mut Rng) -> Vec<f64> {
    let mut w1 = [[0.0f64; IN_DIM]; H1_DIM];
    let mut b1 = [0.0f64; H1_DIM];
    let mut w2 = [[0.0f64; H1_DIM]; H2_DIM];
    let mut b2 = [0.0f64; H2_DIM];
    let mut w3 = [[0.0f64; H2_DIM]; 2];
    let mut b3 = [0.0f64; 2];

    for j in 0..H1_DIM {
        for i in 0..IN_DIM {
            w1[j][i] = rng.normal() * 0.10;
        }
        b1[j] = rng.normal() * 0.06;
    }
    for j in 0..H2_DIM {
        for i in 0..H1_DIM {
            w2[j][i] = rng.normal() * 0.10;
        }
        b2[j] = rng.normal() * 0.05;
    }
    for j in 0..2 {
        for i in 0..H2_DIM {
            w3[j][i] = rng.normal() * 0.04;
        }
    }

    // Seed clean interpretable ABI v2 anchors (all 842 weights freely trained).
    // 0: rightmost low-var
    w1[0][FEAT_IS_RIGHTMOST] = 0.90;
    w1[0][FEAT_EMA_INSERT_VAR] = -0.55;
    b1[0] = 0.0;
    // 1: indexUnchanged hot update (with byte-yield support)
    w1[1][FEAT_INDEX_UNCHANGED_FLAG] = 1.15;
    w1[1][FEAT_EMA_UNCHANGED_RATE] = 0.35;
    b1[1] = 0.0;
    // 2: forward byte-space monotonic append
    w1[2][FEAT_EMA_INSERT_OFF] = 0.85;
    w1[2][FEAT_EMA_INSERT_VAR] = -0.60;
    w1[2][FEAT_SIGNED_MONO_STREAK] = 0.50;
    b1[2] = -0.45;
    // 3: reverse byte-space monotonic prepend (exact mirror of neuron 2)
    w1[3][FEAT_EMA_INSERT_OFF] = -0.85;
    w1[3][FEAT_EMA_INSERT_VAR] = -0.60;
    w1[3][FEAT_SIGNED_MONO_STREAK] = -0.50;
    b1[3] = 0.40;
    // 4: LP_DEAD ratio tempered by newitemsz
    w1[4][FEAT_LP_DEAD_RATIO] = 1.25;
    w1[4][FEAT_EMA_GC_BYTE_YIELD] = 0.45;
    w1[4][FEAT_NEWITEM_SIZE_NORM] = -0.35;
    b1[4] = -0.12;
    // 5: Byte-yield vs incoming newitemsz linear gate (the exact ABI v2 physical criterion!)
    w1[5][FEAT_EMA_GC_BYTE_YIELD] = 1.50;
    w1[5][FEAT_NEWITEM_SIZE_NORM] = -0.90;
    w1[5][FEAT_HEAP_BLK_CLUSTERING] = 0.40;
    b1[5] = -0.65;
    // 6: High proven byte-yield escalation
    w1[6][FEAT_EMA_GC_BYTE_YIELD] = 1.70;
    w1[6][FEAT_NEWITEM_SIZE_NORM] = -0.60;
    b1[6] = -0.85;

    for k in 0..7 {
        w2[k][k] = 0.95;
        b2[k] = 0.0;
    }
    b3[0] = -0.45;
    w3[0][1] = 1.65;
    w3[0][4] = 1.35;
    w3[0][5] = 1.20;
    w3[0][6] = 1.45;

    b3[1] = 0.0;
    w3[1][0] = 0.65;
    w3[1][2] = 1.10;
    w3[1][3] = -1.10;

    let mut g = Vec::with_capacity(GENOME_DIM);
    for row in &w1 {
        g.extend_from_slice(row);
    }
    g.extend_from_slice(&b1);
    for row in &w2 {
        g.extend_from_slice(row);
    }
    g.extend_from_slice(&b2);
    for row in &w3 {
        g.extend_from_slice(row);
    }
    g.extend_from_slice(&b3);
    assert_eq!(g.len(), GENOME_DIM);
    g
}

pub fn precompute_baselines(trajs: &[Trajectory], threads: usize) -> Vec<SimMetrics> {
    let n = trajs.len();
    let next_idx = AtomicUsize::new(0);
    let mut out = vec![SimMetrics::default(); n];
    let t = threads.clamp(1, 6).min(n.max(1));
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(t);
        for _ in 0..t {
            handles.push(s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    local.push((i, run_simulation(&trajs[i], &DefaultPgPolicy)));
                }
                local
            }));
        }
        for h in handles {
            for (i, m) in h.join().unwrap() {
                out[i] = m;
            }
        }
    });
    out
}

pub fn eval_policy_costs_parallel<P: Policy>(
    policy: &P,
    trajs: &[Trajectory],
    base_metrics: &[SimMetrics],
    threads: usize,
) -> Vec<f64> {
    let n = trajs.len();
    let next_idx = AtomicUsize::new(0);
    let mut costs = vec![0.0f64; n];
    let t = threads.clamp(1, 6).min(n.max(1));
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(t);
        for _ in 0..t {
            handles.push(s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let m = run_simulation(&trajs[i], policy);
                    local.push((i, m.normalized_cost(&base_metrics[i])));
                }
                local
            }));
        }
        for h in handles {
            for (i, c) in h.join().unwrap() {
                costs[i] = c;
            }
        }
    });
    costs
}

pub fn eval_weights_stats_parallel(
    weights: &NetworkWeights,
    trajs: &[Trajectory],
    base_metrics: &[SimMetrics],
    threads: usize,
) -> DistStats {
    let policy = LearnedPolicy { weights };
    let costs = eval_policy_costs_parallel(&policy, trajs, base_metrics, threads);
    DistStats::from_costs(&costs)
}

fn eval_batch_mean(
    genome: &[f64],
    trajs: &[Trajectory],
    base_metrics: &[SimMetrics],
    l2_reg: f64,
    tag: &str,
) -> f64 {
    let weights = NetworkWeights::from_genome(genome, tag);
    let policy = LearnedPolicy { weights: &weights };
    let mut sum = 0.0;
    for (traj, base) in trajs.iter().zip(base_metrics.iter()) {
        sum += run_simulation(traj, &policy).normalized_cost(base);
    }
    let mean = sum / (trajs.len().max(1) as f64);
    let l2 = genome.iter().map(|&x| x * x).sum::<f64>() / (genome.len() as f64);
    mean + l2_reg * l2
}

/// Iter 1: Pure diagonal `sep-CMA-ES` with Mean-only loss on 11D ABI v2 simulator.
pub fn train_iter1_sep_cmaes(
    cfg: &SepCmaConfig,
    val_trajs: &[Trajectory],
    val_bases: &[SimMetrics],
) -> IterTrainResult {
    let t_start = Instant::now();
    let threads = cfg.threads.clamp(1, 6);
    let mut rng = Rng::seed(cfg.seed);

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
    let c_cov_base = 2.0 / (mu_eff * (nf + 2.0_f64.sqrt()).powi(2))
        + (1.0 - 1.0 / mu_eff) * ((2.0 * mu_eff - 1.0) / ((nf + 2.0).powi(2) + mu_eff)).min(1.0);
    let c_cov = (c_cov_base * (nf + 2.0) / 3.0).min(1.0);
    let c_1 = c_cov / mu_eff;
    let c_mu = c_cov * (1.0 - 1.0 / mu_eff);
    let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

    let mut mean = build_initial_genome_v2(&mut rng);
    let mut diag_d = vec![1.0f64; n];
    let mut p_sigma = vec![0.0f64; n];
    let mut p_c = vec![0.0f64; n];
    let mut sigma = cfg.init_sigma;

    let init_w = NetworkWeights::from_genome(&mean, &cfg.tag);
    let initial_val_stats = eval_weights_stats_parallel(&init_w, val_trajs, val_bases, threads);
    let mut best_val_stats = initial_val_stats;
    let mut best_genome = mean.clone();

    println!(
        "[iter1:sep-cmaes] start D={}, lambda={}, init val mean={:.4} cvar25={:.4} worst10={:.4}",
        n, lambda, initial_val_stats.mean, initial_val_stats.cvar25, initial_val_stats.worst10
    );

    let mut history = Vec::with_capacity(cfg.generations);

    for gen_idx in 0..cfg.generations {
        let batch_trajs: Vec<Trajectory> = (0..cfg.batch_trajs)
            .map(|b| {
                generate_training_trajectory(
                    100_000 + (gen_idx as u64) * 100 + (b as u64),
                    cfg.traj_ops,
                )
            })
            .collect();
        let batch_bases = precompute_baselines(&batch_trajs, threads);

        let half = lambda / 2;
        let mut zs: Vec<Vec<f64>> = Vec::with_capacity(lambda);
        let mut xs: Vec<Vec<f64>> = Vec::with_capacity(lambda);
        for _ in 0..half {
            let mut z_pos = vec![0.0f64; n];
            let mut z_neg = vec![0.0f64; n];
            let mut x_pos = vec![0.0f64; n];
            let mut x_neg = vec![0.0f64; n];
            for d in 0..n {
                let z = rng.normal();
                let step = sigma * diag_d[d] * z;
                z_pos[d] = z;
                z_neg[d] = -z;
                x_pos[d] = (mean[d] + step).clamp(-16.0, 16.0);
                x_neg[d] = (mean[d] - step).clamp(-16.0, 16.0);
            }
            zs.push(z_pos);
            zs.push(z_neg);
            xs.push(x_pos);
            xs.push(x_neg);
        }

        let next_cand = AtomicUsize::new(0);
        let mut fitness = vec![0.0f64; lambda];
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
                        let f =
                            eval_batch_mean(&xs[k], &batch_trajs, &batch_bases, cfg.l2_reg, &cfg.tag);
                        local.push((k, f));
                    }
                    local
                }));
            }
            for h in handles {
                for (k, f) in h.join().unwrap() {
                    fitness[k] = f;
                }
            }
        });

        let mut order: Vec<usize> = (0..lambda).collect();
        order.sort_by(|&a, &b| fitness[a].total_cmp(&fitness[b]));

        let batch_best = fitness[order[0]];
        let batch_median = fitness[order[lambda / 2]];

        let mut z_w = vec![0.0f64; n];
        let mut y_w = vec![0.0f64; n];
        for (rank, &idx) in order.iter().take(mu).enumerate() {
            let w = weights[rank];
            for d in 0..n {
                z_w[d] += w * zs[idx][d];
                y_w[d] += w * diag_d[d] * zs[idx][d];
            }
        }
        for d in 0..n {
            mean[d] = (mean[d] + sigma * y_w[d]).clamp(-16.0, 16.0);
        }

        let coeff_s = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut ps_norm_sq = 0.0;
        for d in 0..n {
            p_sigma[d] = (1.0 - c_sigma) * p_sigma[d] + coeff_s * z_w[d];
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

        let delta_h = (1.0 - h_sig) * c_c * (2.0 - c_c);
        for d in 0..n {
            let mut rank_mu = 0.0;
            for (rank, &idx) in order.iter().take(mu).enumerate() {
                let yd = diag_d[d] * zs[idx][d];
                rank_mu += weights[rank] * yd * yd;
            }
            let c_old = diag_d[d] * diag_d[d];
            let c_new = (1.0 - c_1 - c_mu) * c_old
                + c_1 * (p_c[d] * p_c[d] + delta_h * c_old)
                + c_mu * rank_mu;
            diag_d[d] = c_new.sqrt().clamp(0.05, 4.0);
        }

        sigma = (sigma * ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp()).clamp(0.008, 0.65);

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
            // Iter 1 selects strictly by pure Mean loss (ablation baseline!)
            let (cur_s, cand) = if sl.mean < sm.mean {
                (sl, &xs[order[0]])
            } else {
                (sm, &mean)
            };
            if cur_s.mean < best_val_stats.mean {
                best_val_stats = cur_s;
                best_genome = cand.clone();
            }
            log.val_mean = Some(cur_s.mean);
            log.val_cvar25 = Some(cur_s.cvar25);
            log.val_worst10 = Some(cur_s.worst10);
            println!(
                "[iter1:sep-cmaes] gen {:3}/{} | val mean={:.4} cvar25={:.4} w10={:.4} (best_mean={:.4}) | sig={:.4} | {:.1}s",
                gen_idx + 1,
                cfg.generations,
                cur_s.mean,
                cur_s.cvar25,
                cur_s.worst10,
                best_val_stats.mean,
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
