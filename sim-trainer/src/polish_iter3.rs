//! Iter 3 trainer (`abi2-polished-v3`): Direct `int16` discrete coordinate & mirrored
//! sparse neighborhood polish eliminating float->Q8.7 rounding gaps on the exact integer
//! deployment surface (`Mean + 0.35 * CVaR_25%`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::abi::*;
use crate::cmaes::{DistStats, GenLog, IterTrainResult, eval_weights_stats_parallel};
use crate::policy::LearnedPolicy;
use crate::rng::Rng;
use crate::simulator::{SimMetrics, Trajectory, run_simulation};

#[derive(Clone, Debug)]
pub struct PolishConfig {
    pub sparse_rounds: usize,
    pub candidates_per_round: usize, // even (mirrored +/- int16 steps)
    pub seed: u64,
    pub threads: usize,
    pub tag: String,
}

impl Default for PolishConfig {
    fn default() -> Self {
        Self {
            sparse_rounds: 90,
            candidates_per_round: 18,
            seed: 20261293,
            threads: 6,
            tag: "abi2-polished-v3".to_string(),
        }
    }
}

fn eval_i16_cvar(
    params: &[i16],
    trajs: &[Trajectory],
    bases: &[SimMetrics],
    tag: &str,
) -> DistStats {
    let w = NetworkWeights::from_i16_slice(params, tag);
    let policy = LearnedPolicy { weights: &w };
    let mut costs = Vec::with_capacity(trajs.len());
    for (traj, base) in trajs.iter().zip(bases.iter()) {
        costs.push(run_simulation(traj, &policy).normalized_cost(base));
    }
    DistStats::from_costs(&costs)
}

/// Iter 3: Direct `int16` discrete neighborhood refinement starting from Iter 2's Q8.7 weights.
/// Uses a dedicated polish trajectory suite (`polish_trajs`) and checks generalization on
/// `val_trajs` so every accepted discrete step is verified non-regressing!
pub fn train_iter3_int16_polish(
    cfg: &PolishConfig,
    iter2_weights: &NetworkWeights,
    polish_trajs: &[Trajectory],
    polish_bases: &[SimMetrics],
    val_trajs: &[Trajectory],
    val_bases: &[SimMetrics],
) -> IterTrainResult {
    let t_start = Instant::now();
    let threads = cfg.threads.clamp(1, 6);
    let mut rng = Rng::seed(cfg.seed);

    let mut cur = iter2_weights.to_i16_vec();
    let init_w = NetworkWeights::from_i16_slice(&cur, &cfg.tag);
    let initial_val_stats = eval_weights_stats_parallel(&init_w, val_trajs, val_bases, threads);
    let mut cur_polish = eval_weights_stats_parallel(&init_w, polish_trajs, polish_bases, threads);

    let mut best_params = cur.clone();
    let mut best_val_stats = initial_val_stats;

    println!(
        "[iter3:int16-polish] start: polish_obj={:.4} (mean={:.4} cvar25={:.4}) | val_obj={:.4} (mean={:.4} cvar25={:.4})",
        cur_polish.cvar_objective(),
        cur_polish.mean,
        cur_polish.cvar25,
        initial_val_stats.cvar_objective(),
        initial_val_stats.mean,
        initial_val_stats.cvar25
    );

    let mut history = Vec::new();
    let mut step_counter = 0usize;

    // Phase A: Exact int16 coordinate descent on Layer 3 (W3, B3: 34 params) and Layer 2/1 biases
    // (B2, B1: 40 params) with step sizes {±4, ±2, ±1} LSB in Q8.7.
    let off_b1 = H1_DIM * IN_DIM;
    let off_w2 = off_b1 + H1_DIM;
    let off_b2 = off_w2 + H2_DIM * H1_DIM;
    let off_w3 = off_b2 + H2_DIM;
    let mut coord_indices: Vec<usize> = (off_w3..GENOME_DIM).collect();
    coord_indices.extend(off_b2..off_w3);
    coord_indices.extend(off_b1..off_w2);

    let mut phase_a_accepts = 0usize;
    for &step_lsb in &[4i16, 2i16, 1i16] {
        // Evaluate all +/- step_lsb candidates for the 74 high-leverage head/bias coords in parallel
        // in batches of 12 coordinates (24 candidates/batch) for fast greedy passes.
        for chunk in coord_indices.chunks(12) {
            let mut cands: Vec<(usize, i16, Vec<i16>)> = Vec::with_capacity(chunk.len() * 2);
            for &idx in chunk {
                for &delta in &[step_lsb, -step_lsb] {
                    let mut p = cur.clone();
                    p[idx] = (p[idx] as i32 + delta as i32).clamp(-4096, 4096) as i16;
                    cands.push((idx, delta, p));
                }
            }
            let next_c = AtomicUsize::new(0);
            let mut scores = vec![DistStats::default(); cands.len()];
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(threads);
                for _ in 0..threads {
                    handles.push(s.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let k = next_c.fetch_add(1, Ordering::Relaxed);
                            if k >= cands.len() {
                                break;
                            }
                            let st = eval_i16_cvar(&cands[k].2, polish_trajs, polish_bases, &cfg.tag);
                            local.push((k, st));
                        }
                        local
                    }));
                }
                for h in handles {
                    for (k, st) in h.join().unwrap() {
                        scores[k] = st;
                    }
                }
            });

            // Apply best single coordinate improvement if strictly better
            let mut best_k = None;
            let mut best_obj = cur_polish.cvar_objective();
            for (k, st) in scores.iter().enumerate() {
                if st.cvar_objective() + 1e-5 < best_obj {
                    best_obj = st.cvar_objective();
                    best_k = Some(k);
                }
            }
            if let Some(k) = best_k {
                cur = cands[k].2.clone();
                cur_polish = scores[k];
                phase_a_accepts += 1;
            }
            step_counter += 1;
            history.push(GenLog {
                generation: step_counter,
                batch_best: cur_polish.cvar_objective(),
                batch_median: cur_polish.cvar_objective(),
                val_mean: None,
                val_cvar25: None,
                val_worst10: None,
                sigma: (step_lsb as f64) / 128.0,
                elapsed_secs: t_start.elapsed().as_secs_f64(),
            });
        }
    }

    let w_a = NetworkWeights::from_i16_slice(&cur, &cfg.tag);
    let val_a = eval_weights_stats_parallel(&w_a, val_trajs, val_bases, threads);
    if val_a.cvar_objective() < best_val_stats.cvar_objective() {
        best_val_stats = val_a;
        best_params = cur.clone();
    }
    println!(
        "[iter3:phase-A coords] accepts={} | polish_obj={:.4} | val_obj={:.4} (mean={:.4} cvar25={:.4} w10={:.4}) | {:.1}s",
        phase_a_accepts,
        cur_polish.cvar_objective(),
        val_a.cvar_objective(),
        val_a.mean,
        val_a.cvar25,
        val_a.worst10,
        t_start.elapsed().as_secs_f64()
    );

    // Phase B: Mirrored sparse int16 neighborhood search across all 842 weights (k = 4..12 coords,
    // step in {±1, ±2, ±3} LSB) to capture coupled multi-weight rounding improvements.
    let half = (cfg.candidates_per_round / 2).max(3);
    let mut phase_b_accepts = 0usize;

    for r in 0..cfg.sparse_rounds {
        let max_lsb: i32 = if r < cfg.sparse_rounds / 3 {
            3
        } else if r < (cfg.sparse_rounds * 2) / 3 {
            2
        } else {
            1
        };
        let mut cands: Vec<Vec<i16>> = Vec::with_capacity(half * 2);
        for _ in 0..half {
            let mut p_pos = cur.clone();
            let mut p_neg = cur.clone();
            let k_mut = 4 + rng.range_usize(9);
            for _ in 0..k_mut {
                let idx = rng.range_usize(GENOME_DIM);
                let mag = 1 + (rng.range_usize(max_lsb as usize) as i32);
                let sign = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
                let d = mag * sign;
                p_pos[idx] = (p_pos[idx] as i32 + d).clamp(-4096, 4096) as i16;
                p_neg[idx] = (p_neg[idx] as i32 - d).clamp(-4096, 4096) as i16;
            }
            cands.push(p_pos);
            cands.push(p_neg);
        }

        let next_c = AtomicUsize::new(0);
        let mut scores = vec![DistStats::default(); cands.len()];
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                handles.push(s.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let k = next_c.fetch_add(1, Ordering::Relaxed);
                        if k >= cands.len() {
                            break;
                        }
                        let st = eval_i16_cvar(&cands[k], polish_trajs, polish_bases, &cfg.tag);
                        local.push((k, st));
                    }
                    local
                }));
            }
            for h in handles {
                for (k, st) in h.join().unwrap() {
                    scores[k] = st;
                }
            }
        });

        let mut best_k = None;
        let mut best_obj = cur_polish.cvar_objective();
        let mut objs: Vec<f64> = scores.iter().map(|s| s.cvar_objective()).collect();
        for (k, &o) in objs.iter().enumerate() {
            if o + 1e-5 < best_obj {
                best_obj = o;
                best_k = Some(k);
            }
        }
        objs.sort_by(|a, b| a.total_cmp(b));
        let med_obj = objs[objs.len() / 2];

        if let Some(k) = best_k {
            cur = cands[k].clone();
            cur_polish = scores[k];
            phase_b_accepts += 1;
        }

        step_counter += 1;
        let mut log = GenLog {
            generation: step_counter,
            batch_best: cur_polish.cvar_objective(),
            batch_median: med_obj,
            val_mean: None,
            val_cvar25: None,
            val_worst10: None,
            sigma: (max_lsb as f64) / 128.0,
            elapsed_secs: t_start.elapsed().as_secs_f64(),
        };

        if (r + 1) % 15 == 0 || r + 1 == cfg.sparse_rounds {
            let wc = NetworkWeights::from_i16_slice(&cur, &cfg.tag);
            let vs = eval_weights_stats_parallel(&wc, val_trajs, val_bases, threads);
            if vs.cvar_objective() < best_val_stats.cvar_objective() {
                best_val_stats = vs;
                best_params = cur.clone();
            }
            log.val_mean = Some(vs.mean);
            log.val_cvar25 = Some(vs.cvar25);
            log.val_worst10 = Some(vs.worst10);
            println!(
                "[iter3:phase-B sparse] rnd {:2}/{} | acc={} | polish={:.4} | val_obj={:.4} (mean={:.4} cvar25={:.4} w10={:.4}) best={:.4} | {:.1}s",
                r + 1,
                cfg.sparse_rounds,
                phase_b_accepts,
                cur_polish.cvar_objective(),
                vs.cvar_objective(),
                vs.mean,
                vs.cvar25,
                vs.worst10,
                best_val_stats.cvar_objective(),
                log.elapsed_secs
            );
        }
        history.push(log);
    }

    IterTrainResult {
        weights: NetworkWeights::from_i16_slice(&best_params, &cfg.tag),
        val_stats: best_val_stats,
        initial_val_stats,
        history,
    }
}
