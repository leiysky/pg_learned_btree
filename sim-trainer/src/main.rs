use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use sim_trainer::abi::NetworkWeights;
use sim_trainer::cmaes::{
    DistStats, GenLog, SepCmaConfig, eval_policy_costs_parallel, eval_weights_stats_parallel,
    precompute_baselines, train_iter1_sep_cmaes,
};
use sim_trainer::policy::{DefaultPgPolicy, Fillfactor70Policy, HeuristicPlusPolicy};
use sim_trainer::polish_iter3::{PolishConfig, train_iter3_int16_polish};
use sim_trainer::rheostat::build_continuous_holdout_suite;
use sim_trainer::surface::export_decision_surfaces;
use sim_trainer::train_iter2::{Iter2Config, train_iter2_qat_lmcma_cvar};

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("ablate-v2");

    let mut threads: usize = 6;
    let mut iter1_gens: usize = 320;
    let mut iter2_gens: usize = 340;
    let mut iter3_rounds: usize = 90;
    let mut header_out = PathBuf::from("../include/learned_nbtree_weights.h");
    let mut artifacts_dir = PathBuf::from("../artifacts");

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = args[i].parse::<usize>().expect("valid --threads").clamp(1, 6);
            }
            "--iter1-gens" => {
                i += 1;
                iter1_gens = args[i].parse().expect("valid --iter1-gens");
            }
            "--iter2-gens" => {
                i += 1;
                iter2_gens = args[i].parse().expect("valid --iter2-gens");
            }
            "--iter3-rounds" => {
                i += 1;
                iter3_rounds = args[i].parse().expect("valid --iter3-rounds");
            }
            "--header-out" => {
                i += 1;
                header_out = PathBuf::from(&args[i]);
            }
            "--artifacts-dir" => {
                i += 1;
                artifacts_dir = PathBuf::from(&args[i]);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    match cmd {
        "ablate-v2" => {
            fs::create_dir_all(&artifacts_dir).expect("create artifacts dir");

            // 1. Disjoint validation suite (36 continuous 11D Rheostat trajectories) for training selection
            println!("[train] generating 36 continuous 11D Rheostat validation trajectories (18,000 ops each)...");
            let val_trajs = build_continuous_holdout_suite(5_100_000, 36, 18_000);
            let val_bases = precompute_baselines(&val_trajs, threads);

            // 2. Disjoint polish suite (40 continuous 11D Rheostat trajectories) for Iter 3 discrete refinement
            println!("[train] generating 40 continuous 11D Rheostat polish trajectories (16,000 ops each)...");
            let polish_trajs = build_continuous_holdout_suite(5_200_000, 40, 16_000);
            let polish_bases = precompute_baselines(&polish_trajs, threads);

            // 3. Strictly unseen 11D continuous holdout test suite (64 trajectories, 25,000 ops each)
            //    NEVER touched during training or model selection!
            println!("[train] generating 64 strictly-unseen 11D continuous holdout test trajectories (25,000 ops each)...");
            let holdout_trajs = build_continuous_holdout_suite(9_500_000, 64, 25_000);
            let holdout_bases = precompute_baselines(&holdout_trajs, threads);

            // === ITER 1: ABI v2 + 11D Varlen Sim + Diagonal sep-CMA-ES (Pure Mean Loss) ===
            println!("\n==================== ITER 1: abi2-sep-cmaes-v1 ====================");
            let cfg1 = SepCmaConfig {
                generations: iter1_gens,
                threads,
                ..SepCmaConfig::default()
            };
            let res1 = train_iter1_sep_cmaes(&cfg1, &val_trajs, &val_bases);
            write_curve_csv(&artifacts_dir.join("iter1_curve.csv"), &res1.history);

            // === ITER 2: Counterfactual STE-QAT Warm-Start + Rank-16 LM-CMA-ES + CVaR_25% + Hard Replay ===
            println!("\n==================== ITER 2: abi2-qat-lmcma-cvar-v2 ====================");
            let cfg2 = Iter2Config {
                generations: iter2_gens,
                threads,
                ..Iter2Config::default()
            };
            let res2 = train_iter2_qat_lmcma_cvar(&cfg2, &res1.weights, &val_trajs, &val_bases);
            write_curve_csv(&artifacts_dir.join("iter2_curve.csv"), &res2.history);

            // === ITER 3: Direct int16 Discrete Coordinate + Mirrored Sparse Neighborhood Polish ===
            println!("\n==================== ITER 3: abi2-polished-v3 ====================");
            let cfg3 = PolishConfig {
                sparse_rounds: iter3_rounds,
                threads,
                ..PolishConfig::default()
            };
            let res3 = train_iter3_int16_polish(
                &cfg3,
                &res2.weights,
                &polish_trajs,
                &polish_bases,
                &val_trajs,
                &val_bases,
            );
            write_curve_csv(&artifacts_dir.join("iter3_curve.csv"), &res3.history);

            // Evaluate ALL policies on the strictly unseen 64-trajectory 11D continuous holdout suite!
            let s_def = DistStats::from_costs(&eval_policy_costs_parallel(
                &DefaultPgPolicy,
                &holdout_trajs,
                &holdout_bases,
                threads,
            ));
            let s_ff70 = DistStats::from_costs(&eval_policy_costs_parallel(
                &Fillfactor70Policy,
                &holdout_trajs,
                &holdout_bases,
                threads,
            ));
            let s_hp = DistStats::from_costs(&eval_policy_costs_parallel(
                &HeuristicPlusPolicy,
                &holdout_trajs,
                &holdout_bases,
                threads,
            ));
            let s_i1 =
                eval_weights_stats_parallel(&res1.weights, &holdout_trajs, &holdout_bases, threads);
            let s_i2 =
                eval_weights_stats_parallel(&res2.weights, &holdout_trajs, &holdout_bases, threads);
            let s_i3 =
                eval_weights_stats_parallel(&res3.weights, &holdout_trajs, &holdout_bases, threads);

            println!("\n=== STRICTLY UNSEEN 64-TRAJECTORY 11D CONTINUOUS HOLDOUT ABLATION ===");
            println!(
                "{:<26} | {:>8} | {:>8} | {:>8} | {:>8} | {:>9}",
                "Policy", "Mean", "CVaR_25%", "Worst10%", "Max", "Mean+0.35C"
            );
            println!("{}", "-".repeat(82));
            let mut summary_csv = String::from("policy,mean,cvar25,worst10,max,cvar_obj\n");
            for (name, st) in [
                ("default", s_def),
                ("fillfactor70", s_ff70),
                ("heuristic_plus_v2", s_hp),
                ("iter1:abi2-sep-cmaes-v1", s_i1),
                ("iter2:abi2-qat-lmcma-cvar-v2", s_i2),
                ("iter3:abi2-polished-v3", s_i3),
            ] {
                println!(
                    "{:<26} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4} | {:>9.4}",
                    name,
                    st.mean,
                    st.cvar25,
                    st.worst10,
                    st.max,
                    st.cvar_objective()
                );
                summary_csv.push_str(&format!(
                    "{},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                    name,
                    st.mean,
                    st.cvar25,
                    st.worst10,
                    st.max,
                    st.cvar_objective()
                ));
            }
            fs::write(
                artifacts_dir.join("ablation_sim_summary.csv"),
                &summary_csv,
            )
            .expect("write ablation summary csv");

            // Export the 3-bank C99 ABI v2 header (`iter1 / iter2 / iter3` in one binary!)
            let header_comment = format!(
                "ABI v2 3-Stage Training Ablation Weights (11D Continuous Variable-Length Rheostat):\n\
                 - Bank 0 (iter1): {} | unseen-64 mean={:.4} cvar25={:.4} worst10={:.4}\n\
                 - Bank 1 (iter2): {} | unseen-64 mean={:.4} cvar25={:.4} worst10={:.4}\n\
                 - Bank 2 (iter3): {} | unseen-64 mean={:.4} cvar25={:.4} worst10={:.4}",
                res1.weights.tag,
                s_i1.mean,
                s_i1.cvar25,
                s_i1.worst10,
                res2.weights.tag,
                s_i2.mean,
                s_i2.cvar25,
                s_i2.worst10,
                res3.weights.tag,
                s_i3.mean,
                s_i3.cvar25,
                s_i3.worst10
            );
            let header_src = NetworkWeights::render_c_header_3banks(
                &res1.weights,
                &res2.weights,
                &res3.weights,
                &header_comment,
            );
            if let Some(parent) = header_out.parent() {
                fs::create_dir_all(parent).expect("create header dir");
            }
            fs::write(&header_out, header_src).expect("write 3-bank C99 header");
            println!("\n[export] wrote 3-bank ABI v2 header -> {}", header_out.display());

            // Also archive individual per-iteration headers for provenance clarity
            for (fname, w) in [
                ("learned_nbtree_weights_iter1.h", &res1.weights),
                ("learned_nbtree_weights_iter2.h", &res2.weights),
                ("learned_nbtree_weights_iter3.h", &res3.weights),
            ] {
                let single_h = NetworkWeights::render_c_header_3banks(w, w, w, &header_comment);
                fs::write(artifacts_dir.join(fname), single_h).expect("write archive header");
            }

            // Export Iter 3 nonlinear decision surfaces (CSV + JSON)
            export_decision_surfaces(&res3.weights, &artifacts_dir)
                .expect("export decision surfaces");
            println!("[export] wrote ABI v2 decision surfaces & ablation CSVs to {}", artifacts_dir.display());
        }
        other => {
            eprintln!("Unknown subcommand: {other} (expected: ablate-v2)");
            std::process::exit(2);
        }
    }
}

fn write_curve_csv(path: &Path, history: &[GenLog]) {
    let mut csv =
        String::from("generation,batch_best,batch_median,val_mean,val_cvar25,val_worst10,sigma,elapsed_secs\n");
    for g in history {
        let vm = g.val_mean.map(|v| format!("{v:.6}")).unwrap_or_default();
        let vc = g.val_cvar25.map(|v| format!("{v:.6}")).unwrap_or_default();
        let vw = g.val_worst10.map(|v| format!("{v:.6}")).unwrap_or_default();
        csv.push_str(&format!(
            "{},{:.6},{:.6},{},{},{},{:.6},{:.2}\n",
            g.generation, g.batch_best, g.batch_median, vm, vc, vw, g.sigma, g.elapsed_secs
        ));
    }
    fs::write(path, csv).expect("write curve csv");
}
