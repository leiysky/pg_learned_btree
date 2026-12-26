//! 2D Nonlinear Decision Surface Exporter (CSV + JSON) for ABI v2 technical blog heatmaps.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::abi::*;

pub fn export_decision_surfaces(weights: &NetworkWeights, out_dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(out_dir)?;

    // Slice 1: ema_insert_off (byte-space) x ema_insert_var -> split_pct
    let mut csv1 = String::from(
        "ema_insert_off,ema_insert_var,norm_byte_off,streak,out0_q7,out1_q7,gc_max_blocks,split_pct\n",
    );
    let mut json1 = Vec::new();
    for off in (0..=128i16).step_by(4) {
        for var in (0..=128i16).step_by(4) {
            let dir = ((off as f64) - 64.0) / 64.0;
            let coherence = (1.0 - (var as f64) / 80.0).clamp(0.0, 1.0);
            let streak = (dir * coherence * 128.0).round() as i16;
            let mut f = neutral_non_rightmost();
            f[FEAT_NORM_BYTE_OFF] = off;
            f[FEAT_EMA_INSERT_OFF] = off;
            f[FEAT_EMA_INSERT_VAR] = var;
            f[FEAT_SIGNED_MONO_STREAK] = streak;
            let (o0, o1) = weights.infer_raw(&f);
            let (gc, pct) = NetworkWeights::decode_actions(o0, o1);
            writeln!(csv1, "{off},{var},{off},{streak},{o0},{o1},{gc},{pct}").unwrap();
            json1.push((off, var, gc, pct));
        }
    }
    fs::write(out_dir.join("surface_split_off_vs_var.csv"), &csv1)?;

    // Slice 2: signed_monotonic_streak x ema_insert_off (byte-space) -> split_pct
    let mut csv2 = String::from(
        "signed_monotonic_streak,ema_insert_off,out0_q7,out1_q7,gc_max_blocks,split_pct\n",
    );
    let mut json2 = Vec::new();
    for streak in (-128..=128i16).step_by(8) {
        for off in (0..=128i16).step_by(4) {
            let mut f = neutral_non_rightmost();
            f[FEAT_NORM_BYTE_OFF] = off;
            f[FEAT_EMA_INSERT_OFF] = off;
            f[FEAT_EMA_INSERT_VAR] = 8;
            f[FEAT_SIGNED_MONO_STREAK] = streak;
            let (o0, o1) = weights.infer_raw(&f);
            let (gc, pct) = NetworkWeights::decode_actions(o0, o1);
            writeln!(csv2, "{streak},{off},{o0},{o1},{gc},{pct}").unwrap();
            json2.push((streak, off, gc, pct));
        }
    }
    fs::write(out_dir.join("surface_split_streak_vs_off.csv"), &csv2)?;

    // Slice 3: ema_gc_byte_yield x heap_block_clustering -> gc_max_blocks (index_unchanged=0)
    let mut csv3 = String::from(
        "ema_gc_byte_yield,heap_block_clustering,out0_q7,out1_q7,gc_max_blocks,split_pct\n",
    );
    let mut json3 = Vec::new();
    for yld in (0..=128i16).step_by(4) {
        for clus in (0..=128i16).step_by(4) {
            let mut f = neutral_non_rightmost();
            f[FEAT_INDEX_UNCHANGED_FLAG] = 0;
            f[FEAT_EMA_UNCHANGED_RATE] = 0;
            f[FEAT_EMA_GC_BYTE_YIELD] = yld;
            f[FEAT_HEAP_BLK_CLUSTERING] = clus;
            let (o0, o1) = weights.infer_raw(&f);
            let (gc, pct) = NetworkWeights::decode_actions(o0, o1);
            writeln!(csv3, "{yld},{clus},{o0},{o1},{gc},{pct}").unwrap();
            json3.push((yld, clus, gc, pct));
        }
    }
    fs::write(out_dir.join("surface_gc_yield_vs_clustering.csv"), &csv3)?;

    // Slice 4 (ABI v2 showcase!): ema_gc_byte_yield x newitem_size_norm -> gc_max_blocks
    // Directly visualizes the learned `byte_yield vs newitemsz` physical decision boundary!
    let mut csv4 = String::from(
        "ema_gc_byte_yield,newitem_size_norm,out0_q7,out1_q7,gc_max_blocks,split_pct\n",
    );
    let mut json4 = Vec::new();
    for yld in (0..=128i16).step_by(4) {
        for nsz in (0..=128i16).step_by(4) {
            let mut f = neutral_non_rightmost();
            f[FEAT_EMA_GC_BYTE_YIELD] = yld;
            f[FEAT_NEWITEM_SIZE_NORM] = nsz;
            f[FEAT_HEAP_BLK_CLUSTERING] = 64;
            let (o0, o1) = weights.infer_raw(&f);
            let (gc, pct) = NetworkWeights::decode_actions(o0, o1);
            writeln!(csv4, "{yld},{nsz},{o0},{o1},{gc},{pct}").unwrap();
            json4.push((yld, nsz, gc, pct));
        }
    }
    fs::write(out_dir.join("surface_gc_yield_vs_newitemsz.csv"), &csv4)?;

    // Slice 5: lp_dead_ratio x fpi_risk_after_ckpt
    let mut csv5 = String::from(
        "fpi_risk_after_ckpt,lp_dead_ratio,ema_gc_byte_yield,out0_q7,out1_q7,gc_max_blocks,split_pct\n",
    );
    for &fpi in &[0i16, 128i16] {
        for dead in (0..=128i16).step_by(4) {
            for yld in (0..=128i16).step_by(8) {
                let mut f = neutral_non_rightmost();
                f[FEAT_LP_DEAD_RATIO] = dead;
                f[FEAT_EMA_GC_BYTE_YIELD] = yld;
                f[FEAT_FPI_RISK_AFTER_CKPT] = fpi;
                f[FEAT_LEFT_RIGHT_DEAD_SKEW] = if dead > 0 { 64 } else { 0 };
                let (o0, o1) = weights.infer_raw(&f);
                let (gc, pct) = NetworkWeights::decode_actions(o0, o1);
                writeln!(csv5, "{fpi},{dead},{yld},{o0},{o1},{gc},{pct}").unwrap();
            }
        }
    }
    fs::write(out_dir.join("surface_gc_dead_vs_fpi.csv"), &csv5)?;

    let mut j = String::with_capacity(65_536);
    writeln!(j, "{{").unwrap();
    writeln!(j, "  \"abi_version\": {ABI_VERSION},").unwrap();
    writeln!(j, "  \"weights_tag\": \"{}\",", weights.tag).unwrap();
    writeln!(j, "  \"architecture\": \"16->24->16->2\", \"fixed_point\": \"Q8.7 (128=1.0)\",").unwrap();
    writeln!(j, "  \"param_count\": {GENOME_DIM}, \"weight_bytes\": {},", GENOME_DIM * 2).unwrap();

    writeln!(j, "  \"split_off_vs_var\": [").unwrap();
    for (i, &(off, var, gc, pct)) in json1.iter().enumerate() {
        let comma = if i + 1 < json1.len() { "," } else { "" };
        writeln!(j, "    {{\"ema_insert_off\": {off}, \"ema_insert_var\": {var}, \"gc_max_blocks\": {gc}, \"split_pct\": {pct}}}{comma}").unwrap();
    }
    writeln!(j, "  ],").unwrap();

    writeln!(j, "  \"split_streak_vs_off\": [").unwrap();
    for (i, &(streak, off, gc, pct)) in json2.iter().enumerate() {
        let comma = if i + 1 < json2.len() { "," } else { "" };
        writeln!(j, "    {{\"signed_monotonic_streak\": {streak}, \"ema_insert_off\": {off}, \"gc_max_blocks\": {gc}, \"split_pct\": {pct}}}{comma}").unwrap();
    }
    writeln!(j, "  ],").unwrap();

    writeln!(j, "  \"gc_yield_vs_clustering\": [").unwrap();
    for (i, &(yld, clus, gc, pct)) in json3.iter().enumerate() {
        let comma = if i + 1 < json3.len() { "," } else { "" };
        writeln!(j, "    {{\"ema_gc_byte_yield\": {yld}, \"heap_block_clustering\": {clus}, \"gc_max_blocks\": {gc}, \"split_pct\": {pct}}}{comma}").unwrap();
    }
    writeln!(j, "  ],").unwrap();

    writeln!(j, "  \"gc_yield_vs_newitemsz\": [").unwrap();
    for (i, &(yld, nsz, gc, pct)) in json4.iter().enumerate() {
        let comma = if i + 1 < json4.len() { "," } else { "" };
        writeln!(j, "    {{\"ema_gc_byte_yield\": {yld}, \"newitem_size_norm\": {nsz}, \"gc_max_blocks\": {gc}, \"split_pct\": {pct}}}{comma}").unwrap();
    }
    writeln!(j, "  ]").unwrap();
    writeln!(j, "}}").unwrap();
    fs::write(out_dir.join("decision_surfaces.json"), &j)?;

    Ok(())
}

fn neutral_non_rightmost() -> [i16; IN_DIM] {
    let mut f = [0i16; IN_DIM];
    f[FEAT_NORM_BYTE_OFF] = 64;
    f[FEAT_EMA_INSERT_OFF] = 64;
    f[FEAT_EMA_INSERT_VAR] = 32;
    f[FEAT_SIGNED_MONO_STREAK] = 0;
    f[FEAT_IS_RIGHTMOST] = 0;
    f[FEAT_IS_LEFTMOST] = 0;
    f[FEAT_DUP_OR_POSTING_RATIO] = 0;
    f[FEAT_NEWITEM_SIZE_NORM] = 4; // ~32B incoming tuple
    f[FEAT_LP_DEAD_RATIO] = 0;
    f[FEAT_INDEX_UNCHANGED_FLAG] = 0;
    f[FEAT_EMA_UNCHANGED_RATE] = 0;
    f[FEAT_EMA_GC_BYTE_YIELD] = 0;
    f[FEAT_LEFT_RIGHT_DEAD_SKEW] = 0;
    f[FEAT_HEAP_BLK_CLUSTERING] = 64;
    f[FEAT_PAGE_SPLIT_CADENCE] = 64;
    f[FEAT_FPI_RISK_AFTER_CKPT] = 0;
    f
}
