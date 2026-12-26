//! Bit-exact ABI v2 equivalence test: Rust Q8.7 3-bank inference, byte-space helpers,
//! and PageDynSlot state machine vs C99 header `include/learned_nbtree_weights.h`.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use sim_trainer::abi::*;
use sim_trainer::rng::Rng;

/// Parse ALL 3 weight banks directly from `include/learned_nbtree_weights.h` (`LEARNED_NBTREE_BANKS`).
fn parse_3banks_from_c_header(src: &str) -> [NetworkWeights; NUM_BANKS] {
    let start = src
        .find("LEARNED_NBTREE_BANKS[")
        .expect("LEARNED_NBTREE_BANKS not found");
    let rest = &src[start..];
    let eq = rest.find('=').unwrap();
    let semi = rest[eq..].find("};").unwrap();
    let body = &rest[eq + 1..eq + semi + 1];

    // Strip /* ... */ comments and "..." tag strings, then parse all int16 weights.
    let bytes = body.as_bytes();
    let mut cleaned = String::with_capacity(body.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            i += 1;
        } else {
            cleaned.push(bytes[i] as char);
            i += 1;
        }
    }

    let ints: Vec<i16> = cleaned
        .split(|c: char| !(c.is_ascii_digit() || c == '-'))
        .filter(|tok| !tok.is_empty() && *tok != "-")
        .map(|tok| tok.parse::<i16>().expect("valid i16 weight"))
        .collect();

    assert_eq!(
        ints.len(),
        NUM_BANKS * GENOME_DIM,
        "expected {} weights across {} banks, got {}",
        NUM_BANKS * GENOME_DIM,
        NUM_BANKS,
        ints.len()
    );

    [
        NetworkWeights::from_i16_slice(&ints[0..GENOME_DIM], "bank0"),
        NetworkWeights::from_i16_slice(&ints[GENOME_DIM..2 * GENOME_DIM], "bank1"),
        NetworkWeights::from_i16_slice(&ints[2 * GENOME_DIM..3 * GENOME_DIM], "bank2"),
    ]
}

#[test]
fn rust_and_c_header_abi_v2_3banks_are_bit_exact() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("../include");
    let header_path = include_dir.join("learned_nbtree_weights.h");
    let header_src = std::fs::read_to_string(&header_path).expect("read header");
    let banks = parse_3banks_from_c_header(&header_src);

    let tmp_dir =
        std::env::temp_dir().join(format!("learned_nbtree_c_parity_v2_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_path = tmp_dir.join("harness.c");
    let bin_path = tmp_dir.join("harness");

    let c_harness = r#"
#include <stdio.h>
#include <stdint.h>
#include <assert.h>
#include "learned_nbtree_weights.h"

int main(void)
{
    int mode;
    assert(LEARNED_NBTREE_ABI_VERSION == 2);
    assert(LEARNED_NBTREE_NUM_BANKS == 3);
    assert(sizeof(LearnedNbtreePageDyn) == 24);
    while (scanf("%d", &mode) == 1)
    {
        if (mode == 0)
        {
            int bank;
            int16_t feat[16];
            int i;
            int32_t o0, o1;
            int gc, pct;
            if (scanf("%d", &bank) != 1) return 2;
            for (i = 0; i < 16; i++)
            {
                int v;
                if (scanf("%d", &v) != 1) return 2;
                feat[i] = (int16_t)v;
            }
            learned_nbtree_infer_bank_raw(bank, feat, &o0, &o1);
            learned_nbtree_infer_iter(bank, feat, &gc, &pct);
            printf("I %d %d %d %d %d\n", bank, (int)o0, (int)o1, gc, pct);
        }
        else if (mode == 1)
        {
            LearnedNbtreePageDyn slot;
            LearnedNbtreePageDyn right;
            int steps;
            int s;
            learned_nbtree_dyn_init(&slot, 42ULL);
            if (scanf("%d", &steps) != 1) return 3;
            for (s = 0; s < steps; s++)
            {
                int op;
                if (scanf("%d", &op) != 1) return 4;
                if (op == 0)
                {
                    int off, norm, unch;
                    if (scanf("%d %d %d", &off, &norm, &unch) != 3) return 5;
                    learned_nbtree_dyn_on_insert(&slot, (uint16_t)off, (int16_t)norm, (int16_t)unch);
                }
                else if (op == 1)
                {
                    unsigned blk, rec_bytes;
                    if (scanf("%u %u", &blk, &rec_bytes) != 2) return 6;
                    learned_nbtree_dyn_on_gc(&slot, blk, rec_bytes);
                }
                else if (op == 2)
                {
                    int skipped;
                    if (scanf("%d", &skipped) != 1) return 7;
                    learned_nbtree_dyn_on_split(&slot, &right, 99ULL, skipped);
                    slot = right;
                }
            }
            printf("S %u %u %u %u %d %u %u\n",
                   (unsigned)slot.ema_off_q11,
                   (unsigned)slot.ema_var_q11,
                   (unsigned)slot.ema_unch_q11,
                   (unsigned)slot.ema_gc_q11,
                   (int)slot.streak,
                   (unsigned)slot.last_off,
                   (unsigned)slot.last_full_seq);
        }
        else if (mode == 2)
        {
            unsigned a, b;
            if (scanf("%u %u", &a, &b) != 2) return 8;
            printf("H %d %d %d\n",
                   (int)learned_nbtree_cadence_q7(a, b),
                   (int)learned_nbtree_norm_byte_off_q7(a, b),
                   (int)learned_nbtree_newitem_size_q7(a));
        }
    }
    return 0;
}
"#;
    std::fs::write(&c_path, c_harness).unwrap();

    let status = Command::new("gcc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-Wconversion",
            "-Wdeclaration-after-statement",
        ])
        .arg(format!("-I{}", include_dir.display()))
        .arg(&c_path)
        .arg("-o")
        .arg(&bin_path)
        .status()
        .expect("invoke gcc");
    assert!(status.success(), "C99 ABI v2 header failed strict GCC compilation");

    let mut rng = Rng::seed(0xAB12_2026);
    let mut input = String::with_capacity(2 << 20);
    let mut expected = Vec::with_capacity(32_000);

    // 1. 10,500 randomized + extreme boundary feature vectors across ALL 3 banks (3,500 * 3 = 10,500+)
    for bank in 0..NUM_BANKS {
        let boundaries: [[i16; IN_DIM]; 5] = [
            [0; IN_DIM],
            [128; IN_DIM],
            [0, 0, 0, -128, 0, 128, 0, 128, 0, 0, 0, 0, -128, 0, 0, 0],
            [128, 128, 128, 128, 128, 0, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [25, 25, 10, 112, 0, 0, 32, 120, 48, 0, 16, 12, -64, 96, 80, 128],
        ];
        for feat in boundaries {
            let (o0, o1) = banks[bank].infer_raw(&feat);
            let (gc, pct) = NetworkWeights::decode_actions(o0, o1);
            input.push_str(&format!("0 {bank}"));
            for v in feat {
                input.push_str(&format!(" {v}"));
            }
            input.push('\n');
            expected.push(format!("I {bank} {o0} {o1} {gc} {pct}"));
        }
        for _ in 0..3500 {
            let mut feat = [0i16; IN_DIM];
            for i in 0..IN_DIM {
                feat[i] = match i {
                    FEAT_SIGNED_MONO_STREAK | FEAT_LEFT_RIGHT_DEAD_SKEW => {
                        (rng.range_usize(257) as i16) - 128
                    }
                    FEAT_IS_RIGHTMOST | FEAT_IS_LEFTMOST | FEAT_INDEX_UNCHANGED_FLAG
                    | FEAT_FPI_RISK_AFTER_CKPT => {
                        if rng.next_u64() & 1 == 0 { 0 } else { 128 }
                    }
                    _ => rng.range_usize(129) as i16,
                };
            }
            let (o0, o1) = banks[bank].infer_raw(&feat);
            let (gc, pct) = NetworkWeights::decode_actions(o0, o1);
            input.push_str(&format!("0 {bank}"));
            for v in feat {
                input.push_str(&format!(" {v}"));
            }
            input.push('\n');
            expected.push(format!("I {bank} {o0} {o1} {gc} {pct}"));
        }
    }

    // 2. 500 randomized PageDynSlot transition sequences (using ABI v2 reclaimed_bytes!)
    for _ in 0..500 {
        let mut slot = PageDynSlot::new(42);
        let steps = 20 + rng.range_usize(40);
        input.push_str(&format!("1 {steps}"));
        for _ in 0..steps {
            let kind = rng.range_usize(10);
            if kind < 7 {
                let off = 1 + rng.range_usize(300) as u16;
                let norm = rng.range_usize(129) as i16;
                let unch = if rng.next_u64() & 3 == 0 { 128 } else { 0 };
                slot.on_insert(off, norm, unch);
                input.push_str(&format!(" 0 {off} {norm} {unch}"));
            } else if kind < 9 {
                let blk = rng.range_usize(129) as u32;
                let rec_bytes = rng.range_usize(8000) as u32;
                slot.on_gc(blk, rec_bytes);
                input.push_str(&format!(" 1 {blk} {rec_bytes}"));
            } else {
                let skipped = (rng.next_u64() & 1) != 0;
                slot = slot.on_split(99, skipped);
                input.push_str(&format!(" 2 {}", if skipped { 1 } else { 0 }));
            }
        }
        input.push('\n');
        expected.push(format!(
            "S {} {} {} {} {} {} {}",
            slot.ema_off_q11,
            slot.ema_var_q11,
            slot.ema_unch_q11,
            slot.ema_gc_q11,
            slot.streak,
            slot.last_off,
            slot.last_full_seq
        ));
    }

    // 3. ABI v2 helper checks (cadence, norm_byte_off, newitem_size)
    for &(a, b) in &[
        (0u32, 0u32),
        (1, 0),
        (16, 8000),
        (1000, 4000),
        (4000, 4000),
        (950, 8152),
        (1200, 8152),
        (5, u32::MAX - 2),
    ] {
        input.push_str(&format!("2 {a} {b}\n"));
        expected.push(format!(
            "H {} {} {}",
            cadence_q7(a, b),
            norm_byte_off_q7(a, b),
            newitem_size_q7(a)
        ));
    }

    let in_path = tmp_dir.join("input.txt");
    std::fs::write(&in_path, input.as_bytes()).unwrap();
    let in_file = std::fs::File::open(&in_path).unwrap();
    let out = Command::new(&bin_path)
        .stdin(Stdio::from(in_file))
        .stdout(Stdio::piped())
        .output()
        .expect("run C harness");
    assert!(out.status.success(), "C harness exited non-zero");

    let actual: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().lines().collect();
    assert_eq!(actual.len(), expected.len());
    for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a, e, "Rust vs C ABI v2 mismatch at case #{idx}");
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
