# `pg_learned_btree` Design & Training Specification

> **Status:** Experimental / educational prototype targeting PostgreSQL 18 (`LEARNED_NBTREE_ABI_VERSION == 2`). Not intended for production use.

This document specifies the runtime architecture, shared-memory state layout, fixed-point neural policy (`16 -> 24 -> 16 -> 2`, `842 x int16 = 1,684 B`), offline 3-stage training pipeline (`sim-trainer`), and per-index online counterfactual trainer (`bgworker`). Every struct size, scaling constant, feature formula, and cost coefficient matches the C99 and Rust implementation in this repository.

---

## 1. Why a Coupled 2D Control Policy?

When an 8 KB PostgreSQL `nbtree` leaf page cannot fit an incoming tuple even after the free in-page `LP_DEAD` sweep (`_bt_simpledel_pass`), stock `nbtree` makes two independent, hardcoded decisions:

1. **Whether to probe heap blocks to reclaim dead tuples** (`_bt_bottomupdel_pass`, triggered only on `indexUnchanged` inserts).
2. **Where to split the page** (`_bt_findsplitloc`: `fillfactor` on the rightmost page or localized rightmost groupings, otherwise a balanced `50:50` split).

In practice, these two actions are coupled against the same full-page event:

- **Post-checkpoint FPI trade-off:** Immediately after a checkpoint (`XLogCheckBufferNeedsBackup(buf)`), the first modification to a clean leaf page emits an 8 KB full-page image (FPI) in WAL. Paying a small heap-probe budget (e.g., 4–16 blocks) to cancel a split avoids allocating a new page, updating parent/sibling links, and risking an additional FPI on an adjacent page.
- **Byte-yield vs. tuple-width trade-off:** Reclaiming 10 dead 24-byte tuples does not make room for a 900-byte key. Probing must weigh expected *reclaimed bytes per heap block* against the *incoming tuple's byte width* (`newitemsz`), not dead tuple counts.
- **Asymmetric frontier splitting vs. cleanup:** When a page receives clustered monotonic appends or prepends, an asymmetric split (`[10%, 90%]`) leaves headroom where future inserts land. Conversely, if a page has high dead-tuple skew on one side or high insertion variance, forcing an extreme split wastes space or promotes a wide separator key into internal pages.

The policy outputs a **coupled 2D action**:

| Action | Domain | Description |
| :--- | :--- | :--- |
| `gc_max_blocks` | `{0, 4, 16, 64, 128}` | Pre-split heap-probe budget in distinct heap blocks (clustered by leaf `TID` density). |
| `split_pct` | `[10, 90]` (integer %) | Target left-page byte fullness fraction when a split is still required. |

### Safety Invariants Independent of Model Weights

No weight matrix—offline, online-adapted, or corrupted—can violate PostgreSQL B-Tree structural or crash-recovery invariants:

- **Legal candidate restriction (`lbt_splitloc.c`):** `policy_split_pct` is clamped to `[10, 90]` and only biases `fillfactormult = clamped_pct / 100.0` over the legal candidate list already validated by `_bt_recsplitloc`. Free-space bounds, `SPLIT_MANY_DUPLICATES`, `SPLIT_SINGLE_VALUE`, suffix truncation within PostgreSQL's `LEAF_SPLIT_DISTANCE = 0.050` (5%) interval (`_bt_defaultinterval`), and Posting List handling remain intact.
- **256 B internal-fanout separator guard (`_bt_bestsplitloc`):** When `policy_active && is_leaf && strategy == SPLIT_DEFAULT`, the extension checks the truncated separator size via `_bt_policy_truncated_sep_size`. If the chosen separator exceeds `256 B`, it scans legal splits inside a balanced `[25%, 75%]` byte window (`leftfree <= leftspace - olddataitemstotal / 4` and `rightfree <= rightspace - olddataitemstotal / 4`) to find `min_sep_sz`. If `chosen_sz > 4 * min_sep_sz`, it falls back to the first delta-ordered legal split in that window whose truncated separator size is at most `max(64, min(256, 2 * min_sep_sz))`.
- **Internal pages untouched:** Non-leaf splits (`!state.is_leaf`) ignore the policy and retain PostgreSQL's `BTREE_NONLEAF_FILLFACTOR` (`70`).
- **On-disk and WAL compatibility:** On-disk 8 KB page layouts, `relam = 403`, and WAL record formats are unchanged.

---

## 2. 24-Byte Per-Page Shared-Memory State & 16D Byte-Space Feature Vector

### 2.1 `LearnedNbtreePageDyn` (24 Bytes)

Shared memory allocates a direct-mapped table of `LBT_PAGE_DYN_SLOTS = 65,536` entries (`1.5 MiB`), guarded by `LBT_PAGE_DYN_LOCKS = 1,024` striped spinlocks (`idx & 1023`). Each leaf page is keyed by a 64-bit hash (`lbt_page_tag`) combining `(relNumber << 32) | blkno`, `dbOid * 0x9e3779b97f4a7c15`, and `spcOid * 0xbf58476d1ce4e5b9`, finalized with SplitMix64 mixing and OR'd with `1` (so `0` is never a valid tag). The table index is `(tag >> 16) & 0xffff`.

Compile-time assertions in both `lbt_policy.c` and `sim-trainer/tests/c_parity.rs` enforce `sizeof(LearnedNbtreePageDyn) == 24`:

| Offset | Type | Field | Range / Encoding | Cold Init | Notes |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 0 | `uint64_t` | `tag_hash` | Non-zero 64-bit hash | `tag_hash` | Evicts on hash mismatch (no collision chaining). |
| 8 | `uint16_t` | `ema_off_q11` | `[0, 2048]` (Q5.11) | `1024` | Byte-space insert offset EMA; `feat[1] = >> 4`. |
| 10 | `uint16_t` | `ema_var_q11` | `[0, 2048]` (Q5.11) | `0` | Byte-space dispersion EMA; `feat[2] = >> 4`. |
| 12 | `uint16_t` | `ema_unch_q11` | `[0, 2048]` (Q5.11) | `0` | `indexUnchanged` rate EMA; `feat[10] = >> 4`. |
| 14 | `uint16_t` | `ema_gc_q11` | `[0, 2048]` (Q5.11) | `1024` | Heap-probe byte-yield EMA (`1024 = 256 B/blk`); `feat[11] = >> 4`. |
| 16 | `int16_t` | `streak` | `[-128, 128]` (Q8.7) | `0` | Signed monotonic insert streak; `feat[3]`. |
| 18 | `uint16_t` | `last_off` | `OffsetNumber` (`0` = cold) | `0` | Last insert slot (`0` clamped to `1` once initialized). |
| 20 | `uint32_t` | `last_full_seq` | Monotonic counter | `0` | `global_full_seq` at last full-page event (`0` = unseen). |

All updates are pure integer arithmetic:

- **On leaf insert (`learned_nbtree_dyn_on_insert`):** Converts `norm_byte_off_q7` and `unchanged_q7` to Q11 via `<< 4` (`* 16`). On a cold slot (`last_off == 0`), initializes `ema_off_q11 = off_q11`, `ema_var_q11 = 0`, `ema_unch_q11 = unch_q11`, `ema_gc_q11 = 1024`, `streak = 0`. On a warm slot, applies integer EMA with `alpha = 1/8`:
  - `dev_q11 = min(2 * |off_q11 - prev_off|, 2048)`
  - `ema_var_q11 += (dev_q11 - ema_var_q11) / 8`
  - `ema_off_q11 += (off_q11 - prev_off) / 8`
  - `ema_unch_q11 += (unch_q11 - ema_unch_q11) / 8`
  - `streak`: if `newitemoff > last_off`, `(streak >= 0 ? streak : streak / 2) + 8`; else `(streak <= 0 ? streak : streak / 2) - 8`, clamped to `[-128, 128]`.
- **On heap GC (`learned_nbtree_dyn_on_gc`):** `bpb = reclaimed_bytes / blocks_probed`, `sample_q7 = min(128, bpb / 4)` (saturates at `512 B/block`), `ema_gc_q11 += (sample_q7 * 16 - ema_gc_q11) / 2` (`alpha = 1/2`).
- **On page split (`learned_nbtree_dyn_on_split`):** If `gc_was_skipped`, drifts `left.ema_gc_q11` back toward cold prior `1024` with `alpha = 1/8`. Copies the EMA fields and `streak` to the new right sibling with `last_off = 1`.

### 2.2 Complete 16D Byte-Space Feature Vector (`f[0]..f[15]`)

All features are `int16_t` in Q8.7 (`1.0 == 128`), extracted only on the cold full-page slow path in `lbt_policy_evaluate_full_page()` (after capturing `LP_DEAD` stats before `_bt_simpledel_pass`).

| Idx | Macro | Range (Q8.7) | Formula / Source | Physical Unit & Normalization |
| ---: | :--- | :--- | :--- | :--- |
| `0` | `LEARNED_FEAT_NORM_BYTE_OFF` | `[0, 128]` | `(bytes_before * 128) / used_data_bytes` (`0` if `newitemoff <= firstdata`, `128` if `> maxoff`) | Cumulative byte offset of incoming tuple within leaf data items (`MAXALIGN(len) + 4 B` line ptr). |
| `1` | `LEARNED_FEAT_EMA_INSERT_OFF` | `[0, 128]` | `snap.ema_off_q11 >> 4` (or `f[0]` if cold) | Smoothed insertion position in byte fraction `[0, 1]`. |
| `2` | `LEARNED_FEAT_EMA_INSERT_VAR` | `[0, 128]` | `snap.ema_var_q11 >> 4` (or `0` if cold) | Smoothed byte-offset dispersion (`2 * |delta|`, clipped at `1.0`). |
| `3` | `LEARNED_FEAT_SIGNED_MONO_STREAK` | `[-128, 128]` | `snap.streak` (or `0` if cold) | Signed monotonic direction streak (`+128` append, `-128` prepend). |
| `4` | `LEARNED_FEAT_IS_RIGHTMOST` | `{0, 128}` | `P_RIGHTMOST(opaque) ? 128 : 0` | Rightmost leaf indicator. |
| `5` | `LEARNED_FEAT_IS_LEFTMOST` | `{0, 128}` | `P_LEFTMOST(opaque) ? 128 : 0` | Leftmost leaf indicator. |
| `6` | `LEARNED_FEAT_DUP_OR_POSTING_RATIO` | `[0, 128]` | `min(128, (128 * dup_items) / n_items)` | Fraction of items that are Posting Lists or share key attributes (`_bt_keep_natts_fast > nkeyatts`). |
| `7` | `LEARNED_FEAT_NEWITEM_SIZE_NORM` | `[0, 128]` | `min(128, (newitemsz + 4) / 8)` | Incoming tuple byte size normalized against `1,024 B` (`8 B/LSB`). |
| `8` | `LEARNED_FEAT_LP_DEAD_RATIO` | `[0, 128]` | `min(128, (128 * total_dead) / n_items)` | Fraction of `LP_DEAD` items captured *before* `_bt_simpledel_pass`. |
| `9` | `LEARNED_FEAT_INDEX_UNCHANGED_FLAG` | `{0, 128}` | `indexUnchanged ? 128 : 0` | PostgreSQL hint that no indexed key column changed on update. |
| `10` | `LEARNED_FEAT_EMA_UNCHANGED_RATE` | `[0, 128]` | `snap.ema_unch_q11 >> 4` (or `f[9]` if cold) | Smoothed fraction of `indexUnchanged` inserts hitting this page. |
| `11` | `LEARNED_FEAT_EMA_GC_BYTE_YIELD` | `[0, 128]` | `snap.ema_gc_q11 >> 4` | Smoothed bytes reclaimed per probed heap block (`512 B/blk -> 128`, cold prior `256 B/blk -> 64`). |
| `12` | `LEARNED_FEAT_LEFT_RIGHT_DEAD_SKEW` | `[-128, 128]` | `clamp((128 * (left_dead - right_dead)) / total_dead, -128, 128)` (`0` if none) | Spatial asymmetry of pre-pass `LP_DEAD` items across page midpoint. |
| `13` | `LEARNED_FEAT_HEAP_BLK_CLUSTERING` | `[0, 128]` | `min(128, (128 * same_blk) / (n_items - 1))` (`0` if `n_items <= 1`) | Fraction of adjacent leaf tuples pointing to the same heap block. |
| `14` | `LEARNED_FEAT_PAGE_SPLIT_CADENCE` | `[0, 128]` | `last_full_seq == 0 ? 0 : max(0, 128 - 12 * floor(log2(max(1, cur - last))))` | Recency of this page's previous full-page event relative to `global_full_seq`. |
| `15` | `LEARNED_FEAT_FPI_RISK_AFTER_CKPT` | `{0, 128}` | `(RelationNeedsWAL(rel) && XLogCheckBufferNeedsBackup(buf)) ? 128 : 0` | `128` when modifying this buffer will trigger an 8 KB WAL full-page image. |

### Why Byte-Space Replaced Row/Slot Counts (ABI v2)

On variable-length keys (e.g., `text` / URL / composite keys spanning `16 B` to `1,152 B`), slot counts lie about page geometry:

- A page holding 40 short keys (`24 B`) on the left and 6 wide keys (`1,000 B`) on the right has its slot midpoint inside the short-key region, far from the 50% byte midpoint. `norm_byte_off` (`f[0]`) measures true cumulative bytes.
- Tracking `reclaimed_bytes / blocks_probed` (`f[11]`) against incoming `newitemsz` (`f[7]`) directly encodes the split-cancellation condition (`expected_bytes >= newitemsz`). Row counts cannot distinguish reclaiming 20 tiny tuples from reclaiming 1 wide tuple.

---

## 3. Fixed-Point `16 -> 24 -> 16 -> 2` Architecture (`1,684 B`)

The policy network is a 3-layer fully connected ReLU MLP stored as pure `int16_t` Q8.7 weights (`LEARNED_NBTREE_SCALE = 128`, `LEARNED_NBTREE_SHIFT = 7`):

| Layer | Shape | Parameters (`int16_t`) | Bytes |
| :--- | :--- | ---: | ---: |
| `w1`, `b1` | `24 x 16` + `24` | `408` | `816` |
| `w2`, `b2` | `16 x 24` + `16` | `400` | `800` |
| `w3`, `b3` | `2 x 16` + `2` | `34` | `68` |
| **Total** | **`16 -> 24 -> 16 -> 2`** | **`842`** | **`1,684 B`** |

`LbtWeightBank` omits the metadata `tag` pointer so it is strictly pointer-free and safe inside PostgreSQL shared memory (`_Static_assert(sizeof(LbtWeightBank) == 1684)`).

### 3.1 Exact Integer Forward Pass

No floating-point instructions, no `libm`, and no heap allocations are used:

```c
// Hidden layers (ReLU + saturation at ACT_CAP = 2048, i.e., 16.0 in Q8.7)
int32_t acc = (int32_t)b[j] * 128;
for (int i = 0; i < fan_in; i++)
    acc += (int32_t)w[j][i] * (int32_t)x[i];
h[j] = (acc <= 0) ? 0 : (int16_t)min((acc + 64) / 128, 2048);

// Output layer (signed symmetric round-to-nearest / 128)
static inline int32_t div128_round(int32_t x) {
    return (x >= 0) ? (x + 64) / 128 : -((-x + 64) / 128);
}
out0_q7 = div128_round(acc0);
out1_q7 = div128_round(acc1);
```

Because `feat[i] in [-128, 128]`, `h[j] in [0, 2048]`, and weights are bounded (`<= 4096` offline, `<= 1024` online), `int32_t` accumulators cannot overflow (worst-case magnitude is `24 * 4096 * 2048 = 2.01e8 < INT32_MAX`).

### 3.2 Action Decoding (`learned_nbtree_decode_actions`)

- **Output 0 (`out0_q7` -> `gc_max_blocks`):**
  - `out0_q7 < 0` -> `0`
  - `0 <= out0_q7 < 64` -> `4`
  - `64 <= out0_q7 < 128` -> `16`
  - `128 <= out0_q7 < 192` -> `64`
  - `out0_q7 >= 192` -> `128`
- **Output 1 (`out1_q7` -> `split_pct`):**
  - `split_pct = clamp(50 + div128_round(out1_q7 * 40), 10, 90)`

`include/learned_nbtree_weights.h` embeds all 3 ablation banks (`iter1`, `iter2`, `iter3`) as `static const` arrays; default inference uses `LEARNED_NBTREE_BANK_ITER3` (`"abi2-polished-v3"`).

On x86-64 (`-O2`), a single forward pass executes `842` multiply-adds over `1.68 KB` (fitting inside L1d cache) in **~80–90 ns**.

---

## 4. Offline 3-Stage Training Pipeline (`sim-trainer`)

The offline trainer in `sim-trainer/` is pure Rust with zero ML-framework dependencies. It produces `include/learned_nbtree_weights.h`.

### 4.1 8 KB Page Simulator (`simulator.rs`)

Models PostgreSQL 18 leaf and internal geometry:

- `BLCKSZ = 8192`, `PAGE_HEADER_BYTES = 24`, `BT_OPAQUE_BYTES = 16`, `USABLE_PAGE_BYTES = 8152`, `LINE_PTR_BYTES = 4`, variable-length tuples in `[16, 1152]` bytes.
- Tracks per-page `lsn` vs. `redo_rec_ptr` to emit 8 KB WAL FPIs after checkpoints.
- Models suffix-truncated high keys (`compute_separator_bytes`), internal page count (`BTREE_NONLEAF_FILLFACTOR = 0.70`), and `tree_level` (up to 8).
- Models duplicate-key Posting List compaction (`~8 B` per additional TID) and periodic `btvacuumcleanup` unlinking of 100%-dead non-rightmost pages every `2,000` operations.
- Splits honor PostgreSQL's `LEAF_SPLIT_DISTANCE = 0.050` window around the target byte fullness, picking the shortest truncated separator inside that window.
- Models warm vs. cold heap probing (`warm_heap_window = clamp(total_heap_blks / 5, 16, 96)`): cold blocks cost `3x` warm blocks, `indexUnchanged` warm hits receive a `0.45x` buffer-pinning discount, and zero-yield / failed-cancel probes pay thrash penalties (`1.5x–1.8x` warm, `2.5x–3.0x` cold).

### 4.2 11D Continuous Drifting Rheostat (`rheostat.rs`)

Training never memorizes fixed benchmark templates. Every trajectory samples an 11-dimensional continuous parameter vector:

- `alpha_dir in [-1, 1]` (prepend / random / append bias)
- `sigma_jitter in [0, 1e6]` (log-uniform jitter around frontier cursor)
- `k_frontiers in [1, 4096]` (active keyspace frontiers)
- `s_zipf in [0, 1.5]` (Zipf skew across frontiers)
- `rho_upd in [0, 0.88]` (non-HOT update rate)
- `beta_key_mut in [0, 1.0]` (fraction of updates mutating the indexed key)
- `rho_del in [0, 0.52]` (delete rate)
- `tau_tail in [0, 0.18]` (long-tail straggler retention)
- `kappa_varlen in [1.0, 64.0]` (bimodal variable-length span)
- `pi_pfx in [0, 1.0]` (shared-prefix suffix-truncation depth)
- `delta_dup in [0, 0.50]` (duplicate-key Posting List density)

Plus auxiliary `bimodal_skew_prob` and `queue_scan_prob`. Parameters drift continuously via an Ornstein-Uhlenbeck process (`ou_step`, `eta = 0.22` every `500` ops) and undergo an abrupt regime jump inside the middle third of `25%` of trajectories.

### 4.3 4-Term Physical Cost Objective (`SimMetrics::normalized_cost`)

Every candidate rollout is normalized against a `DefaultPgPolicy` baseline (`fillfactor = 90`, `gc = 64` iff `indexUnchanged`) on the exact same trajectory:

```text
wal_r      = wal_bytes / max(base.wal_bytes, 1)
space_r    = (avg_leaf_pages + 1.15 * internal_pages) / max(base.avg_leaf_pages + 1.15 * base.internal_pages, 1)
read_r     = (scan_pages_read / max(base.scan_pages_read, 1)) + 0.08 * max(0, tree_level - base.tree_level)
probe_term = max(0, 1 + (heap_probe_cost - base.heap_probe_cost) / (max(base.splits, 10) * 48.0))

raw        = 0.34 * wal_r + 0.32 * space_r + 0.24 * read_r + 0.10 * probe_term
cost       = raw + 3.0 * max(0, raw - 1.02)^2
```

For Stages 2 and 3, distribution robustness optimizes the worst-tail penalized objective:

```text
obj = mean(costs) + 0.35 * CVaR_25%(costs)
```

where `CVaR_25%` is the mean of the highest 25% trajectory costs.

### 4.4 The 3 Training Stages

Evaluation splits are strictly disjoint:
- Validation suite: `36` continuous trajectories × `18,000` ops (seed base `5,100,000`).
- Polish suite (Stage 3 only): `40` trajectories × `16,000` ops (seed base `5,200,000`).
- Unseen holdout suite (never used for selection): `64` trajectories × `25,000` ops (seed base `9,500,000`).

1. **Stage 1 — `iter1` (`abi2-sep-cmaes-v1`, `cmaes.rs`):**
   Initializes an interpretable symmetric anchor genome (`build_initial_genome_v2`) and runs mirrored diagonal `sep-CMA-ES` on pure Mean loss (`generations = 320`, `pop_size = 36`, `batch_trajs = 16`, `traj_ops = 14,000`, `init_sigma = 0.16`, `l2_reg = 1.5e-4`).
2. **Stage 2 — `iter2` (`abi2-qat-lmcma-cvar-v2`, `train_iter2.rs`):**
   - *Stage 2A (Counterfactual STE-QAT warm-start):* Harvests up to `18,000` shuffled 1-step lookahead snapshots across `72` trajectories × `14,000` ops (50/50 rollouts from `iter1` and `HeuristicPlusPolicy`). At each full-page event, an offline oracle sweeps `gc_max_blocks in {0, 4, 16, 64, 128}` against exact dead bytes and `split_pct in {10, 20, ..., 90}` against the next `64` local-range inserts plus separator bloat. Trains latent float weights with a Straight-Through Estimator (forward pass snapped to Q8.7 grid) and Adam (`qat_epochs = 140`, `qat_lr = 0.008`, cosine decay floor `0.08x`, batch size `128`, Huber loss `delta = 0.5`, split-head weight `1.2`, weight decay `3e-4`).
   - *Stage 2B (Rank-16 `LM-CMA-ES` + CVaR + hard replay):* Optimizes `mean + 0.35 * CVaR_25%` using diagonal scale plus a circular buffer of `LM_RANK = 16` anisotropic evolution-path directions (`lm_alpha = 0.28`, updated every `4` gens) to capture cross-head weight coupling (`generations = 340`, `pop_size = 36`, `batch_trajs = 20`, `traj_ops = 14,000`, `init_sigma = 0.085`, `l2_reg = 1.5e-4`). Each batch mixes `70%` fresh trajectories with `30%` mutations from a top-`48` pool of high-regret parameter vectors (`cost > 1.005`).
3. **Stage 3 — `iter3` (`abi2-polished-v3`, `polish_iter3.rs`):**
   Zero-float discrete `int16` refinement directly on the deployment integer surface:
   - *Phase A (Coordinate descent):* Sweeps `74` high-leverage parameters (`w3`, `b3`, `b2`, `b1`) at step sizes `{±4, ±2, ±1}` LSB on the `40`-trajectory polish suite.
   - *Phase B (Mirrored sparse neighborhood search):* `90` rounds × `18` mirrored candidates perturbing `k in [4, 12]` random weights across all `842` parameters, annealing magnitude `{±3, ±2, ±1}` LSB across thirds. Generalization is gated against the validation suite.

### 4.5 Embedded Unseen-64 Holdout Results

Recorded directly in `include/learned_nbtree_weights.h` from the 64-trajectory × 25,000-op unseen continuous holdout suite (normalized to `default = 1.0000`):

| Weight Bank | Tag | Mean | `CVaR_25%` | `Worst10%` |
| :--- | :--- | ---: | ---: | ---: |
| Bank 0 (`iter1`) | `abi2-sep-cmaes-v1` | `0.9121` | `0.9835` | `0.9957` |
| Bank 1 (`iter2`) | `abi2-qat-lmcma-cvar-v2` | `0.9115` | `0.9832` | `0.9935` |
| Bank 2 (`iter3`, default) | `abi2-polished-v3` | `0.9135` | `0.9797` | `0.9880` |

### 4.6 Bit-Exact C/Rust Parity (`tests/c_parity.rs`)

`cargo test --release` compiles `include/learned_nbtree_weights.h` with `gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wdeclaration-after-statement` and asserts bit-exact output equivalence against Rust across:

- `10,515` feature vectors (`5` extreme boundary cases + `3,500` random vectors × all `3` banks) for both raw logits `(out0_q7, out1_q7)` and decoded actions `(gc_max_blocks, split_pct)`.
- `500` randomized `LearnedNbtreePageDyn` state-machine sequences (`20–59` mixed insert / GC / split transitions each).
- Boundary cases of `learned_nbtree_cadence_q7`, `learned_nbtree_norm_byte_off_q7`, and `learned_nbtree_newitem_size_q7`.

---

## 5. Zero-Kernel-Patch Extension & Online Per-Index Trainer (`bgworker`)

### 5.1 `rd_indam->aminsert` Hot-Swapping (`pg_learned_btree.c`)

PostgreSQL stores a private, writable `IndexAmRoutine` copy in each relcache entry's `rd_indam`. Preloaded via `shared_preload_libraries`, `pg_learned_btree` installs:

- `ExecutorStart_hook` (syncs `resultRelations` for `INSERT` / `UPDATE` / `MERGE`),
- `ProcessUtility_hook` (syncs `COPY ... FROM` target tables), and
- `CacheRegisterRelcacheCallback` (invalidates a 64-entry backend-local epoch cache `lbt_local_cache`).

When a btree index is in `'frozen'` or `'online'` mode, its `idxrel->rd_indam->aminsert` points to `lbtinsert`; setting `'off'` snaps it back to stock `btinsert` with zero DDL changes. `BTInsertStateData` is left unmodified so calls into exported core symbols retain exact ABI compatibility.

### 5.2 Clustered Batched Heap Deletion (`lbt_dedup.c`)

To probe up to `gc_max_blocks in {4, 16, 64, 128}` without patching `heapam.c`:

1. Collects all candidate leaf TIDs and duplicate-interval `promising` hints, sorts by TID, groups by heap `BlockNumber`, and ranks groups by power-of-2 bucketed `(npromising_bucket, ntids_bucket, blkno)`.
2. Calls exported `table_index_delete_tuples()` in bounded batches:
   - Release builds (`!USE_ASSERT_CHECKING`): `delstate.bottomup = false`, `bottomupfreespace = 0`, batch size `2` (`max_blocks <= 4`), `4` (`<= 16`), or `8` (`> 16`).
   - Assert builds (`USE_ASSERT_CHECKING`): `1`-block batches with `bottomup = true`, `bottomupfreespace = BLCKSZ` so stock `heap_index_delete_tuples()`'s `Assert(finalndeltids > 0 || delstate->bottomup)` never trips on zero-dead blocks.
3. Stops early when either:
   - `free_before + est_reclaimed >= newitemsz && est_reclaimed >= target_freespace` (`BLCKSZ / 8` when `max_blocks >= 16`, else `BLCKSZ / 16`), or
   - `empty_streak >= max_empty_streak` (`2` for `<= 4`, `4` for `<= 16`, `8` for `> 16`).
4. Merges `snapshotConflictHorizon` across batches (taking the newest XID via `TransactionIdPrecedes`; cleared when `!XLogStandbyInfoActive()`) and emits a **single** `XLOG_BTREE_DELETE` WAL record covering all deleted tuples and partial posting-list updates.
5. If GC fails to free enough room and PostgreSQL's `_bt_dedup_pass()` avoids the split instead, `lbt_policy_record_dedup_avoided()` suppresses incrementing `gc_splits_avoided` so the online trainer never learns a false GC success.

### 5.3 Lock-Free Sample Ring & Snapshotless `bgworker`

Shared memory holds `LBT_MAX_SLOTS = 1,024` per-index slots (`~3.6 MB` total, each containing telemetry and double-buffered `LbtWeightBank banks[2]`) and a single Vyukov sequence-stamped MPSC ring (`LBT_RING_CAP = 4,096`):

- **`LbtSample` (`64 B`, `_Static_assert` enforced):** `feat[16]` (`32 B`), `slot_idx`, `need_bytes`, `blocks_probed`, `bytes_reclaimed`, `dead_tuples_reclaimed`, `free_after_gc` (`2 B` each), `action_gc_bucket`, `action_split_pct`, `did_split`, `fpi_risk`, `post_fill_pct`, `flags` (`1 B` each), `pad` (`2 B`), `reset_epoch`, `active_gen`, `reserved` (`4 B` each).
- **Non-blocking push (`lbt_ring_push`):** Foreground backends CAS `head`; if the ring is full (`diff < 0`), the sample is dropped immediately without stalling writers.
- **Crash recovery (`lbt_ring_tick_recover`):** If a producer dies between claiming `head` and releasing `seq`, the consumer advances past the wedged slot after `8` consecutive empty wakeups.
- **Zero `xmin` holdback:** The background worker registers with `BGWORKER_SHMEM_ACCESS` only—it never connects to a database or holds a transaction snapshot, so `VACUUM` horizon advancement is unaffected. It wakes every `pg_learned_btree.bgworker_naptime_ms` (default `200 ms`, range `50..10000 ms`) or early via `SetLatch` every `16` full-page events in `'online'` mode.

### 5.4 Online Counterfactual NLMS Trainer (`lbt_online_trainer.h`)

Each active `'online'` index maintains a local rolling window of `LBT_WINDOW_CAP = 256` real full-page samples, tracking empirical `est_bytes_per_blk`, `est_hit_rate`, and `est_max_reclaim_bytes` (initialized to `0`, `0.35`, `1024 B`; updated with `alpha = 0.35` for the first 8 probed events, `0.15` thereafter).

- **Safe exploration:** When an `'online'` index predicts `gc == 0`, `lbt_slot_infer_fast` injects a `gc = 4` probe (`LBT_SAMPLE_FLAG_EXPLORE`) once every `16` events, backing off to `1/64` when `ema_yield_bpb < 8 B/blk`.
- **Realized cost (`lbt_sample_realized_cost`):**
  ```text
  cost = 0.028 * blocks_probed
       + (did_split ? (1.0 + 0.45 * fpi_risk + 0.40 * ((action_split_pct - p*) / 40)^2 + fill_pen)
                    : -0.04 * clamp((bytes_reclaimed - need) / need, 0, 3))  // floored at 0.02
  ```
  where `fill_pen = 0.25 * (55 - post_fill_pct) / 55` when `0 < post_fill_pct < 55`, and the slot's `ewma_cost_milli` updates with `alpha = 1/8`.
- **1-step counterfactual cost (`lbt_counterfactual_cost`):** For each bucket `B in {0, 4, 16, 64, 128}`, computes local yield `y_loc` from observed `bytes_reclaimed / blocks_probed` blended with window `est_bytes_per_blk` (`0.72 / 0.28`), rational saturation `expected_reclaim = (y_loc * B * cap) / (cap + y_loc * B)` (`cap` in `[256, 5600]`), split-avoidance probability `p_avoid = r^2 / (1 + r^2)` where `r = expected_reclaim / need` (clamped to `<= 0.05` or `>= 0.85` when contradicted by ground truth), effective probe blocks `b_eff`, and diminishing headroom credit `0.26 * (extra / (1 + 0.35 * extra)) * p_avoid`:
  ```text
  C(B, split_pct) = max(0.01, (1 - p_avoid) * (1.0 + 0.45 * fpi + 0.60 * ((split_pct - p*) / 40)^2)
                              + 0.028 * b_eff - headroom_bonus)
  ```
- **Target split ratio (`lbt_target_split_pct`):** Blends `50%` with local target (`88%` if rightmost & `streak >= 0.05`, `12%` if leftmost & `streak <= -0.05`, else `clamp(100 * ema_off + 18 * streak, 12, 88)`) weighted by `conf = clamp(1 - 1.6 * ema_var, 0, 1)`, then damps back toward `50%` for wide keys (`item_sz > 0.35`, i.e., `> 280 B`).
- **Prior-anchored NLMS update (`lbt_online_train_step`):** Triggered once `new_since_step >= 24 && count >= 24`. Layer 1 (`w1, b1`) stays frozen (cached once per step). Runs `8` micro-epochs of batch-normalized gradient descent (clipped residuals `[-3, 3]`, recency- and advantage-weighted) on `(w2, b2, w3, b3)` with L2 anchoring toward the frozen `iter3` prior:
  - Output layer: `lr_out = 32.0 / (1 + mean(||h2||^2))`, `l2_out = 0.010`.
  - Layer 2: `lr_h2 = 12.0 / (1 + mean(||h1||^2))`, `l2_h2 = 0.025`.
  - Quantization trust radius around `iter3` prior: `±128` LSB (`w2, b2`), `±320` LSB (`w3`), `±384` LSB (`b3`), overall clamped to `[-1024, 1024]`.
- **Discrete acceptance gate:** Publishes `cand` only if `cost_cand_all + 0.015 < cost_active_all && cost_cand_all <= cost_iter3_all`.

### 5.5 Wait-Free Seqlock Banks & `< 1 µs` Shadow EWMA Rollback

- **Double-buffered publish (`lbt_slot_publish_bank`):** Writes the candidate into `banks[(active_gen + 1) & 1]` and publishes `active_gen + 1` with `__ATOMIC_RELEASE`. Foreground readers perform up to `2` lock-free retry reads verifying `active_gen` stability across an acquire fence; on contention they fall back immediately to static `iter3`.
- **Shadow EWMA rollback guardrail:** Evaluated on the freshest `n_recent = min(n_total, 48)` samples whenever `is_adapted == 1 && new_since_step >= 16`. Triggers an atomic rollback to the frozen `iter3` prior (`< 1 µs`) if either:
  1. `cost_active_fresh > cost_iter3_fresh * 1.08 + 0.02`, **or**
  2. `samples_since_update >= 16 && ewma_cost > baseline_cost * 1.25 + 0.12` **and** either `(wasted_ratio > 0.35 && cost_active_fresh >= cost_iter3_fresh * 0.98)` or `cost_active_fresh > cost_iter3_fresh * 1.03`.

On rollback, the slot publishes `iter3`, increments `rollbacks`, resets `baseline_cost_milli` to the current `ewma_cost_milli`, trims the rolling window to the newest `16` samples from the new regime, recomputes yield statistics, and sets `cooldown_steps = 1` before re-adapting.
