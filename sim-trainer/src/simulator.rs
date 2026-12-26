//! High-fidelity PostgreSQL 18 8KB `nbtree` leaf + internal-separator simulator (ABI v2).
//!
//! Models:
//! - Exact 8KB leaf page geometry (`BLCKSZ=8192`, `24B` header, `16B` opaque, `4B` line pointer)
//!   with per-item variable-length tuples (`16 B .. 1,152 B`).
//! - ABI v2 byte-space features (`norm_byte_off`, `newitem_size_norm`, `ema_gc_byte_yield`).
//! - Shared-prefix suffix truncation on split separators + simulated internal page count &
//!   `tree_level` (penalizing giant non-truncatable separator promotion).
//! - Duplicate-key Posting List deduplication (with low-byte-yield GC WAL accounting) &
//!   `indexUnchanged` hot-update heap-buffer discount.
//! - Counterfactual 1-step lookahead label harvester for Stage 2A STE-QAT warm-start.

use std::collections::{BTreeMap, HashMap};

use crate::abi::*;
use crate::policy::Policy;

pub const BLCKSZ: usize = 8192;
pub const PAGE_HEADER_BYTES: usize = 24;
pub const BT_OPAQUE_BYTES: usize = 16;
pub const USABLE_PAGE_BYTES: usize = BLCKSZ - PAGE_HEADER_BYTES - BT_OPAQUE_BYTES; // 8152
pub const LINE_PTR_BYTES: usize = 4;

#[derive(Clone, Copy, Debug)]
pub enum SimOp {
    Insert {
        key: u64,
        row_id: u32,
        tuple_bytes: u16,   // aligned IndexTupleSize (16..1152 B, excluding 4B line pointer)
        prefix_group: u16,  // leading key group for PG suffix truncation
        index_unchanged: bool,
    },
    Delete {
        row_id: u32,
    },
    RangeScan {
        start_key: u64,
        target_live: u32,
    },
    QueueHeadScan {
        target_live: u32,
    },
}

#[derive(Clone, Debug)]
pub struct Trajectory {
    pub name: String,
    pub rows_per_heap_blk: u32,
    pub ckpt_op_interval: usize,
    pub prefix_trunc_depth: f64, // pi_pfx in [0, 1]: how well same-group suffixes truncate
    pub dedup_enabled: bool,     // allequalimage (true unless INCLUDE non-key col)
    pub max_row_id: u32,
    pub ops: Vec<SimOp>,
}

#[derive(Clone, Copy, Debug)]
struct LeafItem {
    key: u64,
    row_id: u32,
    tid_blk: u32,
    bytes: u16, // aligned IndexTupleSize + 4B line pointer
    prefix_group: u16,
    lp_dead: bool,
    is_posting: bool,
}

#[derive(Clone, Debug)]
struct LeafPage {
    high_key: (u64, u32), // (u64::MAX, u32::MAX) for rightmost
    min_key: u64,
    is_rightmost: bool,
    is_leftmost: bool,
    left_sib: Option<usize>,
    right_sib: Option<usize>,
    deleted: bool,
    used_bytes: usize,     // includes High Key if !is_rightmost
    high_key_bytes: usize, // suffix-truncated separator bytes (also stored in parent internal page)
    lsn: u64,
    items: Vec<LeafItem>,
    dyn_slot: PageDynSlot,
}

impl LeafPage {
    fn new(id: usize, is_rightmost: bool, is_leftmost: bool, high_key_bytes: usize) -> Self {
        let hk = if is_rightmost { 0 } else { high_key_bytes };
        Self {
            high_key: (u64::MAX, u32::MAX),
            min_key: 0,
            is_rightmost,
            is_leftmost,
            left_sib: None,
            right_sib: None,
            deleted: false,
            used_bytes: hk,
            high_key_bytes: hk,
            lsn: 0,
            items: Vec::with_capacity(128),
            dyn_slot: PageDynSlot::new(id as u64 + 1),
        }
    }

    #[inline]
    fn free_space(&self) -> usize {
        USABLE_PAGE_BYTES.saturating_sub(self.used_bytes)
    }

    #[inline]
    fn data_bytes(&self) -> usize {
        self.used_bytes.saturating_sub(self.high_key_bytes)
    }

    #[inline]
    fn firstdata(&self) -> u16 {
        if self.is_rightmost { 1 } else { 2 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SimMetrics {
    pub wal_bytes: u64,
    pub wal_fpi_count: u64,
    pub wal_records: u64,
    pub final_leaf_pages: u64,
    pub internal_pages: u64,
    pub tree_level: u32,
    pub avg_leaf_pages: f64,
    pub deleted_pages: u64,
    pub avg_leaf_density: f64,
    pub live_tuple_density: f64,
    pub splits: u64,
    pub gc_cancels: u64,
    pub heap_blocks_probed: u64,
    pub heap_probe_cost: f64,
    pub scan_pages_read: u64,
    pub policy_calls: u64,
    pub split_pct_sum: u64,
    pub gc_budget_sum: u64,
}

impl SimMetrics {
    /// Dimensionless composite cost normalized against a reference `DefaultPgPolicy` run
    /// on the exact same trajectory. Accounts for WAL, leaf+internal space, tree height +
    /// range-scan page reads, and warm/cold heap probe cost.
    pub fn normalized_cost(&self, base: &SimMetrics) -> f64 {
        let wal_r = (self.wal_bytes as f64) / (base.wal_bytes.max(1) as f64);

        let total_space = self.avg_leaf_pages + (self.internal_pages as f64) * 1.15;
        let base_space = base.avg_leaf_pages + (base.internal_pages as f64) * 1.15;
        let space_r = total_space / base_space.max(1.0);

        // Descent + scan read cost reflects BOTH leaf scan pages AND extra tree_level descents!
        let level_extra = (self.tree_level as f64 - base.tree_level as f64).max(0.0);
        let read_r = ((self.scan_pages_read.max(1) as f64) / (base.scan_pages_read.max(1) as f64))
            + 0.08 * level_extra;

        let probe_scale = (base.splits.max(10) as f64) * 48.0;
        let probe_delta = (self.heap_probe_cost - base.heap_probe_cost) / probe_scale;
        let probe_term = (1.0 + probe_delta).max(0.0);

        let raw = 0.34 * wal_r + 0.32 * space_r + 0.24 * read_r + 0.10 * probe_term;

        // Asymmetric regression guardrail protects BIGSERIAL / UUIDv4 / OOD worst cases.
        let excess = (raw - 1.02).max(0.0);
        raw + 3.0 * excess * excess
    }
}

/// Counterfactual supervised sample harvested from 1-step offline lookahead on 11D Rheostat.
#[derive(Clone, Copy, Debug)]
pub struct CounterfactualSample {
    pub feat: [i16; IN_DIM],
    pub target_out0: f64, // target gc_logit in real Q8.7 units (1.0 == 128)
    pub target_out1: f64, // target split_logit in real Q8.7 units (0.0 == 50%, +1 == 90%, -1 == 10%)
    pub weight: f64,      // importance weight (higher on high-contrast / varlen / dead states)
}

#[inline]
fn compute_separator_bytes(
    last_left: &LeafItem,
    first_right: &LeafItem,
    prefix_trunc_depth: f64,
) -> usize {
    // PG suffix truncation: if leading key/prefix group differs, trailing variable-length
    // attributes are truncated away cleanly -> compact 20..28 B separator!
    if last_left.prefix_group != first_right.prefix_group {
        return 24;
    }
    // Same leading group: truncation depends on shared prefix depth `pi_pfx`.
    // When pi_pfx ~= 0 (high-entropy giant suffix), separator stays near full width!
    let base_hdr = 24.0;
    let payload = ((first_right.bytes as f64) - base_hdr).max(0.0);
    let kept = base_hdr + (1.0 - prefix_trunc_depth.clamp(0.0, 1.0) * 0.72) * payload;
    (kept.round() as usize).clamp(20, USABLE_PAGE_BYTES / 3)
}

fn compute_internal_tree_stats(pages: &[LeafPage]) -> (u64, u32) {
    let mut sep_bytes_sum: u64 = 0;
    let mut live_leaves: u64 = 0;
    for p in pages {
        if p.deleted {
            continue;
        }
        live_leaves += 1;
        // Each non-rightmost leaf contributes its high_key separator to level-1 internal pages;
        // rightmost leaf contributes a minimal 16B downlink.
        sep_bytes_sum += if p.is_rightmost {
            16
        } else {
            p.high_key_bytes.max(20) as u64
        };
    }
    if live_leaves <= 1 {
        return (0, 1);
    }
    let avg_sep = ((sep_bytes_sum as f64) / (live_leaves as f64)).max(20.0);
    let usable_internal = (USABLE_PAGE_BYTES as f64) * 0.70; // PG BTREE_NONLEAF_FILLFACTOR = 70%
    let mut level_pages = ((sep_bytes_sum as f64) / usable_internal).ceil().max(1.0) as u64;
    let mut total_internal: u64 = level_pages;
    let mut tree_level: u32 = 2; // 1 leaf + 1 root
    while level_pages > 1 && tree_level < 8 {
        let next_bytes = (level_pages as f64) * avg_sep;
        level_pages = (next_bytes / usable_internal).ceil().max(1.0) as u64;
        total_internal += level_pages;
        tree_level += 1;
    }
    (total_internal, tree_level)
}

#[inline]
fn bytes_before_pos(items: &[LeafItem], pos: usize) -> u32 {
    if pos == 0 {
        return 0;
    }
    let mut acc: u32 = 0;
    for it in &items[..pos.min(items.len())] {
        acc += it.bytes as u32;
    }
    acc
}

pub fn run_simulation<P: Policy>(traj: &Trajectory, policy: &P) -> SimMetrics {
    run_simulation_inner(traj, policy, None)
}

/// Run simulation while harvesting counterfactual 1-step lookahead labels for STE-QAT warm-start.
pub fn harvest_counterfactuals<P: Policy>(
    traj: &Trajectory,
    policy: &P,
    out: &mut Vec<CounterfactualSample>,
) -> SimMetrics {
    run_simulation_inner(traj, policy, Some(out))
}

fn run_simulation_inner<P: Policy>(
    traj: &Trajectory,
    policy: &P,
    mut cf_out: Option<&mut Vec<CounterfactualSample>>,
) -> SimMetrics {
    let mut pages: Vec<LeafPage> = Vec::with_capacity(1024);
    pages.push(LeafPage::new(0, true, true, 24));

    let mut tree: BTreeMap<(u64, u32), usize> = BTreeMap::new();
    tree.insert((u64::MAX, u32::MAX), 0);

    let mut leftmost_id: usize = 0;
    let mut live_leaf_pages: u64 = 1;
    let mut row_alive: Vec<bool> = vec![false; (traj.max_row_id as usize) + 2];
    let mut max_heap_blk: u32 = 0;

    let mut wal_bytes: u64 = 0;
    let mut wal_fpi_count: u64 = 0;
    let mut wal_records: u64 = 0;
    let mut redo_rec_ptr: u64 = 0;
    let mut global_full_seq: u32 = 0;

    let mut splits: u64 = 0;
    let mut gc_cancels: u64 = 0;
    let mut deleted_pages: u64 = 0;
    let mut heap_blocks_probed: u64 = 0;
    let mut heap_probe_cost: f64 = 0.0;
    let mut scan_pages_read: u64 = 0;
    let mut policy_calls: u64 = 0;
    let mut split_pct_sum: u64 = 0;
    let mut gc_budget_sum: u64 = 0;

    let mut leaf_page_samples: u64 = 0;
    let mut leaf_page_sample_sum: f64 = 0.0;

    let mut blk_groups: HashMap<u32, (u32, bool)> = HashMap::with_capacity(256);
    let mut blk_order: Vec<(u32, u32, bool)> = Vec::with_capacity(256);

    let emit_page_wal = |page_lsn: &mut u64,
                         record_bytes: u64,
                         wal_bytes: &mut u64,
                         wal_fpi_count: &mut u64,
                         wal_records: &mut u64,
                         redo_rec_ptr: u64| {
        if *page_lsn < redo_rec_ptr {
            *wal_bytes += BLCKSZ as u64;
            *wal_fpi_count += 1;
        }
        *wal_bytes += record_bytes;
        *wal_records += 1;
        *page_lsn = *wal_bytes;
    };

    let ckpt_interval = traj.ckpt_op_interval.max(1000);
    let total_heap_blks_est = (traj.max_row_id / traj.rows_per_heap_blk.max(1)).max(16);
    let warm_heap_window = (total_heap_blks_est / 5).clamp(16, 96);

    for (op_idx, &op) in traj.ops.iter().enumerate() {
        if op_idx > 0 && (op_idx % ckpt_interval) == 0 {
            redo_rec_ptr = wal_bytes;
        }

        if (op_idx & 255) == 255 {
            leaf_page_samples += 1;
            leaf_page_sample_sum += live_leaf_pages as f64;
        }

        // Periodic PG `btvacuumcleanup` / `_bt_pagedel` on 100%-dead non-rightmost pages.
        if op_idx > 0 && (op_idx % 2000) == 0 {
            let mut to_unlink = Vec::new();
            for (pid, p) in pages.iter().enumerate() {
                if !p.deleted
                    && !p.is_rightmost
                    && !p.items.is_empty()
                    && p.items.iter().all(|it| !row_alive[it.row_id as usize])
                {
                    to_unlink.push(pid);
                }
            }
            for pid in to_unlink {
                emit_page_wal(
                    &mut pages[pid].lsn,
                    64,
                    &mut wal_bytes,
                    &mut wal_fpi_count,
                    &mut wal_records,
                    redo_rec_ptr,
                );
                unlink_empty_page(
                    &mut pages,
                    &mut tree,
                    &mut leftmost_id,
                    &mut live_leaf_pages,
                    &mut deleted_pages,
                    pid,
                );
            }
        }

        match op {
            SimOp::Delete { row_id } => {
                row_alive[row_id as usize] = false;
            }

            SimOp::RangeScan {
                start_key,
                target_live,
            } => {
                let Some((&_hk, &start_pid)) = tree.range((start_key, 0)..).next() else {
                    continue;
                };
                let mut cur = Some(start_pid);
                let mut found: u32 = 0;
                let mut first_page = true;
                while let Some(pid) = cur {
                    scan_pages_read += 1;
                    let page = &mut pages[pid];
                    let start_idx = if first_page {
                        first_page = false;
                        page.items.partition_point(|it| it.key < start_key)
                    } else {
                        0
                    };
                    for it in &mut page.items[start_idx..] {
                        if row_alive[it.row_id as usize] {
                            found += 1;
                            if found >= target_live {
                                break;
                            }
                        } else {
                            it.lp_dead = true;
                        }
                    }
                    if found >= target_live {
                        break;
                    }
                    cur = page.right_sib;
                }
            }

            SimOp::QueueHeadScan { target_live } => {
                let mut cur = Some(leftmost_id);
                let mut found: u32 = 0;
                while let Some(pid) = cur {
                    if pages[pid].deleted {
                        cur = pages[pid].right_sib;
                        continue;
                    }
                    scan_pages_read += 1;
                    let page = &mut pages[pid];
                    for it in &mut page.items {
                        if row_alive[it.row_id as usize] {
                            found += 1;
                            if found >= target_live {
                                break;
                            }
                        } else {
                            it.lp_dead = true;
                        }
                    }
                    if found >= target_live {
                        break;
                    }
                    cur = page.right_sib;
                }
            }

            SimOp::Insert {
                key,
                row_id,
                tuple_bytes,
                prefix_group,
                index_unchanged,
            } => {
                row_alive[row_id as usize] = true;
                let tid_blk = row_id / traj.rows_per_heap_blk;
                if tid_blk > max_heap_blk {
                    max_heap_blk = tid_blk;
                }

                let item_total_bytes = (tuple_bytes as usize) + LINE_PTR_BYTES;
                let pid = *tree
                    .range((key, row_id)..)
                    .next()
                    .expect("rightmost page always covers MAX")
                    .1;

                let pos = pages[pid]
                    .items
                    .partition_point(|it| (it.key, it.row_id) < (key, row_id));
                let firstdata = pages[pid].firstdata();
                let newitemoff = firstdata + (pos as u16);

                // ABI v2: cumulative byte-space offset with O(1) endpoint fast paths!
                let norm_byte_q7 = if pos == 0 {
                    0
                } else if pos >= pages[pid].items.len() {
                    128
                } else {
                    let b_before = bytes_before_pos(&pages[pid].items, pos);
                    let used_data = pages[pid].data_bytes() as u32;
                    norm_byte_off_q7(b_before, used_data)
                };
                let unch_q7: i16 = if index_unchanged { 128 } else { 0 };

                pages[pid]
                    .dyn_slot
                    .on_insert(newitemoff, norm_byte_q7, unch_q7);

                let new_item = LeafItem {
                    key,
                    row_id,
                    tid_blk,
                    bytes: item_total_bytes as u16,
                    prefix_group,
                    lp_dead: false,
                    is_posting: false,
                };

                if pages[pid].free_space() >= item_total_bytes {
                    pages[pid].items.insert(pos, new_item);
                    pages[pid].used_bytes += item_total_bytes;
                    emit_page_wal(
                        &mut pages[pid].lsn,
                        56 + tuple_bytes as u64,
                        &mut wal_bytes,
                        &mut wal_fpi_count,
                        &mut wal_records,
                        redo_rec_ptr,
                    );
                    continue;
                }

                // === FULL PAGE SLOW PATH ===
                global_full_seq = global_full_seq.wrapping_add(1);

                // Step A: Capture pre-pass LP_DEAD stats.
                let (pre_lp_dead_ratio, pre_dead_skew) = {
                    let p = &pages[pid];
                    let n = p.items.len().max(1);
                    let mid = n / 2;
                    let mut left_dead: i32 = 0;
                    let mut right_dead: i32 = 0;
                    for (idx, it) in p.items.iter().enumerate() {
                        if it.lp_dead {
                            if idx < mid {
                                left_dead += 1;
                            } else {
                                right_dead += 1;
                            }
                        }
                    }
                    let total_dead = left_dead + right_dead;
                    let ratio = ((128 * total_dead) / (n as i32)).clamp(0, 128) as i16;
                    let skew = if total_dead == 0 {
                        0
                    } else {
                        ((128 * (left_dead - right_dead)) / total_dead).clamp(-128, 128) as i16
                    };
                    (ratio, skew)
                };

                // Step B: Free `_bt_simpledel_pass` on LP_DEAD items.
                {
                    let p = &mut pages[pid];
                    let before_len = p.items.len();
                    let mut freed = 0usize;
                    p.items.retain(|it| {
                        if it.lp_dead {
                            freed += it.bytes as usize;
                            false
                        } else {
                            true
                        }
                    });
                    let removed = before_len - p.items.len();
                    if removed > 0 {
                        p.used_bytes -= freed;
                        emit_page_wal(
                            &mut p.lsn,
                            64 + (removed as u64) * 2,
                            &mut wal_bytes,
                            &mut wal_fpi_count,
                            &mut wal_records,
                            redo_rec_ptr,
                        );
                    }
                }

                if pages[pid].free_space() >= item_total_bytes {
                    let p = &mut pages[pid];
                    p.dyn_slot.last_full_seq = global_full_seq;
                    let new_pos = p
                        .items
                        .partition_point(|it| (it.key, it.row_id) < (key, row_id));
                    p.items.insert(new_pos, new_item);
                    p.used_bytes += item_total_bytes;
                    emit_page_wal(
                        &mut p.lsn,
                        56 + tuple_bytes as u64,
                        &mut wal_bytes,
                        &mut wal_fpi_count,
                        &mut wal_records,
                        redo_rec_ptr,
                    );
                    continue;
                }

                // Step C: Extract exact ABI v2 16-feature vector & invoke 2D policy.
                let feat = extract_features_v2(
                    &pages[pid],
                    key,
                    row_id,
                    item_total_bytes as u32,
                    unch_q7,
                    pre_lp_dead_ratio,
                    pre_dead_skew,
                    global_full_seq,
                    redo_rec_ptr,
                );

                // Optional Stage 2A counterfactual 1-step lookahead harvesting.
                if let Some(samples) = cf_out.as_deref_mut() {
                    let cf = compute_counterfactual_label(
                        &pages[pid],
                        &feat,
                        new_item,
                        index_unchanged,
                        &row_alive,
                        max_heap_blk,
                        warm_heap_window,
                        traj.prefix_trunc_depth,
                        &traj.ops[op_idx + 1..],
                    );
                    samples.push(cf);
                }

                pages[pid].dyn_slot.last_full_seq = global_full_seq;

                let action = policy.decide(&feat);
                policy_calls += 1;
                gc_budget_sum += action.gc_max_blocks.max(0) as u64;
                split_pct_sum += action.split_pct.clamp(10, 90) as u64;

                // Action 1: Dynamic bottom-up heap probing (`gc_max_blocks`).
                let mut gc_performed = false;
                if action.gc_max_blocks > 0 {
                    gc_performed = true;
                    blk_groups.clear();
                    blk_order.clear();

                    {
                        let p = &pages[pid];
                        for (idx, it) in p.items.iter().enumerate() {
                            let is_dup = it.is_posting
                                || (idx > 0 && p.items[idx - 1].key == it.key)
                                || (idx + 1 < p.items.len() && p.items[idx + 1].key == it.key);
                            let e = blk_groups.entry(it.tid_blk).or_insert((0, false));
                            e.0 += 1;
                            e.1 |= is_dup;
                        }
                    }

                    for (&blk, &(cnt, has_dup)) in &blk_groups {
                        blk_order.push((blk, cnt, has_dup));
                    }
                    blk_order.sort_unstable_by(|a, b| {
                        b.2.cmp(&a.2)
                            .then_with(|| b.1.cmp(&a.1))
                            .then_with(|| a.0.cmp(&b.0))
                    });

                    let probe_limit = (action.gc_max_blocks as usize).min(blk_order.len());
                    blk_groups.clear();
                    let mut warm_probe_cost = 0.0f64;
                    let mut cold_probe_cost = 0.0f64;
                    for &(blk, cnt, has_dup) in &blk_order[..probe_limit] {
                        blk_groups.insert(blk, (cnt, has_dup));
                        heap_blocks_probed += 1;
                        let is_warm = max_heap_blk.saturating_sub(blk) <= warm_heap_window;
                        if is_warm {
                            warm_probe_cost += 1.0;
                        } else {
                            cold_probe_cost += 3.0;
                        }
                    }

                    let mut reclaimed_tuples: u32 = 0;
                    let mut freed_bytes: usize = 0;
                    {
                        let p = &mut pages[pid];
                        p.items.retain(|it| {
                            if blk_groups.contains_key(&it.tid_blk)
                                && !row_alive[it.row_id as usize]
                            {
                                reclaimed_tuples += 1;
                                freed_bytes += it.bytes as usize;
                                false
                            } else {
                                true
                            }
                        });
                        p.used_bytes -= freed_bytes;
                        // ABI v2: pass exact `freed_bytes` (NOT tuple count)!
                        p.dyn_slot.on_gc(probe_limit as u32, freed_bytes as u32);

                        if reclaimed_tuples > 0 {
                            emit_page_wal(
                                &mut p.lsn,
                                64 + (reclaimed_tuples as u64) * 4,
                                &mut wal_bytes,
                                &mut wal_fpi_count,
                                &mut wal_records,
                                redo_rec_ptr,
                            );
                        }
                    }

                    let cancelled = pages[pid].free_space() >= item_total_bytes;
                    // Realistic PG 18 heap-probe cost:
                    // - indexUnchanged warm hit gets 0.45x buffer-pinned hot-chain discount.
                    // - Low-byte-yield GC that fails to cancel the split pays extra WAL/thrash penalty!
                    let hot_mult = if index_unchanged { 0.45 } else { 1.0 };
                    if freed_bytes == 0 {
                        heap_probe_cost += warm_probe_cost * 1.5 * hot_mult + cold_probe_cost * 3.0;
                    } else if !cancelled {
                        // Deleted tiny tuples but still couldn't fit incoming giant key -> thrash!
                        heap_probe_cost += warm_probe_cost * 1.8 + cold_probe_cost * 2.5;
                    } else {
                        heap_probe_cost += warm_probe_cost * hot_mult + cold_probe_cost;
                    }

                    if cancelled {
                        gc_cancels += 1;
                        let p = &mut pages[pid];
                        let new_pos = p
                            .items
                            .partition_point(|it| (it.key, it.row_id) < (key, row_id));
                        p.items.insert(new_pos, new_item);
                        p.used_bytes += item_total_bytes;
                        emit_page_wal(
                            &mut p.lsn,
                            56 + tuple_bytes as u64,
                            &mut wal_bytes,
                            &mut wal_fpi_count,
                            &mut wal_records,
                            redo_rec_ptr,
                        );
                        continue;
                    }
                }

                // Optional PG Posting List deduplication pass (when `dedup_enabled` / allequalimage).
                if traj.dedup_enabled {
                    let freed = run_posting_dedup_pass(&mut pages[pid]);
                    if freed > 0 {
                        emit_page_wal(
                            &mut pages[pid].lsn,
                            72 + (freed as u64) / 8,
                            &mut wal_bytes,
                            &mut wal_fpi_count,
                            &mut wal_records,
                            redo_rec_ptr,
                        );
                        if pages[pid].free_space() >= item_total_bytes {
                            let p = &mut pages[pid];
                            let new_pos = p
                                .items
                                .partition_point(|it| (it.key, it.row_id) < (key, row_id));
                            p.items.insert(new_pos, new_item);
                            p.used_bytes += item_total_bytes;
                            emit_page_wal(
                                &mut p.lsn,
                                56 + tuple_bytes as u64,
                                &mut wal_bytes,
                                &mut wal_fpi_count,
                                &mut wal_records,
                                redo_rec_ptr,
                            );
                            continue;
                        }
                    }
                }

                // Action 2: Page Split targeting `split_pct` within legal PG byte bounds,
                // honoring PG's 5% `_bt_defaultinterval` suffix-truncation sweet spot.
                splits += 1;
                let split_pct = action.split_pct.clamp(10, 90) as usize;

                let mut combined = std::mem::take(&mut pages[pid].items);
                let ins_pos = combined.partition_point(|it| (it.key, it.row_id) < (key, row_id));
                combined.insert(ins_pos, new_item);

                let total_items_bytes: usize = combined.iter().map(|it| it.bytes as usize).sum();
                let was_rightmost = pages[pid].is_rightmost;
                let right_hk_bytes = if was_rightmost {
                    0
                } else {
                    pages[pid].high_key_bytes
                };

                let (best_split_idx, left_hk_bytes) = choose_pg_split_point(
                    &combined,
                    total_items_bytes,
                    right_hk_bytes,
                    split_pct,
                    traj.prefix_trunc_depth,
                );

                let right_items = combined.split_off(best_split_idx);
                let left_items = combined;
                let new_high_key = (right_items[0].key, right_items[0].row_id);
                let old_high_key = pages[pid].high_key;
                let old_right_sib = pages[pid].right_sib;

                let left_items_bytes: usize = left_items.iter().map(|it| it.bytes as usize).sum();
                let right_items_bytes: usize = right_items.iter().map(|it| it.bytes as usize).sum();

                let right_id = pages.len();
                let right_dyn = pages[pid]
                    .dyn_slot
                    .on_split(right_id as u64 + 1, !gc_performed);

                {
                    let left = &mut pages[pid];
                    left.min_key = left_items[0].key;
                    left.items = left_items;
                    left.high_key = new_high_key;
                    left.is_rightmost = false;
                    left.high_key_bytes = left_hk_bytes;
                    left.used_bytes = left_hk_bytes + left_items_bytes;
                    left.right_sib = Some(right_id);
                }

                let mut right_page =
                    LeafPage::new(right_id, was_rightmost, false, right_hk_bytes);
                right_page.min_key = right_items[0].key;
                right_page.high_key = old_high_key;
                right_page.left_sib = Some(pid);
                right_page.right_sib = old_right_sib;
                right_page.items = right_items;
                right_page.used_bytes = right_hk_bytes + right_items_bytes;
                right_page.dyn_slot = right_dyn;

                if let Some(old_r) = old_right_sib {
                    pages[old_r].left_sib = Some(right_id);
                    emit_page_wal(
                        &mut pages[old_r].lsn,
                        32,
                        &mut wal_bytes,
                        &mut wal_fpi_count,
                        &mut wal_records,
                        redo_rec_ptr,
                    );
                }

                emit_page_wal(
                    &mut pages[pid].lsn,
                    80 + (right_items_bytes as u64) + (left_hk_bytes as u64),
                    &mut wal_bytes,
                    &mut wal_fpi_count,
                    &mut wal_records,
                    redo_rec_ptr,
                );
                right_page.lsn = wal_bytes;

                tree.remove(&old_high_key);
                tree.insert(new_high_key, pid);
                tree.insert(old_high_key, right_id);

                pages.push(right_page);
                live_leaf_pages += 1;
            }
        }
    }

    let mut final_pages: u64 = 0;
    let mut density_sum: f64 = 0.0;
    let mut live_density_sum: f64 = 0.0;
    for p in &pages {
        if p.deleted {
            continue;
        }
        final_pages += 1;
        density_sum += (p.used_bytes as f64) / (USABLE_PAGE_BYTES as f64);
        let live_bytes: usize = p
            .items
            .iter()
            .filter(|it| row_alive[it.row_id as usize])
            .map(|it| it.bytes as usize)
            .sum();
        live_density_sum += (live_bytes as f64) / (USABLE_PAGE_BYTES as f64);
    }

    let (internal_pages, tree_level) = compute_internal_tree_stats(&pages);
    let avg_leaf_pages = if leaf_page_samples > 0 {
        leaf_page_sample_sum / (leaf_page_samples as f64)
    } else {
        final_pages as f64
    };

    SimMetrics {
        wal_bytes,
        wal_fpi_count,
        wal_records,
        final_leaf_pages: final_pages,
        internal_pages,
        tree_level,
        avg_leaf_pages,
        deleted_pages,
        avg_leaf_density: density_sum / (final_pages.max(1) as f64),
        live_tuple_density: live_density_sum / (final_pages.max(1) as f64),
        splits,
        gc_cancels,
        heap_blocks_probed,
        heap_probe_cost,
        scan_pages_read,
        policy_calls,
        split_pct_sum,
        gc_budget_sum,
    }
}

/// Faithful model of PG `_bt_findsplitloc` + `_bt_defaultinterval` (5% byte tolerance window):
/// picks the shortest suffix-truncated separator key within 5% of `split_pct`!
fn choose_pg_split_point(
    combined: &[LeafItem],
    total_items_bytes: usize,
    right_hk_bytes: usize,
    split_pct: usize,
    prefix_trunc_depth: f64,
) -> (usize, usize) {
    let target_left_bytes = (USABLE_PAGE_BYTES * split_pct) / 100;
    let tolerance = (USABLE_PAGE_BYTES * 5) / 100; // LEAF_SPLIT_DISTANCE = 0.050

    let mut best_k = combined.len() / 2;
    let mut best_hk = 24usize;
    let mut min_err = usize::MAX;
    let mut prefix_bytes = 0usize;

    // Pass 1: find space-optimal split error
    let mut legal: Vec<(usize, usize, usize)> = Vec::with_capacity(combined.len());
    for k in 1..combined.len() {
        prefix_bytes += combined[k - 1].bytes as usize;
        let sep_hk = compute_separator_bytes(&combined[k - 1], &combined[k], prefix_trunc_depth);
        let left_used = sep_hk + prefix_bytes;
        let right_used = right_hk_bytes + (total_items_bytes - prefix_bytes);
        if left_used <= USABLE_PAGE_BYTES && right_used <= USABLE_PAGE_BYTES {
            let err = left_used.abs_diff(target_left_bytes);
            if err < min_err {
                min_err = err;
                best_k = k;
                best_hk = sep_hk;
            }
            legal.push((k, err, sep_hk));
        }
    }

    // Pass 2: within `min_err + tolerance`, prefer smallest separator key (PG suffix truncation!)
    let mut chosen_k = best_k;
    let mut chosen_hk = best_hk;
    let mut chosen_err = min_err;
    for (k, err, sep_hk) in legal {
        if err <= min_err.saturating_add(tolerance) {
            if sep_hk < chosen_hk || (sep_hk == chosen_hk && err < chosen_err) {
                chosen_k = k;
                chosen_hk = sep_hk;
                chosen_err = err;
            }
        }
    }
    (chosen_k, chosen_hk)
}

/// Compact duplicate-key runs into Posting List space (6B per extra TID instead of full tuple).
fn run_posting_dedup_pass(page: &mut LeafPage) -> usize {
    let mut freed = 0usize;
    for i in 1..page.items.len() {
        if page.items[i].key == page.items[i - 1].key && page.items[i].bytes > 10 {
            let old = page.items[i].bytes as usize;
            let shrunk = 8usize; // ~6B ItemPointerData + small overhead
            if old > shrunk {
                page.items[i].bytes = shrunk as u16;
                page.items[i].is_posting = true;
                page.items[i - 1].is_posting = true;
                freed += old - shrunk;
            }
        }
    }
    page.used_bytes = page.used_bytes.saturating_sub(freed);
    freed
}

fn unlink_empty_page(
    pages: &mut [LeafPage],
    tree: &mut BTreeMap<(u64, u32), usize>,
    leftmost_id: &mut usize,
    live_leaf_pages: &mut u64,
    deleted_pages: &mut u64,
    pid: usize,
) {
    if pages[pid].deleted || pages[pid].is_rightmost {
        return;
    }
    let hk = pages[pid].high_key;
    let lsib = pages[pid].left_sib;
    let rsib = pages[pid].right_sib;

    pages[pid].deleted = true;
    tree.remove(&hk);

    if let Some(l) = lsib {
        pages[l].right_sib = rsib;
    }
    if let Some(r) = rsib {
        pages[r].left_sib = lsib;
        if pid == *leftmost_id {
            pages[r].is_leftmost = true;
            *leftmost_id = r;
        }
    }
    *live_leaf_pages = live_leaf_pages.saturating_sub(1);
    *deleted_pages += 1;
}

/// Extract exact ABI v2 16-dimensional Q8.7 feature vector.
#[allow(clippy::too_many_arguments)]
fn extract_features_v2(
    page: &LeafPage,
    ins_key: u64,
    ins_row_id: u32,
    newitemsz: u32,
    unch_q7: i16,
    pre_lp_dead_ratio: i16,
    pre_dead_skew: i16,
    global_full_seq: u32,
    redo_rec_ptr: u64,
) -> [i16; IN_DIM] {
    let n_items = page.items.len().max(1);
    let pos = page
        .items
        .partition_point(|it| (it.key, it.row_id) < (ins_key, ins_row_id));

    // Feature 0: norm_byte_off in [0, 128]
    let feat0 = if pos == 0 {
        0
    } else if pos >= page.items.len() {
        128
    } else {
        norm_byte_off_q7(bytes_before_pos(&page.items, pos), page.data_bytes() as u32)
    };

    let slot = &page.dyn_slot;
    let feat1 = (slot.ema_off_q11 >> 4) as i16;
    let feat2 = (slot.ema_var_q11 >> 4) as i16;
    let feat3 = slot.streak;
    let feat4 = if page.is_rightmost { 128 } else { 0 };
    let feat5 = if page.is_leftmost { 128 } else { 0 };

    let mut dup_items: usize = 0;
    let mut same_blk_adj: usize = 0;
    for (i, it) in page.items.iter().enumerate() {
        if it.is_posting || (i > 0 && it.key == page.items[i - 1].key) {
            dup_items += 1;
        }
        if i > 0 && it.tid_blk == page.items[i - 1].tid_blk {
            same_blk_adj += 1;
        }
    }
    let feat6 = (((128 * dup_items) / n_items) as i32).clamp(0, 128) as i16;
    // Feature 7 (ABI v2): incoming tuple byte width `clamp((newitemsz + 4) / 8, 0, 128)`
    let feat7 = newitem_size_q7(newitemsz);
    let feat8 = pre_lp_dead_ratio;
    let feat9 = unch_q7;
    let feat10 = (slot.ema_unch_q11 >> 4) as i16;
    // Feature 11 (ABI v2): ema_gc_byte_yield
    let feat11 = (slot.ema_gc_q11 >> 4) as i16;
    let feat12 = pre_dead_skew;
    let feat13 = if n_items <= 1 {
        0
    } else {
        (((128 * same_blk_adj) / (n_items - 1)) as i32).clamp(0, 128) as i16
    };
    let feat14 = cadence_q7(global_full_seq, slot.last_full_seq);
    let feat15 = if page.lsn < redo_rec_ptr { 128 } else { 0 };

    [
        feat0, feat1, feat2, feat3, feat4, feat5, feat6, feat7, feat8, feat9, feat10, feat11,
        feat12, feat13, feat14, feat15,
    ]
}

/// Offline 1-step counterfactual oracle for Stage 2A STE-QAT warm-start.
/// Evaluates both `gc_max_blocks` (exact reclaimed bytes vs `newitemsz`) and `split_pct`
/// (lookahead over future inserts falling into this page's key range + separator size penalty).
#[allow(clippy::too_many_arguments)]
fn compute_counterfactual_label(
    page: &LeafPage,
    feat: &[i16; IN_DIM],
    new_item: LeafItem,
    index_unchanged: bool,
    row_alive: &[bool],
    max_heap_blk: u32,
    warm_heap_window: u32,
    prefix_trunc_depth: f64,
    future_ops: &[SimOp],
) -> CounterfactualSample {
    // --- Part 1: Counterfactual GC budget {0, 4, 16, 64, 128} ---
    let mut blk_map: HashMap<u32, (u32, bool, usize)> = HashMap::with_capacity(64);
    for (idx, it) in page.items.iter().enumerate() {
        let is_dup = it.is_posting
            || (idx > 0 && page.items[idx - 1].key == it.key)
            || (idx + 1 < page.items.len() && page.items[idx + 1].key == it.key);
        let dead_b = if !row_alive[it.row_id as usize] {
            it.bytes as usize
        } else {
            0
        };
        let e = blk_map.entry(it.tid_blk).or_insert((0, false, 0));
        e.0 += 1;
        e.1 |= is_dup;
        e.2 += dead_b;
    }
    let mut blk_order: Vec<(u32, u32, bool, usize)> = blk_map
        .into_iter()
        .map(|(b, (cnt, dup, db))| (b, cnt, dup, db))
        .collect();
    blk_order.sort_unstable_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let needed = (new_item.bytes as usize).saturating_sub(page.free_space());
    let fpi_bonus = if feat[FEAT_FPI_RISK_AFTER_CKPT] > 0 { 0.4 } else { 0.0 };
    let split_base_cost = 1.0 + fpi_bonus;
    let hot_mult = if index_unchanged { 0.45 } else { 1.0 };

    let mut best_gc_cost = split_base_cost;
    let mut best_gc_logit = -0.55f64;

    for &(budget, logit) in &[(4usize, 0.25), (16, 0.75), (64, 1.25), (128, 1.75)] {
        let lim = budget.min(blk_order.len());
        if lim == 0 {
            continue;
        }
        let mut freed = 0usize;
        let mut pcost = 0.0f64;
        for &(blk, _, _, db) in &blk_order[..lim] {
            freed += db;
            let warm = max_heap_blk.saturating_sub(blk) <= warm_heap_window;
            pcost += if warm { 0.018 * hot_mult } else { 0.065 };
        }
        let cost = if freed >= needed {
            // Cancelled the split! Extra reward for freeing multiple incoming items' worth.
            let extra_headroom = ((freed - needed) as f64 / (USABLE_PAGE_BYTES as f64)).min(0.45);
            0.12 + pcost - 0.50 * extra_headroom
        } else {
            // Failed to cancel split: paid probe + delete WAL AND still split!
            split_base_cost + pcost * 2.0 + if freed > 0 { 0.18 } else { 0.05 }
        };
        if cost < best_gc_cost {
            best_gc_cost = cost;
            best_gc_logit = logit;
        }
    }

    // --- Part 2: Counterfactual split_pct {10..90} using next 64 local-range inserts ---
    let mut combined = page.items.clone();
    let ins_pos = combined.partition_point(|it| (it.key, it.row_id) < (new_item.key, new_item.row_id));
    combined.insert(ins_pos, new_item);
    let total_items_bytes: usize = combined.iter().map(|it| it.bytes as usize).sum();
    let right_hk_bytes = if page.is_rightmost { 0 } else { page.high_key_bytes };

    let lo_key = if page.is_leftmost { 0 } else { page.min_key };
    let hi_key = page.high_key.0;
    let mut future_local: Vec<(u64, usize)> = Vec::with_capacity(64);
    for &fop in future_ops.iter().take(4000) {
        if let SimOp::Insert { key, tuple_bytes, .. } = fop {
            if key >= lo_key && key <= hi_key {
                future_local.push((key, tuple_bytes as usize + LINE_PTR_BYTES));
                if future_local.len() >= 64 {
                    break;
                }
            }
        }
    }

    let mut best_pct = if page.is_rightmost { 90usize } else { 50usize };
    let mut best_split_score = f64::INFINITY;

    for pct in (10usize..=90).step_by(10) {
        let (k, sep_hk) = choose_pg_split_point(
            &combined,
            total_items_bytes,
            right_hk_bytes,
            pct,
            prefix_trunc_depth,
        );
        let split_key = combined[k].key;
        let left_bytes: usize = sep_hk + combined[..k].iter().map(|it| it.bytes as usize).sum::<usize>();
        let right_bytes: usize =
            right_hk_bytes + combined[k..].iter().map(|it| it.bytes as usize).sum::<usize>();
        let left_free = USABLE_PAGE_BYTES.saturating_sub(left_bytes) as f64;
        let right_free = USABLE_PAGE_BYTES.saturating_sub(right_bytes) as f64;

        let mut fut_l = 0.0f64;
        let mut fut_r = 0.0f64;
        for &(fk, fb) in &future_local {
            if fk < split_key {
                fut_l += fb as f64;
            } else {
                fut_r += fb as f64;
            }
        }

        // Secondary overflow penalty + dead stranded free space + separator bloat penalty!
        let ov_l = (fut_l - left_free).max(0.0) / (USABLE_PAGE_BYTES as f64);
        let ov_r = (fut_r - right_free).max(0.0) / (USABLE_PAGE_BYTES as f64);
        let stranded_l = if fut_l < 1.0 { left_free / (USABLE_PAGE_BYTES as f64) } else { 0.0 };
        let stranded_r = if fut_r < 1.0 { right_free / (USABLE_PAGE_BYTES as f64) } else { 0.0 };
        let sep_pen = (sep_hk as f64) / 256.0 * 0.12;
        // Mild tie-breaker toward 50% when no future local inserts exist
        let tie = ((pct as f64 - 50.0) / 40.0).abs() * 0.01;

        let score = 1.4 * (ov_l + ov_r) + 0.9 * (stranded_l + stranded_r) + sep_pen + tie;
        if score < best_split_score {
            best_split_score = score;
            best_pct = pct;
        }
    }

    let target_out1 = ((best_pct as f64) - 50.0) / 40.0;
    let contrast_w = if best_gc_logit > 0.0 || new_item.bytes >= 200 || best_pct != 50 {
        1.5
    } else {
        1.0
    };

    CounterfactualSample {
        feat: *feat,
        target_out0: best_gc_logit,
        target_out1,
        weight: contrast_w,
    }
}
