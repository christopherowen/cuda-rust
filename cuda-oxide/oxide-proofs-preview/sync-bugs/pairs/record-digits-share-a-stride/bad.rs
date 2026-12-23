/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `record-digits-share-a-stride`, BAD variant.
//!
//! A record has 1152 words: 64 entries of 16 words, one more word for each entry, and padding. A block copies
//! one entry, with a lane per word, from the record that `table[source]` names to the one that
//! `table[target]` names. The index `record * 1152 + word` has two digits, and `word` has two forms.
//!   BUG: `place % 69` lets lane 4 of entry 68 write word 1092, which is also the extra word of lane 16.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (source < table.len(), target < table.len()),
    )]
    #[verify(no_oob_idx(table, records), disjoint_writes(records))]
    pub fn copy_entry(table: &[u32], records: &mut [u32], source: u32, target: u32, place: u32) {
        let _ = lc;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let from = table[source as usize] as usize;
        let to = table[target as usize] as usize;
        let entry = (place % 69) as usize;
        let lane = thread::threadIdx_x() as usize;
        if lane < 17 && from < records.len() / 1152 && to < records.len() / 1152 {
            let word = if lane < 16 { entry * 16 + lane } else { 1024 + entry };
            records[to * 1152 + word] = records[from * 1152 + word];
        }
    }
}
