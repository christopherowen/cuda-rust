/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `ring-word-written-in-two-phases`, BAD variant.
//!
//! Each lane clears its word of the block's ring. After a barrier, lane 0 marks a word.
//!   BUG: Lane 0 marks a word that another lane wrote. The clause covers reads, not a second writer.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    #[verify(no_oob_idx(rings), phase_disjoint_writes(rings), uniform_barriers)]
    pub fn clear(rings: &mut [u32], by: u32) {
        let _ = lc;
        let block = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        let count = rings.len() / 256;
        if block < count {
            rings[block * 256 + lane] = 0;
        }
        thread::sync_threads();
        if lane == 0 && block < count {
            rings[block * 256 + by as usize % 256] = by;
        }
    }
}
