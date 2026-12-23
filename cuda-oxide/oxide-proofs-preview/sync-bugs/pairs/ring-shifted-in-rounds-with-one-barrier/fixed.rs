/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `ring-shifted-in-rounds-with-one-barrier`, FIXED variant.
//!
//! Each block shifts its ring in place, eight times.
//!   FIX: A second barrier separates the writes of a round from the reads of the next one.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    #[verify(no_oob_idx(rings), phase_disjoint_writes(rings), uniform_barriers)]
    pub fn rounds(rings: &mut [u32], by: u32) {
        let _ = lc;
        let block = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        let count = rings.len() / 256;
        let from = (lane + by as usize % 256) % 256;
        let mut round = 0u32;
        while round < 8 {
            let mut word = 0;
            if block < count {
                word = rings[block * 256 + from];
            }
            thread::sync_threads();
            if block < count {
                rings[block * 256 + lane] = word;
            }
            thread::sync_threads();
            round += 1;
        }
    }
}
