/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `barrier-in-a-loop-that-ends-on-a-warp-vote`, BAD variant.
//!
//! Each thread halves its number until all threads are done, and waits for the block after each step.
//!   BUG: A vote gives one answer for each warp, so the warps leave the loop after different numbers of
//!   barriers. `sync_threads()` is the aligned barrier, which PTX leaves undefined unless all
//!   threads of the block decide alike.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, block = (64, 1, 1))]
    #[verify(no_oob_idx(input, out), disjoint_writes(out), uniform_barriers)]
    pub fn halve(input: &[u32], out: &mut [u32]) {
        let gid = thread::index_1d().get();
        let mut value = if gid < input.len() { input[gid] } else { 0 };
        let mut steps = 0u32;
        loop {
            thread::sync_threads();
            if !warp::any(value > 1) {
                break;
            }
            value /= 2;
            steps = steps.wrapping_add(1);
        }
        if gid < out.len() {
            out[gid] = steps;
        }
    }
}
