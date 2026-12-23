/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `barrier-in-a-loop-that-ends-on-a-warp-vote`, FIXED variant.
//!
//! Each thread halves its number until all threads are done, and waits for the block after each step.
//!   The warps leave their votes in shared memory, and every thread reads all of them after the barrier.

use cuda_device::{SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, block = (64, 1, 1))]
    #[verify(no_oob_idx(input, out, MORE), no_data_race(MORE), disjoint_writes(out), uniform_barriers)]
    pub fn halve(input: &[u32], out: &mut [u32]) {
        static mut MORE: SharedArray<u32, 2> = SharedArray::UNINIT;
        let gid = thread::index_1d().get();
        let tid = thread::threadIdx_x() as usize;
        let mut value = if gid < input.len() { input[gid] } else { 0 };
        let mut steps = 0u32;
        let mut busy = 1u32;
        while busy != 0 {
            let more = warp::redux_sync_or(u32::MAX, (value > 1) as u32);
            if warp::lane_id() == 0 {
                MORE[tid / 32] = more;
            }
            thread::sync_threads();
            busy = MORE[0] | MORE[1];
            thread::sync_threads();
            if value > 1 {
                value /= 2;
                steps = steps.wrapping_add(1);
            }
        }
        if gid < out.len() {
            out[gid] = steps;
        }
    }
}
