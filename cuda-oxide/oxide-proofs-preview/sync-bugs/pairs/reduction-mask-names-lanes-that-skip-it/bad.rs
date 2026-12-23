/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `reduction-mask-names-lanes-that-skip-it`, BAD variant.
//!
//! Each thread gets the largest number of the warp's first 16 lanes.
//!   BUG: The mask names 16 lanes, and only 8 of them reach the reduction, which waits for the others.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, block = (64, 1, 1))]
    #[verify(no_oob_idx(input, out), disjoint_writes(out), uniform_barriers)]
    pub fn largest(input: &[u32], out: &mut [u32]) {
        let gid = thread::index_1d().get();
        let mut value = if gid < input.len() { input[gid] } else { 0 };
        if warp::lane_id() < 8 {
            value = warp::redux_sync_max_u32(0xFFFF, value);
        }
        thread::sync_threads();
        if gid < out.len() {
            out[gid] = value;
        }
    }
}
