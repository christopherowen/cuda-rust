/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `reduction-mask-names-lanes-that-skip-it`, FIXED variant.
//!
//! Each thread gets the largest number of the warp's first 16 lanes.
//!   All lanes reach the reduction with a full mask, and the others put in a zero.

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
        let value = if gid < input.len() && warp::lane_id() < 16 { input[gid] } else { 0 };
        let value = warp::redux_sync_max_u32(u32::MAX, value);
        thread::sync_threads();
        if gid < out.len() {
            out[gid] = value;
        }
    }
}
