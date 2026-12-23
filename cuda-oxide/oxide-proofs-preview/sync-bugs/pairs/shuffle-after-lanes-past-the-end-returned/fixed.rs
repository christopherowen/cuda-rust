/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `shuffle-after-lanes-past-the-end-returned`, FIXED variant.
//!
//! Each thread adds its right neighbour's number to its own.
//!   A thread past the end takes part with a zero, and only writes nothing.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, block = (64, 1, 1))]
    #[verify(no_oob_idx(input, out), disjoint_writes(out), uniform_barriers)]
    pub fn add_right(input: &[u32], out: &mut [u32]) {
        let gid = thread::index_1d().get();
        let value = if gid < input.len() { input[gid] } else { 0 };
        let sum = value.wrapping_add(warp::shuffle_down(value, 1));
        if gid < out.len() {
            out[gid] = sum;
        }
    }
}
