/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `shuffle-mask-names-lanes-a-short-block-lacks`, BAD variant.
//!
//! A block of 16 threads sums its numbers.
//!   BUG: The mask and the first step are those of 32 lanes, so the lanes read others that don't exist.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(16)]
    #[launch_contract(domain = 1, block = (16, 1, 1))]
    #[verify(no_oob_idx(input, out), disjoint_writes(out), uniform_barriers)]
    pub fn sum(input: &[u32], out: &mut [u32]) {
        let gid = thread::index_1d().get();
        let mut value = if gid < input.len() { input[gid] } else { 0 };
        value = value.wrapping_add(warp::shuffle_xor(value, 16));
        value = value.wrapping_add(warp::shuffle_xor(value, 8));
        value = value.wrapping_add(warp::shuffle_xor(value, 4));
        value = value.wrapping_add(warp::shuffle_xor(value, 2));
        value = value.wrapping_add(warp::shuffle_xor(value, 1));
        if gid < out.len() {
            out[gid] = value;
        }
    }
}
