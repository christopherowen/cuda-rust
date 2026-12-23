/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `shuffle-that-only-even-lanes-reach`, BAD variant.
//!
//! Each even lane takes over the number of the odd lane next to it.
//!   BUG: The odd lanes, which have the numbers, don't take part in the shuffle.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, block = (64, 1, 1))]
    #[verify(no_oob_idx(input, out), disjoint_writes(out), uniform_barriers)]
    pub fn from_odd(input: &[u32], out: &mut [u32]) {
        let gid = thread::index_1d().get();
        let mut value = if gid < input.len() { input[gid] } else { 0 };
        if warp::lane_id() % 2 == 0 {
            value = warp::shuffle_xor(value, 1);
        }
        if gid < out.len() {
            out[gid] = value;
        }
    }
}
