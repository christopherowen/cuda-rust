/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pair `vote-in-a-loop-that-lanes-leave-apart`, BAD variant.
//!
//! Each warp counts in how many rounds one of its lanes still has work.
//!   BUG: A lane leaves when its own work is done, so the others wait for it at the vote.

use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, block = (64, 1, 1))]
    #[verify(no_oob_idx(input, out), disjoint_writes(out), uniform_barriers)]
    pub fn rounds(input: &[u32], out: &mut [u32]) {
        let gid = thread::index_1d().get();
        let work = if gid < input.len() { input[gid] } else { 0 };
        let mut round = 0u32;
        let mut busy = 0u32;
        loop {
            if warp::any(work > round) {
                busy = busy.wrapping_add(1);
            }
            round = round.wrapping_add(1);
            if work <= round {
                break;
            }
        }
        if gid < out.len() {
            out[gid] = busy;
        }
    }
}
