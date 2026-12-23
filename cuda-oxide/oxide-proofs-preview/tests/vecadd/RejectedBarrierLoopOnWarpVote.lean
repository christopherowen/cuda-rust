/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: each warp leaves the loop on its own vote, so the warps come to `sync_threads()` in the loop
unequally often. PTX leaves that undefined for the aligned barrier. The split is in the barrier's own block, which `NoDivergentBypass` skips.
-/
namespace RejectedBarrierLoopOnWarpVote
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 64, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { ops := [.syncThreads, .warpSyncFull, .warpCollective true], succs := [(.warpUniform, 1), (.warpUniform, 0)] },
      { isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedBarrierLoopOnWarpVote
