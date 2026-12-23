/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: each lane leaves the loop when its own work is done, so the others wait for it at the collective.
-/
namespace RejectedWarpCollectiveLaneLoop
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 64, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { ops := [.warpCollective true], succs := [(.unknown, 1), (.unknown, 0)] },
      { isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedWarpCollectiveLaneLoop
