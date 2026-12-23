/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: some lanes return before a shuffle, so the lanes that read theirs get undefined results.
-/
namespace RejectedWarpCollectiveLaneReturn
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 64, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { succs := [(.unknown, 1), (.unknown, 2)] },
      { isReturn := true },
      { ops := [.warpCollective true], isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedWarpCollectiveLaneReturn
