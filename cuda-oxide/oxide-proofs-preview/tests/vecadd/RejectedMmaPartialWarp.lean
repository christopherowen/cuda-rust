/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: a block of 48 threads has a warp of 16 lanes, and a register `mma` needs 32 in each warp.
-/
namespace RejectedMmaPartialWarp
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 48, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { ops := [.registerMma true], isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedMmaPartialWarp
