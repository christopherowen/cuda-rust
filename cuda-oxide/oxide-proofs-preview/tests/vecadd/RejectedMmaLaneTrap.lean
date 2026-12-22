/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: an assert that is not proved redundant can trap one lane before the register `mma`.
-/
namespace RejectedMmaLaneTrap
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 32, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { ops := [.laneMayStop], succs := [(.always, 1)] },
      { ops := [.registerMma true], isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedMmaLaneTrap
