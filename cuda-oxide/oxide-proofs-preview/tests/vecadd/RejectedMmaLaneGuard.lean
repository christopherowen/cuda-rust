/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: a register `mma.sync.aligned` inside `if lane == 0` runs on one lane, and PTX needs all 32,
so `UniformBarriersCfg` must refuse it.
-/
namespace RejectedMmaLaneGuard
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 32, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { succs := [(.coord (.eq (.mod .tx 32) (.const 0)), 1), (.coord (.ne (.mod .tx 32) (.const 0)), 2)] },
      { ops := [.registerMma true], succs := [(.always, 2)] },
      { isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedMmaLaneGuard
