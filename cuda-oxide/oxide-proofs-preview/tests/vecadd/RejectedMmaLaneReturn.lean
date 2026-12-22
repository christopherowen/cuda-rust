/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: lane 0 returns early on one side of a uniform `if`, and the `mma` after both sides then lacks it.
The divergent split does not dominate the `mma`, so its active guard is `.tr`. Only `NoLaneSkips`
sees the missing lane.
-/
namespace RejectedMmaLaneReturn
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 32, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { succs := [(.uniform .none, 1), (.uniform .none, 3)] },
      { succs := [(.coord (.eq (.mod .tx 32) (.const 0)), 2), (.coord (.ne (.mod .tx 32) (.const 0)), 3)] },
      { isReturn := true },
      { ops := [.registerMma true], isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedMmaLaneReturn
