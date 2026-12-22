/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Negative model test: a lane-dependent panic (`mir.unreachable`, a block with no successor) takes a lane away before
the register `mma`, just as a return does.
-/
namespace RejectedMmaLanePanic
open CudaOxide.Mir CudaOxide.Contracts

def cfg : ControlFlow.ControlFlowCfg :=
  { blockDimX := 32, blockDimY := 1, numShared := 0, numBarriers := 0
  , blocks := [
      { succs := [(.uniform .none, 1), (.uniform .none, 3)] },
      { succs := [(.coord (.eq (.mod .tx 32) (.const 0)), 2), (.coord (.ne (.mod .tx 32) (.const 0)), 3)] },
      { },
      { ops := [.registerMma true], isReturn := true } ] }

-- Intentionally false.
theorem false_claim : ControlFlow.UniformBarriersCfg cfg :=
  CudaOxide.Proofs.ControlFlow.uniform_barriers_cfg_of_stateMap
    (inv := CudaOxide.Proofs.ControlFlow.inferStateMap cfg) (by decide)

end RejectedMmaLanePanic
