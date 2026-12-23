/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Contracts.ControlFlow

/-!
# What `LanesMeet` Means for Two Lanes (`CudaOxide.Proofs.ControlFlow.LanesMeet`)

`LanesMeet` speaks about paths in the graph. This file follows two lanes that start together and shows that
they come to the same barriers and warp collectives, equally often and in the same order. Its premise is what
certified uniformity (`MirValidUniSetWith`) says: lanes that arrive together at a uniform split take the same edge.
-/
namespace CudaOxide.Proofs.ControlFlow
open CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.ControlFlow

/-- `Way cfg m u p`: one lane goes from `u` to its next visit of `m`, and `p` lists the blocks in between. -/
inductive Way (cfg : ControlFlowCfg) (m : Nat) : Nat → List Nat → Prop where
  /-- The edge `u -> m`. -/
  | arrive {u : Nat} {cond : BranchCond} (hedge : (cond, m) ∈ (cfg.blockAt u).succs) :
      Way cfg m u []
  /-- An edge `u -> w` to another block, and the way on from there. -/
  | step {u w : Nat} {cond : BranchCond} {p : List Nat}
      (hedge : (cond, w) ∈ (cfg.blockAt u).succs) (hbounds : w < cfg.blocks.length) (hne : w ≠ m)
      (hrest : Way cfg m w p) :
      Way cfg m u (w :: p)

/-- `InStep cfg uni targets meet u p q`: two lanes are together at `u`, and `p` and `q` list the blocks that they
    visit from there on. -/
inductive InStep (cfg : ControlFlowCfg) (uni : Nat → Bool) (targets : List Nat) (meet : Nat → Nat) :
    Nat → List Nat → List Nat → Prop where
  /-- Both stop at `u`. -/
  | stop {u : Nat} : InStep cfg uni targets meet u [u] [u]
  /-- `u` is uniform, so both take the same edge. -/
  | same {u w : Nat} {cond : BranchCond} {p q : List Nat} (huni : uni u = true)
      (hedge : (cond, w) ∈ (cfg.blockAt u).succs) (hbounds : w < cfg.blocks.length)
      (hrest : InStep cfg uni targets meet w p q) :
      InStep cfg uni targets meet u (u :: p) (u :: q)
  /-- `u` is not uniform, and each lane goes its own way to `meet u`. -/
  | apart {u : Nat} {p q p' q' : List Nat} (huni : uni u = false)
      (hp : Way cfg (meet u) u p) (hq : Way cfg (meet u) u q) (hbounds : meet u < cfg.blocks.length)
      (hrest : InStep cfg uni targets meet (meet u) p' q') :
      InStep cfg uni targets meet u (u :: (p ++ p')) (u :: (q ++ q'))
  /-- No target can follow `u`, and each lane goes on by itself. -/
  | done {u : Nat} {p q : List Nat}
      (hnone : ∀ (cond : BranchCond) (w b : Nat), (cond, w) ∈ (cfg.blockAt u).succs → b ∈ targets →
        ¬ PathAvoiding cfg [] w b)
      (hp : ∀ x : Nat, x ∈ p → ∃ (cond : BranchCond) (w : Nat),
        (cond, w) ∈ (cfg.blockAt u).succs ∧ PathAvoiding cfg [] w x)
      (hq : ∀ x : Nat, x ∈ q → ∃ (cond : BranchCond) (w : Nat),
        (cond, w) ∈ (cfg.blockAt u).succs ∧ PathAvoiding cfg [] w x) :
      InStep cfg uni targets meet u (u :: p) (u :: q)

/-- Add one edge at the end of a path. -/
theorem pathAvoiding_snoc {cfg : ControlFlowCfg} {avoid : List Nat} {a u w : Nat} {cond : BranchCond}
    (hp : PathAvoiding cfg avoid a u) (hedge : (cond, w) ∈ (cfg.blockAt u).succs)
    (hbounds : w < cfg.blocks.length) (havoid : w ∉ avoid) :
    PathAvoiding cfg avoid a w := by
  induction hp with
  | refl hb ha => exact .step hb ha hedge (.refl hbounds havoid)
  | step hb ha he _ ih => exact .step hb ha he (ih hedge)

/-- The end of a way is reachable when its start is. -/
theorem Way.reach {cfg : ControlFlowCfg} {m u : Nat} {p : List Nat} (hw : Way cfg m u p)
    (hbounds : m < cfg.blocks.length) (h0 : PathAvoiding cfg [] 0 u) :
    PathAvoiding cfg [] 0 m := by
  induction hw with
  | arrive hedge => exact pathAvoiding_snoc h0 hedge hbounds List.not_mem_nil
  | step hedge hb _ _ ih => exact ih (pathAvoiding_snoc h0 hedge hb List.not_mem_nil)

/-- A block on a way is reached from the way's first edge without passing through `m`. -/
theorem Way.pathAvoiding {cfg : ControlFlowCfg} {m u x : Nat} {p : List Nat} (hw : Way cfg m u p)
    (hx : x ∈ p) :
    ∃ (cond : BranchCond) (w : Nat), (cond, w) ∈ (cfg.blockAt u).succs ∧ PathAvoiding cfg [m] w x := by
  induction hw with
  | arrive _ => contradiction
  | @step u w cond p hedge hb hne _ ih =>
      have hav : w ∉ [m] := fun h => hne (List.mem_singleton.mp h)
      refine ⟨cond, w, hedge, ?_⟩
      rcases List.mem_cons.mp hx with rfl | hx
      · exact .refl hb hav
      · obtain ⟨_, _, hedge', hpath⟩ := ih hx
        exact .step hb hav hedge' hpath

/-- **Lanes that meet come to the same targets, equally often and in the same order.** `meet u` is the meeting
    block that `LanesMeet` gives for each split `u` where lanes can part and a target can follow. -/
theorem same_targets_of_inStep {cfg : ControlFlowCfg} {uni : Nat → Bool} {targets : List Nat}
    {meet : Nat → Nat} {u : Nat} {p q : List Nat}
    (hmeet : ∀ u : Nat, PathAvoiding cfg [] 0 u → uni u = false →
      (∃ (cond : BranchCond) (w b : Nat),
        (cond, w) ∈ (cfg.blockAt u).succs ∧ b ∈ targets ∧ PathAvoiding cfg [] w b) →
      MeetAt cfg targets u (meet u))
    (hsteps : InStep cfg uni targets meet u p q) (h0 : PathAvoiding cfg [] 0 u) :
    p.filter targets.contains = q.filter targets.contains := by
  have hempty : ∀ {l : List Nat}, (∀ x : Nat, x ∈ l → x ∉ targets) → l.filter targets.contains = [] :=
    fun h => List.filter_eq_nil_iff.mpr fun x hx hc => h x hx (List.contains_iff_mem.mp hc)
  induction hsteps with
  | stop => rfl
  | same _ hedge hb _ ih =>
      have := ih (pathAvoiding_snoc h0 hedge hb List.not_mem_nil)
      simp only [List.filter_cons, this]
  | @apart u p q p' q' huni hp hq hb _ ih =>
      have hrest := ih (hp.reach hb h0)
      have hfree : ∀ {l : List Nat}, Way cfg (meet u) u l → l.filter targets.contains = [] := by
        intro l hl
        refine hempty fun x hx hxt => ?_
        obtain ⟨cond, w, hedge, hpath⟩ := hl.pathAvoiding hx
        have hany : PathAvoiding cfg [] w x := by
          clear hx hxt hedge
          induction hpath with
          | refl hb _ => exact .refl hb List.not_mem_nil
          | step hb _ he _ ih => exact .step hb List.not_mem_nil he ih
        exact hmeet u h0 huni ⟨cond, w, x, hedge, hxt, hany⟩ cond w hedge x (Or.inr hxt) hpath
      simp only [List.filter_cons, List.filter_append, hfree hp, hfree hq, hrest]
  | @done u p q hnone hp hq =>
      have hfree : ∀ {l : List Nat}, (∀ x : Nat, x ∈ l → ∃ (cond : BranchCond) (w : Nat),
          (cond, w) ∈ (cfg.blockAt u).succs ∧ PathAvoiding cfg [] w x) → l.filter targets.contains = [] :=
        fun hl => hempty fun x hx hxt =>
          let ⟨cond, w, hedge, hpath⟩ := hl x hx
          hnone cond w x hedge hxt hpath
      simp only [List.filter_cons, hfree hp, hfree hq]

/-- `LanesMeet` gives meeting blocks with which every two lanes that start the kernel in step come to the same
    targets, equally often and in the same order. -/
theorem same_targets_of_lanesMeet {cfg : ControlFlowCfg} {uni : Nat → Bool} {targets : List Nat}
    (hmeet : LanesMeet cfg uni targets) (hpos : 0 < cfg.blocks.length) :
    ∃ meet : Nat → Nat, ∀ p q : List Nat, InStep cfg uni targets meet 0 p q →
      p.filter targets.contains = q.filter targets.contains := by
  have hchoice : ∀ u : Nat, ∃ m : Nat, PathAvoiding cfg [] 0 u → uni u = false →
      (∃ (cond : BranchCond) (w b : Nat),
        (cond, w) ∈ (cfg.blockAt u).succs ∧ b ∈ targets ∧ PathAvoiding cfg [] w b) →
      MeetAt cfg targets u m := by
    intro u
    rcases Classical.em (∃ m : Nat, MeetAt cfg targets u m) with ⟨m, hm⟩ | hnone
    · exact ⟨m, fun _ _ _ => hm⟩
    · exact ⟨0, fun h0 huni hnext => absurd (hmeet u h0 huni hnext) hnone⟩
  obtain ⟨meet, hall⟩ := Classical.axiomOfChoice hchoice
  exact ⟨meet, fun _ _ hsteps => same_targets_of_inStep hall hsteps (.refl hpos List.not_mem_nil)⟩

end CudaOxide.Proofs.ControlFlow
