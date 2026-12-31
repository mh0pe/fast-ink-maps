/- Two wrong statements, each a right one of Fourth.lean with one thing changed and the same proof. Lean and turbo-lean must refuse both. Not part of the project's targets. -/
import Fourth
namespace Wrong4
open Flown
/-- `reg` with the last two instructions of a step sideways taking each other's rows -/
def reg' (dx dy p : Nat) : Nat := if dy = 1 ∧ 0 < dx then (if p = 2 then 0 else if p = 3 then 1 else reg dx dy p) else reg dx dy p
def good' (r : Regs) : List (Nat × Nat × Nat) → Bool
  | [] => true
  | (dx, dy, p) :: l => (r[reg' dx dy p]? == some (dy + rowOf dx dy p, dx)) && good' (after dx dy p r) l
theorem wrong_rows : good' [(0, 0), (1, 0), (2, 0), (3, 0)] steps = true := by decide
/-- `edges_right` with the lower border one row too early -/
theorem wrong_edge (RY RX ry rx y x : Nat) (h1 : ry < RY) (h2 : rx < RX) (h3 : y < 18) (h4 : x < 18) :
    (1 ≤ 16 * ry + y ∧ 16 * ry + y ≤ 16 * RY ∧ 1 ≤ 16 * rx + x ∧ 16 * rx + x ≤ 16 * RX) ↔
    ¬ ((ry = 0 ∧ y = 0) ∨ (ry = RY - 1 ∧ y = 16) ∨ (rx = 0 ∧ x = 0) ∨ (rx = RX - 1 ∧ x = 17)) := by omega
end Wrong4
