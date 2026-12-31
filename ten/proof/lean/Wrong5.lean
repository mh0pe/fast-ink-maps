/- Two wrong statements, each a right one of Fifth.lean with one thing changed and the same proof. Lean and turbo-lean must refuse both. Not part of the project's targets. -/
import Fifth
namespace Wrong5
open Climb
/-- `cls` without the 1: even lines would take their middle neighbour from the place before -/
def cls' (a j : Nat) : Nat := (a + j) / 2
theorem wrong_place (y : Int) (a j : Nat) (ha : a < 2) (hj : j < 3) : (2 * y + a + j - 1) / 2 = y + a - 1 + cls' a j := by unfold cls'; omega
/-- `below` with even and odd lines exchanged -/
theorem wrong_line (y : Int) (a j : Nat) (ha : a < 2) (hj : j < 3) : (2 * y + a + j - 1) % 2 = ((a + j) % 2 : Nat) := by omega
end Wrong5
