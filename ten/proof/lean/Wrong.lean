/- Three wrong statements, each a right one of Second.lean with one thing changed and the same proof. Lean and turbo-lean must refuse all three. Not part of the project's targets. -/
import Second
namespace Wrong
open Second
/-- `column_box` with the start of a neighbour turned round (q/3 columns, q%3 lines instead of q%3 columns, q/3 lines) -/
theorem wrong_neighbour (k r q : Nat) (hk : k < 2) (hr : r < 128) (hq : q < 9) :
    let i := k * 128 + (q / 3 * 24 + q % 3) + (r / 8 * 8 + r % 8)
    let c := (k * 128 + r) / 24; let y := (k * 128 + r) % 24
    i < 312 ∧ (c < 10 → y < 18 → i = puts (c + q % 3) (y + q / 3) ∧ c + q % 3 < 12 ∧ y + q / 3 < 20) := by
  unfold puts; dsimp only; omega
/-- `add96` without the first carry -/
theorem wrong_carry (a b c z : Nat) :
    let s0 := a + z % 2^32; let s1 := b + z / 2^32; let s2 := c + 0 + s1 / 2^32
    value96 (s0 % 2^32) (s1 % 2^32) (s2 % 2^32) = (value96 a b c + z) % 2^96 ∧ s0 % 2^32 < 2^32 ∧ s1 % 2^32 < 2^32 ∧ s2 % 2^32 < 2^32 := by
  dsimp only [value96]
  have p : (0:Nat) < 2^32 := by decide
  have hz := Nat.div_add_mod z (2^32)
  have h0 := Nat.div_add_mod (a + z % 2^32) (2^32)
  have l0 := Nat.mod_lt (a + z % 2^32) p
  generalize (a + z % 2^32) / 2^32 = k0 at *
  generalize (a + z % 2^32) % 2^32 = r0 at *
  have h1 := Nat.div_add_mod (b + z / 2^32) (2^32)
  have l1 := Nat.mod_lt (b + z / 2^32) p
  generalize (b + z / 2^32) / 2^32 = k1 at *
  generalize (b + z / 2^32) % 2^32 = r1 at *
  have h2 := Nat.div_add_mod (c + 0 + k1) (2^32)
  have l2 := Nat.mod_lt (c + 0 + k1) p
  generalize (c + 0 + k1) / 2^32 = k2 at *
  generalize (c + 0 + k1) % 2^32 = r2 at *
  generalize z / 2^32 = z1 at *
  generalize z % 2^32 = z0 at *
  refine ⟨?_, l0, l1, l2⟩
  have e : a + b * 2^32 + c * 2^64 + z = (r0 + r1 * 2^32 + r2 * 2^64) + k2 * 2^96 := by omega
  rw [e, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
/-- `both_sets` for 14 layers too: then four reading warps would never ring the third range's bell -/
theorem wrong_layers (D v g : Nat) (h : 14 ≤ D) (hv : v < 8) (hg : g < 3) : ∃ z, z < D ∧ z % 2 = v / 4 ∧ Start.range z = g := by
  unfold Start.range; exact ⟨g * 6 + 1 + (1 + v / 4) % 2, by omega⟩
end Wrong
