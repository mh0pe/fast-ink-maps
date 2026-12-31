/-!
The rewritten readers, statements from the first writing (`free.cu`) that still hold for the second one (`ten.cu`, `base.h`, `ten.py`): each step gives the same as the released
step in exact arithmetic. What is new in the second writing is in Second.lean. Section 7 is about the first writing only.
Numbers a step works on are whole numbers (`Int`) where the program uses whole numbers, and members of any
field where it uses fractions. No library beyond Lean's own. What rounding does is not proven here, only bounded
where it says so; NVIDIA's convolutions are not modelled.
-/
namespace Rewrite

/-! ## 1. Averages: every place is counted once, in any split over blocks, threads and steps -/

/-- block `b`, row `r`, step `j` read place `b*(rows*J) + r + j*rows` (`gather`, `apply` and every other step of ten.cu that deals out places, see `shares`) -/
def place (rows J b r j : Nat) : Nat := b * (rows * J) + r + j * rows

/-- every place is read by somebody -/
theorem place_onto (rows J v : Nat) (hr : 0 < rows) (hJ : 0 < J) :
    ∃ b r j, r < rows ∧ j < J ∧ place rows J b r j = v := by
  refine ⟨v / (rows * J), v % rows, v % (rows * J) / rows, Nat.mod_lt _ hr, ?_, ?_⟩
  · exact Nat.div_lt_of_lt_mul (Nat.mod_lt _ (Nat.mul_pos hr hJ))
  · have h1 := Nat.div_add_mod v (rows * J)
    have h2 := Nat.div_add_mod (v % (rows * J)) rows
    have h3 : v % (rows * J) % rows = v % rows := Nat.mod_mul_right_mod v rows J
    unfold place; rw [h3] at h2
    rw [Nat.mul_comm (v / (rows * J))]
    rw [Nat.mul_comm (v % (rows * J) / rows)]
    omega

/-- and by nobody else -/
theorem place_once (rows J b r j b' r' j' : Nat) (h : r < rows) (hj : j < J) (h' : r' < rows) (hj' : j' < J)
    (e : place rows J b r j = place rows J b' r' j') : b = b' ∧ r = r' ∧ j = j' := by
  have hr : 0 < rows := by omega
  have split : ∀ b r j, r < rows → j < J →
      place rows J b r j / (rows * J) = b ∧ place rows J b r j % rows = r ∧ place rows J b r j % (rows * J) / rows = j := by
    intro b r j h hj
    have lt : r + j * rows < rows * J := by
      have : (j + 1) * rows ≤ J * rows := Nat.mul_le_mul_right _ hj
      rw [Nat.add_mul, Nat.one_mul] at this; rw [Nat.mul_comm rows J]; omega
    have p : 0 < rows * J := by omega
    have q : place rows J b r j = (r + j * rows) + (rows * J) * b := by unfold place; rw [Nat.mul_comm b]; omega
    refine ⟨?_, ?_, ?_⟩
    · rw [q, Nat.add_mul_div_left _ _ p, Nat.div_eq_of_lt lt]; omega
    · rw [q, Nat.mul_assoc, Nat.add_mul_mod_self_left, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]
    · rw [q, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_right _ _ hr, Nat.div_eq_of_lt h]; omega
  have a := split b r j h hj
  have c := split b' r' j' h' hj'
  rw [e] at a
  exact ⟨a.1.symm.trans c.1, a.2.1.symm.trans c.2.1, a.2.2.symm.trans c.2.2⟩

/-- whole numbers may be added in any order and in any parts -/
theorem sum_any_order {l m : List Int} (h : l.Perm m) : l.sum = m.sum := by
  induction h with
  | nil => rfl
  | cons a _ ih => simp [ih]
  | swap a b l => simp only [List.sum_cons]; omega
  | trans _ _ h1 h2 => exact h1.trans h2
theorem sum_parts (L : List (List Int)) : (L.map List.sum).sum = L.flatten.sum := by
  induction L with
  | nil => rfl
  | cons a t ih => simp [List.sum_append, ih]

/-! ## 2. The sums fit. Shown here for numbers up to 2^31 in size (x in steps of 2^-16, so |x| <= 32768); the second writing marks a square as soon as a number reaches 2^29
(|x| = 8192, base.h; Second.lean, `quick_test`), so it stays well inside. The squares are added in two halves, q^2 = high*2^32 + low, each into a 64-bit sum of its own -/

theorem sum_fits (B : Int) (l : List Int) (h : ∀ q ∈ l, -B ≤ q ∧ q ≤ B) :
    -(l.length * B : Int) ≤ l.sum ∧ l.sum ≤ l.length * B := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have ha := h a (by simp); have ht := ih (fun q hq => h q (by simp [hq]))
    simp only [List.sum_cons, List.length_cons, Int.natCast_add, Int.add_mul]; omega

def sq (l : List Int) : List Int := l.map (fun q => q * q)
def low (q : Int) : Int := (q * q) % 2^32
def high (q : Int) : Int := (q * q) / 2^32

theorem self_mul_nonneg (q : Int) : 0 ≤ q * q := by
  rcases Int.le_total 0 q with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

theorem square_small (q : Int) (h : -2^31 ≤ q ∧ q ≤ 2^31) : 0 ≤ q * q ∧ q * q ≤ 2^62 := by
  constructor
  · exact self_mul_nonneg q
  · have a : 0 ≤ (2^31 - q) := by omega
    have b : 0 ≤ (2^31 + q) := by omega
    have c := Int.mul_nonneg a b
    have d : (2^31 - q) * (2^31 + q) = 2^62 - q * q := by grind
    omega

theorem halves_small (q : Int) (h : -2^31 ≤ q ∧ q ≤ 2^31) : 0 ≤ low q ∧ low q < 2^32 ∧ 0 ≤ high q ∧ high q ≤ 2^30 := by
  have := square_small q h; unfold low high; omega

/-- the two halves together are the sum of the squares, with nothing lost -/
theorem halves_exact (l : List Int) : (l.map high).sum * 2^32 + (l.map low).sum = (sq l).sum := by
  induction l with
  | nil => simp [sq]
  | cons a t ih =>
    simp only [sq, List.map_cons, List.sum_cons, Int.add_mul] at *
    have : high a * 2^32 + low a = a * a := by unfold high low; omega
    omega

/-- a square has at most 2^22 numbers in a group: every sum stays inside a signed 64-bit number -/
theorem no_overflow (l : List Int) (h : ∀ q ∈ l, -2^31 ≤ q ∧ q ≤ 2^31) (n : l.length ≤ 2^22) :
    -2^53 ≤ l.sum ∧ l.sum ≤ 2^53 ∧ 0 ≤ (l.map low).sum ∧ (l.map low).sum ≤ 2^54 ∧ 0 ≤ (l.map high).sum ∧ (l.map high).sum ≤ 2^52 := by
  have a := sum_fits (2^31) l h
  have both : 0 ≤ (l.map low).sum ∧ (l.map low).sum ≤ l.length * 2^32 ∧ 0 ≤ (l.map high).sum ∧ (l.map high).sum ≤ l.length * 2^30 := by
    clear a n
    induction l with
    | nil => simp
    | cons a t ih =>
      have ha := halves_small a (h a (by simp)); have ht := ih (fun q hq => h q (by simp [hq]))
      simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add, Int.add_mul]; omega
  have n' : (l.length : Int) ≤ 2^22 := by exact_mod_cast n
  omega

/-- and the spread, worked out in 128 bits, stays below 2^107 on the way -/
theorem spread_fits (N S Q : Int) (hN : 0 ≤ N ∧ N ≤ 2^22) (hS : -2^53 ≤ S ∧ S ≤ 2^53) (hQ : 0 ≤ Q ∧ Q ≤ 2^84 + 2^54) :
    0 ≤ N * Q ∧ N * Q ≤ 2^107 ∧ 0 ≤ S * S ∧ S * S ≤ 2^106 := by
  refine ⟨Int.mul_nonneg hN.1 hQ.1, ?_, self_mul_nonneg S, ?_⟩
  · have := Int.mul_le_mul hN.2 hQ.2 hQ.1 (by omega : (0 : Int) ≤ 2^22); omega
  · have a : 0 ≤ (2^53 - S) := by omega
    have b : 0 ≤ (2^53 + S) := by omega
    have c := Int.mul_nonneg a b
    have d : (2^53 - S) * (2^53 + S) = 2^106 - S * S := by grind
    omega

/-- a 16-bit number is m*2^e; with e >= -16 the step of 2^-16 holds it exactly (all bfloat16 numbers from 2^-9 up, all float16 numbers from 2^-6 up) -/
theorem held_exactly (m : Int) (k : Nat) : ∃ q : Int, q = m * 2^k ∧ q % 2^k = 0 := ⟨m * 2^k, rfl, Int.mul_emod_left m (2^k)⟩

/-! ## 3. The spread without rounding: N*sum(q^2) - sum(q)^2 -/

theorem deviations (l : List Int) (N S : Int) :
    (l.map (fun q => (N * q - S) * (N * q - S))).sum = N * N * (sq l).sum - 2 * N * S * l.sum + l.length * (S * S) := by
  induction l with
  | nil => simp [sq]
  | cons a t ih =>
    simp only [sq, List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add] at *; rw [ih]; grind

/-- N times what the program works out is the sum of the squared distances from the mean (each times N) -/
theorem spread_exact (l : List Int) :
    (l.length : Int) * (l.length * (sq l).sum - l.sum * l.sum)
      = (l.map (fun q => (l.length * q - l.sum) * (l.length * q - l.sum))).sum := by
  rw [deviations]; grind

theorem sum_sq_nonneg (l : List Int) (f : Int → Int) : 0 ≤ (l.map (fun q => f q * f q)).sum := by
  induction l with
  | nil => simp
  | cons a t ih => simp only [List.map_cons, List.sum_cons]; have := self_mul_nonneg (f a); omega

/-- it is never negative, so the square root is safe -/
theorem spread_nonneg (l : List Int) (h : l ≠ []) : 0 ≤ (l.length : Int) * (sq l).sum - l.sum * l.sum := by
  have p : (0 : Int) < l.length := by have := List.length_pos_iff.mpr h; omega
  have a := sum_sq_nonneg l (fun q => l.length * q - l.sum)
  rw [← spread_exact] at a
  exact Int.nonneg_of_mul_nonneg_right a p

theorem const_sums (n : Nat) (c : Int) : (List.replicate n c).sum = n * c ∧ (sq (List.replicate n c)).sum = n * (c * c) := by
  induction n with
  | zero => simp [sq]
  | succ n ih => simp only [sq, List.replicate_succ, List.map_cons, List.sum_cons, Int.natCast_add] at *; constructor <;> grind

/-- an empty or even square: exactly zero, not a small rest of rounding -/
theorem spread_zero (n : Nat) (c : Int) :
    ((List.replicate n c).length : Int) * (sq (List.replicate n c)).sum - (List.replicate n c).sum * (List.replicate n c).sum = 0 := by
  rw [(const_sums n c).1, (const_sums n c).2, List.length_replicate]; grind

/-! ## 4. Taking the nearest whole number: at most half a step off on average -/
theorem mean_bound (l : List (Int × Int)) (h : ∀ p ∈ l, -1 ≤ 2 * p.1 - p.2 ∧ 2 * p.1 - p.2 ≤ 1) :
    -(l.length : Int) ≤ 2 * (l.map (·.1)).sum - (l.map (·.2)).sum ∧ 2 * (l.map (·.1)).sum - (l.map (·.2)).sum ≤ l.length := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have ha := h a (by simp); have ht := ih (fun q hq => h q (by simp [hq]))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add] at *; omega

/-! ## 5. Joined steps, in any field: averages, spread, scale and shift in one go (`line`, `apply`), the layers moved onto the sheet, the softmax of the depth pooling (`choose`) -/
section
variable {K : Type} [Lean.Grind.Field K]

/-- average, spread, scale and shift in one go: a*x + b with a = r*g, b = s - r*g*m -/
theorem joined_norm (x m r g s : K) : g * ((x - m) * r) + s = (r * g) * x + (s - r * g * m) := by grind
/-- the same with the numbers from before added -/
theorem joined_rest (x m r g s z : K) : z + (g * ((x - m) * r) + s) = ((r * g) * x + (s - r * g * m)) + z := by grind
/-- the released program hands the depth over as a share of the half height and turns it back into a layer number; the rewrite adds -/
theorem focus_place (z h : K) (hh : h ≠ 0) (h2 : (2 : K) ≠ 0) : ((z / h) + 1) / 2 * (2 * h) = z + h := by grind
/-- straight line between two layers -/
theorem focus_line (f u v : K) : f * v + (-f * u + u) = (1 - f) * u + f * v := by grind
/-- twice as large: the four neighbours one after the other or in two steps -/
theorem four_neighbours (fx fy a b c d : K) :
    (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d)
      = (1 - fy) * (1 - fx) * a + (1 - fy) * fx * b + fy * (1 - fx) * c + fy * fx * d := by grind
/-- softmax: taking the largest value off first changes nothing, because e^(l-t) = e^l * e^(-t) -/
theorem softmax_shift (e s c : K) (hc : c ≠ 0) (hs : s ≠ 0) : (e * c) / (s * c) = e / s := by grind
theorem sum_scaled (l : List K) (c : K) : (l.map (· * c)).foldr (· + ·) 0 = l.foldr (· + ·) 0 * c := by
  induction l with
  | nil => simp only [List.map_nil, List.foldr_nil]; grind
  | cons a t ih => simp only [List.map_cons, List.foldr_cons]; rw [ih]; grind
end

/-! ## 6. Twice as large: which neighbours, which shares (`larger` in ten.cu) -/
/-- place y of the large picture lies at (2y-1)/4 of the small one: neighbour (y+1)/2-1, share 1/4 for odd y, 3/4 for even y -/
theorem neighbour (y : Nat) (h : 1 ≤ y) : 4 * ((y + 1) / 2 - 1) + (if y % 2 = 1 then 1 else 3) = 2 * y - 1 := by
  split <;> omega
theorem neighbour_inside (y h : Nat) (a : 1 ≤ y) (b : y < 2 * h) : (y + 1) / 2 - 1 < h := by omega

/-! ## 7. First writing only: the 3x1x1 convolution down a column, followed layer by layer with two running sums (`look` in free.cu). The second writing adds the three products
directly (`deep3` in ten.cu; Second.lean, `depth_is_convolution` for begin.cu) -/
/-- x is 0 outside the column; output d is w0*x(d-1) + w1*x(d) + w2*x(d+1) -/
def out (w0 w1 w2 : Int) (x : Int → Int) (d : Int) : Int := w0 * x (d - 1) + w1 * x d + w2 * x (d + 1)
/-- the two running sums before layer d is read -/
def run (w0 w1 : Int) (x : Int → Int) : Nat → Int × Int
  | 0 => (0, 0)
  | d + 1 => ((run w0 w1 x d).2 + w1 * x d, w0 * x d)
theorem run_is (w0 w1 : Int) (x : Int → Int) (hx : x (-1) = 0) (d : Nat) :
    (run w0 w1 x (d + 1)).1 = w0 * x (d - 1) + w1 * x d ∧ (run w0 w1 x (d + 1)).2 = w0 * x d := by
  cases d with
  | zero => simp [run, hx]
  | succ d => simp only [run]; constructor
              · have : ((d + 1 : Nat) : Int) - 1 = d := by omega
                rw [this]
              · trivial
/-- what is written when layer d+1 has been read is output d -/
theorem column (w0 w1 w2 : Int) (x : Int → Int) (hx : x (-1) = 0) (d : Nat) :
    (run w0 w1 x (d + 1)).1 + w2 * x (d + 1 : Nat) = out w0 w1 w2 x d := by
  rw [(run_is w0 w1 x hx d).1]; simp [out]
/-- the last output, written without a layer below -/
theorem column_end (w0 w1 w2 : Int) (x : Int → Int) (hx : x (-1) = 0) (D : Nat) (hD : x (D + 1 : Nat) = 0) :
    (run w0 w1 x (D + 1)).1 = out w0 w1 w2 x D := by
  have := column w0 w1 w2 x hx D; rw [hD] at this; simpa using this

/-! ## 8. Squares side by side in one call: nothing passes from one to another -/
theorem side_by_side {α β : Type} (f : α → β) (a b : List α) : (a ++ b).map f = a.map f ++ b.map f := List.map_append

/-! ## 9. Convolutions of one input channel (the first ones) and means of neighbours (2 x 2 and 5 x 5) -/
/-- leaving out the places beyond the edge is the same as filling them with 0 -/
theorem skip_is_zero {ι : Type} (inside : ι → Bool) (f : ι → Int) (l : List ι) :
    (l.map (fun i => if inside i then f i else 0)).sum = ((l.filter inside).map f).sum := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.filter_cons]
    cases h : inside a <;> simp [ih]
/-- the output place y of a convolution with step s and centred kernel k reads y*s+j-k/2: PyTorch's edge of k/2 zeros, then its place y*s+j -/
theorem centred (y s j k : Nat) : ((y * s + j : Nat) : Int) - (k / 2 : Nat) = (y : Int) * s + j - (k / 2 : Nat) := by
  simp [Int.natCast_add, Int.natCast_mul]
/-- places of the output: (H+s-1)/s, as PyTorch counts them for k = 3, s = 1 and for k = 5, s = 2 -/
theorem places_3_1 (H : Nat) (h : 0 < H) : (H + 1 - 1) / 1 = (H + 2 * 1 - 3) / 1 + 1 := by omega
theorem places_5_2 (H : Nat) (h : 0 < H) : (H + 2 - 1) / 2 = (H + 2 * 2 - 5) / 2 + 1 := by omega
/-- four numbers added one after the other: the released order does not matter -/
theorem four (a b c d : Int) : ((a + b) + c) + d = (a + c) + (b + d) := by omega

/-! ## 10. A column read with several output channels at a time: every pair (column, channel) has one thread (`look`), every number of a 4-wide load one lane -/
theorem lanes (i n : Nat) (_h : 0 < n) : i = n * (i / n) + i % n := (Nat.div_add_mod i n).symm
theorem lanes_once (n a b c d : Nat) (h : b < n) (h' : d < n) (e : n * a + b = n * c + d) : a = c ∧ b = d := by
  have p : 0 < n := by omega
  have x := congrArg (· / n) e; have y := congrArg (· % n) e
  simp only [Nat.mul_add_div p, Nat.div_eq_of_lt h, Nat.div_eq_of_lt h', Nat.mul_add_mod, Nat.mod_eq_of_lt h, Nat.mod_eq_of_lt h'] at x y
  exact ⟨by simpa using x, y⟩

/-! ## 11. Blending the squares in whole numbers -/
/-- a spot of the map is sum(w*p)/sum(w) over the squares that cover it, p in steps of 2^-24 and w in steps of 2^-34: any order of squares, streams and batches gives the same two sums -/
theorem blend_any_order {l m : List (Int × Int)} (h : l.Perm m) :
    (l.map (fun a => a.1 * a.2)).sum = (m.map (fun a => a.1 * a.2)).sum ∧ (l.map (·.1)).sum = (m.map (·.1)).sum :=
  ⟨sum_any_order (h.map _), sum_any_order (h.map _)⟩
/-- and up to 16 squares over one spot fit into 64 bits -/
theorem blend_fits (l : List (Int × Int)) (h : ∀ a ∈ l, 0 ≤ a.1 ∧ a.1 ≤ 2^34 ∧ 0 ≤ a.2 ∧ a.2 ≤ 2^24) (n : l.length ≤ 16) :
    0 ≤ (l.map (fun a => a.1 * a.2)).sum ∧ (l.map (fun a => a.1 * a.2)).sum ≤ 2^62 := by
  have b : 0 ≤ (l.map (fun a => a.1 * a.2)).sum ∧ (l.map (fun a => a.1 * a.2)).sum ≤ l.length * 2^58 := by
    clear n
    induction l with
    | nil => simp
    | cons a t ih =>
      have ha := h a (by simp); have ht := ih (fun q hq => h q (by simp [hq]))
      have u := Int.mul_nonneg ha.1 ha.2.2.1
      have v : a.1 * a.2 ≤ 2^34 * 2^24 := Int.mul_le_mul ha.2.1 ha.2.2.2 ha.2.2.1 (by omega)
      simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add, Int.add_mul]; omega
  have n' : (l.length : Int) ≤ 16 := by exact_mod_cast n
  omega
/-- the blended value lies between 0 and the largest answer of a square -/
theorem blend_between (l : List (Int × Int)) (B : Int) (h : ∀ a ∈ l, 0 ≤ a.1 ∧ 0 ≤ a.2 ∧ a.2 ≤ B) :
    0 ≤ (l.map (fun a => a.1 * a.2)).sum ∧ (l.map (fun a => a.1 * a.2)).sum ≤ (l.map (·.1)).sum * B := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have ha := h a (by simp); have ht := ih (fun q hq => h q (by simp [hq]))
    have u := Int.mul_nonneg ha.1 ha.2.1; have v := Int.mul_le_mul_of_nonneg_left ha.2.2 ha.1
    simp only [List.map_cons, List.sum_cons, Int.add_mul]; omega

/-! ## 12. Empty papyrus need not be worked out: far from papyrus every number is the same constant c -/
theorem empty_counted (l : List Int) (n : Nat) (c : Int) :
    (l ++ List.replicate n c).sum = l.sum + n * c ∧ (sq (l ++ List.replicate n c)).sum = (sq l).sum + n * (c * c) := by
  have k := const_sums n c
  constructor
  · rw [List.sum_append, k.1]
  · have : sq (l ++ List.replicate n c) = sq l ++ sq (List.replicate n c) := by simp [sq]
    rw [this, List.sum_append, k.2]

end Rewrite

#print axioms Rewrite.place_onto
#print axioms Rewrite.place_once
#print axioms Rewrite.sum_any_order
#print axioms Rewrite.no_overflow
#print axioms Rewrite.spread_exact
#print axioms Rewrite.spread_nonneg
#print axioms Rewrite.spread_zero
#print axioms Rewrite.mean_bound
#print axioms Rewrite.joined_norm
#print axioms Rewrite.focus_place
#print axioms Rewrite.four_neighbours
#print axioms Rewrite.softmax_shift
#print axioms Rewrite.neighbour
#print axioms Rewrite.column
#print axioms Rewrite.column_end
#print axioms Rewrite.halves_exact
#print axioms Rewrite.spread_fits
#print axioms Rewrite.skip_is_zero
#print axioms Rewrite.places_5_2
#print axioms Rewrite.lanes_once
#print axioms Rewrite.blend_any_order
#print axioms Rewrite.blend_fits
#print axioms Rewrite.blend_between
#print axioms Rewrite.empty_counted
