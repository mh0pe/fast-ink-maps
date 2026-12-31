/-!
# The wide 3D step of an A100 (`flown` in a100/flow80.cu)
Exact arithmetic only; what the matrix unit's adding does is the last part. Lean's own library, nothing else.
-/
set_option autoImplicit false
namespace Flown

/-! ## 1. The rows of places held in registers: 18 loads instead of 36 -/

/-- which register the p-th instruction of a step (dx sideways, dy down) reads (`mult`, q) -/
def reg (dx dy p : Nat) : Nat :=
  if dy = 2 ∨ (dy = 0 ∧ 0 < dx) then (p + 2) % 4
  else if dy = 0 then p
  else if dx = 0 then (p + 1) % 4
  else if p = 0 then 2 else if p = 1 then 3 else if p = 2 then 1 else 0

/-- which row of the four answers' rows it is for (`mult`, b) -/
def rowOf (dx dy p : Nat) : Nat := (reg dx dy p + 4 - dy) % 4

/-- what lies in the four registers: (row of the region, step sideways) -/
abbrev Regs := List (Nat × Nat)

/-- the load behind the p-th instruction of a step, if there is one (`mult`, places(..)) -/
def after (dx dy p : Nat) (r : Regs) : Regs :=
  let q := reg dx dy p; let b := rowOf dx dy p; let y := dy + b
  if dy < 2 then (if b = 0 then r.set q (dy + 4, dx) else r)
  else if dx < 2 then r.set q (y - (if 3 < y then 4 else 0), dx + 1) else r

/-- all steps in the program's order: d = 0..8, p = 0..3; dx = d/3, dy = d%3 -/
def steps : List (Nat × Nat × Nat) :=
  (List.range 9).flatMap fun d => (List.range 4).map fun p => (d / 3, d % 3, p)

/-- runs the steps and checks that every instruction finds its row -/
def good (r : Regs) : List (Nat × Nat × Nat) → Bool
  | [] => true
  | (dx, dy, p) :: l => (r[reg dx dy p]? == some (dy + rowOf dx dy p, dx)) && good (after dx dy p r) l

/-- every instruction multiplies the row it should: row b of the answers with neighbour row b+dy, dx places on -/
theorem rows_right : good [(0, 0), (1, 0), (2, 0), (3, 0)] steps = true := by decide

/-- in every step the four instructions serve the four rows, each once -/
theorem rows_once : ∀ dx < 3, ∀ dy < 3, ∀ b < 4, ((List.range 4).filter fun p => rowOf dx dy p == b).length = 1 := by decide

/-- is there a load behind this instruction? -/
def loads (dx dy p : Nat) : Bool := if dy < 2 then rowOf dx dy p == 0 else decide (dx < 2)

/-- 4 loads before the first instruction and 14 behind others: 18; three rows of answers a row of places, loaded anew each time, would be 36 -/
theorem loads_18 : 4 + (steps.filter fun s => loads s.1 s.2.1 s.2.2).length = 18 ∧ steps.length = 36 := by decide

/-! ## 2. Every product once -/

/-- the neighbour's number in the weights (`weights`, s%3*3+s/3) is row*3+column of the step -/
theorem neighbour_is : ∀ d < 9, d % 3 * 3 + d / 3 = (d % 3) * 3 + (d / 3) ∧ d % 3 < 3 ∧ d / 3 < 3 := by decide

/-- and every neighbour comes once -/
theorem neighbours_once : ∀ n < 9, ((List.range 9).filter fun d => d % 3 * 3 + d / 3 == n).length = 1 := by decide

/-- a slot of running answers: which (layer of inputs, layer of weights) have been added -/
abbrev Slots := List (Nat × Nat) × List (Nat × Nat) × List (Nat × Nat)

/-- one layer z of inputs: slots K0..K1-1 get it, slot k with weights 2-k (`M_`, `weights`); D layers -/
def layer (D z : Nat) (c : Slots) : Slots :=
  (if z = 0 then c.1 else c.1 ++ [(z, 2)], c.2.1 ++ [(z, 1)], if z + 1 = D then c.2.2 else c.2.2 ++ [(z, 0)])

/-- behind a layer the slots move up by one (`shift`), the last one starts anew (`open`) -/
def shift (c : Slots) : Slots := (c.2.1, c.2.2, [])

/-- the slots before layer z of inputs is multiplied -/
def before (D : Nat) : Nat → Slots
  | 0 => ([], [], [])
  | z + 1 => shift (layer D z (before D z))

/-- what an answer of layer z needs: layers z-1, z, z+1 of the inputs where there are any, with weights 0, 1, 2 -/
def wanted (D z : Nat) : List (Nat × Nat) :=
  (if z = 0 then [] else [(z - 1, 0)]) ++ [(z, 1)] ++ (if z + 1 = D then [] else [(z + 1, 2)])

theorem before_is (D z : Nat) (h : z < D) (h0 : 0 < z) :
    before D z = ((if z = 1 then [] else [(z - 2, 0)]) ++ [(z - 1, 1)], [(z - 1, 0)], []) := by
  induction z with
  | zero => omega
  | succ n ih =>
    cases n with
    | zero => have : ¬ (0 + 1 = D) := by omega
              simp [before, layer, shift, this]
    | succ m =>
      have e := ih (by omega) (by omega)
      have h1 : ¬ (m + 1 + 1 = D) := by omega
      rw [before, e]; simp [layer, shift, h1]

/-- **a layer of answers leaves with every product once**: slot 0 after layer z holds answer z-1 (`gone`, `leave`) -/
theorem leaves_right (D z : Nat) (h : z < D) (h0 : 0 < z) : (layer D z (before D z)).1 = wanted D (z - 1) := by
  rw [before_is D z h h0]
  have h1 : ¬ z = 0 := by omega
  have h2 : ¬ (z - 1 + 1 = D) := by omega
  have h3 : z - 1 + 1 = z := by omega
  by_cases h4 : z = 1
  · subst h4; have h5 : ¬ (1 = D) := by omega
    simp [layer, wanted, h5]
  · have h5 : ¬ (z - 1 = 0) := by omega
    have h6 : z - 1 - 1 = z - 2 := by omega
    have h7 : ¬ z = D := by omega
    simp [layer, wanted, h1, h4, h5, h6, h3, h7]

/-- and so does the last layer, from slot 1 -/
theorem last_right (D : Nat) (h : 1 < D) : (layer D (D - 1) (before D (D - 1))).2.1 = wanted D (D - 1) := by
  rw [before_is D (D - 1) (by omega) (by omega)]
  have h1 : ¬ (D - 1 = 0) := by omega
  have h2 : D - 1 + 1 = D := by omega
  simp [layer, wanted, h1, h2]

/-- the first of a layer's instructions finds an empty slot: nothing of an earlier answer is left (`open`) -/
theorem starts_empty (D z : Nat) : (before D z).2.2 = [] := by cases z <;> simp [before, shift]

/-- two layers only: both slots from the start, slot k gets layer z with weights z-k+1: every product once -/
theorem two_layers : ∀ k < 2, (List.range 2).map (fun z => (z, z + 1 - k)) = wanted 2 k := by decide

/-! ## 3. Where a number lies -/

/-- a region of 16 x 16 places and its border: 18 x 18. Row b of warp wm, place px, neighbour (dy, dx): inside, and one line = 18 places down, one place on -/
theorem reads_neighbour (wm b px dy dx : Nat) (h1 : wm < 4) (h2 : b < 4) (h3 : px < 16) (h4 : dy < 3) (h5 : dx < 3) :
    (dy + b) * 18 + dx + (wm * 4 * 18 + px) = ((wm * 4 + b) + dy) * 18 + (px + dx) ∧ ((wm * 4 + b) + dy) * 18 + (px + dx) < 324 ∧ px + dx < 18 := by omega

/-- a warp's rows and places: all 256 places of the region, each once -/
theorem places_once (y x : Nat) (hy : y < 16) (hx : x < 16) :
    ∃ wm b px, wm < 4 ∧ b < 4 ∧ px < 16 ∧ wm * 4 + b = y ∧ px = x ∧ ∀ wm' b', wm' < 4 → b' < 4 → wm' * 4 + b' = y → wm' = wm ∧ b' = b :=
  ⟨y / 4, y % 4, x, by omega, by omega, hx, by omega, rfl, fun _ _ _ _ _ => by omega⟩

/-- the pieces asked for: thread t takes plane t%2 and pieces t/2 + 128j; every piece of both planes is asked for by exactly one thread, once -/
theorem asked_once (pl c : Nat) (h : pl < 2) (hc : c < 324) :
    ∃ t j, t < 256 ∧ j < 3 ∧ t % 2 = pl ∧ t / 2 + j * 128 = c ∧ ∀ t' j', t' < 256 → t' % 2 = pl → t' / 2 + j' * 128 = c → t' = t ∧ j' = j :=
  ⟨2 * (c % 128) + pl, c / 128, by omega, by omega, by omega, by omega, fun _ _ _ _ _ => by omega⟩

/-- outside the picture exactly where the border flags say so (`area` eb, the table's flags, `ask`, `slice`): region (ry, rx) of RY x RX, place (y, x) of its 18 x 18 -/
theorem edges_right (RY RX ry rx y x : Nat) (h1 : ry < RY) (h2 : rx < RX) (h3 : y < 18) (h4 : x < 18) :
    (1 ≤ 16 * ry + y ∧ 16 * ry + y ≤ 16 * RY ∧ 1 ≤ 16 * rx + x ∧ 16 * rx + x ≤ 16 * RX) ↔
    ¬ ((ry = 0 ∧ y = 0) ∨ (ry = RY - 1 ∧ y = 17) ∨ (rx = 0 ∧ x = 0) ∨ (rx = RX - 1 ∧ x = 17)) := by omega

/-- a region's number taken apart into part, square, row and column (`area`) and put together again -/
theorem area_is (RX RY B k : Nat) :
    let e := k / (RX * RY); let r := k - e * (RX * RY); let y := r / RX; let x := r - y * RX
    ((e / B) * B + (e - (e / B) * B)) * (RX * RY) + (y * RX + x) = k := by
  intro e r y x
  have h1 : (e / B) * B + (e - (e / B) * B) = e := by have := Nat.div_mul_le_self e B; omega
  have h2 : y * RX + x = r := by have : y * RX ≤ r := Nat.div_mul_le_self r RX; omega
  have h3 : e * (RX * RY) ≤ k := Nat.div_mul_le_self k (RX * RY)
  rw [h1, h2]; omega

/-! ## 4. Three buffers in turn -/

/-- run n of the inputs is asked for in turn n-2, bent in turn n-1, multiplied in turn n; in every turn that is another buffer each (a0, a1, a2) -/
theorem buffers_apart (n : Nat) : (n + 2) % 3 ≠ (n + 1) % 3 ∧ (n + 1) % 3 ≠ n % 3 ∧ (n + 2) % 3 ≠ n % 3 := by omega

/-- a buffer is asked for again exactly when the turn that multiplied from it is over -/
theorem buffer_free (n m : Nat) (h : n < m) (e : m % 3 = n % 3) : n + 1 ≤ m - 2 := by omega

/-- the run after this one and the one after that (`NEXT`): counted on from run g of layer z, CI runs a layer -/
theorem next_runs (CI z g : Nat) (h : g < CI) (h3 : 3 ≤ CI) :
    (if g + 1 < CI then z else z + 1) * CI + (if g + 1 < CI then g + 1 else 0) = z * CI + g + 1 ∧
    (if g + 2 < CI then z else z + 1) * CI + (if g + 2 < CI then g + 2 else g + 2 - CI) = z * CI + g + 2 ∧
    (if g + 1 < CI then g + 1 else 0) < CI ∧ (if g + 2 < CI then g + 2 else g + 2 - CI) < CI := by
  have e : (z + 1) * CI = z * CI + CI := Nat.succ_mul z CI
  refine ⟨?_, ?_, ?_, ?_⟩ <;> split <;> omega

/-! ## 5. Copies: first wait, then meet

`cp.async` copies in the background. Times are numbers: `come t n` when the last copy that thread t asked for in turn n is there, `enter t n` when it goes to the meeting point before turn n, `leave t n` when it goes on. -/

/-- as it is now: a thread waits for its own copies and then goes to the meeting point. Then every copy of every thread is there before any thread reads -/
theorem copies_there {T : Type} (come enter leave : T → Nat → Nat) (n : Nat)
    (waits : ∀ t, come t n ≤ enter t (n + 1)) (meets : ∀ t t', enter t (n + 1) ≤ leave t' (n + 1)) :
    ∀ t t', come t n ≤ leave t' (n + 1) := fun t t' => Nat.le_trans (waits t) (meets t t')

/-- as the first version had it (24 December, 19:23 UTC; a piece drawn twice gave other bytes): first the meeting point, then the wait. Then a thread can read another one's place before the copy is there -/
theorem copies_late : ∃ come enter leave ready : Bool → Nat → Nat, (∀ t t' n, enter t n ≤ leave t' n) ∧ (∀ t n, leave t (n + 1) ≤ ready t (n + 1)) ∧
    (∀ t n, come t n ≤ ready t (n + 1)) ∧ ready false 1 < come true 0 :=
  ⟨fun t _ => if t then 5 else 0, fun _ _ => 1, fun _ _ => 1, fun t _ => if t then 5 else 1, by simp, by intro t n; cases t <;> simp, by intro t n; cases t <;> simp, by simp⟩

/-! ## 6. Whole pieces of 16 bytes: four lanes exchange their words -/

/-- the two exchanges of `gone`: lane l has words w l 0..3 -/
def first (w : Nat → Nat → Nat) (l j : Nat) : Nat := if l % 2 = 1 then (if j % 2 = 0 then w (l - 1) (j + 1) else w l j) else (if j % 2 = 1 then w (l + 1) (j - 1) else w l j)
def second (w : Nat → Nat → Nat) (l j : Nat) : Nat := if l / 2 % 2 = 1 then (if j < 2 then w (l - 2) (j + 2) else w l j) else (if 2 ≤ j then w (l + 2) (j - 2) else w l j)

/-- afterwards lane l holds word l of all four lanes, in order: 8 answers of one place side by side -/
theorem exchange_is (w : Nat → Nat → Nat) (l j : Nat) (hl : l < 4) (hj : j < 4) : second (first w) l j = w j l := by
  have : l = 0 ∨ l = 1 ∨ l = 2 ∨ l = 3 := by omega
  have : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases ‹l = 0 ∨ _› with h | h | h | h <;> rcases ‹j = 0 ∨ _› with k | k | k | k <;> subst h <;> subst k <;> rfl

/-! ## 7. The matrix unit cuts sums off toward zero -/

/-- a size kept to 24 binary digits, the rest cut off -/
def cut (x : Nat) : Nat := x / 2 ^ (Nat.log2 x - 23) * 2 ^ (Nat.log2 x - 23)

/-- cutting loses less than a part in 2^23 -/
theorem cut_loses (x : Nat) : cut x ≤ x ∧ (x - cut x) * 2 ^ 23 ≤ x := by
  have h1 : cut x ≤ x := Nat.div_mul_le_self x _
  refine ⟨h1, ?_⟩
  by_cases h : Nat.log2 x ≤ 23
  · have : Nat.log2 x - 23 = 0 := by omega
    simp [cut, this]
  · have hx : x ≠ 0 := by intro e; subst e; simp at h
    have h2 : 2 ^ Nat.log2 x ≤ x := Nat.log2_self_le hx
    have h3 : x - cut x = x % 2 ^ (Nat.log2 x - 23) := by
      have := Nat.div_add_mod x (2 ^ (Nat.log2 x - 23)); rw [Nat.mul_comm] at this; unfold cut; omega
    have h4 : x % 2 ^ (Nat.log2 x - 23) < 2 ^ (Nat.log2 x - 23) := Nat.mod_lt _ (Nat.pow_pos (by omega))
    have h5 : 2 ^ (Nat.log2 x - 23) * 2 ^ 23 = 2 ^ Nat.log2 x := by rw [← Nat.pow_add]; congr 1; omega
    calc (x - cut x) * 2 ^ 23 ≤ 2 ^ (Nat.log2 x - 23) * 2 ^ 23 := Nat.mul_le_mul_right _ (by omega)
      _ = 2 ^ Nat.log2 x := h5
      _ ≤ x := h2

/-- a sum built up one instruction after the other, each time kept by `keep` -/
def run (keep : Int → Int) (p : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => keep (run keep p n + p n)
def total (p : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => total p n + p n

/-- **n instructions on one sum**: if keeping loses at most a part in u each time and no running sum is larger than M, the answer is at most n*M/u off -/
theorem run_off (keep : Int → Int) (p : Nat → Int) (u M : Nat) (n : Nat)
    (lose : ∀ x, (keep x - x).natAbs * u ≤ x.natAbs) (small : ∀ k < n, (run keep p k + p k).natAbs ≤ M) :
    (run keep p n - total p n).natAbs * u ≤ n * M := by
  induction n with
  | zero => simp [run, total]
  | succ n ih =>
    have h1 := ih (fun k hk => small k (by omega))
    have h2 := lose (run keep p n + p n)
    have h3 := small n (by omega)
    have e : run keep p (n + 1) - total p (n + 1) = (keep (run keep p n + p n) - (run keep p n + p n)) + (run keep p n - total p n) := by simp [run, total]; omega
    have h4 : (run keep p (n + 1) - total p (n + 1)).natAbs ≤ (keep (run keep p n + p n) - (run keep p n + p n)).natAbs + (run keep p n - total p n).natAbs := by rw [e]; exact Int.natAbs_add_le _ _
    calc (run keep p (n + 1) - total p (n + 1)).natAbs * u ≤ ((keep (run keep p n + p n) - (run keep p n + p n)).natAbs + (run keep p n - total p n).natAbs) * u := Nat.mul_le_mul_right _ h4
      _ = (keep (run keep p n + p n) - (run keep p n + p n)).natAbs * u + (run keep p n - total p n).natAbs * u := Nat.add_mul _ _ _
      _ ≤ M + n * M := Nat.add_le_add (Nat.le_trans h2 h3) h1
      _ = (n + 1) * M := by rw [Nat.succ_mul, Nat.add_comm]

/-- cutting a signed number toward zero -/
def cutz (x : Int) : Int := if 0 ≤ x then (cut x.natAbs : Int) else -(cut x.natAbs : Int)

theorem cutz_loses (x : Int) : (cutz x - x).natAbs * 2 ^ 23 ≤ x.natAbs := by
  have h := cut_loses x.natAbs
  have e : (cutz x - x).natAbs = x.natAbs - cut x.natAbs := by
    unfold cutz; split <;> omega
  rw [e]; exact h.2

/-- 48 channels, 3x3x3: 27 neighbours x 3 runs of 16 inputs = 81 instructions on one sum; 256 channels: 432 -/
theorem instructions : 27 * (48 / 16) = 81 ∧ 27 * (96 / 16) = 162 ∧ 27 * (256 / 16) = 432 := by decide

/-- so an answer of the 48-channel layers is at most 81*M/2^23 off by the unit's adding, M the largest running sum -/
theorem adding_off (p : Nat → Int) (M : Nat) (small : ∀ k < 81, (run cutz p k + p k).natAbs ≤ M) :
    (run cutz p 81 - total p 81).natAbs * 2 ^ 23 ≤ 81 * M := run_off cutz p (2 ^ 23) M 81 cutz_loses small

/-- that is less than a fiftieth of what the one rounding to 16 bits behind it may be (half a unit of 11 digits: a part in 2^11) -/
theorem far_below : 81 * 2 ^ 11 * 50 < 2 ^ 23 := by decide

end Flown

#print axioms Flown.rows_right
#print axioms Flown.leaves_right
#print axioms Flown.last_right
#print axioms Flown.edges_right
#print axioms Flown.area_is
#print axioms Flown.copies_there
#print axioms Flown.copies_late
#print axioms Flown.adding_off
