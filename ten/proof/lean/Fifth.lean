import Second
/-!
# A level of the planar nets' way up as one convolution (`climb` in a100/climb80.cu, weights: `joined` and `climbs` in a100/lift80.py)
The nets have two steps here: a 1x1 convolution whose answers go to four places each (a shift is added), then a 3x3 convolution over that picture of twice the size.
The step does both at once: an answer takes 2 x 2 places of the small picture, with one of four sets of weights (its line and its place in the line even or odd).
Exact arithmetic, any commutative ring; the weights are worked out beforehand and rounded once.
-/
set_option autoImplicit false
namespace Climb
open Lean.Grind Second
variable {K : Type} [CommRing K]

/-- which of the two places below (0 or 1) neighbour `j` (0, 1, 2) of an even (a = 0) or odd (a = 1) line comes from -/
def cls (a j : Nat) : Nat := (a + j + 1) / 2 - a
/-- is that neighbour's own line even or odd -/
def par (a j : Nat) : Nat := (a + j + 1) % 2

theorem cls_two (a j : Nat) (ha : a < 2) (hj : j < 3) : cls a j < 2 := by unfold cls; omega
/-- the neighbour's line in the large picture, and where it comes from -/
theorem below (y : Int) (a j : Nat) (ha : a < 2) (hj : j < 3) :
    (2 * y + a + j - 1) / 2 = y + a - 1 + cls a j ∧ (2 * y + a + j - 1) % 2 = par a j := by unfold cls par; omega

/-- inside a picture of h lines and w places -/
def Inside (h w : Nat) (y x : Int) : Prop := 0 ≤ y ∧ y < h ∧ 0 ≤ x ∧ x < w
instance (h w : Nat) (y x : Int) : Decidable (Inside h w y x) := by unfold Inside; infer_instance

/-- the picture of twice the size: place (Y, X), channel c, as the 1x1 convolution with its shift gives it; zero outside -/
def up (h w CI : Nat) (o : Nat → Nat → Nat → Nat → K) (sh : Nat → K) (x : Int → Int → Nat → K) (Y X : Int) (c : Nat) : K :=
  if Inside (2 * h) (2 * w) Y X then sum CI (fun i => o (Y % 2).toNat (X % 2).toNat c i * x (Y / 2) (X / 2) i) + sh c else 0

/-- outside the small picture there is nothing, so only the shift asks whether a place lies inside -/
theorem up_is (h w CI : Nat) (o : Nat → Nat → Nat → Nat → K) (sh : Nat → K) (x : Int → Int → Nat → K)
    (hx : ∀ p q i, ¬ Inside h w p q → x p q i = 0) (Y X : Int) (c : Nat) :
    up h w CI o sh x Y X c = sum CI (fun i => o (Y % 2).toNat (X % 2).toNat c i * x (Y / 2) (X / 2) i) + (if Inside (2 * h) (2 * w) Y X then sh c else 0) := by
  unfold up
  by_cases q : Inside (2 * h) (2 * w) Y X
  · simp only [q, ite_true]
  · have out : ¬ Inside h w (Y / 2) (X / 2) := by unfold Inside at *; omega
    simp only [q, ite_false]
    rw [sum_zero CI (fun i _ => by rw [hx _ _ i out]; grind)]; grind

/-- the two convolutions, one after the other: the part of the 3x3 convolution over what comes from below -/
def twoSteps (h w CI C : Nat) (v : Nat → Nat → Nat → K) (o : Nat → Nat → Nat → Nat → K) (sh : Nat → K) (x : Int → Int → Nat → K) (Y X : Int) : K :=
  sum 3 fun j => sum 3 fun l => sum C fun c => v j l c * up h w CI o sh x (Y + j - 1) (X + l - 1) c

/-- the joined weights (`joined`): for an answer of class (a, b) the place (dy, dx) of the 2 x 2 below, input i -/
def M (C : Nat) (v : Nat → Nat → Nat → K) (o : Nat → Nat → Nat → Nat → K) (a b dy dx i : Nat) : K :=
  sum 3 fun j => sum 3 fun l => if cls a j = dy ∧ cls b l = dx then sum C (fun c => v j l c * o (par a j) (par b l) c i) else 0

/-- what the shift adds (`climbs`, add): the neighbours that lie inside -/
def shiftPart (h w C : Nat) (v : Nat → Nat → Nat → K) (sh : Nat → K) (Y X : Int) : K :=
  sum 3 fun j => sum 3 fun l => if Inside (2 * h) (2 * w) (Y + j - 1) (X + l - 1) then sum C (fun c => v j l c * sh c) else 0

/-- the one step: 2 x 2 places below with the weights of the answer's class, and the shift's part -/
def oneStep (h w CI C : Nat) (v : Nat → Nat → Nat → K) (o : Nat → Nat → Nat → Nat → K) (sh : Nat → K) (x : Int → Int → Nat → K) (y z : Int) (a b : Nat) : K :=
  (sum 2 fun dy => sum 2 fun dx => sum CI fun i => M C v o a b dy dx i * x (y + a - 1 + dy) (z + b - 1 + dx) i) + shiftPart h w C v sh (2 * y + a) (2 * z + b)

theorem ite_mul' (p : Prop) [Decidable p] (s t : K) : (if p then s else 0) * t = if p then s * t else 0 := by split <;> grind
theorem sum_ite (n : Nat) (p : Prop) [Decidable p] (f : Nat → K) : sum n (fun i => if p then f i else 0) = if p then sum n f else 0 := by
  by_cases q : p
  · simp only [q, ite_true]
  · simp only [q, ite_false]; exact sum_zero n (fun _ _ => rfl)
theorem sum_mul_right (n : Nat) (c : K) (f : Nat → K) : sum n (fun i => f i * c) = sum n f * c := by
  rw [show (fun i => f i * c) = (fun i => c * f i) from funext fun i => by grind, sum_mul]; grind

/-- one neighbour: its products with the picture below, gathered by input -/
theorem neighbour (h w CI C : Nat) (v : Nat → Nat → Nat → K) (o : Nat → Nat → Nat → Nat → K) (sh : Nat → K) (x : Int → Int → Nat → K)
    (hx : ∀ p q i, ¬ Inside h w p q → x p q i = 0) (y z : Int) (a b j l : Nat) (ha : a < 2) (hb : b < 2) (hj : j < 3) (hl : l < 3) :
    sum C (fun c => v j l c * up h w CI o sh x (2 * y + a + j - 1) (2 * z + b + l - 1) c)
      = sum CI (fun i => sum C (fun c => v j l c * o (par a j) (par b l) c i) * x (y + a - 1 + cls a j) (z + b - 1 + cls b l) i)
        + (if Inside (2 * h) (2 * w) (2 * y + a + j - 1) (2 * z + b + l - 1) then sum C (fun c => v j l c * sh c) else 0) := by
  obtain ⟨e1, e2⟩ := below y a j ha hj; obtain ⟨e3, e4⟩ := below z b l hb hl
  have step : ∀ c, c < C → v j l c * up h w CI o sh x (2 * y + a + j - 1) (2 * z + b + l - 1) c
      = sum CI (fun i => v j l c * (o (par a j) (par b l) c i * x (y + a - 1 + cls a j) (z + b - 1 + cls b l) i))
        + (if Inside (2 * h) (2 * w) (2 * y + a + j - 1) (2 * z + b + l - 1) then v j l c * sh c else 0) := by
    intro c _; rw [up_is h w CI o sh x hx, e1, e2, e3, e4, sum_mul]
    simp only [Int.toNat_natCast]
    split <;> grind
  rw [sum_congr C step, sum_add, sum_ite, sum_swap C CI]
  congr 1
  exact sum_congr CI fun i _ => by
    rw [← sum_mul_right]; exact sum_congr C fun c _ => by grind

/-- **Both convolutions and the one step give the same answer**, at every place, also at the edges -/
theorem one_step_is (h w CI C : Nat) (v : Nat → Nat → Nat → K) (o : Nat → Nat → Nat → Nat → K) (sh : Nat → K) (x : Int → Int → Nat → K)
    (hx : ∀ p q i, ¬ Inside h w p q → x p q i = 0) (y z : Int) (a b : Nat) (ha : a < 2) (hb : b < 2) :
    twoSteps h w CI C v o sh x (2 * y + a) (2 * z + b) = oneStep h w CI C v o sh x y z a b := by
  -- the part from below, neighbour by neighbour
  let N := fun (j l dy dx : Nat) => sum CI fun i => sum C (fun c => v j l c * o (par a j) (par b l) c i) * x (y + a - 1 + dy) (z + b - 1 + dx) i
  have left : twoSteps h w CI C v o sh x (2 * y + a) (2 * z + b)
      = (sum 3 fun j => sum 3 fun l => N j l (cls a j) (cls b l)) + shiftPart h w C v sh (2 * y + a) (2 * z + b) := by
    unfold twoSteps shiftPart
    rw [← sum_add]
    refine sum_congr 3 fun j hj => ?_
    rw [← sum_add]
    exact sum_congr 3 fun l hl => neighbour h w CI C v o sh x hx y z a b j l ha hb hj hl
  have right : (sum 2 fun dy => sum 2 fun dx => sum CI fun i => M C v o a b dy dx i * x (y + a - 1 + dy) (z + b - 1 + dx) i)
      = sum 3 fun j => sum 3 fun l => N j l (cls a j) (cls b l) := by
    have inner : ∀ dy dx, (sum CI fun i => M C v o a b dy dx i * x (y + a - 1 + dy) (z + b - 1 + dx) i)
        = sum 3 fun j => sum 3 fun l => if cls a j = dy ∧ cls b l = dx then N j l dy dx else 0 := by
      intro dy dx; unfold M
      rw [show (fun i => (sum 3 fun j => sum 3 fun l => if cls a j = dy ∧ cls b l = dx then sum C (fun c => v j l c * o (par a j) (par b l) c i) else 0) * x (y + a - 1 + dy) (z + b - 1 + dx) i)
          = fun i => sum 3 fun j => sum 3 fun l => if cls a j = dy ∧ cls b l = dx then sum C (fun c => v j l c * o (par a j) (par b l) c i) * x (y + a - 1 + dy) (z + b - 1 + dx) i else 0
          from funext fun i => by
            rw [← sum_mul_right]; refine sum_congr 3 fun j _ => ?_
            rw [← sum_mul_right]; exact sum_congr 3 fun l _ => ite_mul' _ _ _]
      rw [sum_swap CI 3]; refine sum_congr 3 fun j _ => ?_
      rw [sum_swap CI 3]; exact sum_congr 3 fun l _ => sum_ite _ _ _
    rw [sum_congr 2 fun dy _ => sum_congr 2 fun dx _ => inner dy dx]
    -- bring the neighbours outside, then only one of the 2 x 2 places is left for each
    rw [sum_congr 2 fun dy _ => sum_swap 2 3 _, sum_swap 2 3]
    refine sum_congr 3 fun j hj => ?_
    rw [sum_congr 2 fun dy _ => sum_swap 2 3 _, sum_swap 2 3]
    refine sum_congr 3 fun l hl => ?_
    rw [sum_one 2 (cls a j) (cls_two a j ha hj), sum_one 2 (cls b l) (cls_two b l hb hl)]
    · simp
    · intro dx _ ne; simp [Ne.symm ne]
    · intro dy _ ne; exact sum_zero 2 fun dx _ => by simp [Ne.symm ne]
  rw [left]; unfold oneStep; rw [right]

/-- every place of the large picture is an answer of one class of one place -/
theorem every_place (Y : Int) : ∃ (y : Int) (a : Nat), a < 2 ∧ Y = 2 * y + a := ⟨Y / 2, (Y % 2).toNat, by omega, by omega⟩

/-- products for one answer: separate steps CI (its share of the 1x1 convolution, C answers of CI each for C channels) + 9 * 2 C, one step 4 CI + 9 C -/
theorem products (C : Nat) : (∀ CI, CI = 2 * C → 4 * CI + 9 * C = 17 * C ∧ CI + 18 * C = 20 * C) ∧ (∀ CI, 4 * CI = 5 * C → 4 * CI + 9 * C = 14 * C ∧ 4 * (CI + 18 * C) = 77 * C) := by
  constructor <;> intro CI h <;> omega

#print axioms one_step_is
#print axioms products
end Climb
