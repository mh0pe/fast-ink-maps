/-!
The second writing of the two readers (`flow.cu`, `ten.cu`, `base.h`, `ten.py`, `start.cu`, `start.py`, `begin.cu`, `begin.py`): why it computes the same as Reader V5 and
Reader V3 in exact arithmetic. The statements use the code's own index formulas. Numbers of the nets are members of any commutative ring `K`; what the program adds up as whole
numbers are whole numbers here too. Nothing beyond Lean's own library.
Not proven here: what rounding does to a value (only how often it happens), that the card does what its instructions promise, and that the code is what these formulas say it is.
-/

/-! ## 0. Sums -/
namespace Second
open Lean.Grind
section
variable {K : Type} [CommRing K]

/-- f 0 + ... + f (n-1) -/
def sum : Nat → (Nat → K) → K
  | 0, _ => 0
  | n+1, f => sum n f + f n

theorem sum_congr (n : Nat) {f g : Nat → K} (h : ∀ i, i < n → f i = g i) : sum n f = sum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]
theorem sum_zero (n : Nat) {f : Nat → K} (h : ∀ i, i < n → f i = 0) : sum n f = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]; grind
theorem sum_add (n : Nat) (f g : Nat → K) : sum n (fun i => f i + g i) = sum n f + sum n g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih]; grind
theorem sum_mul (n : Nat) (c : K) (f : Nat → K) : sum n (fun i => c * f i) = c * sum n f := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih]; grind
theorem sum_swap (n m : Nat) (f : Nat → Nat → K) : sum n (fun i => sum m (f i)) = sum m (fun j => sum n (fun i => f i j)) := by
  induction n with
  | zero => simp only [sum]; exact (sum_zero m (fun _ _ => rfl)).symm
  | succ n ih => simp only [sum]; rw [ih, sum_add]
theorem sum_split (a b : Nat) (f : Nat → K) : sum (a + b) f = sum a f + sum b (fun i => f (a + i)) := by
  induction b with
  | zero => simp only [sum, Nat.add_zero]; grind
  | succ b ih => rw [← Nat.add_assoc]; simp only [sum]; rw [ih]; grind
theorem sum_pairs (a b : Nat) (f : Nat → K) : sum (a * b) f = sum a (fun i => sum b (fun j => f (i * b + j))) := by
  induction a with
  | zero => simp only [sum, Nat.zero_mul]
  | succ a ih => simp only [sum, Nat.succ_mul]; rw [sum_split, ih]
theorem sum_one (n k : Nat) (hk : k < n) (f : Nat → K) (h : ∀ i, i < n → i ≠ k → f i = 0) : sum n f = f k := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sum]
    by_cases e : k = n
    · subst e; rw [sum_zero k (fun i hi => h i (by omega) (by omega))]; grind
    · rw [ih (by omega) (fun i hi hn => h i (by omega) hn), h n (by omega) (by omega)]; grind
/-- two ways of counting the same things: `there` leads from the first numbering to the second, `back` the other way -/
theorem sum_match (n m : Nat) (P Q : Nat → Prop) [DecidablePred P] [DecidablePred Q] (there back : Nat → Nat) (f : Nat → K)
    (h1 : ∀ t, t < n → P t → there t < m ∧ Q (there t) ∧ back (there t) = t)
    (h2 : ∀ k, k < m → Q k → back k < n ∧ P (back k) ∧ there (back k) = k) :
    sum n (fun t => if P t then f (there t) else 0) = sum m (fun k => if Q k then f k else 0) := by
  have a : sum n (fun t => if P t then f (there t) else 0)
      = sum n (fun t => sum m (fun k => if P t ∧ k = there t then f k else 0)) := by
    apply sum_congr; intro t ht
    by_cases p : P t
    · rw [ite_eq_left p, sum_one m (there t) (h1 t ht p).1 _ (fun k _ hk => by rw [ite_eq_right (fun h => hk h.2)])]; rw [ite_eq_left ⟨p, rfl⟩]
    · rw [ite_eq_right p]; exact (sum_zero m (fun k _ => by rw [ite_eq_right (fun h => p h.1)])).symm
  rw [a, sum_swap]
  apply sum_congr; intro k hk
  by_cases q : Q k
  · have b := h2 k hk q
    rw [ite_eq_left q, sum_one n (back k) b.1 _ (fun t ht hn => by
      by_cases c : P t ∧ k = there t
      · exact absurd (by rw [c.2]; exact ((h1 t ht c.1).2.2).symm) hn
      · rw [ite_eq_right c])]
    rw [ite_eq_left ⟨b.2.1, b.2.2.symm⟩]
  · rw [ite_eq_right q]; exact sum_zero n (fun t ht => by
      by_cases c : P t ∧ k = there t
      · exact absurd (by rw [c.2]; exact (h1 t ht c.1).2.1) q
      · rw [ite_eq_right c])
/-- starting in the middle and going round once -/
theorem sum_turn (n c : Nat) (h : c < n) (f : Nat → K) : sum n (fun j => f (if c + j ≥ n then c + j - n else c + j)) = sum n f := by
  have a := sum_match n n (fun _ => True) (fun _ => True) (fun j => if c + j ≥ n then c + j - n else c + j)
    (fun k => if k ≥ c then k - c else k + n - c) f
    (fun t ht _ => by refine ⟨?_, trivial, ?_⟩ <;> (repeat' split) <;> omega)
    (fun k hk _ => by refine ⟨?_, trivial, ?_⟩ <;> (repeat' split) <;> omega)
  simpa using a
end
end Second

/-! ## 1. Layers side by side = the convolution over depth (class `Conv` in ten.py) -/
namespace Second
open Lean.Grind
section
variable {K : Type} [CommRing K]

/-- number c of layer z; zeros outside the stack of D layers -/
def inside (D : Nat) (x : Nat → Nat → K) (z : Int) (c : Nat) : K := if 0 ≤ z ∧ z < D then x z.toNat c else 0
/-- layers of the answer -/
def answers (D kd st pd : Nat) : Nat := (D + 2 * pd - kd) / st + 1
/-- the convolution over depth: layer o of the answer. c runs over everything a weight has besides its layer step (input channel and neighbour in the picture): flattening leaves that alone -/
def deep (D Ci kd st pd : Nat) (w x : Nat → Nat → K) (o : Nat) : K :=
  sum kd (fun k => sum Ci (fun c => w k c * inside D x ((o * st : Nat) + (k : Int) - pd) c))
structure Flat where (L step pad imgs m off : Nat)
/-- ten.py, Conv.__init__ -/
def flat (D kd st pd g : Nat) : Flat :=
  if g = 0 ∨ answers D kd st pd ≤ g then ⟨D, D, 0, 1, answers D kd st pd, pd⟩
  else ⟨(g - 1) * st + kd, g * st, pd, (answers D kd st pd + g - 1) / g, g, 0⟩
/-- weight of part e of the answer for layer l of the picture, as ten.py fills it in: all zeros, then for every k the layer e*st+k-off -/
def fill (st off : Nat) (w : Nat → K) (e l : Nat) : Nat → K
  | 0 => 0
  | k + 1 => if e * st + k = l + off then w k else fill st off w e l k
theorem fill_is (st off : Nat) (w : Nat → K) (e l kd : Nat) :
    fill st off w e l kd = if e * st ≤ l + off ∧ l + off < e * st + kd then w (l + off - e * st) else 0 := by
  induction kd with
  | zero => rw [ite_eq_right (by omega)]; rfl
  | succ k ih =>
    simp only [fill]
    by_cases h : e * st + k = l + off
    · rw [ite_eq_left h, ite_eq_left (by omega)]; congr 1; omega
    · rw [ite_eq_right h, ih]
      by_cases h2 : e * st ≤ l + off ∧ l + off < e * st + k
      · rw [ite_eq_left h2, ite_eq_left (by omega)]
      · rw [ite_eq_right h2, ite_eq_right (by omega)]

theorem digit (n a b : Nat) (h : b < n) : (a * n + b) / n = a ∧ (a * n + b) % n = b := by
  constructor
  · rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt h]; omega
  · rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h]

/-- picture i, part e of the flat convolution is layer i*m+e of the convolution over depth, for every number of layers, step, padding and g -/
theorem flat_is_deep (D Ci kd st pd g : Nat) (w x : Nat → Nat → K) (i e : Nat)
    (hi : i < (flat D kd st pd g).imgs) (he : e < (flat D kd st pd g).m) :
    sum ((flat D kd st pd g).L * Ci) (fun q =>
        fill st (flat D kd st pd g).off (fun k => w k (q % Ci)) e (q / Ci) kd
          * inside D x ((i * (flat D kd st pd g).step : Nat) - ((flat D kd st pd g).pad : Int) + (q / Ci : Nat)) (q % Ci))
      = deep D Ci kd st pd w x (i * (flat D kd st pd g).m + e) := by
  rw [sum_pairs]
  have key : ∀ (L step pad m off : Nat), (∀ k, k < kd → off ≤ e * st + k → e * st + k - off < L →
        ((i * step : Nat) : Int) - pad + (e * st + k - off : Nat) = ((i * m + e) * st : Nat) + (k : Int) - pd) →
      (∀ k, k < kd → ¬ (off ≤ e * st + k ∧ e * st + k - off < L) → ∀ c, inside D x (((i * m + e) * st : Nat) + (k : Int) - pd) c = 0) →
      sum L (fun l => sum Ci (fun c => fill st off (fun k => w k ((l * Ci + c) % Ci)) e ((l * Ci + c) / Ci) kd
          * inside D x ((i * step : Nat) - (pad : Int) + ((l * Ci + c) / Ci : Nat)) ((l * Ci + c) % Ci))) = deep D Ci kd st pd w x (i * m + e) := by
    intro L step pad m off h1 h2
    have a : sum L (fun l => sum Ci (fun c => fill st off (fun k => w k ((l * Ci + c) % Ci)) e ((l * Ci + c) / Ci) kd
          * inside D x ((i * step : Nat) - (pad : Int) + ((l * Ci + c) / Ci : Nat)) ((l * Ci + c) % Ci)))
        = sum L (fun l => if e * st ≤ l + off ∧ l + off < e * st + kd then
            (fun k => sum Ci (fun c => w k c * inside D x (((i * m + e) * st : Nat) + (k : Int) - pd) c)) (l + off - e * st) else 0) := by
      apply sum_congr; intro l hl
      by_cases h : e * st ≤ l + off ∧ l + off < e * st + kd
      · rw [ite_eq_left h]; apply sum_congr; intro c hc
        rw [(digit Ci l c hc).1, (digit Ci l c hc).2, fill_is, ite_eq_left h]
        have := h1 (l + off - e * st) (by omega) (by omega) (by omega)
        rw [show e * st + (l + off - e * st) - off = l by omega] at this
        rw [this]
      · rw [ite_eq_right h]; apply sum_zero; intro c hc
        rw [(digit Ci l c hc).1, fill_is, ite_eq_right h]; grind
    rw [a, sum_match L kd (fun l => e * st ≤ l + off ∧ l + off < e * st + kd) (fun k => off ≤ e * st + k ∧ e * st + k - off < L)
      (fun l => l + off - e * st) (fun k => e * st + k - off) (fun k => sum Ci (fun c => w k c * inside D x (((i * m + e) * st : Nat) + (k : Int) - pd) c))
      (fun l hl h => by omega) (fun k hk h => by omega)]
    apply sum_congr; intro k hk
    by_cases h : off ≤ e * st + k ∧ e * st + k - off < L
    · rw [ite_eq_left h]
    · rw [ite_eq_right h]; symm; apply sum_zero; intro c hc; rw [h2 k hk h c]; grind
  by_cases hg : g = 0 ∨ answers D kd st pd ≤ g
  · simp only [flat, ite_eq_left hg] at hi he ⊢
    have i0 : i = 0 := by omega
    subst i0
    apply key
    · intro k hk h1 h2; simp only [Nat.zero_mul, Nat.zero_add]; omega
    · intro k hk h c; simp only [Nat.zero_mul, Nat.zero_add, inside]; rw [ite_eq_right (by omega)]
  · simp only [flat, ite_eq_right hg] at hi he ⊢
    have m1 : e * st ≤ (g - 1) * st := Nat.mul_le_mul_right st (by omega)
    apply key
    · intro k hk h1 h2
      have : (i * g + e) * st = i * (g * st) + e * st := by rw [Nat.add_mul, Nat.mul_assoc]
      omega
    · intro k hk h; exact absurd (by omega) h

/-- every layer of the answer is there: part o%m of picture o/m -/
theorem answer_is_there (D kd st pd g o : Nat) (h : o < answers D kd st pd) :
    o / (flat D kd st pd g).m < (flat D kd st pd g).imgs ∧ o % (flat D kd st pd g).m < (flat D kd st pd g).m
      ∧ o / (flat D kd st pd g).m * (flat D kd st pd g).m + o % (flat D kd st pd g).m = o := by
  have hm : 0 < (flat D kd st pd g).m := by
    unfold flat; by_cases hg : g = 0 ∨ answers D kd st pd ≤ g
    · rw [ite_eq_left hg]; show 0 < answers D kd st pd; omega
    · rw [ite_eq_right hg]; show 0 < g; omega
  refine ⟨?_, Nat.mod_lt _ hm, Nat.div_add_mod' _ _⟩
  unfold flat; by_cases hg : g = 0 ∨ answers D kd st pd ≤ g
  · rw [ite_eq_left hg]; show o / answers D kd st pd < 1; rw [Nat.div_eq_of_lt h]; omega
  · rw [ite_eq_right hg]; show o / g < (answers D kd st pd + g - 1) / g
    have : 0 < g := by omega
    have a : o / g + 1 = (o + g) / g := (Nat.add_div_right o this).symm
    have b : (o + g) / g ≤ (answers D kd st pd + g - 1) / g := Nat.div_le_div_right (by omega)
    omega

/-- averages: layers from D on are padding and are never counted; every real layer of every place is counted once (base.h, `gather`: picture i, part ly, z0 = i*m+ly, nothing if z0 >= deep) -/
theorem padding_not_counted (imgs m D HW : Nat) (h : D ≤ imgs * m) (f : Nat → Nat → K) :
    sum imgs (fun i => sum m (fun ly => if i * m + ly < D then sum HW (f (i * m + ly)) else 0)) = sum D (fun z => sum HW (f z)) := by
  have a := sum_pairs imgs m (fun t => if t < D then sum HW (f t) else 0)
  rw [← a]
  have b := sum_match (imgs * m) D (fun t => t < D) (fun _ => True) id id (fun z => sum HW (f z))
    (fun t _ h => ⟨h, trivial, rfl⟩) (fun k hk _ => ⟨by show k < imgs * m; omega, hk, rfl⟩)
  simpa using b
end

/-! ### where `apply` lays a layer (ten.cu) -/
/-- `to(v)`: layer v goes to place q of picture k -/
def goes (L step pad imgs : Nat) (v : Int) (k q : Nat) : Prop := k < imgs ∧ q < L ∧ (q : Int) = v + pad - (k * step : Nat)
/-- what the thread of layer z0 writes: its numbers ... -/
def writes (L step pad imgs deep z0 k q : Nat) : Prop := z0 < deep ∧ goes L step pad imgs z0 k q
/-- ... and the zero layers it looks after: -1-z0 in front, 2*deep-1-z0 behind -/
def zeros (L step pad imgs deep z0 k q : Nat) : Prop := z0 < deep ∧
  ((z0 < pad ∧ goes L step pad imgs (-1 - (z0 : Int)) k q) ∨
   (2 * (deep : Int) - 1 - z0 ≤ ((imgs - 1) * step : Nat) - (pad : Int) + L - 1 ∧ goes L step pad imgs (2 * (deep : Int) - 1 - z0) k q))
/-- every place of every picture gets exactly one layer: the right one, or zeros where the stack has none. The two conditions are those `applyx` refuses to work without -/
theorem laid_down (L step pad imgs deep : Nat) (h1 : pad ≤ deep) (h2 : ((imgs - 1) * step : Nat) - (pad : Int) + L - deep ≤ deep)
    (k q : Nat) (hk : k < imgs) (hq : q < L) :
    (∀ z : Nat, z < deep → (z : Int) = (k * step : Nat) - (pad : Int) + q →
        (∀ z0, writes L step pad imgs deep z0 k q ↔ z0 = z) ∧ ∀ z0, ¬ zeros L step pad imgs deep z0 k q) ∧
    ((((k * step : Nat) - (pad : Int) + q < 0) ∨ (deep : Int) ≤ (k * step : Nat) - (pad : Int) + q) →
        (∀ z0, ¬ writes L step pad imgs deep z0 k q) ∧ ∃ z0, zeros L step pad imgs deep z0 k q ∧ ∀ z1, zeros L step pad imgs deep z1 k q → z1 = z0) := by
  have m : k * step ≤ (imgs - 1) * step := Nat.mul_le_mul_right step (by omega)
  unfold writes zeros goes
  refine ⟨fun z hz e => ⟨fun z0 => ⟨fun h => by omega, fun h => by omega⟩, fun z0 h => by omega⟩, fun h => ⟨fun z0 h => by omega, ?_⟩⟩
  rcases h with h | h
  · refine ⟨(-1 - ((k * step : Nat) - (pad : Int) + q)).toNat, ⟨by omega, Or.inl ⟨by omega, hk, hq, by omega⟩⟩, fun z1 h' => by omega⟩
  · refine ⟨(2 * (deep : Int) - 1 - ((k * step : Nat) - (pad : Int) + q)).toNat, ⟨by omega, Or.inr ⟨by omega, hk, hq, by omega⟩⟩, fun z1 h' => by omega⟩
/-- a layer goes to at most three pictures, one after the other (`y[3]`; L <= 3*step is asked for) -/
theorem three_pictures (L step pad imgs : Nat) (h : L ≤ 3 * step) (v : Int) (k q k' q' : Nat)
    (a : goes L step pad imgs v k q) (b : goes L step pad imgs v k' q') : k < k' + 3 := by
  unfold goes at a b
  rcases Nat.lt_or_ge k (k' + 3) with c | c
  · exact c
  · have : (k' + 3) * step ≤ k * step := Nat.mul_le_mul_right step c
    rw [Nat.add_mul] at this; omega
/-- and a thread has at most two places for zeros (`e[2]`): one in the first picture, one in the last, for every shape class Conv makes with padding <= step -/
theorem two_zeros (D kd st pd g : Nat) (hg : ¬ (g = 0 ∨ answers D kd st pd ≤ g)) (h : pd ≤ st) (hk : kd ≤ D + 2 * pd) (z0 k q : Nat) :
    let f := flat D kd st pd g
    (z0 < f.pad → goes f.L f.step f.pad f.imgs (-1 - (z0 : Int)) k q → k = 0) ∧
    (z0 < D → goes f.L f.step f.pad f.imgs (2 * (D : Int) - 1 - z0) k q → k = f.imgs - 1) := by
  simp only [flat, ite_eq_right hg, goes]
  have g0 : 0 < g := by omega
  constructor
  · intro a b
    rcases Nat.eq_zero_or_pos k with c | c
    · exact c
    · have : 1 * (g * st) ≤ k * (g * st) := Nat.mul_le_mul_right _ c
      have : 1 * st ≤ g * st := Nat.mul_le_mul_right _ g0
      omega
  · intro a b
    rcases Nat.lt_or_ge k ((answers D kd st pd + g - 1) / g - 1) with c | c
    · exfalso
      -- picture k is not the last one: all its answers are real ones, so all it needs lies inside the stack
      have n1 : (k + 2) * g ≤ answers D kd st pd + g - 1 := by
        have : (k + 2) * g ≤ (answers D kd st pd + g - 1) / g * g := Nat.mul_le_mul_right g (by omega)
        have := Nat.div_mul_le_self (answers D kd st pd + g - 1) g
        omega
      have n2 : (answers D kd st pd - 1) * st ≤ D + 2 * pd - kd := by
        have := Nat.div_mul_le_self (D + 2 * pd - kd) st
        unfold answers; rw [Nat.add_sub_cancel]; exact this
      have n3 : (k * g + (g - 1) + 1) * st ≤ (answers D kd st pd - 1) * st := Nat.mul_le_mul_right st (by rw [Nat.add_mul] at n1; omega)
      have n4 : (k * g + (g - 1) + 1) * st = k * (g * st) + (g - 1) * st + st := by rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc]; omega
      omega
    · omega
end Second

/-! ## 2 and 4. The shifted start reads the neighbour; regions, tiles and the split over the units -/
namespace Second

/-! ### the matrix unit's shifted start (flow.cu): UX = 8 places, UY = 16 lines a tile, KY x KX tiles a region, one place more on every side -/
/-- places in a line of the buffer -/
def BW (KX : Nat) : Nat := 8 * KX + 2
/-- places of a layer in the buffer -/
def BOX (KY KX : Nat) : Nat := BW KX * (16 * KY + 2)
/-- where the unit reads row r (0..127) for tile k, neighbour q (0..8), layer number `slot` of the buffer: A0 + (k/KX*UY*BW + k%KX*UX) + slot*BOX + (q/3*BW + q%3), and 8 rows are one piece, pieces BW apart -/
def reads (KY KX slot k q r : Nat) : Nat := slot * BOX KY KX + (k / KX * 16 * BW KX + k % KX * 8) + (q / 3 * BW KX + q % 3) + (r / 8 * BW KX + r % 8)

/-- it reads exactly the neighbour (q/3-1 lines, q%3-1 places) of line r/8, place r%8 of the tile, by the loaders' own reckoning (slot i/BOX, line i%BOX/BW - 1, place i%BOX%BW - 1), and never leaves the box -/
theorem reads_neighbour (KY KX ZA slot k q r : Nat) (hs : slot < ZA) (hk : k < KY * KX) (hq : q < 9) (hr : r < 128) :
    let i := reads KY KX slot k q r
    i < ZA * BOX KY KX ∧ i / BOX KY KX = slot
      ∧ ((i % BOX KY KX / BW KX : Nat) : Int) - 1 = (k / KX * 16 + r / 8 : Nat) + ((q / 3 : Nat) : Int) - 1
      ∧ ((i % BOX KY KX % BW KX : Nat) : Int) - 1 = (k % KX * 8 + r % 8 : Nat) + ((q % 3 : Nat) : Int) - 1 := by
  have x0 : 0 < KX := Nat.pos_of_ne_zero (fun h => by subst h; simp at hk)
  have ty : k / KX < KY := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)
  have tx : k % KX < KX := Nat.mod_lt _ x0
  have l : k / KX * 16 + q / 3 + r / 8 < 16 * KY + 2 := by omega
  have c : k % KX * 8 + q % 3 + r % 8 < BW KX := by unfold BW; omega
  have e : reads KY KX slot k q r = slot * BOX KY KX + ((k / KX * 16 + q / 3 + r / 8) * BW KX + (k % KX * 8 + q % 3 + r % 8)) := by
    unfold reads; rw [Nat.add_mul, Nat.add_mul]; omega
  have lt : (k / KX * 16 + q / 3 + r / 8) * BW KX + (k % KX * 8 + q % 3 + r % 8) < BOX KY KX := by
    have : (k / KX * 16 + q / 3 + r / 8 + 1) * BW KX ≤ (16 * KY + 2) * BW KX := Nat.mul_le_mul_right _ l
    unfold BOX; rw [Nat.mul_comm (BW KX)]; rw [Nat.add_mul] at this; omega
  have m : (slot + 1) * BOX KY KX ≤ ZA * BOX KY KX := Nat.mul_le_mul_right _ hs
  rw [Nat.add_mul] at m
  dsimp only
  rw [e, (digit _ slot _ lt).1, (digit _ slot _ lt).2, (digit _ _ _ c).1, (digit _ _ _ c).2]
  refine ⟨by omega, rfl, by omega, by omega⟩

/-- every piece (half h of the 16 numbers, place i of the buffer) is written by one loader thread, once: thread tl, turn k write half tl%2, place tl/2 + k*ST -/
theorem loaders_once (ST NP KL h i : Nat) (hs : 0 < ST) (hh : h < 2) (hi : i < NP) (hk : (NP + ST - 1) / ST ≤ KL) :
    ∃ tl k, tl < 2 * ST ∧ k < KL ∧ tl % 2 = h ∧ tl / 2 + k * ST = i ∧
      ∀ tl' k', tl' < 2 * ST → tl' % 2 = h → tl' / 2 + k' * ST = i → tl' = tl ∧ k' = k := by
  have a := Nat.mod_lt i hs
  have b := Nat.div_add_mod' i ST
  refine ⟨2 * (i % ST) + h, i / ST, by omega, ?_, by omega, by omega, ?_⟩
  · have : i / ST + 1 = (i + ST) / ST := (Nat.add_div_right i hs).symm
    have : (i + ST) / ST ≤ (NP + ST - 1) / ST := Nat.div_le_div_right (by omega)
    omega
  · intro tl' k' h1 h2 h3
    have d := digit ST k' (tl' / 2) (by omega)
    rw [show k' * ST + tl' / 2 = i by omega] at d
    omega

/-! ### regions, tiles, rows -/
/-- `spot(i)`: part, square, first layer, first line, first place of region i -/
def spot (KY KX Z rx ry zs B i : Nat) : Nat × Nat × Nat × Nat × Nat :=
  (i / rx / ry / zs / B, i / rx / ry / zs % B, i / rx / ry % zs * Z, i / rx % ry * (KY * 16), i % rx * (KX * 8))
/-- the place whose answers row `row` of slab q (tile q/Z, layer q%Z) of region i holds (readers: `rest`, `base`, `inside`) -/
def holds (KY KX Z rx ry zs B i q row : Nat) : Nat × Nat × Nat × Nat × Nat :=
  let p := spot KY KX Z rx ry zs B i
  (p.1, p.2.1, p.2.2.1 + q % Z, p.2.2.2.1 + q / Z / KX * 16 + row / 8, p.2.2.2.2 + q / Z % KX * 8 + row % 8)
/-- who holds a place -/
def holder (KY KX Z rx ry zs B part s z y x : Nat) : Nat × Nat × Nat :=
  ((((part * B + s) * zs + z / Z) * ry + y / (KY * 16)) * rx + x / (KX * 8), (y % (KY * 16) / 16 * KX + x % (KX * 8) / 8) * Z + z % Z, y % 16 * 8 + x % 8)

/-- every place of every layer of every square (and part of the outputs) lies in one region, tile and row -/
theorem places_onto (KY KX Z rx ry zs B parts part s z y x : Nat) (h1 : part < parts) (h2 : s < B) (h3 : z < zs * Z) (h4 : y < ry * (KY * 16)) (h5 : x < rx * (KX * 8)) :
    let w := holder KY KX Z rx ry zs B part s z y x
    w.1 < parts * B * zs * ry * rx ∧ w.2.1 < KY * KX * Z ∧ w.2.2 < 128 ∧ holds KY KX Z rx ry zs B w.1 w.2.1 w.2.2 = (part, s, z, y, x) := by
  have z0 : 0 < Z := Nat.pos_of_ne_zero (fun h => by subst h; simp at h3)
  have ky : 0 < KY := Nat.pos_of_ne_zero (fun h => by subst h; simp at h4)
  have kx : 0 < KX := Nat.pos_of_ne_zero (fun h => by subst h; simp at h5)
  have a3 : z / Z < zs := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h3)
  have a4 : y / (KY * 16) < ry := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h4)
  have a5 : x / (KX * 8) < rx := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h5)
  have b3 := Nat.mod_lt z z0
  have b4 := Nat.mod_lt y (show 0 < KY * 16 by omega)
  have b5 := Nat.mod_lt x (show 0 < KX * 8 by omega)
  have c4 : y % (KY * 16) / 16 < KY := by omega
  have c5 : x % (KX * 8) / 8 < KX := by omega
  have e4 : y % (KY * 16) % 16 = y % 16 := Nat.mod_mul_left_mod y KY 16
  have e5 : x % (KX * 8) % 8 = x % 8 := Nat.mod_mul_left_mod x KX 8
  have up : ∀ a b n : Nat, a < n → b * n + n ≤ b * n + a + (n - a) := by intros; omega
  have bound : ∀ (n a b N : Nat), a < N → b < n → a * n + b < N * n := by
    intro n a b N ha hb
    have : (a + 1) * n ≤ N * n := Nat.mul_le_mul_right n ha
    rw [Nat.add_mul] at this; omega
  have d1 := Nat.div_add_mod' z Z
  have d2 := Nat.div_add_mod' y (KY * 16)
  have d3 := Nat.div_add_mod' x (KX * 8)
  dsimp only [holder, holds, spot]
  refine ⟨bound _ _ _ _ (bound _ _ _ _ (bound _ _ _ _ (bound _ _ _ _ h1 h2) a3) a4) a5, bound _ _ _ _ (bound _ _ _ _ c4 c5) b3, by omega, ?_⟩
  rw [(digit _ _ _ a5).1, (digit _ _ _ a5).2, (digit _ _ _ a4).1, (digit _ _ _ a4).2, (digit _ _ _ a3).1, (digit _ _ _ a3).2, (digit _ _ _ h2).1, (digit _ _ _ h2).2,
    (digit _ _ _ b3).1, (digit _ _ _ b3).2, (digit _ _ _ c5).1, (digit _ _ _ c5).2]
  refine Prod.ext rfl (Prod.ext rfl (Prod.ext ?_ (Prod.ext ?_ ?_))) <;> dsimp only <;> omega

/-- and in no other: whatever region, tile and row hold it, they are the ones `holder` names -/
theorem places_once (KY KX Z rx ry zs B i q row : Nat) (hq : q < KY * KX * Z) (hr : row < 128) :
    let p := holds KY KX Z rx ry zs B i q row
    holder KY KX Z rx ry zs B p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2 = (i, q, row) := by
  have z0 : 0 < Z := Nat.pos_of_ne_zero (fun h => by subst h; simp at hq)
  have kx : 0 < KX := Nat.pos_of_ne_zero (fun h => by subst h; simp at hq)
  have q1 : q / Z < KY * KX := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hq)
  have q2 : q / Z / KX < KY := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact q1)
  have q3 := Nat.mod_lt (q / Z) kx
  have q4 := Nat.mod_lt q z0
  have a : q / Z % KX * 8 + row % 8 < KX * 8 := by omega
  have b : q / Z / KX * 16 + row / 8 < KY * 16 := by omega
  have e1 := Nat.div_add_mod' i rx
  have e2 := Nat.div_add_mod' (i / rx) ry
  have e3 := Nat.div_add_mod' (i / rx / ry) zs
  have e4 := Nat.div_add_mod' (i / rx / ry / zs) B
  have e5 := Nat.div_add_mod' q Z
  have e6 := Nat.div_add_mod' (q / Z) KX
  have m1 : ∀ n a t : Nat, (n * (KX * 8) + (a * 8 + t)) % 8 = t % 8 := by intro n a t; rw [← Nat.mul_assoc]; omega
  have m2 : ∀ n a t : Nat, (n * (KY * 16) + (a * 16 + t)) % 16 = t % 16 := by intro n a t; rw [← Nat.mul_assoc]; omega
  dsimp only [holder, holds, spot]
  rw [Nat.add_assoc (i % rx * (KX * 8)), Nat.add_assoc (i / rx % ry * (KY * 16)), (digit _ _ _ a).1, (digit _ _ _ a).2, (digit _ _ _ b).1, (digit _ _ _ b).2, (digit _ _ _ q4).1, (digit _ _ _ q4).2,
    m1, m2, e4, e3, e2, e1]
  refine Prod.ext rfl (Prod.ext ?_ ?_) <;> dsimp only
  · rw [show (q / Z / KX * 16 + row / 8) / 16 = q / Z / KX by omega, show (q / Z % KX * 8 + row % 8) / 8 = q / Z % KX by omega, e6, e5]
  · omega

/-- cutting a row of numbers at places that only go up: every number lies in one piece -/
theorem cut_once (f : Nat → Nat) (up : ∀ b, f b ≤ f (b + 1)) (n i : Nat) (h0 : f 0 ≤ i) (hn : i < f n) :
    ∃ b, b < n ∧ f b ≤ i ∧ i < f (b + 1) ∧ ∀ c, f c ≤ i → i < f (c + 1) → c = b := by
  have mono : ∀ a k, f a ≤ f (a + k) := by
    intro a k; induction k with
    | zero => exact Nat.le_refl _
    | succ k ih => exact Nat.le_trans ih (up (a + k))
  have ex : ∃ b, b < n ∧ f b ≤ i ∧ i < f (b + 1) := by
    induction n with
    | zero => omega
    | succ n ih =>
      rcases Nat.lt_or_ge i (f n) with h | h
      · obtain ⟨b, hb, h⟩ := ih h; exact ⟨b, by omega, h⟩
      · exact ⟨n, by omega, h, hn⟩
  obtain ⟨b, hb, h1, h2⟩ := ex
  refine ⟨b, hb, h1, h2, fun c c1 c2 => ?_⟩
  rcases Nat.lt_trichotomy c b with h | h | h
  · have := mono (c + 1) (b - (c + 1)); rw [show c + 1 + (b - (c + 1)) = b by omega] at this; omega
  · exact h
  · have := mono (b + 1) (c - (b + 1)); rw [show b + 1 + (c - (b + 1)) = c by omega] at this; omega
/-- unit b of n does the regions from b*items/n to (b+1)*items/n: every region is done by one unit -/
theorem units_once (n items i : Nat) (hn : 0 < n) (hi : i < items) :
    ∃ b, b < n ∧ b * items / n ≤ i ∧ i < (b + 1) * items / n ∧ ∀ c, c * items / n ≤ i → i < (c + 1) * items / n → c = b := by
  apply cut_once (fun b => b * items / n)
  · intro b; exact Nat.div_le_div_right (Nat.mul_le_mul_right items (Nat.le_succ b))
  · simp
  · show i < n * items / n; rw [Nat.mul_comm, Nat.mul_div_cancel items hn]; exact hi

theorem digit_next (n i : Nat) (hn : 0 < n) :
    (i % n + 1 < n → (i + 1) / n = i / n ∧ (i + 1) % n = i % n + 1) ∧ (i % n + 1 = n → (i + 1) / n = i / n + 1 ∧ (i + 1) % n = 0) := by
  have e := Nat.div_add_mod' i n
  constructor
  · intro h; have := digit n (i / n) (i % n + 1) h; rw [show i / n * n + (i % n + 1) = i + 1 by omega] at this; exact this
  · intro h; have := digit n (i / n + 1) 0 hn; rw [Nat.add_mul, show i / n * n + 1 * n + 0 = i + 1 by omega] at this; exact this
theorem up_to (a n : Nat) (hn : 0 < n) (k : Nat) : a ≤ k * n ↔ (a + n - 1) / n ≤ k := by
  constructor
  · intro h
    rcases Nat.lt_or_ge k ((a + n - 1) / n) with c | c
    · exfalso
      have : (k + 1) * n ≤ (a + n - 1) / n * n := Nat.mul_le_mul_right n c
      have := Nat.div_mul_le_self (a + n - 1) n
      rw [Nat.add_mul] at *; omega
    · exact c
  · intro h
    have : (a + n - 1) / n * n ≤ k * n := Nat.mul_le_mul_right n h
    have e := Nat.div_add_mod' (a + n - 1) n; have := Nat.mod_lt (a + n - 1) hn
    omega
/-- the turning start: which 16 inputs and which layer step region i begins with -/
def begins (KY KX rx CI ES y0 x0 z0 : Nat) : Nat × Nat :=
  let rg := y0 / (KY * 16) * rx + x0 / (KX * 8) + z0; (rg % CI, rg / CI % ES)
/-- `next`: the region after p without working `spot` out again (none: it does call `spot`): first place, first line, c0, k0 -/
def nextx (KY KX H W CI ES : Nat) (p : Nat × Nat × Nat × Nat) : Option (Nat × Nat × Nat × Nat) :=
  let (y0, x0, c0, k0) := p
  let (y1, x1) := if W ≤ x0 + KX * 8 then (y0 + KY * 16, 0) else (y0, x0 + KX * 8)
  if H ≤ y1 then none else some (if c0 + 1 = CI then (y1, x1, 0, if k0 + 1 = ES then 0 else k0 + 1) else (y1, x1, c0 + 1, k0))
theorem next_is_spot (KY KX Z rx ry zs B H W CI ES i : Nat) (hky : 0 < KY) (hkx : 0 < KX) (hW : 0 < W) (hH : 0 < H) (hCI : 0 < CI) (hES : 0 < ES)
    (hrx : rx = (W + KX * 8 - 1) / (KX * 8)) (hry : ry = (H + KY * 16 - 1) / (KY * 16)) (r : Nat × Nat × Nat × Nat) :
    let a := spot KY KX Z rx ry zs B i
    let b := spot KY KX Z rx ry zs B (i + 1)
    nextx KY KX H W CI ES (a.2.2.2.1, a.2.2.2.2, begins KY KX rx CI ES a.2.2.2.1 a.2.2.2.2 a.2.2.1) = some r →
      r = (b.2.2.2.1, b.2.2.2.2, begins KY KX rx CI ES b.2.2.2.1 b.2.2.2.2 b.2.2.1) ∧ b.1 = a.1 ∧ b.2.1 = a.2.1 ∧ b.2.2.1 = a.2.2.1 := by
  have x8 : 0 < KX * 8 := by omega
  have y16 : 0 < KY * 16 := by omega
  have rx0 : 0 < rx := by rw [hrx]; exact Nat.div_pos (by omega) x8
  have ry0 : 0 < ry := by rw [hry]; exact Nat.div_pos (by omega) y16
  have ux := up_to W (KX * 8) x8 (i % rx + 1); rw [← hrx, Nat.add_mul, Nat.one_mul] at ux
  have uy := up_to H (KY * 16) y16 (i / rx % ry + 1); rw [← hry, Nat.add_mul, Nat.one_mul] at uy
  have uy0 := up_to H (KY * 16) y16 (i / rx % ry); rw [← hry] at uy0
  have mx := Nat.mod_lt i rx0
  have my := Nat.mod_lt (i / rx) ry0
  have dx := digit_next rx i rx0
  have dy := digit_next ry (i / rx) ry0
  dsimp only [spot, begins, nextx]
  rw [Nat.mul_div_cancel _ y16, Nat.mul_div_cancel _ x8, Nat.mul_div_cancel _ y16, Nat.mul_div_cancel _ x8]
  have turn : ∀ rg : Nat, (if rg % CI + 1 = CI then (0, if rg / CI % ES + 1 = ES then 0 else rg / CI % ES + 1) else (rg % CI + 1, rg / CI % ES)) = ((rg + 1) % CI, (rg + 1) / CI % ES) := by
    intro rg
    have mc := Nat.mod_lt rg hCI
    have me := Nat.mod_lt (rg / CI) hES
    have d := digit_next CI rg hCI
    by_cases h : rg % CI + 1 = CI
    · rw [ite_eq_left h, (d.2 h).1, (d.2 h).2]
      have f := digit_next ES (rg / CI) hES
      by_cases g : rg / CI % ES + 1 = ES
      · rw [ite_eq_left g, (f.2 g).2]
      · rw [ite_eq_right g, (f.1 (by omega)).2]
    · rw [ite_eq_right h, (d.1 (by omega)).1, (d.1 (by omega)).2]
  have pull : ∀ (c : Prop) [Decidable c] (y x a b d e : Nat), (if c then (y, x, a, b) else (y, x, d, e)) = (y, x, if c then (a, b) else (d, e)) := by
    intro c _ y x a b d e; by_cases h : c
    · rw [ite_eq_left h, ite_eq_left h]
    · rw [ite_eq_right h, ite_eq_right h]
  by_cases h : W ≤ i % rx * (KX * 8) + KX * 8
  · have hx : i % rx + 1 = rx := by have := ux.1 h; omega
    simp only [ite_eq_left h]
    by_cases g : H ≤ i / rx % ry * (KY * 16) + KY * 16
    · rw [ite_eq_left g]; intro k; exact absurd k (by simp)
    · rw [ite_eq_right g, pull, turn]
      intro k; have k := (Option.some.inj k).symm
      have hy : i / rx % ry + 1 < ry := by rcases Nat.lt_or_ge (i / rx % ry + 1) ry with c | c; exact c; exact absurd (uy.2 c) g
      rw [(dx.2 hx).1, (dx.2 hx).2, (dy.1 hy).1, (dy.1 hy).2, k]
      refine ⟨?_, rfl, rfl, rfl⟩
      have : (i / rx % ry + 1) * rx + 0 + i / rx / ry % zs * Z = i / rx % ry * rx + i % rx + i / rx / ry % zs * Z + 1 := by rw [Nat.add_mul]; omega
      rw [this, Nat.add_mul (i / rx % ry) 1 (KY * 16), Nat.one_mul, Nat.zero_mul]
  · have hx : i % rx + 1 < rx := by rcases Nat.lt_or_ge (i % rx + 1) rx with c | c; exact c; exact absurd (ux.2 c) h
    simp only [ite_eq_right h]
    have g : ¬ H ≤ i / rx % ry * (KY * 16) := fun c => by have := uy0.1 c; omega
    rw [ite_eq_right g, pull, turn]
    intro k; have k := (Option.some.inj k).symm
    rw [(dx.1 hx).1, (dx.1 hx).2, k]
    refine ⟨?_, rfl, rfl, rfl⟩
    rw [Nat.add_mul (i % rx) 1 (KX * 8), Nat.one_mul, show i / rx % ry * rx + (i % rx + 1) + i / rx / ry % zs * Z = i / rx % ry * rx + i % rx + i / rx / ry % zs * Z + 1 by omega]
end Second

/-! ## 3. The flow adds every product once (flow.cu, one layer of answers an instruction) -/
namespace Second
open Lean.Grind

/-! ### loops as the program runs them -/
def loop {σ : Type} : Nat → (Nat → σ → σ) → σ → σ
  | 0, _, s => s
  | n + 1, f, s => f n (loop n f s)
/-- looking at one part of the state only -/
theorem loop_view {σ τ : Type} (see : σ → τ) (n : Nat) (f : Nat → σ → σ) (g : Nat → τ → τ) (h : ∀ i, i < n → ∀ s, see (f i s) = g i (see s)) (s : σ) :
    see (loop n f s) = loop n g (see s) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [loop]; rw [h n (by omega), ih (fun i hi => h i (by omega))]
theorem loop_none {τ : Type} (n : Nat) (g : Nat → τ → τ) (h : ∀ i, i < n → ∀ a, g i a = a) (a : τ) : loop n g a = a := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [loop]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]
theorem loop_only {τ : Type} (n k : Nat) (hk : k < n) (g : Nat → τ → τ) (h : ∀ i, i < n → i ≠ k → ∀ a, g i a = a) (a : τ) : loop n g a = g k a := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [loop]
    by_cases e : k = n
    · subst e; rw [loop_none k g (fun i hi => h i (by omega) (by omega))]
    · rw [ih (by omega) (fun i hi hn => h i (by omega) hn), h n (by omega) (by omega)]
theorem loop_same {τ : Type} (n : Nat) (f g : Nat → τ → τ) (h : ∀ i, i < n → ∀ a, f i a = g i a) (a : τ) : loop n f a = loop n g a := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [loop]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

section
variable {K : Type} [CommRing K]
theorem loop_add (n : Nat) (v : Nat → K) (a : K) : loop n (fun i a => a + v i) a = a + sum n v := by
  induction n with
  | zero => simp only [loop, sum]; grind
  | succ n ih => simp only [loop, sum]; rw [ih]; grind

/-! ### one instruction of the matrix unit (unit.h, `unit`, `matrix`): 128 rows, `cols` answers, 16 numbers. In pieces of 8 numbers: the second half of the 16 lies `ha` (`hb`) pieces further, 8 rows of the first matrix are one piece and pieces lie `down` apart. keep: added to what is there, otherwise it replaces it -/
def unit (A B : Nat → Nat → K) (ha hb down c a b cols : Nat) (keep : Bool) (T : Nat → Nat → K) : Nat → Nat → K := fun r j =>
  if r < 128 ∧ c ≤ j ∧ j < c + cols then
    (if keep then T r j else 0) + sum 16 (fun i => A (a + i / 8 * ha + (r / 8 * down + r % 8)) (i % 8) * B (b + i / 8 * hb + (j - c)) (i % 8))
  else T r j

/-- a region: its shape and where it starts -/
structure Reg where (N KY KX Z ZA D HD CI ES z0 y0 x0 c0 k0 col : Nat)
def Reg.NP (g : Reg) : Nat := g.ZA * BOX g.KY g.KX
/-- going on from s and round once -/
def wrap (n s j : Nat) : Nat := if s + j ≥ n then s + j - n else s + j
/-- what the loaders have written for the 16 inputs number cc: piece p is half p/NP, place p%NP of the buffer; u: the bent numbers, layer, line, place, channel (zeros outside the picture) -/
def buffer (g : Reg) (u : Nat → Int → Int → Nat → K) (cc p e : Nat) : K :=
  u (g.z0 - g.HD + p % g.NP / BOX g.KY g.KX) (g.y0 + ((p % g.NP % BOX g.KY g.KX / BW g.KX : Nat) : Int) - 1)
    (g.x0 + ((p % g.NP % BOX g.KY g.KX % BW g.KX : Nat) : Int) - 1) (cc * 16 + p / g.NP * 8 + e)
/-- a piece of the weights as the host packs it, one layer step a piece: [neighbour][half][answer][8]. W: answer, channel, layer step, neighbour -/
def weights1 (N : Nat) (W : Nat → Nat → Nat → Nat → K) (cc kd p e : Nat) : K := W (p % (2 * N) % N) (cc * 16 + p % (2 * N) / N * 8 + e) kd (p / (2 * N))
/-- and with three layer steps side by side, the last first: [neighbour][half][layer step][answer][8] -/
def weights3 (N : Nat) (W : Nat → Nat → Nat → Nat → K) (cc p e : Nat) : K :=
  W (p % (2 * (3 * N)) % (3 * N) % N) (cc * 16 + p % (2 * (3 * N)) / (3 * N) * 8 + e) (2 - p % (2 * (3 * N)) % (3 * N) / N) (p / (2 * (3 * N)))

/-- what one answer has to be: all inputs, all layer steps that meet a layer of the stack, all nine neighbours -/
def wanted (g : Reg) (KD : Nat) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (z : Nat) (y x : Int) (n : Nat) : K :=
  sum g.CI (fun c => sum KD (fun kd => if g.HD ≤ z + kd ∧ z + kd < g.D + g.HD then
    sum 9 (fun q => sum 16 (fun i => u (z + kd - g.HD) (y + ((q / 3 : Nat) : Int) - 1) (x + ((q % 3 : Nat) : Int) - 1) (c * 16 + i) * W n (c * 16 + i) kd q)) else 0))

omit [CommRing K] in
/-- one instruction of a region: tile k, layer number `slot` of the buffer, neighbour q -/
theorem one_instruction (g : Reg) (u : Nat → Int → Int → Nat → K) (cc slot k q r : Nat) (hs : slot < g.ZA) (hk : k < g.KY * g.KX) (hq : q < 9) (hr : r < 128) (i : Nat) :
    buffer g u cc (slot * BOX g.KY g.KX + (k / g.KX * 16 * BW g.KX + k % g.KX * 8) + (q / 3 * BW g.KX + q % 3) + i / 8 * g.NP + (r / 8 * BW g.KX + r % 8)) (i % 8)
      = u (g.z0 - g.HD + slot) (((g.y0 + (k / g.KX * 16 + r / 8) : Nat) : Int) + ((q / 3 : Nat) : Int) - 1) (((g.x0 + (k % g.KX * 8 + r % 8) : Nat) : Int) + ((q % 3 : Nat) : Int) - 1) (cc * 16 + i) := by
  have a := reads_neighbour g.KY g.KX g.ZA slot k q r hs hk hq hr
  dsimp only at a
  have e : slot * BOX g.KY g.KX + (k / g.KX * 16 * BW g.KX + k % g.KX * 8) + (q / 3 * BW g.KX + q % 3) + i / 8 * g.NP + (r / 8 * BW g.KX + r % 8)
      = i / 8 * g.NP + reads g.KY g.KX slot k q r := by unfold reads; omega
  have d := digit g.NP (i / 8) (reads g.KY g.KX slot k q r) a.1
  unfold buffer
  rw [e, d.1, d.2, a.2.1]
  congr 1 <;> omega

/-! ### the order of the instructions (flow.cu, last branch), one layer step a piece -/
/-- the program of one region: for every 16 inputs (from c0 on), every layer step (from k0 on), every tile, every layer of answers that needs it, nine instructions; `was`: which layers of answers have got something already -/
def region1 (g : Reg) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (s : (Nat → Bool) × (Nat → Nat → K)) : (Nat → Bool) × (Nat → Nat → K) :=
  loop g.CI (fun j s => loop g.ES (fun i s =>
    let kd := wrap g.ES g.k0 i
    let has := fun z => decide (g.HD ≤ g.z0 + z + kd ∧ g.z0 + z + kd < g.D + g.HD)
    (fun z => s.1 z || has z,
     loop (g.KY * g.KX) (fun k T => loop g.Z (fun z T => if has z then
        loop 9 (fun q T => unit (buffer g u (wrap g.CI g.c0 j)) (weights1 g.N W (wrap g.CI g.c0 j) kd) g.NP g.N (BW g.KX)
          (g.col + (k * g.Z + z) * g.N) ((g.z0 + z + kd - g.HD - (g.z0 - g.HD)) * BOX g.KY g.KX + (k / g.KX * 16 * BW g.KX + k % g.KX * 8) + (q / 3 * BW g.KX + q % 3))
          (q * 2 * g.N) g.N (!(!s.1 z && q == 0)) T) T
        else T) T) s.2)) s) s

/-- the sums so far: either something has been written (then it is the sum), or nothing was due yet -/
def Good (c : Bool × K) (t : K) : Prop := (c.1 = true ∧ c.2 = t) ∨ (c.1 = false ∧ t = 0)
theorem loop_good (n : Nat) (f : Nat → Bool × K → Bool × K) (v : Nat → K) (h : ∀ i, i < n → ∀ c t, Good c t → Good (f i c) (t + v i)) (c : Bool × K) (t : K) (g : Good c t) :
    Good (loop n f c) (t + sum n v) := by
  induction n with
  | zero => simp only [loop, sum]; rw [show t + 0 = t by grind]; exact g
  | succ n ih => simp only [loop, sum]; rw [show t + (sum n v + v n) = (t + sum n v) + v n by grind]; exact h n (by omega) _ _ (ih (fun i hi => h i (by omega)))
omit [CommRing K] in
theorem loop_true (n k : Nat) (hk : k < n) (f : Nat → Bool × K → Bool × K) (h1 : ∀ i, i < n → ∀ c, c.1 = true → (f i c).1 = true) (h2 : ∀ c, (f k c).1 = true) (c : Bool × K) :
    (loop n f c).1 = true := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [loop]
    by_cases e : k = n
    · subst e; exact h2 _
    · exact h1 n (by omega) _ (ih (by omega) (fun i hi => h1 i (by omega)))

theorem nine (keepall : Bool) (v : Nat → K) (a : K) :
    loop 9 (fun q a => (if (!(!keepall && q == 0)) = true then a else 0) + v q) a = (if keepall = true then a else 0) + sum 9 v := by
  cases keepall <;> simp [loop, sum] <;> grind

/-- **the flow adds every product of the convolution exactly once**, whatever inputs c0 and layer step k0 a region starts with and whatever was in the unit's memory before; only the first instruction for an answer replaces -/
theorem region1_is_convolution (g : Reg) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (T0 : Nat → Nat → K)
    (hKD : g.ES = 2 * g.HD + 1) (hc : g.c0 < g.CI) (hk0 : g.k0 < g.ES) (hD : g.z0 + g.Z ≤ g.D) (hZA : ∀ z, z < g.D → g.z0 - g.HD ≤ z → z < g.z0 + g.Z + g.HD → z - (g.z0 - g.HD) < g.ZA)
    (k z n r : Nat) (hk : k < g.KY * g.KX) (hz : z < g.Z) (hn : n < g.N) (hr : r < 128) :
    (region1 g u W (fun _ => false, T0)).2 r (g.col + (k * g.Z + z) * g.N + n)
      = wanted g g.ES u W (g.z0 + z) (g.y0 + (k / g.KX * 16 + r / 8) : Nat) (g.x0 + (k % g.KX * 8 + r % 8) : Nat) n := by
  let P : Nat → Prop := fun kd => g.HD ≤ g.z0 + z + kd ∧ g.z0 + z + kd < g.D + g.HD
  let y : Int := (g.y0 + (k / g.KX * 16 + r / 8) : Nat)
  let x : Int := (g.x0 + (k % g.KX * 8 + r % 8) : Nat)
  let S : Nat → Nat → K := fun c kd => sum 9 (fun q => sum 16 (fun i => u (g.z0 + z + kd - g.HD) (y + ((q / 3 : Nat) : Int) - 1) (x + ((q % 3 : Nat) : Int) - 1) (c * 16 + i) * W n (c * 16 + i) kd q))
  let cell : Nat → Nat → Bool × K → Bool × K := fun j i c => (c.1 || decide (P (wrap g.ES g.k0 i)), if P (wrap g.ES g.k0 i) then (if c.1 = true then c.2 else 0) + S (wrap g.CI g.c0 j) (wrap g.ES g.k0 i) else c.2)
  let see : (Nat → Bool) × (Nat → Nat → K) → Bool × K := fun s => (s.1 z, s.2 r (g.col + (k * g.Z + z) * g.N + n))
  have view : see (region1 g u W (fun _ => false, T0)) = loop g.CI (fun j c => loop g.ES (cell j) c) (false, T0 r (g.col + (k * g.Z + z) * g.N + n)) := by
    unfold region1
    refine loop_view see g.CI _ _ (fun j hj s => ?_) _
    refine loop_view see g.ES _ _ (fun i hi s => ?_) _
    have wk : wrap g.ES g.k0 i < g.ES := by unfold wrap; split <;> omega
    refine Prod.ext rfl ?_
    show loop (g.KY * g.KX) _ s.2 r (g.col + (k * g.Z + z) * g.N + n) = _
    have far : ∀ k' z', z' < g.Z → ∀ T, ∀ f : Nat → Nat, ∀ b : Nat → Nat, ∀ keep : Nat → Bool, ∀ A B : Nat → Nat → K, (k' ≠ k ∨ z' ≠ z) →
        loop 9 (fun q T => unit A B g.NP g.N (BW g.KX) (g.col + (k' * g.Z + z') * g.N) (f q) (b q) g.N (keep q) T) T r (g.col + (k * g.Z + z) * g.N + n) = T r (g.col + (k * g.Z + z) * g.N + n) := by
      intro k' z' hz' T f b keep A B ne
      rw [loop_view (fun T : Nat → Nat → K => T r (g.col + (k * g.Z + z) * g.N + n)) 9 _ (fun _ a => a) (fun q _ T => by
        show unit _ _ _ _ _ _ _ _ _ _ _ _ _ = _
        unfold unit
        refine ite_eq_right (fun h => ?_)
        have h1 : k' * g.Z + z' = k * g.Z + z := by
          have a1 := digit g.N (k * g.Z + z) n hn
          have a2 := digit g.N (k' * g.Z + z') ((k * g.Z + z) * g.N + n - (k' * g.Z + z') * g.N) (by omega)
          rw [show (k' * g.Z + z') * g.N + ((k * g.Z + z) * g.N + n - (k' * g.Z + z') * g.N) = (k * g.Z + z) * g.N + n by omega] at a2
          omega
        have b1 := digit g.Z k z hz
        have b2 := digit g.Z k' z' hz'
        rw [h1] at b2; omega) T, loop_none _ _ (fun _ _ _ => rfl)]
    rw [loop_view (fun T : Nat → Nat → K => T r (g.col + (k * g.Z + z) * g.N + n)) (g.KY * g.KX) _
      (fun k' a => if k' = k then (cell j i (s.1 z, a)).2 else a) (fun k' hk' T => ?_)]
    · rw [loop_only _ k hk _ (fun i _ hne a => ite_eq_right hne)]; rw [ite_eq_left rfl]
    · show loop g.Z _ T r _ = _
      rw [loop_view (fun T : Nat → Nat → K => T r (g.col + (k * g.Z + z) * g.N + n)) g.Z _
        (fun z' a => if k' = k ∧ z' = z then (cell j i (s.1 z, a)).2 else a) (fun z' hz' T => ?_)]
      · by_cases e : k' = k
        · rw [loop_only _ z hz _ (fun i _ hne a => ite_eq_right (fun h => hne h.2))]; rw [ite_eq_left ⟨e, rfl⟩, ite_eq_left e]
        · rw [loop_none _ _ (fun i _ a => ite_eq_right (fun h => e h.1)), ite_eq_right e]
      · by_cases e : k' = k ∧ z' = z
        · obtain ⟨e1, e2⟩ := e; subst e1; subst e2
          rw [ite_eq_left (show k' = k' ∧ z' = z' from ⟨rfl, rfl⟩)]
          show (if decide (P (wrap g.ES g.k0 i)) = true then (_ : Nat → Nat → K) else _) r _ = if P (wrap g.ES g.k0 i) then _ else _
          by_cases p : P (wrap g.ES g.k0 i)
          · rw [ite_eq_left (decide_eq_true p), ite_eq_left p]
            rw [loop_view (fun T : Nat → Nat → K => T r (g.col + (k' * g.Z + z') * g.N + n)) 9 _
              (fun q a => (if (!(!s.1 z' && q == 0)) = true then a else 0) + sum 16 (fun i' => u (g.z0 + z' + wrap g.ES g.k0 i - g.HD) (y + ((q / 3 : Nat) : Int) - 1) (x + ((q % 3 : Nat) : Int) - 1) (wrap g.CI g.c0 j * 16 + i') * W n (wrap g.CI g.c0 j * 16 + i') (wrap g.ES g.k0 i) q)) (fun q hq T => ?_)]
            · exact nine (s.1 z') _ _
            · show unit _ _ _ _ _ _ _ _ _ _ _ _ _ = _
              unfold unit
              rw [ite_eq_left ⟨hr, by omega, by omega⟩]
              congr 1
              apply sum_congr; intro i' hi'
              have p' : g.HD ≤ g.z0 + z' + wrap g.ES g.k0 i ∧ g.z0 + z' + wrap g.ES g.k0 i < g.D + g.HD := p
              have sl := hZA (g.z0 + z' + wrap g.ES g.k0 i - g.HD) (by omega) (by omega) (by omega)
              rw [one_instruction g u _ _ k' q r sl hk hq hr i']
              rw [show g.z0 - g.HD + (g.z0 + z' + wrap g.ES g.k0 i - g.HD - (g.z0 - g.HD)) = g.z0 + z' + wrap g.ES g.k0 i - g.HD by omega]
              congr 1
              have d1 := digit (2 * g.N) q (i' / 8 * g.N + n) (by
                have : i' / 8 * g.N ≤ 1 * g.N := Nat.mul_le_mul_right _ (by omega)
                omega)
              have d2 := digit g.N (i' / 8) n hn
              unfold weights1
              rw [show q * 2 * g.N + i' / 8 * g.N + (g.col + (k' * g.Z + z') * g.N + n - (g.col + (k' * g.Z + z') * g.N)) = q * (2 * g.N) + (i' / 8 * g.N + n) by rw [Nat.mul_assoc]; omega]
              rw [d1.1, d1.2, d2.1, d2.2]
              congr 1; omega
          · rw [ite_eq_right (by simpa using p), ite_eq_right p]
        · rw [ite_eq_right e]
          split
          · exact far k' z' hz' T _ _ _ _ _ (by
              by_cases c : k' = k
              · exact Or.inr (fun h => e ⟨c, h⟩)
              · exact Or.inl c)
          · rfl
  have step : ∀ j, ∀ i, i < g.ES → ∀ c t, Good c t → Good (cell j i c) (t + if P (wrap g.ES g.k0 i) then S (wrap g.CI g.c0 j) (wrap g.ES g.k0 i) else 0) := by
    intro j i _ c t h
    by_cases p : P (wrap g.ES g.k0 i)
    · refine Or.inl ⟨by show (c.1 || decide _) = true; simp [p], ?_⟩
      show (if P (wrap g.ES g.k0 i) then _ else _) = _
      rw [ite_eq_left p, ite_eq_left p]
      rcases h with ⟨a, b⟩ | ⟨a, b⟩
      · rw [ite_eq_left a, b]
      · rw [ite_eq_right (by simp [a]), b]
    · have e1 : cell j i c = c := by
        refine Prod.ext (by show (c.1 || decide _) = c.1; simp [p]) ?_
        show (if P (wrap g.ES g.k0 i) then _ else _) = _; rw [ite_eq_right p]
      rw [e1, ite_eq_right p, show t + 0 = t by grind]; exact h
  have all := loop_good g.CI (fun j c => loop g.ES (cell j) c) (fun j => sum g.ES (fun i => if P (wrap g.ES g.k0 i) then S (wrap g.CI g.c0 j) (wrap g.ES g.k0 i) else 0))
    (fun j _ c t h => loop_good g.ES (cell j) _ (step j) c t h) (false, T0 r (g.col + (k * g.Z + z) * g.N + n)) 0 (Or.inr ⟨rfl, rfl⟩)
  -- layer step HD always meets a layer: so something has been written
  have hit : ∃ i, i < g.ES ∧ P (wrap g.ES g.k0 i) := by
    refine ⟨if g.HD ≥ g.k0 then g.HD - g.k0 else g.HD + g.ES - g.k0, by split <;> omega, ?_⟩
    have : wrap g.ES g.k0 (if g.HD ≥ g.k0 then g.HD - g.k0 else g.HD + g.ES - g.k0) = g.HD := by unfold wrap; (repeat' split) <;> omega
    rw [this]; show _ ∧ _; omega
  obtain ⟨i1, hi1, p1⟩ := hit
  have stays : ∀ j i, ∀ c : Bool × K, c.1 = true → (cell j i c).1 = true := by intro j i c h; show (c.1 || _) = true; simp [h]
  have flag := loop_true g.CI 0 (by omega) (fun j c => loop g.ES (cell j) c) (fun j _ c h => by
      have : ∀ m, (loop m (cell j) c).1 = true := by intro m; induction m with
        | zero => exact h
        | succ m ih => exact stays j m _ ih
      exact this g.ES)
    (fun c => loop_true g.ES i1 hi1 (cell 0) (fun i _ c h => stays 0 i c h) (fun c => by show (c.1 || decide _) = true; simp [p1]) c) (false, T0 r (g.col + (k * g.Z + z) * g.N + n))
  have res : (see (region1 g u W (fun _ => false, T0))).2 = 0 + sum g.CI (fun j => sum g.ES (fun i => if P (wrap g.ES g.k0 i) then S (wrap g.CI g.c0 j) (wrap g.ES g.k0 i) else 0)) := by
    rw [view]
    rcases all with ⟨_, b⟩ | ⟨a, _⟩
    · exact b
    · rw [flag] at a; exact absurd a (by simp)
  show (see (region1 g u W (fun _ => false, T0))).2 = _
  rw [res]
  have t1 : ∀ c, sum g.ES (fun i => if P (wrap g.ES g.k0 i) then S c (wrap g.ES g.k0 i) else 0) = sum g.ES (fun kd => if P kd then S c kd else 0) :=
    fun c => sum_turn g.ES g.k0 hk0 (fun kd => if P kd then S c kd else 0)
  have t2 := sum_turn g.CI g.c0 hc (fun c => sum g.ES (fun kd => if P kd then S c kd else 0))
  rw [sum_congr g.CI (fun j _ => t1 (wrap g.CI g.c0 j))]
  show 0 + sum g.CI (fun j => (fun c => sum g.ES (fun kd => if P kd then S c kd else 0)) (if g.c0 + j ≥ g.CI then g.c0 + j - g.CI else g.c0 + j)) = _
  rw [t2]
  unfold wanted
  grind
end
end Second

/-! ## 3. The same for up to three layers of answers in one instruction (flow.cu, RK = 3) -/
namespace Second
open Lean.Grind
theorem covers (N A L M n : Nat) (hn : n < N) : (A * N ≤ M * N + n ∧ M * N + n < A * N + L * N) ↔ (A ≤ M ∧ M < A + L) := by
  constructor
  · rintro ⟨a, b⟩
    constructor
    · rcases Nat.lt_or_ge M A with c | c
      · have : (M + 1) * N ≤ A * N := Nat.mul_le_mul_right N c
        rw [Nat.add_mul] at this; omega
      · exact c
    · rcases Nat.lt_or_ge M (A + L) with c | c
      · exact c
      · have : (A + L) * N ≤ M * N := Nat.mul_le_mul_right N c
        rw [Nat.add_mul] at this; omega
  · rintro ⟨a, b⟩
    have h1 : A * N ≤ M * N := Nat.mul_le_mul_right N a
    have h2 : (M + 1) * N ≤ (A + L) * N := Nat.mul_le_mul_right N b
    rw [Nat.add_mul, Nat.add_mul] at h2; omega
section
variable {K : Type} [CommRing K]
/-- what an instruction does to one number of the unit's memory -/
theorem cell_unit (A B : Nat → Nat → K) (ha hb down col A0 a b L N M n r : Nat) (keep : Bool) (T : Nat → Nat → K) (hn : n < N) (hr : r < 128) :
    unit A B ha hb down (col + A0 * N) a b (L * N) keep T r (col + M * N + n)
      = if A0 ≤ M ∧ M < A0 + L then (if keep then T r (col + M * N + n) else 0)
          + sum 16 (fun i => A (a + i / 8 * ha + (r / 8 * down + r % 8)) (i % 8) * B (b + i / 8 * hb + ((M - A0) * N + n)) (i % 8)) else T r (col + M * N + n) := by
  have c := covers N A0 L M n hn
  unfold unit
  by_cases h : A0 ≤ M ∧ M < A0 + L
  · have c' := c.2 h
    rw [ite_eq_left h, ite_eq_left ⟨hr, by omega, by omega⟩, Nat.sub_mul]
    rw [show col + M * N + n - (col + A0 * N) = M * N - A0 * N + n by have := Nat.mul_le_mul_right N h.1; omega]
  · rw [ite_eq_right h, ite_eq_right (fun x => h (c.1 ⟨by omega, by omega⟩))]

/-- the program of one region when three layer steps of the weights lie side by side: for every 16 inputs, every tile, every layer zi of the buffer: one instruction fills all the layers of answers za..zb that zi reaches; only with the first 16 inputs and the first neighbour each layer of answers gets its own instruction, because then the first one has to replace -/
def region3 (g : Reg) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (T : Nat → Nat → K) : Nat → Nat → K :=
  let zl := g.z0 - 1; let ze := min (g.z0 + g.Z - 1 + 1) (g.D - 1)
  loop g.CI (fun c T => loop (g.KY * g.KX) (fun k T => loop (ze + 1 - zl) (fun t T =>
    let zi := zl + t; let za := max g.z0 (zi - 1); let zb := min (g.z0 + g.Z - 1) (zi + 1); let nn := zb + 1 - za
    let A1 := (zi - zl) * BOX g.KY g.KX + (k / g.KX * 16 * BW g.KX + k % g.KX * 8)
    let run := fun (z q cols : Nat) (keep : Bool) => unit (buffer g u c) (weights3 g.N W c) g.NP (3 * g.N) (BW g.KX)
      (g.col + (k * g.Z + (z - g.z0)) * g.N) (A1 + (q / 3 * BW g.KX + q % 3)) ((z + 1 - zi) * g.N + q * 2 * 3 * g.N) (cols * g.N) keep
    loop 8 (fun q T => run za (q + 1) nn true T)
      (if c = 0 then loop nn (fun v T => run (za + v) 0 1 (zi != za + v - 1) T) T else run za 0 nn true T)) T) T) T

/-- **the same with three layers of answers in one instruction**: every product once, only the first instruction for an answer replaces (max(z-1,0) is the first layer it needs), the borders in depth right -/
theorem region3_is_convolution (g : Reg) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (T0 : Nat → Nat → K)
    (hHD : g.HD = 1) (hCI : 0 < g.CI) (hD : g.z0 + g.Z ≤ g.D) (hZA : ∀ z, z < g.D → g.z0 - 1 ≤ z → z < g.z0 + g.Z + 1 → z - (g.z0 - 1) < g.ZA)
    (k z n r : Nat) (hk : k < g.KY * g.KX) (hz : z < g.Z) (hn : n < g.N) (hr : r < 128) :
    region3 g u W T0 r (g.col + (k * g.Z + z) * g.N + n)
      = wanted g 3 u W (g.z0 + z) (g.y0 + (k / g.KX * 16 + r / 8) : Nat) (g.x0 + (k % g.KX * 8 + r % 8) : Nat) n := by
  let y : Int := (g.y0 + (k / g.KX * 16 + r / 8) : Nat)
  let x : Int := (g.x0 + (k % g.KX * 8 + r % 8) : Nat)
  let zl := g.z0 - 1
  let ze := min (g.z0 + g.Z - 1 + 1) (g.D - 1)
  let F : Nat → Nat → Nat → K := fun c kd q => sum 16 (fun i => u (g.z0 + z + kd - 1) (y + ((q / 3 : Nat) : Int) - 1) (x + ((q % 3 : Nat) : Int) - 1) (c * 16 + i) * W n (c * 16 + i) kd q)
  let S : Nat → Nat → K := fun c kd => sum 9 (F c kd)
  let touch : Nat → Prop := fun t => zl + t ≤ g.z0 + z + 1 ∧ g.z0 + z ≤ zl + t + 1
  let J := g.col + (k * g.Z + z) * g.N + n
  -- one instruction for the layers zs.. (cols of them) of tile k', at the number we look at
  have run : ∀ c k' t zs q cols keep, k' < g.KY * g.KX → t < ze + 1 - zl → g.z0 ≤ zs → zl + t ≤ zs + 1 → zs + cols ≤ g.z0 + g.Z → zs + cols ≤ zl + t + 2 → q < 9 → ∀ T : Nat → Nat → K,
      unit (buffer g u c) (weights3 g.N W c) g.NP (3 * g.N) (BW g.KX) (g.col + (k' * g.Z + (zs - g.z0)) * g.N)
        ((zl + t - zl) * BOX g.KY g.KX + (k' / g.KX * 16 * BW g.KX + k' % g.KX * 8) + (q / 3 * BW g.KX + q % 3)) ((zs + 1 - (zl + t)) * g.N + q * 2 * 3 * g.N) (cols * g.N) keep T r J
      = if k' = k ∧ zs ≤ g.z0 + z ∧ g.z0 + z < zs + cols then (if keep then T r J else 0) + F c (zl + t + 1 - (g.z0 + z)) q else T r J := by
    intro c k' t zs q cols keep hk' ht h1 h2 h3 h4 hq T
    rw [cell_unit _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hn hr]
    have same : (k' * g.Z + (zs - g.z0) ≤ k * g.Z + z ∧ k * g.Z + z < k' * g.Z + (zs - g.z0) + cols) ↔ (k' = k ∧ zs ≤ g.z0 + z ∧ g.z0 + z < zs + cols) := by
      constructor
      · rintro ⟨a, b⟩
        have d1 := digit g.Z k z hz
        have d2 := digit g.Z k' (k * g.Z + z - k' * g.Z) (by omega)
        rw [show k' * g.Z + (k * g.Z + z - k' * g.Z) = k * g.Z + z by omega] at d2
        have : k' = k := by omega
        subst this; exact ⟨rfl, by omega, by omega⟩
      · rintro ⟨a, b, c⟩; subst a; exact ⟨by omega, by omega⟩
    by_cases h : k' = k ∧ zs ≤ g.z0 + z ∧ g.z0 + z < zs + cols
    · rw [ite_eq_left (same.2 h), ite_eq_left h]
      obtain ⟨e, h5, h6⟩ := h; subst e
      show (if keep = true then T r J else 0) + _ = _
      congr 1
      apply sum_congr; intro i hi
      have sl := hZA (zl + t) (by omega) (by omega) (by omega)
      have one := one_instruction g u c (zl + t - zl) k' q r sl hk hq hr i
      rw [hHD] at one
      rw [one]
      have lay : g.z0 - 1 + (zl + t - zl) = g.z0 + z + (zl + t + 1 - (g.z0 + z)) - 1 := by omega
      rw [lay]
      congr 1
      have b1 : (g.z0 + z + 1 - (zl + t)) * g.N ≤ 2 * g.N := Nat.mul_le_mul_right _ (by omega)
      have b2 : i / 8 * (3 * g.N) ≤ 1 * (3 * g.N) := Nat.mul_le_mul_right _ (by omega)
      have d1 := digit (2 * (3 * g.N)) q (i / 8 * (3 * g.N) + ((g.z0 + z + 1 - (zl + t)) * g.N + n)) (by omega)
      have d2 := digit (3 * g.N) (i / 8) ((g.z0 + z + 1 - (zl + t)) * g.N + n) (by omega)
      have d3 := digit g.N (g.z0 + z + 1 - (zl + t)) n hn
      have e : (zs + 1 - (zl + t)) * g.N + q * 2 * 3 * g.N + i / 8 * (3 * g.N) + ((k' * g.Z + z - (k' * g.Z + (zs - g.z0))) * g.N + n)
          = q * (2 * (3 * g.N)) + (i / 8 * (3 * g.N) + ((g.z0 + z + 1 - (zl + t)) * g.N + n)) := by
        have : (g.z0 + z + 1 - (zl + t)) * g.N = (zs + 1 - (zl + t)) * g.N + (k' * g.Z + z - (k' * g.Z + (zs - g.z0))) * g.N := by
          rw [← Nat.add_mul]; congr 1; omega
        have : q * 2 * 3 * g.N = q * (2 * (3 * g.N)) := by rw [Nat.mul_assoc, Nat.mul_assoc]
        omega
      unfold weights3
      rw [e, d1.1, d1.2, d2.1, d2.2, d3.1, d3.2]
      congr 1 <;> omega
    · rw [ite_eq_right (fun a => h (same.1 a)), ite_eq_right h]
  -- all the instructions of one layer zi of the buffer, at the number we look at
  have group : ∀ c k' t, k' < g.KY * g.KX → t < ze + 1 - zl → ∀ T : Nat → Nat → K,
      (let zi := zl + t; let za := max g.z0 (zi - 1); let zb := min (g.z0 + g.Z - 1) (zi + 1); let nn := zb + 1 - za
       let A1 := (zi - zl) * BOX g.KY g.KX + (k' / g.KX * 16 * BW g.KX + k' % g.KX * 8)
       let run := fun (z q cols : Nat) (keep : Bool) => unit (buffer g u c) (weights3 g.N W c) g.NP (3 * g.N) (BW g.KX)
         (g.col + (k' * g.Z + (z - g.z0)) * g.N) (A1 + (q / 3 * BW g.KX + q % 3)) ((z + 1 - zi) * g.N + q * 2 * 3 * g.N) (cols * g.N) keep
       loop 8 (fun q T => run za (q + 1) nn true T)
         (if c = 0 then loop nn (fun v T => run (za + v) 0 1 (zi != za + v - 1) T) T else run za 0 nn true T)) r J
      = if k' = k ∧ touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else T r J) + S c (zl + t + 1 - (g.z0 + z)) else T r J := by
    intro c k' t hk' ht T
    dsimp only
    have t1 : touch t ↔ (max g.z0 (zl + t - 1) ≤ g.z0 + z ∧ g.z0 + z < max g.z0 (zl + t - 1) + (min (g.z0 + g.Z - 1) (zl + t + 1) + 1 - max g.z0 (zl + t - 1))) := by
      show (_ ∧ _) ↔ _; omega
    rw [loop_view (fun T : Nat → Nat → K => T r J) 8 _ (fun q a => a + if k' = k ∧ touch t then F c (zl + t + 1 - (g.z0 + z)) (q + 1) else 0) (fun q hq T => by
      show unit _ _ _ _ _ _ _ _ _ _ _ _ _ = _
      rw [run c k' t _ (q + 1) _ true hk' ht (by omega) (by omega) (by omega) (by omega) (by omega) T]
      by_cases h : k' = k ∧ touch t
      · rw [ite_eq_left h, ite_eq_left ⟨h.1, t1.1 h.2⟩]; simp
      · rw [ite_eq_right h, ite_eq_right (fun a => h ⟨a.1, t1.2 a.2⟩)]; grind) _]
    rw [loop_add]
    have first : (if c = 0 then loop (min (g.z0 + g.Z - 1) (zl + t + 1) + 1 - max g.z0 (zl + t - 1)) (fun v T => unit (buffer g u c) (weights3 g.N W c) g.NP (3 * g.N) (BW g.KX)
            (g.col + (k' * g.Z + (max g.z0 (zl + t - 1) + v - g.z0)) * g.N) ((zl + t - zl) * BOX g.KY g.KX + (k' / g.KX * 16 * BW g.KX + k' % g.KX * 8) + (0 / 3 * BW g.KX + 0 % 3))
            ((max g.z0 (zl + t - 1) + v + 1 - (zl + t)) * g.N + 0 * 2 * 3 * g.N) (1 * g.N) (zl + t != max g.z0 (zl + t - 1) + v - 1) T) T
          else unit (buffer g u c) (weights3 g.N W c) g.NP (3 * g.N) (BW g.KX) (g.col + (k' * g.Z + (max g.z0 (zl + t - 1) - g.z0)) * g.N)
            ((zl + t - zl) * BOX g.KY g.KX + (k' / g.KX * 16 * BW g.KX + k' % g.KX * 8) + (0 / 3 * BW g.KX + 0 % 3)) ((max g.z0 (zl + t - 1) + 1 - (zl + t)) * g.N + 0 * 2 * 3 * g.N)
            ((min (g.z0 + g.Z - 1) (zl + t + 1) + 1 - max g.z0 (zl + t - 1)) * g.N) true T) r J
        = if k' = k ∧ touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else T r J) + F c (zl + t + 1 - (g.z0 + z)) 0 else T r J := by
      by_cases hc : c = 0
      · rw [ite_eq_left hc]
        rw [loop_view (fun T : Nat → Nat → K => T r J) _ _ (fun v a => if k' = k ∧ max g.z0 (zl + t - 1) + v = g.z0 + z then (if zl + t = g.z0 + z - 1 then 0 else a) + F c (zl + t + 1 - (g.z0 + z)) 0 else a) (fun v hv T => by
          show unit _ _ _ _ _ _ _ _ _ _ _ _ _ = _
          rw [run c k' t _ 0 1 _ hk' ht (by omega) (by omega) (by omega) (by omega) (by omega) T]
          by_cases h : k' = k ∧ max g.z0 (zl + t - 1) + v = g.z0 + z
          · rw [ite_eq_left h, ite_eq_left ⟨h.1, by omega, by omega⟩, h.2]
            by_cases e : zl + t = g.z0 + z - 1
            · rw [ite_eq_left e, ite_eq_right (by simp [e])]
            · rw [ite_eq_right e, ite_eq_left (by simpa using e)]
          · rw [ite_eq_right h, ite_eq_right (fun a => h ⟨a.1, by omega⟩)]) T]
        by_cases h : k' = k ∧ touch t
        · have h2 := t1.1 h.2
          rw [loop_only _ (g.z0 + z - max g.z0 (zl + t - 1)) (by omega) _ (fun v _ hne a => ite_eq_right (fun b => hne (by omega)))]
          rw [ite_eq_left ⟨h.1, by omega⟩, ite_eq_left h]
          simp only [hc, true_and]
        · rw [ite_eq_right h, loop_none _ _ (fun v hv a => ite_eq_right (fun b => h ⟨b.1, t1.2 (by omega)⟩))]
      · rw [ite_eq_right hc, run c k' t _ 0 _ true hk' ht (by omega) (by omega) (by omega) (by omega) (by omega) T]
        by_cases h : k' = k ∧ touch t
        · rw [ite_eq_left h, ite_eq_left ⟨h.1, t1.1 h.2⟩]; simp [hc]
        · rw [ite_eq_right h, ite_eq_right (fun a => h ⟨a.1, t1.2 a.2⟩)]
    show (ite _ _ _ : Nat → Nat → K) r J + _ = _
    rw [first]
    by_cases h : k' = k ∧ touch t
    · simp only [ite_eq_left h]
      have s9 : S c (zl + t + 1 - (g.z0 + z)) = F c (zl + t + 1 - (g.z0 + z)) 0 + sum 8 (fun q => F c (zl + t + 1 - (g.z0 + z)) (q + 1)) := by
        show sum 9 _ = _
        rw [show (9 : Nat) = 1 + 8 from rfl, sum_split]
        have a : sum 1 (F c (zl + t + 1 - (g.z0 + z))) = F c (zl + t + 1 - (g.z0 + z)) 0 := by simp only [sum]; grind
        rw [a, sum_congr 8 (fun q _ => by rw [Nat.add_comm 1 q])]
      rw [s9]; grind
    · simp only [ite_eq_right h]; rw [sum_zero 8 (fun _ _ => rfl)]; grind
  -- one round of all tiles and layers for the inputs c
  let M := ze + 1 - zl
  have round : ∀ c, ∀ T : Nat → Nat → K, (loop (g.KY * g.KX) (fun k T => loop M (fun t T =>
        let zi := zl + t; let za := max g.z0 (zi - 1); let zb := min (g.z0 + g.Z - 1) (zi + 1); let nn := zb + 1 - za
        let A1 := (zi - zl) * BOX g.KY g.KX + (k / g.KX * 16 * BW g.KX + k % g.KX * 8)
        let run := fun (z q cols : Nat) (keep : Bool) => unit (buffer g u c) (weights3 g.N W c) g.NP (3 * g.N) (BW g.KX)
          (g.col + (k * g.Z + (z - g.z0)) * g.N) (A1 + (q / 3 * BW g.KX + q % 3)) ((z + 1 - zi) * g.N + q * 2 * 3 * g.N) (cols * g.N) keep
        loop 8 (fun q T => run za (q + 1) nn true T)
          (if c = 0 then loop nn (fun v T => run (za + v) 0 1 (zi != za + v - 1) T) T else run za 0 nn true T)) T) T) r J
      = loop M (fun t a => if touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else a) + S c (zl + t + 1 - (g.z0 + z)) else a) (T r J) := by
    intro c T
    rw [loop_view (fun T : Nat → Nat → K => T r J) (g.KY * g.KX) _
      (fun k' a => if k' = k then loop M (fun t a => if touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else a) + S c (zl + t + 1 - (g.z0 + z)) else a) a else a) (fun k' hk' T => by
        show loop M _ T r J = _
        rw [loop_view (fun T : Nat → Nat → K => T r J) M _ (fun t a => if k' = k ∧ touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else a) + S c (zl + t + 1 - (g.z0 + z)) else a)
          (fun t ht T => group c k' t hk' ht T) T]
        by_cases e : k' = k
        · rw [ite_eq_left e]; exact loop_same M _ _ (fun t _ a => by simp only [e, true_and]) _
        · rw [ite_eq_right e]; exact loop_none M _ (fun t _ a => ite_eq_right (fun h => e h.1)) _) T]
    rw [loop_only _ k hk _ (fun i _ hne a => ite_eq_right hne), ite_eq_left rfl]
  let V : Nat → K := fun c => sum M (fun t => if touch t then S c (zl + t + 1 - (g.z0 + z)) else 0)
  -- the first inputs: nothing before layer z-1 touches the answer, z-1 replaces, the rest adds
  let G : Nat → K → K := fun t a => if touch t then (if zl + t = g.z0 + z - 1 then 0 else a) + S 0 (zl + t + 1 - (g.z0 + z)) else a
  let v0 : Nat → K := fun t => if touch t then S 0 (zl + t + 1 - (g.z0 + z)) else 0
  have start : ∀ a : K, loop M (fun t a => if touch t then (if 0 = 0 ∧ zl + t = g.z0 + z - 1 then 0 else a) + S 0 (zl + t + 1 - (g.z0 + z)) else a) a = V 0 := by
    intro a
    rw [loop_same M _ G (fun t _ a => by show _ = ite _ _ _; simp only [true_and])]
    let t1 := g.z0 + z - 1 - zl
    have both : ∀ m, m ≤ M → (m ≤ t1 → loop m G a = a ∧ sum m v0 = 0) ∧ (t1 < m → loop m G a = sum m v0) := by
      intro m; induction m with
      | zero => intro _; exact ⟨fun _ => ⟨rfl, rfl⟩, fun h => by omega⟩
      | succ m ih =>
        intro hm; have ih := ih (by omega)
        constructor
        · intro h
          have no : ¬ touch m := fun a => by have a : _ ∧ _ := a; omega
          show G m (loop m G a) = a ∧ sum m v0 + v0 m = 0
          rw [(ih.1 (by omega)).1, (ih.1 (by omega)).2, show G m a = a from ite_eq_right no, show v0 m = 0 from ite_eq_right no]; exact ⟨rfl, by grind⟩
        · intro h
          show G m (loop m G a) = sum m v0 + v0 m
          by_cases e : m = t1
          · have yes : touch m := by show _ ∧ _; omega
            rw [(ih.1 (by omega)).2, show v0 m = S 0 (zl + m + 1 - (g.z0 + z)) from ite_eq_left yes]
            show ite _ _ _ = _
            rw [ite_eq_left yes, ite_eq_left (by omega)]
          · rw [ih.2 (by omega)]
            by_cases y : touch m
            · rw [show v0 m = S 0 (zl + m + 1 - (g.z0 + z)) from ite_eq_left y]
              show ite _ _ _ = _
              rw [ite_eq_left y, ite_eq_right (by omega)]
            · rw [show v0 m = 0 from ite_eq_right y, show G m (sum m v0) = sum m v0 from ite_eq_right y]; grind
    exact (both M (Nat.le_refl _)).2 (by omega)
  have later : ∀ c, c ≠ 0 → ∀ a : K, loop M (fun t a => if touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else a) + S c (zl + t + 1 - (g.z0 + z)) else a) a = a + V c := by
    intro c hc a
    rw [loop_same M _ (fun t a => a + if touch t then S c (zl + t + 1 - (g.z0 + z)) else 0) (fun t _ a => by
      by_cases y : touch t
      · rw [ite_eq_left y, ite_eq_left y, ite_eq_right (fun b => hc b.1)]
      · rw [ite_eq_right y, ite_eq_right y]; grind), loop_add]
  have total : ∀ C, 0 < C → ∀ a : K, loop C (fun c a => loop M (fun t a => if touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else a) + S c (zl + t + 1 - (g.z0 + z)) else a) a) a = sum C V := by
    intro C; induction C with
    | zero => intro h; omega
    | succ C ih =>
      intro _ a; simp only [loop, sum]
      by_cases e : C = 0
      · subst e
        have b := start a
        show loop M _ a = 0 + V 0
        rw [b]; grind
      · rw [ih (by omega), later C e]
  have view : region3 g u W T0 r J = loop g.CI (fun c a => loop M (fun t a => if touch t then (if c = 0 ∧ zl + t = g.z0 + z - 1 then 0 else a) + S c (zl + t + 1 - (g.z0 + z)) else a) a) (T0 r J) := by
    unfold region3
    exact loop_view (fun T : Nat → Nat → K => T r J) g.CI _ _ (fun c _ T => round c T) T0
  show region3 g u W T0 r J = _
  rw [view, total g.CI hCI]
  unfold wanted
  apply sum_congr; intro c _
  have m := sum_match M 3 touch (fun kd => g.HD ≤ g.z0 + z + kd ∧ g.z0 + z + kd < g.D + g.HD) (fun t => zl + t + 1 - (g.z0 + z)) (fun kd => g.z0 + z + kd - 1 - zl) (S c)
    (fun t ht h => by have h : _ ∧ _ := h; refine ⟨?_, ⟨?_, ?_⟩, ?_⟩ <;> omega) (fun kd hkd h => by refine ⟨?_, ⟨?_, ?_⟩, ?_⟩ <;> omega)
  show V c = _
  rw [show V c = sum M (fun t => if touch t then S c (zl + t + 1 - (g.z0 + z)) else 0) from rfl, m, hHD]
end
end Second

/-! ## 2 and 3. The start of the planar net (start.cu) -/
namespace Second
open Lean.Grind
section
variable {K : Type} [CommRing K]

/-! ### the planar start (start.cu): the 24 numbers of a place, read 16 at a time -/
/-- number i of a place: a zero, the D layers, zeros (`columns`) -/
def number (D : Nat) (x : Nat → K) (i : Nat) : K := if 1 ≤ i ∧ i ≤ D then x (i - 1) else 0
/-- `from8`: the 16 numbers for the answers first .. first+n-1 start at 0 or at 8 -/
def from8 (first n : Nat) : Nat := if first + n + 2 ≤ 16 then 0 else 8
/-- the weight table of the first convolution (`firsts2`): answers r*16+o, input k; q: neighbour -/
def table (w : Nat → Nat → Nat → K) (r o k q : Nat) : K := if r ≤ k ∧ k < r + 3 then w o (k - r) q else 0
/-- piece b/8 + k/8 of a place, number k%8 of it, is number b + k when b is 0 or 8 -/
theorem pieces_of_8 (b k : Nat) (h : b % 8 = 0) : (b / 8 + k / 8) * 8 + k % 8 = b + k := by omega
/-- **16 numbers from place 0 or 8 hold every input a run of layers needs**: answer first+u gets exactly its three input layers, zeros outside the stack -/
theorem run_of_layers (D first n u o q : Nat) (w : Nat → Nat → Nat → K) (x : Nat → K) (hu : u < n) (fits : first + n + 2 ≤ from8 first n + 16) (low : from8 first n ≤ first) :
    sum 16 (fun k => number D x (from8 first n + k) * table w (first - from8 first n + u) o k q)
      = sum 3 (fun kd => (if 1 ≤ first + u + kd ∧ first + u + kd < D + 1 then x (first + u + kd - 1) else 0) * w o kd q) := by
  generalize from8 first n = b at *
  have m := sum_match 16 3 (fun k => first - b + u ≤ k ∧ k < first - b + u + 3) (fun _ => True) (fun k => k - (first - b + u)) (fun kd => first - b + u + kd)
    (fun kd => (if 1 ≤ first + u + kd ∧ first + u + kd < D + 1 then x (first + u + kd - 1) else 0) * w o kd q)
    (fun k hk h => ⟨by omega, trivial, by omega⟩) (fun kd hkd _ => ⟨by omega, by omega, by omega⟩)
  simp only [ite_true] at m
  rw [← m]
  apply sum_congr; intro k hk
  unfold table number
  by_cases h : first - b + u ≤ k ∧ k < first - b + u + 3
  · rw [ite_eq_left h, ite_eq_left h]
    congr 1
    have e : first + u + (k - (first - b + u)) = b + k := by omega
    rw [e]
    by_cases g : 1 ≤ b + k ∧ b + k ≤ D
    · rw [ite_eq_left g, ite_eq_left (by omega)]
    · rw [ite_eq_right g, ite_eq_right (by omega)]
  · rw [ite_eq_right h, ite_eq_right h]; grind
/-- `two` (runs of 6 layers, D from 15 to 18) and `alone` (two halves, D from 12 to 22) never ask for more than the 24 numbers hold -/
theorem runs_fit (D : Nat) :
    (∀ g, 15 ≤ D → D ≤ 20 → g * 6 < D → let n := min 6 (D - g * 6); g * 6 + n + 2 ≤ from8 (g * 6) n + 16 ∧ from8 (g * 6) n ≤ g * 6 ∧ from8 (g * 6) n + 16 ≤ 24) ∧
    (∀ g, g < 2 → 12 ≤ D → D ≤ 22 → let G := (D + 1) / 2; let n := if g = 1 then D - G else G; g * G + n + 2 ≤ from8 (g * G) n + 16 ∧ from8 (g * G) n ≤ g * G ∧ from8 (g * G) n + 16 ≤ 24) := by
  constructor
  · intro g h1 h2 h3; dsimp only; unfold from8; split <;> omega
  · intro g h0 h1 h2; dsimp only; unfold from8
    have : g = 0 ∨ g = 1 := by omega
    rcases this with h | h <;> subst h <;> simp <;> split <;> omega

/-! ### the box of the first convolution, column by column (start.cu, `two`): 24 places a column, 12 columns, 20 lines of them filled -/
/-- where the loading warp puts the place `cx` columns and `ly` lines into the box, that is place x0+cx-2, line y0+ly-2 of the picture -/
def puts (cx ly : Nat) : Nat := cx * 24 + ly
/-- **two instructions' rows hold all 18 x 10 places wanted; for each of them neighbour q is read from exactly where it was put**: row r of instruction k is column (k*128+r)/24, line (k*128+r)%24 -/
theorem column_box (k r q : Nat) (hk : k < 2) (hr : r < 128) (hq : q < 9) :
    let i := k * 128 + (q % 3 * 24 + q / 3) + (r / 8 * 8 + r % 8)
    let c := (k * 128 + r) / 24; let y := (k * 128 + r) % 24
    i < 312 ∧ (c < 10 → y < 18 → i = puts (c + q % 3) (y + q / 3) ∧ c + q % 3 < 12 ∧ y + q / 3 < 20) := by
  unfold puts; dsimp only; omega
theorem column_box_onto (c y : Nat) (hc : c < 10) (hy : y < 18) :
    ∃ k r, k < 2 ∧ r < 128 ∧ (k * 128 + r) / 24 = c ∧ (k * 128 + r) % 24 = y := ⟨(c * 24 + y) / 128, (c * 24 + y) % 128, by omega⟩
/-- every lane of the 8 bending warps has one row, and every row one lane -/
theorem rows_of_lanes (r : Nat) (h : r < 256) : ∃ w t, w < 8 ∧ t < 32 ∧ w / 4 * 128 + w % 4 * 32 + t = r ∧ ∀ w' t', w' < 8 → t' < 32 → w' / 4 * 128 + w' % 4 * 32 + t' = r → w' = w ∧ t' = t :=
  ⟨r / 32, r % 32, by omega, by omega, by omega, fun w' t' a b c => by omega⟩
/-- the 240 places the loading warp brings go to 240 different spots, all inside the box -/
theorem box_filled (k k' : Nat) (h : k < 240) (h' : k' < 240) : puts (k % 12) (k / 12) < 312 ∧ (puts (k % 12) (k / 12) = puts (k' % 12) (k' / 12) → k = k') := by unfold puts; omega

/-- two instructions that read the same numbers do the same -/
theorem unit_same (A A' B : Nat → Nat → K) (ha ha' hb down down' c a a' b cols : Nat) (keep : Bool) (T : Nat → Nat → K)
    (h : ∀ r i, r < 128 → i < 16 → A (a + i / 8 * ha + (r / 8 * down + r % 8)) (i % 8) = A' (a' + i / 8 * ha' + (r / 8 * down' + r % 8)) (i % 8)) :
    unit A B ha hb down c a b cols keep T = unit A' B ha' hb down' c a' b cols keep T := by
  funext r j; unfold unit
  by_cases g : r < 128 ∧ c ≤ j ∧ j < c + cols
  · rw [ite_eq_left g, ite_eq_left g]; congr 1; exact sum_congr 16 (fun i hi => by rw [h r i g.1 hi])
  · rw [ite_eq_right g, ite_eq_right g]
/-- one instruction for m1+m2 answers is two instructions, for the first m1 and for the m2 behind them -/
theorem unit_split (A B : Nat → Nat → K) (ha hb down c a b m1 m2 : Nat) (keep : Bool) (T : Nat → Nat → K) :
    unit A B ha hb down (c + m1) a (b + m1) m2 keep (unit A B ha hb down c a b m1 keep T) = unit A B ha hb down c a b (m1 + m2) keep T := by
  funext r j; unfold unit
  by_cases h : r < 128 ∧ c + m1 ≤ j ∧ j < c + m1 + m2
  · have n : ¬ (r < 128 ∧ c ≤ j ∧ j < c + m1) := by omega
    rw [ite_eq_left h, ite_eq_right n, ite_eq_left (show r < 128 ∧ c ≤ j ∧ j < c + (m1 + m2) by omega)]
    congr 1; exact sum_congr 16 (fun i _ => by rw [show b + m1 + i / 8 * hb + (j - (c + m1)) = b + i / 8 * hb + (j - c) by omega])
  · rw [ite_eq_right h]
    by_cases g : r < 128 ∧ c ≤ j ∧ j < c + m1
    · rw [ite_eq_left g, ite_eq_left (show r < 128 ∧ c ≤ j ∧ j < c + (m1 + m2) by omega)]
    · rw [ite_eq_right g, ite_eq_right (show ¬ (r < 128 ∧ c ≤ j ∧ j < c + (m1 + m2)) by omega)]

/-! ### the second convolution of `two` -/
/-- the bent numbers as the bending warps lay them: every layer has 360 pieces of its own, 180 for the first 8 channels, 180 for the others; `lay` says which layer lies in slot s -/
def shelf (u : Nat → Int → Int → Nat → K) (lay : Nat → Nat) (y0 x0 p e : Nat) : K :=
  u (lay (p / 360)) (y0 + ((p % 360 % 180 / 10 : Nat) : Int) - 1) (x0 + ((p % 360 % 180 % 10 : Nat) : Int) - 1) (p % 360 / 180 * 8 + e)
/-- the instructions for input layer z of a region (start.cu): the answers that have got something already are added to, the others replaced; then the eight other neighbours -/
def layer2 (D y0 x0 to1 : Nat) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (lay slot : Nat → Nat) (z : Nat) (T : Nat → Nat → K) : Nat → Nat → K :=
  let za := max (z - 1) 0; let zb := min (z + 1) (D - 1); let to := to1 + za * 16; let a := slot z * 360; let Be := (za + 1 - z) * 16
  let old := if z = 0 then 0 else if zb > z then 2 else zb - za + 1
  let go := fun (c a b cols : Nat) (keep : Bool) => unit (shelf u lay y0 x0) (weights3 16 W 0) 180 48 10 c a b cols keep
  let T := if old ≠ 0 then go to a Be (old * 16) true T else T
  let T := if old < zb - za + 1 then go (to + old * 16) a (Be + old * 16) ((zb - za + 1 - old) * 16) false T else T
  loop 8 (fun q T => go to (a + ((q + 1) / 3 * 10 + (q + 1) % 3)) (Be + (q + 1) * 96) ((zb - za + 1) * 16) true T) T
def Two (D y0 x0 to1 : Nat) : Reg := ⟨16, 1, 1, D, D, D, 1, 1, 3, 0, y0, x0, 0, 0, to1⟩
theorem loop_split {τ : Type} (a b : Nat) (f : Nat → τ → τ) (s : τ) : loop (a + b) f s = loop b (fun i => f (a + i)) (loop a f s) := by
  induction b with
  | zero => rfl
  | succ b ih => show f (a + b) (loop (a + b) f s) = f (a + b) _; rw [ih]
/-- one answer layer (16 answers) after the other is the same as all of them in one instruction -/
theorem singles (A B : Nat → Nat → K) (ha hb down a : Nat) (keep : Bool) (m c b : Nat) (T : Nat → Nat → K) :
    loop m (fun v T => unit A B ha hb down (c + v * 16) a (b + v * 16) 16 keep T) T = unit A B ha hb down c a b (m * 16) keep T := by
  induction m with
  | zero => funext r j; show T r j = _; unfold unit; rw [ite_eq_right (by omega)]
  | succ m ih => show unit _ _ _ _ _ _ _ _ _ _ _ = _; rw [ih, unit_split, Nat.succ_mul]
/-- the way `two` starts a layer (add to the `old` ones, replace the rest) and the way flow.cu does (one instruction for each, replacing where nothing was yet) -/
theorem start_layer (A B : Nat → Nat → K) (ha hb down a c b D z : Nat) (hD : 2 ≤ D) (hz : z < D) (T : Nat → Nat → K) :
    let za := max (z - 1) 0; let nn := min (z + 1) (D - 1) + 1 - za
    let old := if z = 0 then 0 else if min (z + 1) (D - 1) > z then 2 else min (z + 1) (D - 1) - za + 1
    (if old < min (z + 1) (D - 1) - za + 1 then unit A B ha hb down (c + old * 16) a (b + old * 16) ((min (z + 1) (D - 1) - za + 1 - old) * 16) false (if old ≠ 0 then unit A B ha hb down c a b (old * 16) true T else T)
      else (if old ≠ 0 then unit A B ha hb down c a b (old * 16) true T else T))
    = loop nn (fun v T => unit A B ha hb down (c + v * 16) a (b + v * 16) 16 (z != za + v - 1) T) T := by
  intro za nn old
  have e : nn = old + (min (z + 1) (D - 1) - za + 1 - old) := by
    show min (z + 1) (D - 1) + 1 - max (z - 1) 0 = (if z = 0 then 0 else if min (z + 1) (D - 1) > z then 2 else min (z + 1) (D - 1) - max (z - 1) 0 + 1) + (min (z + 1) (D - 1) - max (z - 1) 0 + 1 - (if z = 0 then 0 else if min (z + 1) (D - 1) > z then 2 else min (z + 1) (D - 1) - max (z - 1) 0 + 1))
    split
    · omega
    · split <;> omega
  have keeps : ∀ v, v < nn → (z != za + v - 1) = decide (v < old) := by
    intro v hv
    have hv : v < min (z + 1) (D - 1) + 1 - max (z - 1) 0 := hv
    have : (z ≠ max (z - 1) 0 + v - 1) ↔ v < (if z = 0 then 0 else if min (z + 1) (D - 1) > z then 2 else min (z + 1) (D - 1) - max (z - 1) 0 + 1) := by
      split
      · omega
      · split <;> omega
    by_cases h : v < old
    · rw [decide_eq_true h]; exact bne_iff_ne.2 (this.2 h)
    · rw [_root_.decide_eq_false h, bne_eq_false_iff_eq]; exact Decidable.not_not.1 (mt this.1 h)
  rw [loop_same nn _ (fun v T => unit A B ha hb down (c + v * 16) a (b + v * 16) 16 (decide (v < old)) T) (fun v hv T => by rw [keeps v hv]) T, e, loop_split]
  rw [loop_same old _ (fun v T => unit A B ha hb down (c + v * 16) a (b + v * 16) 16 true T) (fun v hv T => by rw [decide_eq_true hv]) T, singles]
  rw [loop_same (min (z + 1) (D - 1) - za + 1 - old) _ (fun v T => unit A B ha hb down (c + old * 16 + v * 16) a (b + old * 16 + v * 16) 16 false T) (fun v hv T => by
    rw [_root_.decide_eq_false (by omega), Nat.add_mul, ← Nat.add_assoc, ← Nat.add_assoc]) _, singles]
  have none : ∀ c b keep T, unit A B ha hb down c a b (0 * 16) keep T = T := by intro c b keep T; funext r j; unfold unit; rw [ite_eq_right (by omega)]
  have o : (if old ≠ 0 then unit A B ha hb down c a b (old * 16) true T else T) = unit A B ha hb down c a b (old * 16) true T := by
    by_cases h : old = 0
    · rw [ite_eq_right (by simp [h]), h, none]
    · rw [ite_eq_left h]
  rw [o]
  by_cases h : old < min (z + 1) (D - 1) - za + 1
  · rw [ite_eq_left h]
  · rw [ite_eq_right h, show min (z + 1) (D - 1) - za + 1 - old = 0 by omega, none]
theorem loop_first {τ : Type} (f : Nat → τ → τ) (s : τ) : loop 1 f s = f 0 s := rfl
theorem loop_both {τ : Type} (n : Nat) (f g : Nat → τ → τ) (h : ∀ i, i < n → ∀ a, f i a = g i a) (s s' : τ) (e : s = s') : loop n f s = loop n g s' := by rw [e]; exact loop_same n f g h s'
/-- layer by layer the instructions of `two` leave the same in the unit's memory as flow.cu's order for one run of 16 inputs -/
theorem layer2_is (D y0 x0 to1 : Nat) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (lay slot : Nat → Nat) (hD : 2 ≤ D) (z : Nat) (hz : z < D) (hl : lay (slot z) = z) (T : Nat → Nat → K) :
    layer2 D y0 x0 to1 u W lay slot z T =
      (let g := Two D y0 x0 to1
       let zi := 0 + z; let za := max g.z0 (zi - 1); let zb := min (g.z0 + g.Z - 1) (zi + 1); let nn := zb + 1 - za
       let A1 := (zi - 0) * BOX g.KY g.KX + (0 / g.KX * 16 * BW g.KX + 0 % g.KX * 8)
       let run := fun (z q cols : Nat) (keep : Bool) => unit (buffer g u 0) (weights3 g.N W 0) g.NP (3 * g.N) (BW g.KX)
         (g.col + (0 * g.Z + (z - g.z0)) * g.N) (A1 + (q / 3 * BW g.KX + q % 3)) ((z + 1 - zi) * g.N + q * 2 * 3 * g.N) (cols * g.N) keep
       loop 8 (fun q T => run za (q + 1) nn true T)
         (if (0 : Nat) = 0 then loop nn (fun v T => run (za + v) 0 1 (zi != za + v - 1) T) T else run za 0 nn true T)) := by
  have swap : ∀ q, q < 9 → ∀ c b cols keep T, unit (shelf u lay y0 x0) (weights3 16 W 0) 180 48 10 c (slot z * 360 + (q / 3 * 10 + q % 3)) b cols keep T
      = unit (buffer (Two D y0 x0 to1) u 0) (weights3 16 W 0) (D * 180) 48 10 c (z * 180 + (q / 3 * 10 + q % 3)) b cols keep T := by
    intro q hq c b cols keep T
    apply unit_same; intro r i hr hi
    have one := one_instruction (Two D y0 x0 to1) u 0 z 0 q r hz (by show 0 < 1 * 1; decide) hq hr i
    have e : z * 180 + (q / 3 * 10 + q % 3) + i / 8 * (D * 180) + (r / 8 * 10 + r % 8)
      = z * 180 + (0 / 1 * 16 * 10 + 0 % 1 * 8) + (q / 3 * 10 + q % 3) + i / 8 * (D * 180) + (r / 8 * 10 + r % 8) := by omega
    rw [e]
    refine Eq.trans ?_ one.symm
    unfold shelf
    have p : slot z * 360 + (q / 3 * 10 + q % 3) + i / 8 * 180 + (r / 8 * 10 + r % 8) = slot z * 360 + (i / 8 * 180 + (q / 3 * 10 + q % 3 + (r / 8 * 10 + r % 8))) := by omega
    have d := digit 360 (slot z) (i / 8 * 180 + (q / 3 * 10 + q % 3 + (r / 8 * 10 + r % 8))) (by omega)
    rw [p, d.1, d.2, hl]
    show u _ _ _ _ = u (0 - 1 + z) (((y0 + (0 / 1 * 16 + r / 8) : Nat) : Int) + _ - 1) (((x0 + (0 % 1 * 8 + r % 8) : Nat) : Int) + _ - 1) (0 * 16 + i)
    congr 1 <;> omega
  have swap0 := swap 0 (by decide)
  simp only [Nat.zero_div, Nat.zero_mod, Nat.zero_mul, Nat.add_zero] at swap0
  have st := start_layer (buffer (Two D y0 x0 to1) u 0) (weights3 16 W 0) (D * 180) 48 10 (z * 180) (to1 + max (z - 1) 0 * 16) ((max (z - 1) 0 + 1 - z) * 16) D z hD hz T
  dsimp only at st
  unfold layer2
  dsimp only [Two, Reg.NP, BOX, BW] at swap swap0 st ⊢
  simp only [swap0, ite_true, Nat.zero_add, Nat.zero_mul, Nat.sub_zero, Nat.zero_div, Nat.zero_mod, Nat.add_zero]
  rw [show max 0 (z - 1) = max (z - 1) 0 by omega, show min (D - 1) (z + 1) = min (z + 1) (D - 1) by omega]
  refine loop_both 8 _ _ (fun q hq T => ?_) _ _ (Eq.trans st (loop_same _ _ _ (fun v _ T => ?_) T))
  · rw [swap (q + 1) (by omega)]
    congr 1 <;> omega
  · have h : to1 + max (z - 1) 0 * 16 + v * 16 = to1 + (max (z - 1) 0 + v) * 16 := by omega
    by_cases c : z ≤ max (z - 1) 0 + v + 1
    · have h' : (max (z - 1) 0 + 1 - z) * 16 + v * 16 = (max (z - 1) 0 + v + 1 - z) * 16 := by omega
      rw [h, h']
    · omega
/-- **the second convolution of `two`**: after its instructions for all layers of a region every answer holds every product once: 16 inputs, the layer steps that meet a layer, nine neighbours; nothing of what was in the unit's memory before is left. `slot z`: where the bending warps put layer z; `lay z s`: which layer lies in slot s while the instructions for layer z run (the slots are used again, see `slots` and the machine of `two`) -/
theorem two_is_convolution (D y0 x0 to1 : Nat) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (lay : Nat → Nat → Nat) (slot : Nat → Nat) (hD : 2 ≤ D) (hl : ∀ z, z < D → lay z (slot z) = z)
    (T0 : Nat → Nat → K) (z n r : Nat) (hz : z < D) (hn : n < 16) (hr : r < 128) :
    loop D (fun z T => layer2 D y0 x0 to1 u W (lay z) slot z T) T0 r (to1 + z * 16 + n) = wanted (Two D y0 x0 to1) 3 u W z (y0 + r / 8 : Nat) (x0 + r % 8 : Nat) n := by
  have all := region3_is_convolution (Two D y0 x0 to1) u W T0 rfl (by show 0 < 1; decide) (by show 0 + D ≤ D; omega) (fun z h _ _ => by show z - (0 - 1) < D; have h : z < D := h; omega) 0 z n r (by show 0 < 1 * 1; decide) hz hn hr
  have e : (Two D y0 x0 to1).col + (0 * (Two D y0 x0 to1).Z + z) * (Two D y0 x0 to1).N + n = to1 + z * 16 + n := by show to1 + (0 * D + z) * 16 + n = _; omega
  rw [e] at all
  have e2 : wanted (Two D y0 x0 to1) 3 u W ((Two D y0 x0 to1).z0 + z) ((Two D y0 x0 to1).y0 + (0 / (Two D y0 x0 to1).KX * 16 + r / 8) : Nat) ((Two D y0 x0 to1).x0 + (0 % (Two D y0 x0 to1).KX * 8 + r % 8) : Nat) n
      = wanted (Two D y0 x0 to1) 3 u W z (y0 + r / 8 : Nat) (x0 + r % 8 : Nat) n := by
    show wanted _ 3 u W (0 + z) (y0 + (0 / 1 * 16 + r / 8) : Nat) (x0 + (0 % 1 * 8 + r % 8) : Nat) n = _
    rw [show 0 + z = z by omega, show 0 / 1 * 16 + r / 8 = r / 8 by omega, show 0 % 1 * 8 + r % 8 = r % 8 by omega]
  rw [e2] at all
  have prog : region3 (Two D y0 x0 to1) u W T0 = loop D (fun z T => layer2 D y0 x0 to1 u W (lay z) slot z T) T0 := by
    have count : min (0 + D - 1 + 1) (D - 1) + 1 - (0 - 1) = D := by omega
    have a := loop_same D _ _ (fun z hz T => (layer2_is D y0 x0 to1 u W (lay z) slot hD z hz (hl z hz) T).symm) T0
    refine Eq.trans ?_ a
    unfold region3
    show loop 1 _ T0 = _
    rw [loop_first]
    show loop 1 _ T0 = _
    rw [loop_first]
    show loop (min (0 + D - 1 + 1) (D - 1) + 1 - (0 - 1)) _ T0 = _
    rw [count]
    rfl
  rw [← all, prog]
/-- where the bending warps put layer z of run n = j*3 + z/6: half n%2 of the buffer, slot z%6. The unit reads the same slot (`(k&1)*GL + z - g*GL`), and the 12 slots hold the 6 layers of this run and of the one before or behind -/
theorem slots (j z z' : Nat) (h : z / 6 = z' / 6) (e : (j * 3 + z / 6) % 2 * 6 + z % 6 = (j * 3 + z' / 6) % 2 * 6 + z' % 6) : z = z' := by omega
/-- while run g of region j goes through the unit, slot s holds the layer of this run that the bending warps put there -/
theorem slot_holds (j z : Nat) : (fun s => z / 6 * 6 + s % 6) ((j * 3 + z / 6) % 2 * 6 + z % 6) = z := by dsimp only; omega
theorem slot_read (j z : Nat) : (j * 3 + z / 6) % 2 * 6 + z - z / 6 * 6 = (j * 3 + z / 6) % 2 * 6 + z % 6 ∧ (j * 3 + z / 6) % 2 * 6 + z % 6 < 12 := by omega
/-- `two_is_convolution` with the real slots of region j -/
theorem two_with_slots (D y0 x0 to1 j : Nat) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (hD : 2 ≤ D) (T0 : Nat → Nat → K) (z n r : Nat) (hz : z < D) (hn : n < 16) (hr : r < 128) :
    loop D (fun z T => layer2 D y0 x0 to1 u W (fun s => z / 6 * 6 + s % 6) (fun z => (j * 3 + z / 6) % 2 * 6 + z % 6) z T) T0 r (to1 + z * 16 + n)
      = wanted (Two D y0 x0 to1) 3 u W z (y0 + r / 8 : Nat) (x0 + r % 8 : Nat) n :=
  two_is_convolution D y0 x0 to1 u W (fun z s => z / 6 * 6 + s % 6) (fun z => (j * 3 + z / 6) % 2 * 6 + z % 6) hD (fun z _ => slot_holds j z) T0 z n r hz hn hr
/-- the first convolution's answers lie in columns 0..191 (two instructions, 6 layers of 16), the second one's from 192 on: neither touches the other's -/
theorem columns_apart (D k u o z n : Nat) (hk : k < 2) (hu : u < 6) (ho : o < 16) (hz : z < D) (hD : D ≤ 20) (hn : n < 16) :
    k * 6 * 16 + u * 16 + o < 2 * 6 * 16 ∧ 2 * 6 * 16 ≤ 2 * 6 * 16 + z * 16 + n ∧ 2 * 6 * 16 + z * 16 + n < 512 := by omega

/-! ### the first convolution of `two` -/
/-- what the loading warp has put down: piece array p/312 (8 of the 24 numbers of a place), place p%312 of the box: column (p%312)/24, line (p%312)%24 -/
def box (D : Nat) (x : Nat → Int → Int → K) (y0 x0 p e : Nat) : K :=
  number D (fun z => x z (y0 + ((p % 312 % 24 : Nat) : Int) - 2) (x0 + ((p % 312 / 24 : Nat) : Int) - 2)) (p / 312 * 8 + e)
/-- the weight table as `firsts2` lays it: [neighbour][half][answer][8 numbers], R layers of 16 answers -/
def table16 (R : Nat) (w : Nat → Nat → Nat → K) (p e : Nat) : K :=
  table (fun o kd q => w o kd q) (p % (2 * (R * 16)) % (R * 16) / 16) (p % (2 * (R * 16)) % (R * 16) % 16) (p % (2 * (R * 16)) / (R * 16) * 8 + e) (p / (2 * (R * 16)))
/-- the nine instructions for run first..first+n-1 of layers, rows k*128.. of the box -/
def run1 (D R y0 x0 first n k c : Nat) (x : Nat → Int → Int → K) (w : Nat → Nat → Nat → K) (T : Nat → Nat → K) : Nat → Nat → K :=
  let b := from8 first n
  loop 9 (fun q T => unit (box D x y0 x0) (table16 R w) 312 (R * 16) 8 c (b / 8 * 312 + (k * 128 + q % 3 * 24 + q / 3)) ((first - b) * 16 + q * 2 * R * 16) (n * 16) (decide (q > 0)) T) T
/-- **the first convolution of `two`**: layer first+u of the answer, channel o, for place (x0+c-1, y0+y-1): every product once, zeros above the first and below the last layer, nothing left of what was there -/
theorem run1_is_convolution (D R y0 x0 first n k c0 : Nat) (x : Nat → Int → Int → K) (w : Nat → Nat → Nat → K) (T : Nat → Nat → K)
    (u o r : Nat) (hu : u < n) (ho : o < 16) (hk : k < 2) (hr : r < 128) (fits : first + n + 2 ≤ from8 first n + 16) (low : from8 first n ≤ first) (hR : first - from8 first n + n ≤ R)
    (hc : (k * 128 + r) / 24 < 10) (hy : (k * 128 + r) % 24 < 18) :
    run1 D R y0 x0 first n k c0 x w T r (c0 + u * 16 + o)
      = sum 9 (fun q => sum 3 (fun kd => (if 1 ≤ first + u + kd ∧ first + u + kd < D + 1 then
          x (first + u + kd - 1) (y0 + ((k * 128 + r) % 24 : Nat) - 1 + ((q / 3 : Nat) : Int) - 1) (x0 + ((k * 128 + r) / 24 : Nat) - 1 + ((q % 3 : Nat) : Int) - 1) else 0) * w o kd q)) := by
  unfold run1
  have b8 : from8 first n = 0 ∨ from8 first n = 8 := by unfold from8; split <;> simp
  rw [loop_view (fun T : Nat → Nat → K => T r (c0 + u * 16 + o)) 9 _ (fun q a => (if decide (q > 0) = true then a else 0) + sum 3 (fun kd => (if 1 ≤ first + u + kd ∧ first + u + kd < D + 1 then
          x (first + u + kd - 1) (y0 + ((k * 128 + r) % 24 : Nat) - 1 + ((q / 3 : Nat) : Int) - 1) (x0 + ((k * 128 + r) / 24 : Nat) - 1 + ((q % 3 : Nat) : Int) - 1) else 0) * w o kd q)) (fun q hq T => ?_)]
  · simp [loop, sum]
  · have cell := cell_unit (box D x y0 x0) (table16 R w) 312 (R * 16) 8 c0 0 (from8 first n / 8 * 312 + (k * 128 + q % 3 * 24 + q / 3)) ((first - from8 first n) * 16 + q * 2 * R * 16) n 16 u o r (decide (q > 0)) T ho hr
    rw [Nat.zero_mul, Nat.add_zero] at cell
    show unit _ _ _ _ _ _ _ _ _ _ _ _ _ = _
    rw [cell, ite_eq_left ⟨Nat.zero_le _, by omega⟩]
    congr 1
    rw [← run_of_layers D first n u o q w (fun z => x z (y0 + ((k * 128 + r) % 24 : Nat) - 1 + ((q / 3 : Nat) : Int) - 1) (x0 + ((k * 128 + r) / 24 : Nat) - 1 + ((q % 3 : Nat) : Int) - 1)) hu fits low]
    apply sum_congr; intro i hi
    have cb := (column_box k r q hk hr hq).2 hc hy
    dsimp only [puts] at cb
    congr 1
    · unfold box
      have p : from8 first n / 8 * 312 + (k * 128 + q % 3 * 24 + q / 3) + i / 8 * 312 + (r / 8 * 8 + r % 8) = (from8 first n / 8 + i / 8) * 312 + (k * 128 + (q % 3 * 24 + q / 3) + (r / 8 * 8 + r % 8)) := by omega
      have d := digit 312 (from8 first n / 8 + i / 8) (k * 128 + (q % 3 * 24 + q / 3) + (r / 8 * 8 + r % 8)) (column_box k r q hk hr hq).1
      rw [p, d.1, d.2, cb.1, pieces_of_8 (from8 first n) i (by omega)]
      congr 1; funext z; congr 1 <;> omega
    · unfold table16
      have h1 : (first - from8 first n) * 16 + u * 16 + o < R * 16 := by omega
      have e : (first - from8 first n) * 16 + q * 2 * R * 16 + i / 8 * (R * 16) + ((u - 0) * 16 + o) = q * (2 * (R * 16)) + (i / 8 * (R * 16) + ((first - from8 first n + u) * 16 + o)) := by
        have : q * 2 * R * 16 = q * (2 * (R * 16)) := by rw [Nat.mul_assoc, Nat.mul_assoc]
        omega
      have b1 : i / 8 * (R * 16) ≤ 1 * (R * 16) := Nat.mul_le_mul_right _ (by omega)
      have d1 := digit (2 * (R * 16)) q (i / 8 * (R * 16) + ((first - from8 first n + u) * 16 + o)) (by omega)
      have d2 := digit (R * 16) (i / 8) ((first - from8 first n + u) * 16 + o) (by omega)
      have d3 := digit 16 (first - from8 first n + u) o ho
      rw [e, d1.1, d1.2, d2.1, d2.2, d3.1, d3.2, show i / 8 * 8 + i % 8 = i by omega]
end
end Second

/-! ## 2 and 3. The deep net's first level (begin.cu), and the order of the unit's instructions -/
namespace Second
open Lean.Grind
section
variable {K : Type} [CommRing K]
/-! ### begin.cu: the deep net's first level -/
/-- `stem`: a tile of 32 lines x 8 places in a box 10 wide, 34 high; column r of the unit's memory with the start moved by q/3*10 + q%3 reads neighbour q -/
theorem stem_box (r q : Nat) (hr : r < 256) (hq : q < 9) :
    (q / 3 * 10 + q % 3) + (r / 8 * 10 + r % 8) = (r / 8 + q / 3) * 10 + (r % 8 + q % 3) ∧ r / 8 + q / 3 < 34 ∧ r % 8 + q % 3 < 10 := by omega
/-- `strips`: the input of the first level is laid down in strips of 16 places, the even and the odd places apart, 9 a line: place k of a line of strip tx, parity p is place 16*tx + 2*k - p of the picture -/
def stripped (tx p k : Nat) : Int := 16 * (tx : Int) + 2 * k - p
/-- **`look0` takes every second place of a line (px: the even or the odd ones); for all nine neighbours the start reads exactly the neighbour**: with v = px + q%3 it lies in the strip of parity (v+1)%2, q/3 lines and v/2 places further on; a tile's box holds 18 lines (one above, one below) of 9 places. Row r is line y0 + r/8, place 16*tx + 2*(r%8) + px -/
theorem strip_start (tx px r q : Nat) (hp : px < 2) (hr : r < 128) (hq : q < 9) :
    let v := px + q % 3; let i := q / 3 * 9 + v / 2 + (r / 8 * 9 + r % 8)
    i < 18 * 9 ∧ i / 9 = r / 8 + q / 3 ∧ stripped tx ((v + 1) % 2) (i % 9) = 16 * (tx : Int) + 2 * (r % 8 : Nat) + px + (q % 3 : Nat) - 1 := by
  have a : px = 0 ∨ px = 1 := by omega
  have b : q % 3 = 0 ∨ q % 3 = 1 ∨ q % 3 = 2 := by omega
  unfold stripped; dsimp only
  rcases a with a | a <;> subst a <;> rcases b with b | b | b <;> rw [b] <;> refine ⟨by omega, by omega, ?_⟩ <;> omega
/-- the bent numbers as `look0` lays them: layer z of the 16, two halves of 128 places -/
def shelf0 (f : Nat → Nat → Nat → K) (p e : Nat) : K := f (p / 256) (p % 256 % 128) (p % 256 / 128 * 8 + e)
/-- `deepz`: nine blocks of 16 answers; three of zeros, those for the layers below (kd = 2), beside (1) and above (0) the input layer, three of zeros -/
def deepW (w : Nat → Nat → Nat → K) (p e : Nat) : K := if 3 ≤ p % 144 / 16 ∧ p % 144 / 16 < 6 then w (5 - p % 144 / 16) (p % 144 % 16) (p / 144 * 8 + e) else 0
/-- the six instructions of `deep4` on one answer: input layers 4j-1 .. 4j+4, those inside the stack; the first one replaces -/
theorem six_add (P : Nat → K) (v0 : K) (j u : Nat) (hj : j < 4) (hu : u < 4) :
    loop 6 (fun i a => if 1 ≤ 4 * j + i ∧ 4 * j + i < 17 then (if decide (4 * j + i - 1 > max (4 * j - 1) 0) = true then a else 0) + (if 3 ≤ 5 - i + u ∧ 5 - i + u < 6 then P (4 * j + i - 1) else 0) else a) v0
      = sum 3 (fun kd => if 1 ≤ 4 * j + u + kd ∧ 4 * j + u + kd < 17 then P (4 * j + u + kd - 1) else 0) := by
  have c : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  have d : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 := by omega
  rcases c with c | c | c | c <;> subst c <;> rcases d with d | d | d | d <;> subst d <;> simp [loop, sum] <;> grind
/-- **the depth convolution of `look0`** (`deep4`): every answer (layer 4j+u, channel n) holds each of its products once, zeros above and below the stack, nothing of what was there before. All six instructions have the same start and width -/
theorem depth_is_convolution (f w : Nat → Nat → Nat → K) (to : Nat) (T : Nat → Nat → K) (j u n r : Nat) (hj : j < 4) (hu : u < 4) (hn : n < 16) (hr : r < 128) :
    loop 6 (fun i T => if 1 ≤ 4 * j + i ∧ 4 * j + i < 17 then unit (shelf0 f) (deepW w) 128 144 8 to ((4 * j + i - 1) * 256) ((5 - i) * 16) 64 (decide (4 * j + i - 1 > max (4 * j - 1) 0)) T else T) T r (to + u * 16 + n)
      = sum 3 (fun kd => if 1 ≤ 4 * j + u + kd ∧ 4 * j + u + kd < 17 then sum 16 (fun i => f (4 * j + u + kd - 1) r i * w kd n i) else 0) := by
  have right : sum 3 (fun kd => if 1 ≤ 4 * j + u + kd ∧ 4 * j + u + kd < 17 then sum 16 (fun i => f (4 * j + u + kd - 1) r i * w kd n i) else 0)
      = sum 3 (fun kd => if 1 ≤ 4 * j + u + kd ∧ 4 * j + u + kd < 17 then (fun z => sum 16 (fun i => f z r i * w (z + 1 - (4 * j + u)) n i)) (4 * j + u + kd - 1) else 0) := by
    apply sum_congr; intro kd hkd
    by_cases c : 1 ≤ 4 * j + u + kd ∧ 4 * j + u + kd < 17
    · rw [ite_eq_left c, ite_eq_left c]; dsimp only; rw [show 4 * j + u + kd - 1 + 1 - (4 * j + u) = kd by omega]
    · rw [ite_eq_right c, ite_eq_right c]
  rw [right, ← six_add (fun z => sum 16 (fun i => f z r i * w (z + 1 - (4 * j + u)) n i)) (T r (to + u * 16 + n)) j u hj hu]
  refine loop_view (fun T : Nat → Nat → K => T r (to + u * 16 + n)) 6 _ _ (fun i hi T => ?_) T
  by_cases c : 1 ≤ 4 * j + i ∧ 4 * j + i < 17
  · rw [ite_eq_left c, ite_eq_left c]
    have cell := cell_unit (shelf0 f) (deepW w) 128 144 8 to 0 ((4 * j + i - 1) * 256) ((5 - i) * 16) 4 16 u n r (decide (4 * j + i - 1 > max (4 * j - 1) 0)) T hn hr
    rw [Nat.zero_mul, Nat.add_zero] at cell
    rw [cell, ite_eq_left ⟨Nat.zero_le _, by omega⟩]
    congr 1
    have row : ∀ k, k < 16 → deepW w ((5 - i) * 16 + k / 8 * 144 + ((u - 0) * 16 + n)) (k % 8) = if 3 ≤ 5 - i + u ∧ 5 - i + u < 6 then w (4 * j + i - 1 + 1 - (4 * j + u)) n k else 0 := by
      intro k hk; unfold deepW
      have q : (5 - i) * 16 + k / 8 * 144 + ((u - 0) * 16 + n) = k / 8 * 144 + ((5 - i + u) * 16 + n) := by omega
      have d := digit 144 (k / 8) ((5 - i + u) * 16 + n) (by omega)
      have e := digit 16 (5 - i + u) n hn
      rw [q, d.1, d.2, e.1, e.2]
      by_cases g : 3 ≤ 5 - i + u ∧ 5 - i + u < 6
      · rw [ite_eq_left g, ite_eq_left g]; congr 1 <;> omega
      · rw [ite_eq_right g, ite_eq_right g]
    have col : ∀ k, k < 16 → shelf0 f ((4 * j + i - 1) * 256 + k / 8 * 128 + (r / 8 * 8 + r % 8)) (k % 8) = f (4 * j + i - 1) r k := by
      intro k hk; unfold shelf0
      have p : (4 * j + i - 1) * 256 + k / 8 * 128 + (r / 8 * 8 + r % 8) = (4 * j + i - 1) * 256 + (k / 8 * 128 + r) := by omega
      have d := digit 256 (4 * j + i - 1) (k / 8 * 128 + r) (by omega)
      rw [p, d.1, d.2]; congr 1 <;> omega
    by_cases g : 3 ≤ 5 - i + u ∧ 5 - i + u < 6
    · rw [ite_eq_left g]; exact sum_congr 16 (fun k hk => by rw [row k hk, col k hk, ite_eq_left g])
    · rw [ite_eq_right g]; exact sum_zero 16 (fun k hk => by rw [row k hk, ite_eq_right g]; grind)
  · rw [ite_eq_right c, ite_eq_right c]

/-! ### the order of the unit's instructions -/
/-- the handbook's rule (PTX ISA 9.7.18.6.2): two matrix instructions keep their order if they touch no common column of the unit's memory, or if start and width are the same. (c, m): start and width -/
def Keeps (c m c' m' : Nat) : Prop := (c + m ≤ c' ∨ c' + m' ≤ c) ∨ (c = c' ∧ m = m')
/-- flow.cu with one layer of answers an instruction (RK = 1): any two instructions of a region keep their order -/
theorem flow_one_keeps (Z N k z k' z' : Nat) : Keeps ((k * Z + z) * N) N ((k' * Z + z') * N) N := by
  unfold Keeps
  have m := fun {a b : Nat} (h : a + 1 ≤ b) => (by rw [Nat.add_mul, Nat.one_mul] : (a + 1) * N = a * N + N) ▸ Nat.mul_le_mul_right N h
  rcases Nat.lt_trichotomy (k * Z + z) (k' * Z + z') with h | h | h
  · exact Or.inl (Or.inl (m h))
  · exact Or.inr ⟨by rw [h], rfl⟩
  · exact Or.inl (Or.inr (m h))
/-- start.cu: the first convolution of `two` (two instruction groups of at most 6 layers), and of `alone` (one start and width a run) -/
theorem start_keeps (k k' n : Nat) (hn : n ≤ 6) : Keeps (k * 6 * 16) (n * 16) (k' * 6 * 16) (n * 16) := by unfold Keeps; omega
/-- begin.cu `look0`: the first convolution's two halves (128 columns each) and the depth convolution's four windows (64 each, from 256 on) -/
theorem look0_keeps (g g' j j' : Nat) (hg : g < 2) :
    Keeps (g * 128) 128 (g' * 128) 128 ∧ Keeps (256 + j * 64) 64 (256 + j' * 64) 64 ∧ Keeps (g * 128) 128 (256 + j * 64) 64 := by unfold Keeps; omega
/-- **two places where the rule doesn't promise the order the statements need**: flow.cu, RK = 3, N = 48, input layer 0: the instruction that replaces answer layer 1 (columns 48..95) and the next ones, which add to layers 0 and 1 (0..95); start.cu, second convolution of `two`, input layer 1: replacing 32..47, then adding to 0..47 -/
theorem order_not_promised : ¬ Keeps 48 48 0 96 ∧ ¬ Keeps 32 16 0 48 := by unfold Keeps; omega
end
end Second

/-! ## 3. A safe order -/
namespace Second
open Lean.Grind
section
variable {K : Type} [CommRing K]
/-! ### a form that keeps the handbook's order everywhere: all instructions of a window of M answer layers have the same start and the same width M*N; the weights of an input layer lie between zeros (`deep4` in begin.cu does it for 4 layers without neighbours) -/
theorem sum_single (f : Nat → K) : sum 1 f = f 0 := by show 0 + f 0 = f 0; grind
/-- steps in three nested turns, the very first of which replaces: what is left is the sum of all, and nothing of what was there -/
theorem first_of_all (CI M z0 D : Nat) (hc : 0 < CI) (hz : z0 < D) (val : Nat → Nat → Nat → K) (v0 : K) :
    loop CI (fun c a => loop (M + 2) (fun i a => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then loop 9 (fun q a => (if decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1)) = true then a else 0) + val c i q) a else a) a) v0
      = sum CI (fun c => sum (M + 2) (fun i => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then sum 9 (fun q => val c i q) else 0)) := by
  -- an input layer that isn't the very first one only adds
  have adds : ∀ c i, ¬ (c = 0 ∧ z0 + i - 1 = z0 - 1) → ∀ a, (if 1 ≤ z0 + i ∧ z0 + i < D + 1 then loop 9 (fun q a => (if decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1)) = true then a else 0) + val c i q) a else a)
      = a + (if 1 ≤ z0 + i ∧ z0 + i < D + 1 then sum 9 (fun q => val c i q) else 0) := by
    intro c i h a
    by_cases p : 1 ≤ z0 + i ∧ z0 + i < D + 1
    · rw [ite_eq_left p, ite_eq_left p, loop_same 9 _ (fun q a => a + val c i q) (fun q _ a => by rw [ite_eq_left (by rw [decide_eq_true_iff]; omega)]), loop_add]
    · rw [ite_eq_right p, ite_eq_right p]; grind
  -- the very first one replaces
  have first : ∀ i a, z0 + i - 1 = z0 - 1 → (1 ≤ z0 + i ∧ z0 + i < D + 1) → loop 9 (fun q a => (if decide (¬ (0 = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1)) = true then a else 0) + val 0 i q) a = sum 9 (fun q => val 0 i q) := by
    intro i a h _
    rw [show (9 : Nat) = 1 + 8 from rfl, loop_split, loop_first, sum_split, ite_eq_right (by simp [h]),
      loop_same 8 _ (fun q a => a + val 0 i (1 + q)) (fun q _ a => by rw [ite_eq_left (by rw [decide_eq_true_iff]; omega)]), loop_add]
    show 0 + val 0 i 0 + _ = (0 + val 0 i 0) + _; rfl
  have later : ∀ c, c ≠ 0 → ∀ a, loop (M + 2) (fun i a => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then loop 9 (fun q a => (if decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1)) = true then a else 0) + val c i q) a else a) a
      = a + sum (M + 2) (fun i => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then sum 9 (fun q => val c i q) else 0) := by
    intro c h a; rw [loop_same (M + 2) _ _ (fun i _ a => adds c i (by omega) a), loop_add]
  have begin0 : ∀ a, loop (M + 2) (fun i a => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then loop 9 (fun q a => (if decide (¬ (0 = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1)) = true then a else 0) + val 0 i q) a else a) a
      = sum (M + 2) (fun i => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then sum 9 (fun q => val 0 i q) else 0) := by
    intro a
    by_cases z : z0 = 0
    · rw [show M + 2 = 1 + (1 + M) by omega, loop_split, loop_first, loop_split, loop_first, sum_split, sum_split,
        ite_eq_right (show ¬ (1 ≤ z0 + 0 ∧ z0 + 0 < D + 1) by omega), ite_eq_left (show 1 ≤ z0 + (1 + 0) ∧ z0 + (1 + 0) < D + 1 by omega), first (1 + 0) a (by omega) (by omega),
        loop_same M _ _ (fun i _ a => adds 0 (1 + (1 + i)) (by omega) a), loop_add]
      have s1 : sum 1 (fun i => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then sum 9 (fun q => val 0 i q) else 0) = 0 := by rw [sum_single, ite_eq_right (by omega)]
      have s2 : sum 1 (fun i => if 1 ≤ z0 + (1 + i) ∧ z0 + (1 + i) < D + 1 then sum 9 (fun q => val 0 (1 + i) q) else 0) = sum 9 (fun q => val 0 (1 + 0) q) := by rw [sum_single, ite_eq_left (by omega)]
      rw [s1, s2]; grind
    · rw [show M + 2 = 1 + (M + 1) by omega, loop_split, loop_first, sum_split, ite_eq_left (show 1 ≤ z0 + 0 ∧ z0 + 0 < D + 1 by omega), first 0 a (by omega) (by omega),
        loop_same (M + 1) _ _ (fun i _ a => adds 0 (1 + i) (by omega) a), loop_add]
      have s1 : sum 1 (fun i => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then sum 9 (fun q => val 0 i q) else 0) = sum 9 (fun q => val 0 0 q) := by rw [sum_single, ite_eq_left (by omega)]
      rw [s1]
  obtain ⟨C, rfl⟩ : ∃ C, CI = 1 + C := ⟨CI - 1, by omega⟩
  rw [loop_split, loop_first, begin0, loop_same C _ _ (fun c _ a => later (1 + c) (by omega) a), loop_add, sum_split 1 C]
  congr 1; rw [sum_single]
/-- **a window of M answer layers z0 .. z0+M-1 whose instructions all have the same start and width M*N**: input layer z0+i-1 (i = 0 .. M+1, those inside the stack), nine neighbours, blocks of 16 inputs. If the weights for input layer i start at (M+1-i)*N of a table that holds the three layer steps kd = 2, 1, 0 between M-1 blocks of zeros on either side, every answer holds every product once, and nothing of what was there before. `X c z q r k`: input k of block c, layer z, as row r reads it for neighbour q; `W c kd q n k`: its weight for answer n -/
theorem window_is_convolution (CI M N z0 D : Nat) (hc : 0 < CI) (hz : z0 < D) (A B : Nat → Nat → Nat → K) (ha hb down to : Nat) (start wstart : Nat → Nat → Nat → Nat)
    (X : Nat → Nat → Nat → Nat → Nat → K) (W : Nat → Nat → Nat → Nat → Nat → K)
    (hA : ∀ c i q r k, c < CI → i < M + 2 → 1 ≤ z0 + i → z0 + i < D + 1 → q < 9 → r < 128 → k < 16 → A c (start c i q + k / 8 * ha + (r / 8 * down + r % 8)) (k % 8) = X c (z0 + i - 1) q r k)
    (hB : ∀ c i q u n k, c < CI → i < M + 2 → q < 9 → u < M → n < N → k < 16 → B c (wstart c i q + k / 8 * hb + (u * N + n)) (k % 8) = if u ≤ i ∧ i < u + 3 then W c (i - u) q n k else 0)
    (T0 : Nat → Nat → K) (u n r : Nat) (hu : u < M) (hn : n < N) (hr : r < 128) :
    loop CI (fun c T => loop (M + 2) (fun i T => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then
        loop 9 (fun q T => unit (A c) (B c) ha hb down to (start c i q) (wstart c i q) (M * N) (decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1))) T) T else T) T) T0 r (to + u * N + n)
      = sum CI (fun c => sum 3 (fun kd => if 1 ≤ z0 + u + kd ∧ z0 + u + kd < D + 1 then sum 9 (fun q => sum 16 (fun k => X c (z0 + u + kd - 1) q r k * W c kd q n k)) else 0)) := by
  have cell : ∀ c i q T, c < CI → i < M + 2 → 1 ≤ z0 + i ∧ z0 + i < D + 1 → q < 9 →
      unit (A c) (B c) ha hb down to (start c i q) (wstart c i q) (M * N) (decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1))) T r (to + u * N + n)
        = (if decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1)) = true then T r (to + u * N + n) else 0) + (fun c i q => if u ≤ i ∧ i < u + 3 then sum 16 (fun k => X c (z0 + i - 1) q r k * W c (i - u) q n k) else 0) c i q := by
    intro c i q T hc hi hp hq
    have a := cell_unit (A c) (B c) ha hb down to 0 (start c i q) (wstart c i q) M N u n r (decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1))) T hn hr
    rw [Nat.zero_mul, Nat.add_zero] at a
    rw [a, ite_eq_left ⟨Nat.zero_le _, by omega⟩]; dsimp only; congr 1
    by_cases g : u ≤ i ∧ i < u + 3
    · rw [ite_eq_left g]; exact sum_congr 16 (fun k hk => by rw [Nat.sub_zero, hA c i q r k hc hi hp.1 hp.2 hq hr hk, hB c i q u n k hc hi hq hu hn hk, ite_eq_left g])
    · rw [ite_eq_right g]; exact sum_zero 16 (fun k hk => by rw [Nat.sub_zero, hB c i q u n k hc hi hq hu hn hk, ite_eq_right g]; grind)
  have one := loop_view (fun T : Nat → Nat → K => T r (to + u * N + n)) CI
    (fun c T => loop (M + 2) (fun i T => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then loop 9 (fun q T => unit (A c) (B c) ha hb down to (start c i q) (wstart c i q) (M * N) (decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1))) T) T else T) T)
    (fun c a => loop (M + 2) (fun i a => if 1 ≤ z0 + i ∧ z0 + i < D + 1 then loop 9 (fun q a => (if decide (¬ (c = 0 ∧ q = 0 ∧ z0 + i - 1 = z0 - 1)) = true then a else 0) + (fun c i q => if u ≤ i ∧ i < u + 3 then sum 16 (fun k => X c (z0 + i - 1) q r k * W c (i - u) q n k) else 0) c i q) a else a) a)
    (fun c hc T => loop_view (fun T : Nat → Nat → K => T r (to + u * N + n)) (M + 2) _ _ (fun i hi T => by
      by_cases p : 1 ≤ z0 + i ∧ z0 + i < D + 1
      · rw [ite_eq_left p, ite_eq_left p]; exact loop_view (fun T : Nat → Nat → K => T r (to + u * N + n)) 9 _ _ (fun q hq T => cell c i q T hc hi p hq) T
      · rw [ite_eq_right p, ite_eq_right p]) T) T0
  refine Eq.trans one ?_
  rw [first_of_all CI M z0 D hc hz]
  apply sum_congr; intro c _
  have m := sum_match (M + 2) 3 (fun i => u ≤ i ∧ i < u + 3) (fun _ => True) (fun i => i - u) (fun kd => u + kd)
    (fun kd => if 1 ≤ z0 + u + kd ∧ z0 + u + kd < D + 1 then sum 9 (fun q => sum 16 (fun k => X c (z0 + u + kd - 1) q r k * W c kd q n k)) else 0)
    (fun i _ h => ⟨by omega, trivial, by omega⟩) (fun kd hkd _ => ⟨by omega, by omega, by omega⟩)
  simp only [ite_true] at m
  rw [← m]
  apply sum_congr; intro i _
  by_cases g : u ≤ i ∧ i < u + 3
  · rw [ite_eq_left g, show z0 + u + (i - u) = z0 + i by omega]
    by_cases p : 1 ≤ z0 + i ∧ z0 + i < D + 1
    · rw [ite_eq_left p, ite_eq_left p]; exact sum_congr 9 (fun q _ => by rw [ite_eq_left g])
    · rw [ite_eq_right p, ite_eq_right p]
  · rw [ite_eq_right g]
    by_cases p : 1 ≤ z0 + i ∧ z0 + i < D + 1
    · rw [ite_eq_left p]; exact sum_zero 9 (fun q _ => by rw [ite_eq_right g])
    · rw [ite_eq_right p]
/-- the table with zeros on either side: block b (answers of one layer) of input layer i's rows is layer step kd = i-u for answer layer u, zeros elsewhere -/
theorem window_table (M N i u n : Nat) (hi : i < M + 2) (hu : u < M) (hn : n < N) :
    ((M + 1 - i) * N + (u * N + n)) / N = M + 1 - i + u ∧ ((M + 1 - i) * N + (u * N + n)) % N = n ∧ (M - 1 ≤ M + 1 - i + u ∧ M + 1 - i + u < M + 2 ↔ u ≤ i ∧ i < u + 3) ∧ (u ≤ i → M + 1 - (M + 1 - i + u) = i - u) ∧ M + 1 - i + u < 2 * M + 1 := by
  have d := digit N (M + 1 - i + u) n hn
  rw [show (M + 1 - i) * N + (u * N + n) = (M + 1 - i + u) * N + n by rw [Nat.add_mul (M + 1 - i)]; omega]
  exact ⟨d.1, d.2, by omega, by omega, by omega⟩
/-- an instruction changes nothing outside its own columns: what the instructions for other layers do in between doesn't matter -/
theorem unit_elsewhere (A B : Nat → Nat → K) (ha hb down c a b cols : Nat) (keep : Bool) (T : Nat → Nat → K) (r j : Nat) (h : j < c ∨ c + cols ≤ j) : unit A B ha hb down c a b cols keep T r j = T r j := by
  unfold unit; rw [ite_eq_right (by omega)]
/-- windows next to each other keep the handbook's order: they share no column -/
theorem windows_keep (M N j j' : Nat) : Keeps (j * (M * N)) (M * N) (j' * (M * N)) (M * N) := by
  have a := flow_one_keeps 1 (M * N) j 0 j' 0; rwa [Nat.mul_one, Nat.mul_one, Nat.add_zero, Nat.add_zero] at a
/-- **the safe order with the tables flow.cu already has** (RK = 3): one layer of answers at a time (M = 1: no zeros needed), its up to three input layers, nine neighbours each, always start col+(k*Z+z)*N and width N, weights from (2-i)*N + q*6*N on. It gives the convolution, and every pair of instructions keeps the handbook's order (`flow_one_keeps`) -/
theorem one_layer_at_a_time (g : Reg) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (T0 : Nat → Nat → K)
    (hHD : g.HD = 1) (hCI : 0 < g.CI) (hD : g.z0 + g.Z ≤ g.D) (hZA : ∀ z, z < g.D → g.z0 - 1 ≤ z → z < g.z0 + g.Z + 1 → z - (g.z0 - 1) < g.ZA)
    (k z n r : Nat) (hk : k < g.KY * g.KX) (hz : z < g.Z) (hn : n < g.N) (hr : r < 128) :
    loop g.CI (fun c T => loop (1 + 2) (fun i T => if 1 ≤ g.z0 + z + i ∧ g.z0 + z + i < g.D + 1 then
        loop 9 (fun q T => unit (buffer g u c) (weights3 g.N W c) g.NP (3 * g.N) (BW g.KX) (g.col + (k * g.Z + z) * g.N)
          ((g.z0 + z + i - 1 - (g.z0 - 1)) * BOX g.KY g.KX + (k / g.KX * 16 * BW g.KX + k % g.KX * 8) + (q / 3 * BW g.KX + q % 3)) ((2 - i) * g.N + q * 2 * 3 * g.N) (1 * g.N)
          (decide (¬ (c = 0 ∧ q = 0 ∧ g.z0 + z + i - 1 = g.z0 + z - 1))) T) T else T) T) T0 r (g.col + (k * g.Z + z) * g.N + n)
      = wanted g 3 u W (g.z0 + z) (g.y0 + (k / g.KX * 16 + r / 8) : Nat) (g.x0 + (k % g.KX * 8 + r % 8) : Nat) n := by
  have w := window_is_convolution g.CI 1 g.N (g.z0 + z) g.D hCI (by omega) (fun c => buffer g u c) (fun c => weights3 g.N W c) g.NP (3 * g.N) (BW g.KX) (g.col + (k * g.Z + z) * g.N)
    (fun _ i q => (g.z0 + z + i - 1 - (g.z0 - 1)) * BOX g.KY g.KX + (k / g.KX * 16 * BW g.KX + k % g.KX * 8) + (q / 3 * BW g.KX + q % 3)) (fun _ i q => (2 - i) * g.N + q * 2 * 3 * g.N)
    (fun c zi q r i => u zi (((g.y0 + (k / g.KX * 16 + r / 8) : Nat) : Int) + ((q / 3 : Nat) : Int) - 1) (((g.x0 + (k % g.KX * 8 + r % 8) : Nat) : Int) + ((q % 3 : Nat) : Int) - 1) (c * 16 + i))
    (fun c kd q n i => W n (c * 16 + i) kd q)
    (fun c i q r j _ hi h1 h2 hq hr _ => by
      have a := one_instruction g u c (g.z0 + z + i - 1 - (g.z0 - 1)) k q r (hZA (g.z0 + z + i - 1) (by omega) (by omega) (by omega)) hk hq hr j
      rw [a]; congr 1; omega)
    (fun c i q v n j _ hi hq hv hn hj => by
      have v0 : v = 0 := by omega
      subst v0
      rw [ite_eq_left ⟨Nat.zero_le _, by omega⟩]
      show weights3 g.N W c _ _ = _
      unfold weights3
      have b1 : (2 - i) * g.N ≤ 2 * g.N := Nat.mul_le_mul_right _ (by omega)
      have b2 : j / 8 * (3 * g.N) ≤ 1 * (3 * g.N) := Nat.mul_le_mul_right _ (by omega)
      have e : (2 - i) * g.N + q * 2 * 3 * g.N + j / 8 * (3 * g.N) + (0 * g.N + n) = q * (2 * (3 * g.N)) + (j / 8 * (3 * g.N) + ((2 - i) * g.N + n)) := by
        have : q * 2 * 3 * g.N = q * (2 * (3 * g.N)) := by rw [Nat.mul_assoc, Nat.mul_assoc]
        omega
      have d1 := digit (2 * (3 * g.N)) q (j / 8 * (3 * g.N) + ((2 - i) * g.N + n)) (by omega)
      have d2 := digit (3 * g.N) (j / 8) ((2 - i) * g.N + n) (by omega)
      have d3 := digit g.N (2 - i) n hn
      rw [e, d1.1, d1.2, d2.1, d2.2, d3.1, d3.2]
      congr 1 <;> omega)
    T0 0 n r (by omega) hn hr
  rw [Nat.zero_mul, Nat.add_zero] at w
  refine Eq.trans w ?_
  unfold wanted; rw [hHD]; rfl
end
end Second

/-! ## 5. Whole-number sums -/
namespace Second

/-! ### whole-number sums -/
/-- a 96-bit number in three pieces of 32 bits -/
def value96 (a b c : Nat) : Nat := a + b * 2^32 + c * 2^64
/-- `add96`: add, keep the carry, add, keep the carry, add (add.cc, addc.cc, addc) -/
def add96 (a b c z : Nat) : Nat × Nat × Nat :=
  let s0 := a + z % 2^32; let s1 := b + z / 2^32 + s0 / 2^32; let s2 := c + 0 + s1 / 2^32
  (s0 % 2^32, s1 % 2^32, s2 % 2^32)
/-- it is adding modulo 2^96, and the three pieces stay below 2^32 -/
theorem add96_is (a b c z : Nat) :
    let r := add96 a b c z
    value96 r.1 r.2.1 r.2.2 = (value96 a b c + z) % 2^96 ∧ r.1 < 2^32 ∧ r.2.1 < 2^32 ∧ r.2.2 < 2^32 := by
  dsimp only [add96, value96]
  have p : (0:Nat) < 2^32 := by decide
  have hz := Nat.div_add_mod z (2^32)
  have h0 := Nat.div_add_mod (a + z % 2^32) (2^32)
  have l0 := Nat.mod_lt (a + z % 2^32) p
  generalize (a + z % 2^32) / 2^32 = k0 at *
  generalize (a + z % 2^32) % 2^32 = r0 at *
  have h1 := Nat.div_add_mod (b + z / 2^32 + k0) (2^32)
  have l1 := Nat.mod_lt (b + z / 2^32 + k0) p
  generalize (b + z / 2^32 + k0) / 2^32 = k1 at *
  generalize (b + z / 2^32 + k0) % 2^32 = r1 at *
  have h2 := Nat.div_add_mod (c + 0 + k1) (2^32)
  have l2 := Nat.mod_lt (c + 0 + k1) p
  generalize (c + 0 + k1) / 2^32 = k2 at *
  generalize (c + 0 + k1) % 2^32 = r2 at *
  generalize z / 2^32 = z1 at *
  generalize z % 2^32 = z0 at *
  refine ⟨?_, l0, l1, l2⟩
  have e : a + b * 2^32 + c * 2^64 + z = (r0 + r1 * 2^32 + r2 * 2^64) + k2 * 2^96 := by omega
  rw [e, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
/-- adding with coming round gives the true total as long as that is small enough -/
theorem fold_round {σ : Type} (v : σ → Nat) (f : σ → Nat → σ) (M : Nat) (h : ∀ s z, v (f s z) = (v s + z) % M) (l : List Nat) (s : σ) (fits : v s + l.sum < M) :
    v (l.foldl f s) = v s + l.sum := by
  induction l generalizing s with
  | nil => simp
  | cons z t ih =>
    simp only [List.sum_cons] at fits
    have e : v (f s z) = v s + z := by rw [h]; exact Nat.mod_eq_of_lt (by omega)
    simp only [List.foldl_cons, List.sum_cons]
    rw [ih (f s z) (by rw [e]; omega), e]; omega
/-- all squares a reader thread adds up, round after round: the total, as long as it is below 2^96 -/
theorem add96_all (l : List Nat) (s : Nat × Nat × Nat) (fits : value96 s.1 s.2.1 s.2.2 + l.sum < 2^96) :
    value96 (l.foldl (fun s z => add96 s.1 s.2.1 s.2.2 z) s).1 (l.foldl (fun s z => add96 s.1 s.2.1 s.2.2 z) s).2.1 (l.foldl (fun s z => add96 s.1 s.2.1 s.2.2 z) s).2.2
      = value96 s.1 s.2.1 s.2.2 + l.sum :=
  fold_round (fun s => value96 s.1 s.2.1 s.2.2) (fun s z => add96 s.1 s.2.1 s.2.2 z) (2^96) (fun s z => (add96_is s.1 s.2.1 s.2.2 z).1) l s fits
theorem sum_at_most (B : Nat) (l : List Nat) (h : ∀ q ∈ l, q ≤ B) : l.sum ≤ l.length * B := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have := h a (by simp); have := ih (fun q hq => h q (by simp [hq]))
    simp only [List.sum_cons, List.length_cons, Nat.add_mul]; omega
/-- a group has at most 2^22 numbers (16 layers of 384x384 places are 2,359,296; 4 channels of 21 layers of 192x192 are 3,096,576), a clipped number is at most 2^31, its square 2^62: far below 2^96, and what is handed in as the upper 64 bits stays far below 2^63 -/
theorem never_round (l : List Nat) (n : l.length ≤ 2^22) (h : ∀ q ∈ l, q ≤ 2^62) : l.sum ≤ 2^84 ∧ l.sum < 2^96 ∧ l.sum / 2^32 < 2^63 := by
  have a := sum_at_most (2^62) l h
  have b : l.length * 2^62 ≤ 2^22 * 2^62 := Nat.mul_le_mul_right _ n
  omega
/-- what is handed in: the lowest 32 bits in one 64-bit sum, the rest in another; from the two totals the sum comes back exactly (`finish`: (p[2] << 32) + p[1]) -/
theorem two_totals (l : List Nat) : (l.map (· / 2^32)).sum * 2^32 + (l.map (· % 2^32)).sum = l.sum := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [Nat.add_mul, Nat.add_add_add_comm, ih, Nat.div_add_mod']
theorem pieces96 (a b c : Nat) (h : a < 2^32) : value96 a b c / 2^32 = c * 2^32 + b ∧ value96 a b c % 2^32 = a := by unfold value96; omega

/-- a 32-bit pattern read as a signed number -/
def signed (p : Nat) : Int := if p % 2^32 < 2^31 then (p % 2^32 : Nat) else ((p % 2^32 : Nat) : Int) - 2^32
/-- a signed number as a 32-bit pattern -/
def bits (w : Int) : Nat := (w % 2^32).toNat
/-- four rows are added in 32 bits, coming round if need be; when every |w| is below 2^29 the pattern read as a signed number is the true sum -/
theorem four_rows (a b c d : Int) (ha : -2^29 < a ∧ a < 2^29) (hb : -2^29 < b ∧ b < 2^29) (hc : -2^29 < c ∧ c < 2^29) (hd : -2^29 < d ∧ d < 2^29) :
    signed (bits a + bits b + bits c + bits d) = a + b + c + d := by
  unfold signed bits; split <;> omega
/-- fewer rows (the last ones of a round) count as zeros -/
theorem fewer_rows (a b c : Int) (ha : -2^29 < a ∧ a < 2^29) (hb : -2^29 < b ∧ b < 2^29) (hc : -2^29 < c ∧ c < 2^29) :
    signed (bits a) = a ∧ signed (bits a + bits b) = a + b ∧ signed (bits a + bits b + bits c) = a + b + c := by
  unfold signed bits; refine ⟨?_, ?_, ?_⟩ <;> split <;> omega

theorem square_or (w : Int) (h : w * w < 2^58) : -2^29 < w ∧ w < 2^29 := by
  have big : ∀ v : Int, 2^29 ≤ v → 2^29 * 2^29 ≤ v * v := fun v hv => Int.mul_le_mul hv hv (by decide) (Int.le_trans (by decide) hv)
  have e : (2^29 * 2^29 : Int) = 2^58 := by decide
  rw [e] at big
  constructor
  · rcases Int.lt_or_le (-2^29) w with c | c
    · exact c
    · have := big (-w) (by omega); rw [Int.neg_mul_neg] at this; omega
  · rcases Int.lt_or_le w (2^29) with c | c
    · exact c
    · have := big w c; omega
/-- the running sum of squares in 64 bits, coming round if need be -/
def run64 (z : Nat) (l : List Nat) : Nat := l.foldl (fun z q => (z + q) % 2^64) z
/-- base.h (`seen` after every row): looked at after every number. If no look shows 2^58 or more, nothing has come round, every square is below 2^58 -/
theorem each_look (l : List Nat) (z : Nat) (hz : z < 2^58) (h : ∀ q ∈ l, q ≤ 2^62) (look : ∀ k, k ≤ l.length → run64 z (l.take k) < 2^58) :
    run64 z l = z + l.sum ∧ ∀ q ∈ l, q < 2^58 := by
  induction l generalizing z with
  | nil => simp [run64]
  | cons a t ih =>
    have ha := h a (by simp)
    have l1 := look 1 (by simp)
    simp only [List.take_succ_cons, List.take_zero, run64, List.foldl_cons, List.foldl_nil] at l1
    have e : (z + a) % 2^64 = z + a := Nat.mod_eq_of_lt (by omega)
    rw [e] at l1
    have r := ih (z + a) l1 (fun q hq => h q (by simp [hq])) (fun k hk => by
      have := look (k + 1) (by simp; omega)
      simp only [List.take_succ_cons, run64, List.foldl_cons] at this
      rw [e] at this; exact this)
    constructor
    · simp only [run64, List.foldl_cons, List.sum_cons]; rw [e]; have := r.1; unfold run64 at this; omega
    · intro q hq
      rcases List.mem_cons.1 hq with h | h
      · omega
      · exact r.2 q h
/-- flow.cu: looked at after every two rows. Two squares are at most 2^63 (numbers clipped at 2^31), so a sum below 2^58 can't have come round unseen -/
theorem look_every_two (z q1 q2 : Nat) (hz : z < 2^58) (h1 : q1 ≤ 2^62) (h2 : q2 ≤ 2^62) (look : ((z + q1) % 2^64 + q2) % 2^64 < 2^58) :
    ((z + q1) % 2^64 + q2) % 2^64 = z + q1 + q2 ∧ q1 < 2^58 ∧ q2 < 2^58 := by omega
theorem pairs_look (l : List (Nat × Nat)) (z : Nat) (hz : z < 2^58) (h : ∀ q ∈ l, q.1 ≤ 2^62 ∧ q.2 ≤ 2^62)
    (look : ∀ k, k ≤ l.length → (l.take k).foldl (fun z q => ((z + q.1) % 2^64 + q.2) % 2^64) z < 2^58) :
    l.foldl (fun z q => ((z + q.1) % 2^64 + q.2) % 2^64) z = z + (l.map (fun q => q.1 + q.2)).sum ∧ ∀ q ∈ l, q.1 < 2^58 ∧ q.2 < 2^58 := by
  induction l generalizing z with
  | nil => simp
  | cons a t ih =>
    have ha := h a (by simp)
    have l1 := look 1 (by simp)
    simp only [List.take_succ_cons, List.take_zero, List.foldl_cons, List.foldl_nil] at l1
    have e := look_every_two z a.1 a.2 hz ha.1 ha.2 l1
    have r := ih _ l1 (fun q hq => h q (by simp [hq])) (fun k hk => by
      have := look (k + 1) (by simp; omega)
      simpa only [List.take_succ_cons, List.foldl_cons] using this)
    constructor
    · simp only [List.foldl_cons, List.map_cons, List.sum_cons]; rw [r.1, e.1]; omega
    · intro q hq
      rcases List.mem_cons.1 hq with h | h
      · rw [h]; exact e.2
      · exact r.2 q h
/-- and so every number was below 2^29 in size: the quick test misses nothing. A number clipped at 2^31-1 (or -2^31) has a square of at least 2^61 and is always seen -/
theorem quick_test (w : Int) (q : Nat) (e : (q : Int) = w * w) (h : q < 2^58) : -2^29 < w ∧ w < 2^29 := square_or w (by omega)
theorem clipped_is_seen (w : Int) (h : w = 2^31 - 1 ∨ w = -2^31) : ¬ w * w < 2^58 := by rcases h with h | h <;> subst h <;> decide
/-- the marks of all looks are joined with `|`; the joined mark is below 2^26 exactly when each was, that is when each sum was below 2^58 -/
theorem marks (a b : Nat) : (a ||| b) >>> 26 = 0 ↔ a >>> 26 = 0 ∧ b >>> 26 = 0 := by
  rw [Nat.shiftRight_or_distrib, Nat.or_eq_zero_iff]
theorem mark (z : Nat) : (z / 2^32) >>> 26 = 0 ↔ z < 2^58 := by rw [Nat.shiftRight_eq_div_pow]; omega

/-- a number that is held in 24 bits (a 32-bit float) and is smaller than 8192 gives a whole number below 2^29: from 2^28 on such numbers times 2^16 are multiples of 32 -/
theorem small_enough (m w : Int) (h : -2^29 < 32 * m ∧ 32 * m < 2^29) (r : -1 ≤ 2 * w - 2 * (32 * m) ∧ 2 * w - 2 * (32 * m) ≤ 1) : -2^29 < w ∧ w < 2^29 := by omega

/-- `huge`: is one of the two 16-bit numbers in a word 8192 or more in size (or not a number)? The two halves are looked at in one go; adding never carries from one to the other -/
theorem huge_halves (lo hi add least : Nat) (h1 : lo < 2^15) (h2 : hi < 2^15) (e : least + add = 2^15) :
    let s := (hi * 2^16 + lo) + (add * 2^16 + add)
    s < 2^32 ∧ (s % 2^16 ≥ 2^15 ↔ least ≤ lo) ∧ (s / 2^16 ≥ 2^15 ↔ least ≤ hi) := by
  dsimp only; omega
/-- the two masks: taking the signs off, and looking at the top bit of each half -/
theorem signs_off (lo hi : Nat) (h1 : lo < 2^16) : (hi * 2^16 + lo) &&& 0x7FFF7FFF = (hi % 2^15) * 2^16 + lo % 2^15 := by
  apply Nat.eq_of_testBit_eq; intro i
  have m : (0x7FFF7FFF : Nat) = 2^16 * (2^15 - 1) + (2^15 - 1) := by decide
  rw [Nat.testBit_and, m, Nat.mul_comm hi, Nat.mul_comm (hi % 2^15), Nat.testBit_two_pow_mul_add _ h1, Nat.testBit_two_pow_mul_add _ (by omega), Nat.testBit_two_pow_mul_add _ (by omega)]
  by_cases c : i < 16
  · simp only [c, ite_true, Nat.testBit_two_pow_sub_one, Nat.testBit_mod_two_pow]; exact Bool.and_comm _ _
  · simp only [c, ite_false, Nat.testBit_two_pow_sub_one, Nat.testBit_mod_two_pow]; exact Bool.and_comm _ _
theorem top_bits (lo hi : Nat) (h1 : lo < 2^16) (h2 : hi < 2^16) : (hi * 2^16 + lo) &&& 0x80008000 ≠ 0 ↔ 2^15 ≤ lo ∨ 2^15 ≤ hi := by
  have key : ∀ n : Nat, n < 2^16 → (n.testBit 15 = true ↔ 2^15 ≤ n) := by
    intro n h; rw [Nat.testBit_eq_decide_div_mod_eq]; simp only [decide_eq_true_eq]; omega
  have m : (0x80008000 : Nat) = 2^16 * 2^15 + 2^15 := by decide
  constructor
  · intro h
    obtain ⟨i, hi'⟩ := Nat.exists_testBit_of_ne_zero h
    rw [Nat.testBit_and, m, Nat.mul_comm hi, Nat.testBit_two_pow_mul_add _ h1, Nat.testBit_two_pow_mul_add _ (by omega)] at hi'
    by_cases c : i < 16
    · simp only [c, ite_true, Bool.and_eq_true, Nat.testBit_two_pow, decide_eq_true_eq] at hi'
      obtain ⟨a, b⟩ := hi'; subst b; exact Or.inl ((key lo h1).1 a)
    · simp only [c, ite_false, Bool.and_eq_true, Nat.testBit_two_pow, decide_eq_true_eq] at hi'
      obtain ⟨a, b⟩ := hi'; rw [← b] at a; exact Or.inr ((key hi h2).1 a)
  · intro h e
    have t : ∀ i, ((hi * 2^16 + lo) &&& 0x80008000).testBit i = false := by intro i; rw [e]; exact Nat.zero_testBit i
    rcases h with h | h
    · have := t 15
      rw [Nat.testBit_and, m, Nat.mul_comm hi, Nat.testBit_two_pow_mul_add _ h1, Nat.testBit_two_pow_mul_add _ (by omega)] at this
      rw [ite_eq_left (by omega), ite_eq_left (by omega), (key lo h1).2 h, Nat.testBit_two_pow_self] at this
      exact absurd this (by decide)
    · have := t 31
      rw [Nat.testBit_and, m, Nat.mul_comm hi, Nat.testBit_two_pow_mul_add _ h1, Nat.testBit_two_pow_mul_add _ (by omega)] at this
      rw [ite_eq_right (by omega), ite_eq_right (by omega), show 31 - 16 = 15 from rfl, (key hi h2).2 h, Nat.testBit_two_pow_self] at this
      exact absurd this (by decide)
/-- the whole test as the program writes it, for bfloat16 (8192 is 0x4600, 0x3A00 is added) and float16 (8192 is 0x7000, 0x1000 is added) -/
theorem huge_is (lo hi : Nat) (h1 : lo < 2^16) :
    ((((hi * 2^16 + lo) &&& 0x7FFF7FFF) + 0x3A003A00) &&& 0x80008000 ≠ 0 ↔ 0x4600 ≤ lo % 2^15 ∨ 0x4600 ≤ hi % 2^15) ∧
    ((((hi * 2^16 + lo) &&& 0x7FFF7FFF) + 0x10001000) &&& 0x80008000 ≠ 0 ↔ 0x7000 ≤ lo % 2^15 ∨ 0x7000 ≤ hi % 2^15) := by
  rw [signs_off lo hi h1]
  constructor
  · rw [show hi % 2^15 * 2^16 + lo % 2^15 + 0x3A003A00 = (hi % 2^15 + 0x3A00) * 2^16 + (lo % 2^15 + 0x3A00) by omega, top_bits _ _ (by omega) (by omega)]; omega
  · rw [show hi % 2^15 * 2^16 + lo % 2^15 + 0x10001000 = (hi % 2^15 + 0x1000) * 2^16 + (lo % 2^15 + 0x1000) by omega, top_bits _ _ (by omega) (by omega)]; omega
end Second

/-! ## 5. Sums from small chunks -/
namespace Second

/-! ### rounding to 16 bits, on the bits (base.h `near16`; the card's own instruction `cvt.rn` gives the same) -/
/-- a bfloat16 is the upper half of a 32-bit float. For a number's bits u (the sign apart) (u + ((u>>16)&1) + 0x7FFF) >> 16 is the nearest upper half; when two are equally near, the even one -/
theorem near16_is (u : Nat) : let r := (u + (u / 65536 % 2 + 32767)) / 65536
    2 * u ≤ 2 * (r * 65536) + 65536 ∧ 2 * (r * 65536) ≤ 2 * u + 65536 ∧ (2 * u = 2 * (r * 65536) + 65536 ∨ 2 * (r * 65536) = 2 * u + 65536 → r % 2 = 0) := by dsimp only; omega
/-! ### averages from small chunks (start.cu `whole`, begin.cu): a fixed handful of numbers is added in 32-bit floats; the two sums become whole numbers once, then everything is whole -/
/-- the total depends only on the chunks: any order of them, any split over threads, blocks and rounds gives the same three numbers of 32 bits -/
theorem chunks_any_order {l m : List Nat} (h : l.Perm m) : l.sum = m.sum := by
  induction h with
  | nil => rfl
  | cons a _ ih => simp [ih]
  | swap a b l => simp only [List.sum_cons]; omega
  | trans _ _ h1 h2 => exact h1.trans h2
/-- a thread's three pieces, whatever order its chunks came in -/
def pour (l : List Nat) : Nat × Nat × Nat := l.foldl (fun s z => add96 s.1 s.2.1 s.2.2 z) (0, 0, 0)
theorem pour_is (l : List Nat) (h : l.sum < 2^96) : value96 (pour l).1 (pour l).2.1 (pour l).2.2 = l.sum := by
  have a := add96_all l (0, 0, 0) (by show value96 0 0 0 + l.sum < 2^96; unfold value96; omega)
  unfold pour; rw [a]; show value96 0 0 0 + l.sum = l.sum; unfold value96; omega
theorem pour_small (l : List Nat) : (pour l).1 < 2^32 ∧ (pour l).2.1 < 2^32 ∧ (pour l).2.2 < 2^32 := by
  have gen : ∀ (l : List Nat) (s : Nat × Nat × Nat), s.1 < 2^32 ∧ s.2.1 < 2^32 ∧ s.2.2 < 2^32 →
      let r := l.foldl (fun s z => add96 s.1 s.2.1 s.2.2 z) s; r.1 < 2^32 ∧ r.2.1 < 2^32 ∧ r.2.2 < 2^32 := by
    intro l; induction l with
    | nil => intro s h; exact h
    | cons z t ih => intro s _; exact ih _ (add96_is s.1 s.2.1 s.2.2 z).2
  exact gen l (0, 0, 0) (by decide)
/-- what the threads hand in (`hand_over`: the lowest 32 bits into one sum, the upper 64 into another), put together again as `finish` does it: the sum over all chunks of all threads -/
theorem handed_in (threads : List (List Nat)) (h : ∀ l ∈ threads, l.sum < 2^96) :
    ((threads.map (fun l => (pour l).2.2 * 2^32 + (pour l).2.1)).sum) * 2^32 + (threads.map (fun l => (pour l).1)).sum = threads.flatten.sum := by
  induction threads with
  | nil => rfl
  | cons l t ih =>
    have a := pour_is l (h l (by simp)); have b := ih (fun x hx => h x (by simp [hx]))
    unfold value96 at a
    simp only [List.map_cons, List.sum_cons, List.flatten_cons, List.sum_append]
    rw [← b, ← a]; clear a b h ih
    generalize (List.map (fun l => (pour l).2.2 * 2^32 + (pour l).2.1) t).sum = X
    generalize (List.map (fun l => (pour l).1) t).sum = Y
    generalize (pour l).1 = p; generalize (pour l).2.1 = q; generalize (pour l).2.2 = r
    omega
/-- **so a square's averages are the same bytes wherever it stands and however its places are dealt out**, as long as the chunks are the same: two ways of dealing the same chunks out hand in the same total -/
theorem same_total (a b : List (List Nat)) (ha : ∀ l ∈ a, l.sum < 2^96) (hb : ∀ l ∈ b, l.sum < 2^96) (h : a.flatten.Perm b.flatten) :
    ((a.map (fun l => (pour l).2.2 * 2^32 + (pour l).2.1)).sum) * 2^32 + (a.map (fun l => (pour l).1)).sum
      = ((b.map (fun l => (pour l).2.2 * 2^32 + (pour l).2.1)).sum) * 2^32 + (b.map (fun l => (pour l).1)).sum := by
  rw [handed_in a ha, handed_in b hb]; exact chunks_any_order h
/-- a chunk whose squares add up to less than 2^30 (the test `b < 1073741824.f`; the sum is n/2^t, a 32-bit float) becomes, times 2^32 and to the nearest whole number, at most 2^62: it fits a signed 64-bit number -/
theorem chunk_fits (n t q : Nat) (h : n < 2^30 * 2^t) (near : 2 * (q * 2^t) ≤ 2 * (n * 2^32) + 2^t) : q ≤ 2^62 := by
  have p : 0 < 2^t := Nat.pow_pos (by decide)
  rcases Nat.lt_or_ge (2^62) q with c | c
  · exfalso
    have a : (2^62 + 1) * 2^t ≤ q * 2^t := Nat.mul_le_mul_right _ c
    have b : n * 2^32 < 2^30 * 2^t * 2^32 := Nat.mul_lt_mul_of_pos_right h (by decide)
    have e : 2^30 * 2^t * 2^32 = 2^62 * 2^t := by rw [Nat.mul_assoc, Nat.mul_comm (2^t), ← Nat.mul_assoc]
    rw [Nat.add_mul] at a; omega
  · exact c
/-- a square has at most 2^22 numbers a group, so at most 2^22 chunks: the 96-bit total can't come round -/
theorem chunks_never_round (l : List Nat) (n : l.length ≤ 2^22) (h : ∀ q ∈ l, q ≤ 2^62) : l.sum < 2^96 := (never_round l n h).2.1
/-- the sum of a chunk's numbers is small when its squares are: (x1 + ... + xn)^2 <= n * (x1^2 + ... + xn^2). With squares below 2^30 and up to 64 numbers the sum is below 2^18, times 2^16 below 2^34: far inside 64 bits -/
theorem sum_against_squares (l : List Int) : l.sum * l.sum ≤ l.length * (l.map (fun x => x * x)).sum := by
  have sq : ∀ x : Int, 0 ≤ x * x := fun x => by
    rcases Int.le_total 0 x with h | h
    · exact Int.mul_nonneg h h
    · exact Int.mul_nonneg_of_nonpos_of_nonpos h h
  have dev : ∀ (l : List Int) (N S : Int), (l.map (fun q => (N * q - S) * (N * q - S))).sum = N * N * (l.map (fun x => x * x)).sum - 2 * N * S * l.sum + l.length * (S * S) := by
    intro l N S; induction l with
    | nil => simp
    | cons a t ih => simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add]; rw [ih]; grind
  have pos : ∀ (l : List Int) (f : Int → Int), 0 ≤ (l.map (fun q => f q * f q)).sum := by
    intro l f; induction l with
    | nil => simp
    | cons a t ih => simp only [List.map_cons, List.sum_cons]; have := sq (f a); omega
  by_cases e : l = []
  · subst e; simp
  · have p : (0 : Int) < l.length := by have := List.length_pos_iff.mpr e; omega
    have a := pos l (fun q => l.length * q - l.sum)
    rw [dev] at a
    have b : 0 ≤ (l.length : Int) * (l.length * (l.map (fun x => x * x)).sum - l.sum * l.sum) := by
      have : (l.length : Int) * (l.length * (l.map (fun x => x * x)).sum - l.sum * l.sum) = l.length * l.length * (l.map (fun x => x * x)).sum - 2 * l.length * l.sum * l.sum + l.length * (l.sum * l.sum) := by grind
      rw [this]; exact a
    have := Int.nonneg_of_mul_nonneg_right b p
    omega
/-- a chunk is a handful of numbers of one place (or one tile) of one square: which numbers it holds is worked out from the place in the square alone. start.cu `two`: lane t of set s of the reading warps, region i of the square: the layers s, s+2, ... of place (i/rx*16 + row/8, i%rx*8 + row%8). The square's number is not in it -/
def chunk (rx i s row v : Nat) : Nat × Nat × Nat := (s + 2 * v, i / rx * 16 + row / 8, i % rx * 8 + row % 8)
/-- every layer of every place is in exactly one chunk, once -/
theorem chunk_once (rx i s row v i' s' row' v' : Nat) (hs : s < 2) (hs' : s' < 2) (hr : row < 128) (hr' : row' < 128)
    (e : chunk rx i s row v = chunk rx i' s' row' v') : i = i' ∧ s = s' ∧ row = row' ∧ v = v' := by
  unfold chunk at e
  have e1 := congrArg (·.1) e; have e2 := congrArg (·.2.1) e; have e3 := congrArg (·.2.2) e
  dsimp only at e1 e2 e3
  have a := Nat.div_add_mod' i rx; have b := Nat.div_add_mod' i' rx
  have c : i / rx = i' / rx := by omega
  have d : i % rx = i' % rx := by omega
  rw [c, d] at a
  exact ⟨by omega, by omega, by omega, by omega⟩
theorem chunk_onto (rx D z y x ry : Nat) (hrx : 0 < rx) (hy : y < ry * 16) (hx : x < rx * 8) (hz : z < D) :
    ∃ i s row v, i < ry * rx ∧ s < 2 ∧ row < 128 ∧ s + 2 * v < D ∧ chunk rx i s row v = (z, y, x) := by
  have h1 : x / 8 < rx := by omega
  have h2 : y / 16 < ry := by omega
  have d1 : (y / 16 * rx + x / 8) / rx = y / 16 ∧ (y / 16 * rx + x / 8) % rx = x / 8 := by
    constructor
    · rw [Nat.mul_comm, Nat.mul_add_div hrx, Nat.div_eq_of_lt h1]; omega
    · rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h1]
  refine ⟨y / 16 * rx + x / 8, z % 2, y % 16 * 8 + x % 8, z / 2, ?_, by omega, by omega, by omega, ?_⟩
  · have : (y / 16 + 1) * rx ≤ ry * rx := Nat.mul_le_mul_right rx h2
    rw [Nat.add_mul] at this; omega
  · unfold chunk; rw [d1.1, d1.2]
    refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> dsimp only <;> omega
end Second

/-! ## 6. Waiting: never stuck, and bells -/
namespace Second

/-! ### who waits for whom: actions, and what each has to wait for -/
/-- `todo`: the actions of one block. `needs a b`: a starts only when b is finished, because the same thread does b first or because a waits for a bell that b rings. `rank` shows that no waiting goes round in a circle -/
structure Work (A : Type) where
  todo : A → Prop
  needs : A → A → Prop
  rank : A → Nat
  down : ∀ a b, todo a → needs a b → todo b ∧ rank b < rank a
/-- a set of finished actions that can come about -/
def Work.Possible {A : Type} (p : Work A) (fin : A → Prop) : Prop := (∀ a, fin a → p.todo a) ∧ ∀ a b, fin a → p.needs a b → fin b
/-- at the start nothing is finished; finishing an action whose turn has come leads to the next possible state -/
theorem Work.start {A : Type} (p : Work A) : p.Possible (fun _ => False) := ⟨fun _ h => h.elim, fun _ _ h => h.elim⟩
theorem Work.step {A : Type} (p : Work A) (fin : A → Prop) (h : p.Possible fin) (a : A) (t : p.todo a) (n : ∀ b, p.needs a b → fin b) : p.Possible (fun x => fin x ∨ x = a) := by
  refine ⟨fun x hx => ?_, fun x b hx nb => ?_⟩
  · rcases hx with hx | hx
    · exact h.1 x hx
    · subst hx; exact t
  · rcases hx with hx | hx
    · exact Or.inl (h.2 x b hx nb)
    · subst hx; exact Or.inl (n b nb)
/-- **never stuck**: as long as something is left to do, some action has everything it waits for -/
theorem Work.never_stuck {A : Type} (p : Work A) (fin : A → Prop) (h : ∃ a, p.todo a ∧ ¬ fin a) : ∃ a, p.todo a ∧ ¬ fin a ∧ ∀ b, p.needs a b → fin b := by
  have go : ∀ n a, p.rank a ≤ n → p.todo a → ¬ fin a → ∃ a, p.todo a ∧ ¬ fin a ∧ ∀ b, p.needs a b → fin b := by
    intro n; induction n with
    | zero => intro a ha t f; exact ⟨a, t, f, fun b nb => by have := (p.down a b t nb).2; omega⟩
    | succ n ih =>
      intro a ha t f
      rcases Classical.em (∀ b, p.needs a b → fin b) with c | c
      · exact ⟨a, t, f, c⟩
      · obtain ⟨b, hb⟩ := Classical.not_forall.1 c
        have nb : p.needs a b := Classical.byContradiction (fun x => hb (fun y => absurd y x))
        have d := p.down a b t nb
        exact ih b (by omega) d.1 (fun x => hb (fun _ => x))
  obtain ⟨a, t, f⟩ := h
  exact go (p.rank a) a (Nat.le_refl _) t f

/-! ### bells (mbarrier): W arrivals end a phase; who waits looks only at the phase's parity -/
def nsum : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n+1, f => nsum n f + f n
theorem nsum_between (W p : Nat) (f : Nat → Nat) (h : ∀ w, w < W → p ≤ f w ∧ f w ≤ p + 1) :
    W * p ≤ nsum W f ∧ nsum W f ≤ W * p + W ∧ (nsum W f = W * p + W ↔ ∀ w, w < W → f w = p + 1) := by
  induction W with
  | zero => simp [nsum]
  | succ W ih =>
    have a := ih (fun w hw => h w (by omega)); have b := h W (by omega)
    simp only [nsum, Nat.succ_mul]
    refine ⟨by omega, by omega, ⟨fun e w hw => ?_, fun e => ?_⟩⟩
    · by_cases c : w = W
      · subst c; omega
      · exact a.2.2.1 (by omega) w (by omega)
    · have := a.2.2.2 (fun w hw => e w (by omega)); have := e W (by omega); omega
/-- phases a bell for W arrivals has gone through, when member w has arrived f w times -/
def phases (W : Nat) (f : Nat → Nat) : Nat := nsum W f / W
/-- as long as no member is a whole phase ahead or behind, looking at the parity is the same as waiting for phase p to be over -/
theorem parity_is_enough (W p : Nat) (f : Nat → Nat) (hW : 0 < W) (h : ∀ w, w < W → p ≤ f w ∧ f w ≤ p + 1) :
    (phases W f % 2 ≠ p % 2 ↔ ∀ w, w < W → f w = p + 1) := by
  have a := nsum_between W p f h
  have b : phases W f = p + (nsum W f - W * p) / W := by
    unfold phases
    obtain ⟨d, hd⟩ : ∃ d, nsum W f = d + W * p := ⟨nsum W f - W * p, by omega⟩
    rw [hd, Nat.add_mul_div_left _ _ hW, show d + W * p - W * p = d by omega]; omega
  by_cases c : nsum W f = W * p + W
  · have e : (nsum W f - W * p) / W = 1 := by rw [show nsum W f - W * p = W by omega]; exact Nat.div_self hW
    rw [b, e]; exact ⟨fun _ => a.2.2.1 c, fun _ => by omega⟩
  · have e : (nsum W f - W * p) / W = 0 := Nat.div_eq_of_lt (by omega)
    rw [b, e]; exact ⟨fun x => absurd rfl x, fun x => absurd (a.2.2.2 x) c⟩
/-- how many of a member's first n arrivals have happened -/
noncomputable def tally (fin : Nat → Prop) : Nat → Nat
  | 0 => 0
  | n+1 => tally fin n + (@ite Nat (fin n) (Classical.propDecidable _) 1 0)
theorem tally_is (fin : Nat → Prop) (order : ∀ k, fin (k + 1) → fin k) (p n : Nat) (hn : p < n) (before : p = 0 ∨ fin (p - 1)) (after : ¬ fin (p + 1)) :
    p ≤ tally fin n ∧ tally fin n ≤ p + 1 ∧ (tally fin n = p + 1 ↔ fin p) := by
  have low : ∀ k m, fin (k + m) → fin k := by intro k m; induction m with
    | zero => intro h; exact h
    | succ m ih => intro h; exact ih (order _ h)
  have all : ∀ m, m ≤ p → tally fin m = m := by
    intro m; induction m with
    | zero => intro _; rfl
    | succ m ih =>
      intro h
      have f : fin m := by rcases before with b | b; omega; exact low m (p - 1 - m) (by rw [show m + (p - 1 - m) = p - 1 by omega]; exact b)
      simp only [tally]; rw [ih (by omega), @ite_eq_left_iff _ _ (Classical.propDecidable _) _ _ |>.2 (fun x => absurd f x)]
  have rest : ∀ m, tally fin (p + 1 + m) = tally fin (p + 1) := by
    intro m; induction m with
    | zero => rfl
    | succ m ih =>
      have f : ¬ fin (p + 1 + m) := fun x => after (low (p + 1) m x)
      show tally fin (p + 1 + m) + (@ite Nat (fin (p + 1 + m)) (Classical.propDecidable _) 1 0) = _
      rw [ih, @ite_eq_right_iff _ _ (Classical.propDecidable _) _ _ |>.2 (fun x => absurd x f), Nat.add_zero]
  have last : tally fin (p + 1) = p + (@ite Nat (fin p) (Classical.propDecidable _) 1 0) := by simp only [tally]; rw [all p (Nat.le_refl _)]
  have e : tally fin n = tally fin (p + 1) := by rw [show n = p + 1 + (n - (p + 1)) by omega]; exact rest _
  rw [e, last]
  rcases Classical.em (fin p) with f | f
  · rw [@ite_eq_left_iff _ _ (Classical.propDecidable _) _ _ |>.2 (fun x => absurd f x)]; exact ⟨by omega, by omega, fun _ => f, fun _ => rfl⟩
  · rw [@ite_eq_right_iff _ _ (Classical.propDecidable _) _ _ |>.2 (fun x => absurd x f)]; exact ⟨by omega, by omega, fun x => by omega, fun x => absurd x f⟩
/-- **a waiter that sees the parity it waits for sees the truth**: c w k is member w's arrival number k at the bell. If every member's arrival before p has happened and nobody's arrival p+1 has, the bell has the parity `bar_wait(bell, p&1)` waits for exactly when arrival p of every member has happened -/
theorem bell {A : Type} (fin : A → Prop) (W p n : Nat) (hW : 0 < W) (hn : p < n) (c : Nat → Nat → A) (order : ∀ w, w < W → ∀ k, fin (c w (k + 1)) → fin (c w k))
    (before : ∀ w, w < W → p = 0 ∨ fin (c w (p - 1))) (after : ∀ w, w < W → ¬ fin (c w (p + 1))) :
    phases W (fun w => tally (fun k => fin (c w k)) n) % 2 ≠ p % 2 ↔ ∀ w, w < W → fin (c w p) := by
  have t := fun w hw => tally_is (fun k => fin (c w k)) (order w hw) p n hn (before w hw) (after w hw)
  rw [parity_is_enough W p _ hW (fun w hw => ⟨(t w hw).1, (t w hw).2.1⟩)]
  exact ⟨fun h w hw => (t w hw).2.2.1 (h w hw), fun h w hw => (t w hw).2.2.2 (h w hw)⟩
end Second

/-! ## 6. The hand-over in flow.cu -/
namespace Second
/-- a wait at a bell, seen from the waiting thread: `a` is what it does once the bell has rung phase k. If the members' arrivals come in order, phase k-1 is over when the thread gets here, and nobody can arrive a second time before `a` is done, then the parity it looks at tells exactly whether all have arrived -/
theorem Work.bell {A : Type} (p : Work A) (fin : A → Prop) (_ : p.Possible fin) (a : A) (W k n : Nat) (hW : 0 < W) (hn : k < n) (c : Nat → Nat → A) (not_yet : ¬ fin a)
    (order : ∀ w, w < W → ∀ i, fin (c w (i + 1)) → fin (c w i)) (before : ∀ w, w < W → k = 0 ∨ fin (c w (k - 1))) (after : ∀ w, w < W → fin (c w (k + 1)) → fin a) :
    phases W (fun w => tally (fun i => fin (c w i)) n) % 2 ≠ k % 2 ↔ ∀ w, w < W → fin (c w k) :=
  Second.bell fin W k n hW hn c order before (fun w hw h => not_yet (after w hw h))

/-- the same for a bell with one member (the unit, or bytes that arrive) -/
theorem Work.bell1 {A : Type} (p : Work A) (fin : A → Prop) (h : p.Possible fin) (a : A) (k n : Nat) (hn : k < n) (c : Nat → A) (not_yet : ¬ fin a)
    (order : ∀ i, fin (c (i + 1)) → fin (c i)) (before : k = 0 ∨ fin (c (k - 1))) (after : fin (c (k + 1)) → fin a) :
    phases 1 (fun _ => tally (fun i => fin (c i)) n) % 2 ≠ k % 2 ↔ fin (c k) := by
  rw [p.bell fin h a 1 k n (by decide) hn (fun _ => c) not_yet (fun _ _ => order) (fun _ _ => before) (fun _ _ => after)]
  exact ⟨fun x => x 0 (by decide), fun x _ _ => x⟩

namespace Flow
/-! ### flow.cu (its lines in brackets): LW loading warps, one thread that starts the matrix unit, AW reading warps. J regions of T pieces (a piece: 16 inputs, one step of the weights; CI*ES a region, ES a step), HV parts of the unit's memory, WB buffers for the weights that run past; `ring = false`: all weights stay (STAY) -/
structure Shape where
  (J CI ES HV WB LW AW : Nat) (ring : Bool)
  (ci : 0 < CI) (es : 0 < ES) (hv : 0 < HV) (wb : 2 ≤ WB) (lw : 0 < LW) (aw : 0 < AW)
inductive Act
  | enter (w n : Nat)  -- loader w has passed its wait for step n and begins to write buffer n%2
  | load (w n : Nat)   -- it has written its part and rings full[n%2]
  | start (e : Nat)    -- the instructions for piece e are started
  | run (e : Nat)      -- the unit is done with them (and all before): used[e%WB]; after a step's last piece empty[n%2]; after a region's last done[j%HV]
  | see (r j : Nat)    -- reader r has passed its wait for region j
  | took (r j : Nat)   -- it has read the answers and rings freed[j%HV]
  | ask (x : Nat)      -- weights for piece x are asked for: buffer x%WB is written from now on (`ring = false`: x = 0, all at once)
  | come (x : Nat)     -- they are there: got[x%WB]
  | leave              -- the unit's memory is given back
open Act
def todo (s : Shape) : Act → Prop
  | enter w n | load w n => w < s.LW ∧ n < s.J * s.CI
  | start e | run e => e < s.J * s.CI * s.ES
  | see r j | took r j => r < s.AW ∧ j < s.J
  | ask x | come x => x < s.J * s.CI * s.ES ∧ (s.ring = false → x = 0)
  | leave => True
/-- who waits for what. -/
inductive Needs (s : Shape) : Act → Act → Prop
  | next_step (w n) : 1 ≤ n → Needs s (enter w n) (load w (n - 1))
  | empty (w n) : 2 ≤ n → Needs s (enter w n) (run ((n - 1) * s.ES - 1))                                  -- [90] if(n>=2) bar_wait(empty+(n&1),((n>>1)-1)&1): the last piece of step n-2
  | written (w n) : Needs s (load w n) (enter w n)
  | next_piece (e) : 1 ≤ e → Needs s (start e) (start (e - 1))
  | asked (e) : s.ring = true → 2 ≤ e → e - 2 + s.WB < s.J * s.CI * s.ES → Needs s (start e) (ask (e - 2 + s.WB))   -- [211] weigh() after piece e-1
  | full (w n) : w < s.LW → Needs s (start (n * s.ES)) (load w n)                                         -- [196] bar_wait(full+(n&1),(n>>1)&1)
  | freed (r j) : r < s.AW → s.HV ≤ j → Needs s (start (j * s.CI * s.ES)) (took r (j - s.HV))              -- [193] if(j>=HV) bar_wait(freed+hv,(j/HV-1)&1)
  | got (e) : s.ring = true → Needs s (start e) (come e)                                                 -- [197] bar_wait(got+sl,sp)
  | got_all (e) : s.ring = false → Needs s (start e) (come 0)
  | started (e) : Needs s (run e) (start e)
  | in_order (e) : 1 ≤ e → Needs s (run e) (run (e - 1))                                                 -- a bell set after an instruction rings when all instructions up to it are done
  | next_region (r j) : 1 ≤ j → Needs s (see r j) (took r (j - 1))
  | done (r j) : Needs s (see r j) (run ((j + 1) * s.CI * s.ES - 1))                                     -- [135] bar_wait(done+hv,(j/HV)&1)
  | reads (r j) : Needs s (took r j) (see r j)
  | next_ask (x) : 1 ≤ x → Needs s (ask x) (ask (x - 1))
  | after_start (x) : s.WB ≤ x → Needs s (ask x) (start (x - s.WB + 1))
  | used (x) : s.WB ≤ x → Needs s (ask x) (run (x - s.WB))                                              -- [211] bar_wait(used+back,bp)
  | comes (x) : Needs s (come x) (ask x)
  | last_started : 0 < s.J → Needs s leave (start (s.J * s.CI * s.ES - 1))
  | all_read (r j) : r < s.AW → j < s.J → s.J ≤ j + s.HV → Needs s leave (took r j)                       -- [214] the starter's last loop
def rank (s : Shape) : Act → Nat
  | enter _ n => 10 * (n * s.ES) + 34 + 10 * s.WB
  | load _ n => 10 * (n * s.ES) + 35 + 10 * s.WB
  | start e => 10 * e + 36 + 10 * s.WB
  | run e => 10 * e + 38 + 10 * s.WB
  | see _ j => 10 * ((j + 1) * s.CI * s.ES) + 29 + 10 * s.WB
  | took _ j => 10 * ((j + 1) * s.CI * s.ES) + 30 + 10 * s.WB
  | ask x => 10 * x + 47
  | come x => 10 * x + 48
  | leave => 10 * (s.J * s.CI * s.ES) + 40 + 10 * s.WB
theorem down (s : Shape) (a b : Act) (t : todo s a) (h : Needs s a b) : todo s b ∧ rank s b < rank s a := by
  have ci := s.ci; have es := s.es; have hv := s.hv; have wb := s.wb
  have T : 0 < s.CI * s.ES := Nat.mul_pos ci es
  cases h with
  | next_step w n h => 
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    simp only [todo, rank, Nat.add_sub_cancel, Nat.add_mul] at t ⊢; omega
  | empty w n h =>
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 2 := ⟨n - 2, by omega⟩
    have a : (m + 2) * s.ES ≤ s.J * s.CI * s.ES := Nat.mul_le_mul_right _ (by have := t.2; omega)
    simp only [todo, rank, Nat.add_mul, show m + 2 - 1 = m + 1 by omega] at a t ⊢; omega
  | written w n => simp only [todo, rank] at t ⊢; omega
  | next_piece e h => simp only [todo, rank] at t ⊢; omega
  | asked e r h l => simp only [todo, rank, r] at t ⊢; exact ⟨⟨l, by simp⟩, by omega⟩
  | full w n h =>
    have a : n < s.J * s.CI := Nat.lt_of_mul_lt_mul_right t
    simp only [todo, rank] at t ⊢; exact ⟨⟨h, a⟩, by omega⟩
  | freed r j h l =>
    have a : j < s.J := by
      have t : j * s.CI * s.ES < s.J * s.CI * s.ES := t
      rw [Nat.mul_assoc, Nat.mul_assoc] at t; exact Nat.lt_of_mul_lt_mul_right t
    have b : (j - s.HV + 1) * s.CI * s.ES ≤ j * s.CI * s.ES := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))
    simp only [todo, rank]; exact ⟨⟨h, by omega⟩, by omega⟩
  | got e r => simp only [todo, rank, r] at t ⊢; exact ⟨⟨t, by simp⟩, by omega⟩
  | got_all e r => simp only [todo, rank] at t ⊢; exact ⟨⟨by omega, fun _ => trivial⟩, by omega⟩
  | started e => simp only [todo, rank] at t ⊢; omega
  | in_order e h => simp only [todo, rank] at t ⊢; omega
  | next_region r j h =>
    obtain ⟨m, rfl⟩ : ∃ m, j = m + 1 := ⟨j - 1, by omega⟩
    simp only [todo, rank, Nat.add_sub_cancel] at t ⊢
    have : (m + 1 + 1) * s.CI * s.ES = (m + 1) * s.CI * s.ES + s.CI * s.ES := by rw [Nat.add_mul (m+1), Nat.add_mul, Nat.one_mul]
    exact ⟨⟨t.1, by omega⟩, by omega⟩
  | done r j =>
    have a : (j + 1) * s.CI * s.ES ≤ s.J * s.CI * s.ES := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ t.2)
    have b : 0 < (j + 1) * s.CI * s.ES := by rw [Nat.mul_assoc]; exact Nat.mul_pos (by omega) T
    simp only [todo, rank] at t ⊢; omega
  | reads r j => simp only [todo, rank] at t ⊢; omega
  | next_ask x h => simp only [todo, rank] at t ⊢; exact ⟨⟨by omega, fun r => by have := t.2 r; omega⟩, by omega⟩
  | after_start x h => simp only [todo, rank] at t ⊢; exact ⟨by omega, by omega⟩
  | used x h => simp only [todo, rank] at t ⊢; omega
  | comes x => simp only [todo, rank] at t ⊢; exact ⟨t, by omega⟩
  | last_started h =>
    have b : 0 < s.J * s.CI * s.ES := by rw [Nat.mul_assoc]; exact Nat.mul_pos h T
    simp only [todo, rank]; omega
  | all_read r j h l m =>
    have a : (j + 1) * s.CI * s.ES ≤ s.J * s.CI * s.ES := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ l)
    simp only [todo, rank]; exact ⟨⟨h, l⟩, by omega⟩
def work (s : Shape) : Work Act := ⟨todo s, Needs s, rank s, down s⟩
/-- **flow.cu never gets stuck**: whatever has been done so far, as long as something is left, some thread or the unit can go on -/
theorem never_stuck (s : Shape) (fin : Act → Prop) (h : ∃ a, todo s a ∧ ¬ fin a) : ∃ a, todo s a ∧ ¬ fin a ∧ ∀ b, Needs s a b → fin b := (work s).never_stuck fin h

variable (s : Shape) (fin : Act → Prop) (h : (work s).Possible fin)
include h
theorem runs_back (e : Nat) (f : fin (run e)) : ∀ d, d ≤ e → fin (run d) := by
  induction e with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ e ih => intro d hd; by_cases c : d = e + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.in_order _ (by omega))) d (by omega)
theorem starts_back (e : Nat) (f : fin (start e)) : ∀ d, d ≤ e → fin (start d) := by
  induction e with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ e ih => intro d hd; by_cases c : d = e + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.next_piece _ (by omega))) d (by omega)
theorem loads_back (w n : Nat) (f : fin (load w n)) : ∀ d, d ≤ n → fin (load w d) := by
  induction n with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ n ih => intro d hd; by_cases c : d = n + 1; rw [c]; exact f; exact ih (h.2 _ _ (h.2 _ _ f (.written _ _)) (.next_step _ _ (by omega))) d (by omega)
theorem reads_back (r j : Nat) (f : fin (took r j)) : ∀ d, d ≤ j → fin (took r d) := by
  induction j with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ j ih => intro d hd; by_cases c : d = j + 1; rw [c]; exact f; exact ih (h.2 _ _ (h.2 _ _ f (.reads _ _)) (.next_region _ _ (by omega))) d (by omega)
theorem asks_back (x : Nat) (f : fin (ask x)) : ∀ d, d ≤ x → fin (ask d) := by
  induction x with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ x ih => intro d hd; by_cases c : d = x + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.next_ask _ (by omega))) d (by omega)

/-- **the inputs**: a loader begins to write a buffer again only when the unit is done with every piece of the step that lay in it (and every one before) -/
theorem inputs_not_too_early (w n e : Nat) (hn : 2 ≤ n) (he : e < (n - 1) * s.ES) (f : fin (enter w n)) : fin (run e) :=
  runs_back s fin h _ (h.2 _ _ f (.empty _ _ hn)) e (by omega)
/-- the unit reads a step's inputs only when all loaders have written them -/
theorem inputs_there (w e : Nat) (hw : w < s.LW) (f : fin (start e)) : fin (load w (e / s.ES)) :=
  h.2 _ _ (starts_back s fin h e f (e / s.ES * s.ES) (Nat.div_mul_le_self _ _)) (.full w _ hw)
/-- **the answers**: a part of the unit's memory gets the next region's answers only when all readers have read the ones in it -/
theorem answers_not_too_early (r j e : Nat) (hr : r < s.AW) (hj : s.HV ≤ j) (he : j * s.CI * s.ES ≤ e) (f : fin (start e)) : fin (took r (j - s.HV)) :=
  h.2 _ _ (starts_back s fin h e f _ he) (.freed r j hr hj)
/-- readers read a region only when every one of its instructions is done -/
theorem answers_there (r j e : Nat) (he : e < (j + 1) * s.CI * s.ES) (f : fin (see r j)) : fin (run e) :=
  runs_back s fin h _ (h.2 _ _ f (.done r j)) e (by omega)
/-- **the weights that run past**: a buffer is asked to be filled again only when the piece that used it is done; and a piece starts only when its weights have come -/
theorem weights_not_too_early (x : Nat) (hx : s.WB ≤ x) (f : fin (ask x)) : fin (run (x - s.WB)) := h.2 _ _ f (.used x hx)
theorem weights_there (e : Nat) (f : fin (start e)) : fin (come (if s.ring then e else 0)) := by
  cases r : s.ring with
  | true => exact h.2 _ _ f (.got e r)
  | false => exact h.2 _ _ f (.got_all e r)
/-- the unit's memory is given back only when all readers have read everything -/
theorem given_back_last (r j : Nat) (hr : r < s.AW) (hj : j < s.J) (f : fin leave) : fin (took r j) :=
  reads_back s fin h r (s.J - 1) (h.2 _ _ f (.all_read r (s.J - 1) hr (by omega) (by have := s.hv; omega))) j (by omega)
/-! every wait of flow.cu looks at a parity only. `here`: what the same thread did just before; `not_yet`: it is still waiting. m: how many times the bell is rung in the whole run (any number above this phase) -/
/-- [90] a loader before step n: `empty[n&1]`, phase (n>>1)-1 -/
theorem bell_empty (w n m : Nat) (hn : 2 ≤ n) (hm : n / 2 - 1 < m) (hw : w < s.LW) (here : fin (load w (n - 1))) (not_yet : ¬ fin (enter w n)) :
    phases 1 (fun _ => tally (fun k => fin (run ((2 * k + n % 2 + 1) * s.ES - 1))) m) % 2 ≠ (n / 2 - 1) % 2 ↔ fin (run ((n - 1) * s.ES - 1)) := by
  have es := s.es
  have r := (work s).bell1 fin h (enter w n) (n / 2 - 1) m hm (fun k => run ((2 * k + n % 2 + 1) * s.ES - 1)) not_yet
    (fun i f => runs_back s fin h _ f _ (by have : (2 * i + n % 2 + 1) * s.ES ≤ (2 * (i + 1) + n % 2 + 1) * s.ES := Nat.mul_le_mul_right _ (by omega); omega))
    (by
      by_cases c : n < 4
      · exact Or.inl (by omega)
      · right
        have a := h.2 _ _ (h.2 _ _ (loads_back s fin h w _ here (n - 2) (by omega)) (.written _ _)) (.empty _ _ (by omega))
        rw [show 2 * (n / 2 - 1 - 1) + n % 2 + 1 = n - 2 - 1 by omega]; exact a)
    (fun f => by
      rw [show 2 * (n / 2 - 1 + 1) + n % 2 + 1 = n + 1 by omega] at f
      have a := h.2 _ _ (runs_back s fin h _ f (n * s.ES) (by rw [Nat.add_mul]; omega)) (.started _)
      exact h.2 _ _ (h.2 _ _ a (.full w n hw)) (.written _ _))
  rw [show 2 * (n / 2 - 1) + n % 2 + 1 = n - 1 by omega] at r; exact r
/-- the starter before step n: `full[n&1]`, phase n>>1, LW members -/
theorem bell_full (n m : Nat) (hm : n / 2 < m) (here : n = 0 ∨ fin (start (n * s.ES - 1))) (not_yet : ¬ fin (start (n * s.ES))) :
    phases s.LW (fun w => tally (fun k => fin (load w (2 * k + n % 2))) m) % 2 ≠ n / 2 % 2 ↔ ∀ w, w < s.LW → fin (load w n) := by
  have es := s.es
  have r := (work s).bell fin h (start (n * s.ES)) s.LW (n / 2) m s.lw hm (fun w k => load w (2 * k + n % 2)) not_yet
    (fun w _ i f => loads_back s fin h w _ f _ (by omega))
    (fun w hw => by
      by_cases c : n < 2
      · exact Or.inl (by omega)
      · right
        rcases here with x | x
        · omega
        · have p : (n - 2) * s.ES ≤ n * s.ES - 1 := by obtain ⟨q, rfl⟩ : ∃ q, n = q + 2 := ⟨n - 2, by omega⟩; rw [Nat.add_mul, show q + 2 - 2 = q by omega]; omega
          have a := h.2 _ _ (starts_back s fin h _ x _ p) (.full w (n - 2) hw)
          rw [show 2 * (n / 2 - 1) + n % 2 = n - 2 by omega]; exact a)
    (fun w _ f => by
      rw [show 2 * (n / 2 + 1) + n % 2 = n + 2 by omega] at f
      have a := h.2 _ _ (h.2 _ _ f (.written _ _)) (.empty _ _ (by omega))
      rw [show n + 2 - 1 = n + 1 by omega] at a
      exact h.2 _ _ (runs_back s fin h _ a (n * s.ES) (by rw [Nat.add_mul]; omega)) (.started _))
  rw [show 2 * (n / 2) + n % 2 = n by omega] at r; exact r
theorem region_mono {a b : Nat} (l : a ≤ b) : a * s.CI * s.ES ≤ b * s.CI * s.ES := by have := h; exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ l)
theorem region_step (a : Nat) : (a + 1) * s.CI * s.ES = a * s.CI * s.ES + s.CI * s.ES ∧ 0 < s.CI * s.ES := by have := h; exact ⟨by rw [Nat.add_mul, Nat.add_mul, Nat.one_mul], Nat.mul_pos s.ci s.es⟩
/-- a reader before region j: `done[j%HV]`, phase j/HV -/
theorem bell_done (r j m : Nat) (hr : r < s.AW) (hm : j / s.HV < m) (here : j = 0 ∨ fin (took r (j - 1))) (not_yet : ¬ fin (see r j)) :
    phases 1 (fun _ => tally (fun k => fin (run ((k * s.HV + j % s.HV + 1) * s.CI * s.ES - 1))) m) % 2 ≠ j / s.HV % 2 ↔ fin (run ((j + 1) * s.CI * s.ES - 1)) := by
  have hv := s.hv; have dm := Nat.div_add_mod' j s.HV
  have q := (work s).bell1 fin h (see r j) (j / s.HV) m hm (fun k => run ((k * s.HV + j % s.HV + 1) * s.CI * s.ES - 1)) not_yet
    (fun i f => runs_back s fin h _ f _ (by have := region_mono s fin h (show i * s.HV + j % s.HV + 1 ≤ (i + 1) * s.HV + j % s.HV + 1 by rw [Nat.add_mul]; omega); omega))
    (by
      by_cases c : j / s.HV = 0
      · exact Or.inl c
      · right
        have e : (j / s.HV - 1) * s.HV + j % s.HV + 1 = j - s.HV + 1 ∧ s.HV ≤ j := by
          obtain ⟨u, hu⟩ := Nat.exists_eq_add_one_of_ne_zero c
          rw [hu, Nat.add_mul] at dm; rw [hu, show u + 1 - 1 = u by omega]; omega
        rw [e.1]
        rcases here with x | x
        · omega
        · exact h.2 _ _ (h.2 _ _ (reads_back s fin h r _ x (j - s.HV) (by omega)) (.reads _ _)) (.done _ _))
    (fun f => by
      have e : (j / s.HV + 1) * s.HV + j % s.HV + 1 = j + s.HV + 1 := by rw [Nat.add_mul]; omega
      rw [e] at f
      have st := region_step s fin h (j + s.HV)
      have a := h.2 _ _ (runs_back s fin h _ f ((j + s.HV) * s.CI * s.ES) (by omega)) (.started _)
      have b := h.2 _ _ a (.freed r (j + s.HV) hr (by omega))
      rw [show j + s.HV - s.HV = j by omega] at b
      exact h.2 _ _ b (.reads _ _))
  rw [show j / s.HV * s.HV + j % s.HV + 1 = j + 1 by omega] at q; exact q
/-- the starter before region j: `freed[j%HV]`, phase j/HV-1, AW members -/
theorem bell_freed (j m : Nat) (hj : s.HV ≤ j) (hm : j / s.HV - 1 < m) (here : fin (start (j * s.CI * s.ES - 1))) (not_yet : ¬ fin (start (j * s.CI * s.ES))) :
    phases s.AW (fun r => tally (fun k => fin (took r (k * s.HV + j % s.HV))) m) % 2 ≠ (j / s.HV - 1) % 2 ↔ ∀ r, r < s.AW → fin (took r (j - s.HV)) := by
  have hv := s.hv; have dm := Nat.div_add_mod' j s.HV
  obtain ⟨u, hu⟩ : ∃ u, j / s.HV = u + 1 := ⟨j / s.HV - 1, by have := Nat.div_pos hj hv; omega⟩
  rw [hu, Nat.add_mul] at dm
  rw [hu, show u + 1 - 1 = u by omega] at hm ⊢
  have q := (work s).bell fin h (start (j * s.CI * s.ES)) s.AW u m s.aw hm (fun r k => took r (k * s.HV + j % s.HV)) not_yet
    (fun r _ i f => reads_back s fin h r _ f _ (by rw [Nat.add_mul]; omega))
    (fun r hr => by
      by_cases c : u = 0
      · exact Or.inl c
      · right
        obtain ⟨v, rfl⟩ : ∃ v, u = v + 1 := ⟨u - 1, by omega⟩
        rw [Nat.add_mul] at dm
        have st := region_mono s fin h (show j - s.HV + 1 ≤ j by omega); have st2 := region_step s fin h (j - s.HV)
        have a := h.2 _ _ (starts_back s fin h _ here ((j - s.HV) * s.CI * s.ES) (by omega)) (.freed r (j - s.HV) hr (by omega))
        rw [show v + 1 - 1 = v by omega, show v * s.HV + j % s.HV = j - s.HV - s.HV by omega]; exact a)
    (fun r _ f => by
      rw [show (u + 1) * s.HV + j % s.HV = j by rw [Nat.add_mul]; omega] at f
      have a := h.2 _ _ (h.2 _ _ f (.reads _ _)) (.done _ _)
      have st := region_step s fin h j
      exact h.2 _ _ (runs_back s fin h _ a (j * s.CI * s.ES) (by omega)) (.started _))
  rw [show u * s.HV + j % s.HV = j - s.HV by omega] at q; exact q
/-- the starter before piece e, when the weights run past: `got[e%WB]`, phase e/WB -/
theorem bell_got (e m : Nat) (r : s.ring = true) (hm : e / s.WB < m) (here : e = 0 ∨ fin (start (e - 1))) (not_yet : ¬ fin (start e)) :
    phases 1 (fun _ => tally (fun k => fin (come (k * s.WB + e % s.WB))) m) % 2 ≠ e / s.WB % 2 ↔ fin (come e) := by
  have wb := s.wb; have dm := Nat.div_add_mod' e s.WB
  have q := (work s).bell1 fin h (start e) (e / s.WB) m hm (fun k => come (k * s.WB + e % s.WB)) not_yet
    (fun i f => by
      have a := h.2 _ _ (h.2 _ _ (h.2 _ _ f (.comes _)) (.used _ (by rw [Nat.add_mul]; omega))) (.started _)
      rw [show (i + 1) * s.WB + e % s.WB - s.WB = i * s.WB + e % s.WB by rw [Nat.add_mul]; omega] at a
      exact h.2 _ _ a (.got _ r))
    (by
      by_cases c : e / s.WB = 0
      · exact Or.inl c
      · right
        obtain ⟨u, hu⟩ := Nat.exists_eq_add_one_of_ne_zero c
        rw [hu, Nat.add_mul] at dm
        rcases here with x | x
        · omega
        · have a := h.2 _ _ (starts_back s fin h _ x (e - s.WB) (by omega)) (.got _ r)
          rw [hu, show u + 1 - 1 = u by omega, show u * s.WB + e % s.WB = e - s.WB by omega]; exact a)
    (fun f => by
      rw [show (e / s.WB + 1) * s.WB + e % s.WB = e + s.WB by rw [Nat.add_mul]; omega] at f
      have a := h.2 _ _ (h.2 _ _ (h.2 _ _ f (.comes _)) (.used _ (by omega))) (.started _)
      rw [show e + s.WB - s.WB = e by omega] at a; exact a)
  rw [show e / s.WB * s.WB + e % s.WB = e by omega] at q; exact q
/-- the starter before it asks for piece x again: `used[x%WB]`, the phase in which piece x-WB was used -/
theorem bell_used (x m : Nat) (r : s.ring = true) (hx : s.WB ≤ x) (hm : (x - s.WB) / s.WB < m) (here : fin (ask (x - 1))) (not_yet : ¬ fin (ask x)) :
    phases 1 (fun _ => tally (fun k => fin (run (k * s.WB + (x - s.WB) % s.WB))) m) % 2 ≠ (x - s.WB) / s.WB % 2 ↔ fin (run (x - s.WB)) := by
  have wb := s.wb
  generalize hy : x - s.WB = y at *
  have dm := Nat.div_add_mod' y s.WB
  have q := (work s).bell1 fin h (ask x) (y / s.WB) m hm (fun k => run (k * s.WB + y % s.WB)) not_yet
    (fun i f => runs_back s fin h _ f _ (by rw [Nat.add_mul]; omega))
    (by
      by_cases c : y / s.WB = 0
      · exact Or.inl c
      · right
        obtain ⟨u, hu⟩ := Nat.exists_eq_add_one_of_ne_zero c
        rw [hu, Nat.add_mul] at dm
        have a := h.2 _ _ (asks_back s fin h _ here y (by omega)) (.used _ (by omega))
        rw [hu, show u + 1 - 1 = u by omega, show u * s.WB + y % s.WB = y - s.WB by omega]; exact a)
    (fun f => by
      rw [show (y / s.WB + 1) * s.WB + y % s.WB = x by rw [Nat.add_mul]; omega] at f
      exact h.2 _ _ (h.2 _ _ (h.2 _ _ f (.started _)) (.got _ r)) (.comes _))
  rw [show y / s.WB * s.WB + y % s.WB = y by omega] at q; exact q
end Flow
end Second

/-! ## 6. The hand-over in start.cu, `two` -/
namespace Second
namespace Start
/-! ### start.cu, `two`: one loading warp, 8 bending warps, one thread that starts the matrix unit, 8 reading warps (0..3 the even layers, 4..7 the odd ones). J regions; D layers in three runs of at most 6; run n = 3*j + g belongs to region j -/
/-- the shapes the step takes on (its handle refuses all others) are those with 15 to 18 layers: then every reading warp has a layer in each of the three ranges 0..6, 7..12, 13..D-1 -/
theorem shapes (D : Nat) : (¬ (D < 14 ∨ D > 20 ∨ (D - 1) % 6 < 2)) ↔ 15 ≤ D ∧ D ≤ 18 := by omega
/-- the range layer z of the answers belongs to -/
def range (z : Nat) : Nat := (z - 1) / 6
theorem both_sets (D v g : Nat) (h : 15 ≤ D) (hv : v < 8) (hg : g < 3) : ∃ z, z < D ∧ z % 2 = v / 4 ∧ range z = g := by
  unfold range; exact ⟨g * 6 + 1 + (1 + v / 4) % 2, by omega⟩
/-- with 14 layers the last range is layer 13 alone, which the four warps of the even layers never see: they would never ring its bell, so the handle has to refuse it -/
theorem fourteen_would_wait : ¬ ∃ z, z < 14 ∧ z % 2 = 0 ∧ range z = 2 := by unfold range; omega
/-- which answers a run touches for the first time (and so replaces): input layer z gives answer layer e its first number only if z = max(e-1, 0); then e lies in the run's own range -/
theorem replaced (z e : Nat) (c : z = max (e - 1) 0) : range e = z / 6 := by unfold range; omega
inductive Act
  | refill (j : Nat)      -- the loading warp has passed its wait for region j and begins to write half j%2 of the input
  | brought (j : Nat)   -- the input of region j is there: xfull[j%2]
  | start (n : Nat)     -- the first convolution of run n is started
  | first (n : Nat)     -- the unit is done with it: yready; for a region's last run xempty[j%2]
  | enter (w n : Nat)   -- bending warp w has passed its two waits for run n: it reads the unit's answers and begins to write half n%2 of the bent numbers
  | look (w n : Nat)    -- it has read them all: yfree
  | lay (w n : Nat)     -- it has written all: afull[n%2]
  | second (n : Nat)    -- the second convolution of run n is started
  | through (j z : Nat) -- the unit is done with input layer z of region j: done[z-1], for the last layer also done[z]; after a run's last layer aempty[n%2]
  | see (v j z : Nat)   -- reading warp v has passed its wait for layer z of region j
  | took (v j g : Nat)  -- it has read its last layer of range g: freed[g]
  | leave
open Act
def todo (J D : Nat) : Act → Prop
  | refill j | brought j => j < J
  | start n | first n | second n => n < J * 3
  | enter w n | look w n | lay w n => w < 8 ∧ n < J * 3
  | through j z => j < J ∧ z < D
  | see v j z => v < 8 ∧ j < J ∧ z < D ∧ z % 2 = v / 4
  | took v j g => v < 8 ∧ j < J ∧ g < 3
  | leave => 0 < J
/-- the input layer after which layer z of the answers is complete -/
def upto (D z : Nat) : Nat := min (z + 1) (D - 1)
inductive Needs (J D : Nat) : Act → Act → Prop
  | next_fill (j) : 1 ≤ j → Needs J D (refill j) (brought (j - 1))
  | xempty (j) : 2 ≤ j → Needs J D (refill j) (first ((j - 2) * 3 + 2))                                    -- if(j>=2) bar_wait(xempty+(j&1),((j>>1)-1)&1)
  | brings (j) : Needs J D (brought j) (refill j)
  | next_start (n) : 1 ≤ n → Needs J D (start n) (start (n - 1))
  | after_second (n) : 2 ≤ n → Needs J D (start n) (second (n - 2))
  | xfull (j) : Needs J D (start (j * 3)) (brought j)                                                   -- if(g==0) bar_wait(xfull+(j&1),(j>>1)&1)
  | yfree (w n) : w < 8 → 1 ≤ n → Needs J D (start n) (look w (n - 1))                                   -- if(n>0) bar_wait(yfree,(n-1)&1)
  | first_done (n) : Needs J D (first n) (start n)
  | first_order (n) : 1 ≤ n → Needs J D (first n) (first (n - 1))
  | first_after (j g z) : 3 * j + g + 2 < J * 3 → g < 3 → z < D → z / 6 = g → Needs J D (first (3 * j + g + 2)) (through j z)   -- started earlier, so done earlier: the bell waits for all of them
  | next_enter (w n) : 1 ≤ n → Needs J D (enter w n) (lay w (n - 1))
  | yready (w n) : Needs J D (enter w n) (first n)                                                       -- bar_wait(yready,n&1)
  | aempty (w j g z) : g < 3 → z < D → z / 6 = g → Needs J D (enter w (3 * j + g + 2)) (through j z)       -- if(n>=2) bar_wait(aempty+(n&1),((n>>1)-1)&1)
  | looks (w n) : Needs J D (look w n) (enter w n)
  | lays (w n) : Needs J D (lay w n) (look w n)
  | start_first (n) : n + 1 < J * 3 → Needs J D (second n) (start (n + 1))
  | next_second (n) : 1 ≤ n → Needs J D (second n) (second (n - 1))
  | afull (w n) : w < 8 → Needs J D (second n) (lay w n)                                                 -- bar_wait(afull+(k&1),(k>>1)&1)
  | freed (v j g) : v < 8 → g < 3 → 1 ≤ j → Needs J D (second (3 * j + g)) (took v (j - 1) g)              -- if(j>0) bar_wait(freed+g,(j-1)&1)
  | second_done (j z) : Needs J D (through j z) (second (3 * j + z / 6))
  | next_layer (j z) : 1 ≤ z → Needs J D (through j z) (through j (z - 1))
  | next_region (j) : 1 ≤ j → Needs J D (through j 0) (through (j - 1) (D - 1))
  | through_after (j z) : 3 * j + z / 6 + 1 < J * 3 → Needs J D (through j z) (first (3 * j + z / 6 + 1))
  | next_see (v j z) : 2 ≤ z → Needs J D (see v j z) (see v j (z - 2))
  | after_took (v j z) : 1 ≤ range z → Needs J D (see v j z) (took v j (range z - 1))
  | next_place (v j z) : z < 2 → 1 ≤ j → Needs J D (see v j z) (took v (j - 1) 2)
  | done (v j z) : Needs J D (see v j z) (through j (upto D z))                                         -- bar_wait(done+z,(i-i0)&1)
  | takes (v j g z) : z < D → z % 2 = v / 4 → range z = g → Needs J D (took v j g) (see v j z)
  | last_second : Needs J D leave (second (J * 3 - 1))
  | all_took (v g) : v < 8 → g < 3 → Needs J D leave (took v (J - 1) g)                                  -- the starter's last loop
def rank (J D : Nat) : Act → Nat
  | refill j => 360 * j + 1004
  | brought j => 360 * j + 1005
  | start n => 120 * n + 1010
  | first n => 120 * n + 1045
  | enter _ n => 120 * n + 1050
  | look _ n => 120 * n + 1060
  | lay _ n => 120 * n + 1070
  | second n => 120 * n + 1170
  | through j z => 360 * j + 20 * z + 1180
  | see _ j z => 360 * j + 20 * z + 1215
  | took _ j g => 360 * j + 20 * min (6 * g + 6) (D - 1) + 1216
  | leave => 360 * J + 3000
theorem down (J D : Nat) (h1 : 15 ≤ D) (h2 : D ≤ 18) (a b : Act) (t : todo J D a) (h : Needs J D a b) : todo J D b ∧ rank J D b < rank J D a := by
  cases h <;> simp only [todo, rank, upto, range] at * <;> omega
def work (J D : Nat) (h1 : 15 ≤ D) (h2 : D ≤ 18) : Work Act := ⟨todo J D, Needs J D, rank J D, down J D h1 h2⟩
/-- **`two` never gets stuck**, for every number of regions and all layers it takes on -/
theorem never_stuck (J D : Nat) (h1 : 15 ≤ D) (h2 : D ≤ 18) (fin : Act → Prop) (h : ∃ a, todo J D a ∧ ¬ fin a) : ∃ a, todo J D a ∧ ¬ fin a ∧ ∀ b, Needs J D a b → fin b := (work J D h1 h2).never_stuck fin h

variable (J D : Nat) (h1 : 15 ≤ D) (h2 : D ≤ 18) (fin : Act → Prop) (h : (work J D h1 h2).Possible fin)
include h
theorem need {a b : Act} (f : fin a) (n : Needs J D a b) : fin b := h.2 a b f n
theorem todo_of {a : Act} (f : fin a) : todo J D a := h.1 a f
theorem firsts_back (n : Nat) (f : fin (first n)) : ∀ d, d ≤ n → fin (first d) := by
  induction n with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ n ih => intro d hd; by_cases c : d = n + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.first_order _ (by omega))) d (by omega)
theorem starts_back (n : Nat) (f : fin (start n)) : ∀ d, d ≤ n → fin (start d) := by
  induction n with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ n ih => intro d hd; by_cases c : d = n + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.next_start _ (by omega))) d (by omega)
theorem seconds_back (n : Nat) (f : fin (second n)) : ∀ d, d ≤ n → fin (second d) := by
  induction n with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ n ih => intro d hd; by_cases c : d = n + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.next_second _ (by omega))) d (by omega)
theorem layers_back (j z : Nat) (f : fin (through j z)) : ∀ d, d ≤ z → fin (through j d) := by
  induction z with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ z ih => intro d hd; by_cases c : d = z + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.next_layer _ _ (by omega))) d (by omega)
/-- everything the unit was given for a region is done before anything it was given for a later one -/
theorem through_back (j z : Nat) (f : fin (through j z)) : ∀ j' z', z' < D → (j' < j ∨ (j' = j ∧ z' ≤ z)) → fin (through j' z') := by
  have go : ∀ k z, fin (through (0 + k) z) → ∀ j' z', z' < D → (j' < 0 + k ∨ (j' = 0 + k ∧ z' ≤ z)) → fin (through j' z') := by
    intro k; induction k with
    | zero => intro z f j' z' _ c; rcases c with c | c; omega; rw [c.1]; exact layers_back J D h1 h2 fin h _ z f z' c.2
    | succ k ih =>
      intro z f j' z' hz c
      rcases c with c | c
      · have a := h.2 _ _ (layers_back J D h1 h2 fin h _ z f 0 (by omega)) (.next_region _ (by omega))
        rw [show 0 + (k + 1) - 1 = 0 + k by omega] at a
        exact ih _ a j' z' hz (by omega)
      · rw [c.1]; exact layers_back J D h1 h2 fin h _ z f z' c.2
  have := go j z (by rw [Nat.zero_add]; exact f); rw [Nat.zero_add] at this; exact this
theorem laid_back (w n : Nat) (f : fin (lay w n)) : ∀ d, d ≤ n → fin (lay w d) := by
  induction n with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ n ih => intro d hd; by_cases c : d = n + 1; rw [c]; exact f; exact ih (h.2 _ _ (h.2 _ _ (h.2 _ _ f (.lays _ _)) (.looks _ _)) (.next_enter _ _ (by omega))) d (by omega)
theorem brought_back (j : Nat) (f : fin (brought j)) : ∀ d, d ≤ j → fin (brought d) := by
  induction j with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ j ih => intro d hd; by_cases c : d = j + 1; rw [c]; exact f; exact ih (h.2 _ _ (h.2 _ _ f (.brings _)) (.next_fill _ (by omega))) d (by omega)

/-- **input**: half j%2 is written again only when all three runs of region j-2 have been read by the unit -/
theorem input_not_too_early (j n : Nat) (hj : 2 ≤ j) (hn : n < (j - 1) * 3) (f : fin (refill j)) : fin (first n) :=
  firsts_back J D h1 h2 fin h _ (h.2 _ _ f (.xempty _ hj)) n (by omega)
theorem input_there (n : Nat) (f : fin (start n)) : fin (brought (n / 3)) :=
  h.2 _ _ (starts_back J D h1 h2 fin h n f (n / 3 * 3) (by omega)) (.xfull _)
/-- **the first convolution's answers** in the unit's memory: the next run's come only when every bending warp has read this run's -/
theorem firsts_not_too_early (w n : Nat) (hw : w < 8) (hn : 1 ≤ n) (f : fin (start n)) : fin (look w (n - 1)) := h.2 _ _ f (.yfree w n hw hn)
theorem firsts_there (w n : Nat) (f : fin (enter w n)) : fin (first n) := h.2 _ _ f (.yready w n)
/-- **the bent numbers**: half n%2 is written again only when the unit is done with every layer of run n-2 that lay there -/
theorem bent_not_too_early (w j g z : Nat) (hg : g < 3) (hz : z < D) (e : z / 6 = g) (f : fin (enter w (3 * j + g + 2))) : fin (through j z) := h.2 _ _ f (.aempty w j g z hg hz e)
theorem bent_there (w n : Nat) (hw : w < 8) (f : fin (second n)) : fin (lay w n) := h.2 _ _ f (.afull w n hw)
/-- **the second convolution's answers**: before the first number for layers of range g of region j is written, all reading warps have read these layers of region j-1 -/
theorem answers_not_too_early (v j z : Nat) (hv : v < 8) (hj : 1 ≤ j) (hz : z < D) (f : fin (second (3 * j + range z))) (p : z % 2 = v / 4) : fin (see v (j - 1) z) ∧ fin (took v (j - 1) (range z)) := by
  have g : range z < 3 := by unfold range; omega
  have a := h.2 _ _ f (.freed v j _ hv g hj)
  exact ⟨h.2 _ _ a (.takes v (j - 1) _ z hz p rfl), a⟩
/-- a layer is read only when every input layer that adds to it is through -/
theorem answers_there (v j z z' : Nat) (hz' : z' < D) (n : z' ≤ z + 1) (f : fin (see v j z)) : fin (through j z') :=
  layers_back J D h1 h2 fin h j _ (h.2 _ _ f (.done v j z)) z' (by unfold upto; omega)
/-- the unit's memory is given back only when everything has been read -/
theorem given_back_last (v z : Nat) (hv : v < 8) (hz : z < D) (p : z % 2 = v / 4) (f : fin leave) : fin (see v (J - 1) z) :=
  h.2 _ _ (h.2 _ _ f (.all_took v (range z) hv (by unfold range; omega))) (.takes v _ _ z hz p rfl)
/-! every wait of `two` looks at a parity only. `here`: what the same thread did just before; `not_yet`: it is still waiting -/
/-- the loading warp before region j: `xempty[j&1]`, phase (j>>1)-1 -/
theorem bell_xempty (j m : Nat) (hj : 2 ≤ j) (hm : j / 2 - 1 < m) (here : fin (brought (j - 1))) (not_yet : ¬ fin (refill j)) :
    phases 1 (fun _ => tally (fun i => fin (first ((2 * i + j % 2) * 3 + 2))) m) % 2 ≠ (j / 2 - 1) % 2 ↔ fin (first ((j - 2) * 3 + 2)) := by
  have r := (work J D h1 h2).bell1 fin h (refill j) (j / 2 - 1) m hm (fun i => first ((2 * i + j % 2) * 3 + 2)) not_yet
    (fun i f => firsts_back J D h1 h2 fin h _ f _ (by omega))
    (by
      by_cases c : j < 4
      · exact Or.inl (by omega)
      · right
        have a := h.2 _ _ (h.2 _ _ (brought_back J D h1 h2 fin h _ here (j - 2) (by omega)) (.brings _)) (.xempty _ (by omega))
        rw [show 2 * (j / 2 - 1 - 1) + j % 2 = j - 2 - 2 by omega]; exact a)
    (fun f => by
      rw [show 2 * (j / 2 - 1 + 1) + j % 2 = j by omega] at f
      have a := starts_back J D h1 h2 fin h _ (h.2 _ _ f (.first_done _)) (j * 3) (by omega)
      exact h.2 _ _ (h.2 _ _ a (.xfull _)) (.brings _))
  rw [show 2 * (j / 2 - 1) + j % 2 = j - 2 by omega] at r; exact r
/-- the starter before the first run of region j: `xfull[j&1]`, phase j>>1 -/
theorem bell_xfull (j m : Nat) (hm : j / 2 < m) (here : j = 0 ∨ fin (start (j * 3 - 1))) (not_yet : ¬ fin (start (j * 3))) :
    phases 1 (fun _ => tally (fun i => fin (brought (2 * i + j % 2))) m) % 2 ≠ j / 2 % 2 ↔ fin (brought j) := by
  have r := (work J D h1 h2).bell1 fin h (start (j * 3)) (j / 2) m hm (fun i => brought (2 * i + j % 2)) not_yet
    (fun i f => brought_back J D h1 h2 fin h _ f _ (by omega))
    (by
      by_cases c : j < 2
      · exact Or.inl (by omega)
      · right
        rcases here with x | x
        · omega
        · have a := h.2 _ _ (starts_back J D h1 h2 fin h _ x ((j - 2) * 3) (by omega)) (.xfull _)
          rw [show 2 * (j / 2 - 1) + j % 2 = j - 2 by omega]; exact a)
    (fun f => by
      rw [show 2 * (j / 2 + 1) + j % 2 = j + 2 by omega] at f
      have a := h.2 _ _ (h.2 _ _ f (.brings _)) (.xempty _ (by omega))
      exact starts_back J D h1 h2 fin h _ (h.2 _ _ a (.first_done _)) (j * 3) (by omega))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
/-- a bending warp before run n: `yready`, phase n -/
theorem bell_yready (w n m : Nat) (hw : w < 8) (hm : n < m) (here : n = 0 ∨ fin (lay w (n - 1))) (not_yet : ¬ fin (enter w n)) :
    phases 1 (fun _ => tally (fun i => fin (first i)) m) % 2 ≠ n % 2 ↔ fin (first n) :=
  (work J D h1 h2).bell1 fin h (enter w n) n m hm (fun i => first i) not_yet
    (fun i f => firsts_back J D h1 h2 fin h _ f _ (by omega))
    (by rcases here with x | x; exact Or.inl x; exact Or.inr (h.2 _ _ (h.2 _ _ (h.2 _ _ x (.lays _ _)) (.looks _ _)) (.yready _ _)))
    (fun f => h.2 _ _ (h.2 _ _ (h.2 _ _ f (.first_done _)) (.yfree w _ hw (by omega))) (.looks _ _))
/-- the starter before run n: `yfree`, phase n-1, 8 members -/
theorem bell_yfree (n m : Nat) (hn : 1 ≤ n) (hm : n - 1 < m) (here : fin (start (n - 1))) (not_yet : ¬ fin (start n)) :
    phases 8 (fun w => tally (fun i => fin (look w i)) m) % 2 ≠ (n - 1) % 2 ↔ ∀ w, w < 8 → fin (look w (n - 1)) :=
  (work J D h1 h2).bell fin h (start n) 8 (n - 1) m (by decide) hm (fun w i => look w i) not_yet
    (fun w _ i f => by
      have a := h.2 _ _ (h.2 _ _ f (.looks _ _)) (.next_enter _ _ (by omega))
      exact h.2 _ _ a (.lays _ _))
    (fun w hw => by
      by_cases c : n - 1 = 0
      · exact Or.inl c
      · exact Or.inr (h.2 _ _ here (.yfree w _ hw (by omega))))
    (fun w _ f => by
      rw [show n - 1 + 1 = n by omega] at f
      exact h.2 _ _ (h.2 _ _ (h.2 _ _ f (.looks _ _)) (.yready _ _)) (.first_done _))
/-- the last layer of run n, and that it is through: the moment `aempty[n&1]` rings -/
def last (D n : Nat) : Nat := min (n % 3 * 6 + 5) (D - 1)
theorem last_back (n : Nat) (f : fin (through (n / 3) (last D n))) : ∀ d, d ≤ n → fin (through (d / 3) (last D d)) := fun d hd =>
  through_back J D h1 h2 fin h _ _ f _ _ (by unfold last; omega) (by unfold last; omega)
theorem last_needs (n : Nat) (f : fin (through (n / 3) (last D n))) : fin (second n) := by
  have a := h.2 _ _ f (.second_done _ _); unfold last at a
  rw [show 3 * (n / 3) + min (n % 3 * 6 + 5) (D - 1) / 6 = n by omega] at a; exact a
theorem enter_needs (w n : Nat) (hn : 2 ≤ n) (f : fin (enter w n)) : fin (through ((n - 2) / 3) (last D (n - 2))) := by
  have a : fin (enter w (3 * ((n - 2) / 3) + (n - 2) % 3 + 2)) := by rw [show 3 * ((n - 2) / 3) + (n - 2) % 3 + 2 = n by omega]; exact f
  exact h.2 _ _ a (.aempty w _ _ _ (by omega) (by unfold last; omega) (by unfold last; omega))
/-- a bending warp before run n: `aempty[n&1]`, phase (n>>1)-1 -/
theorem bell_aempty (w n m : Nat) (hw : w < 8) (hn : 2 ≤ n) (hm : n / 2 - 1 < m) (here : fin (lay w (n - 1))) (not_yet : ¬ fin (enter w n)) :
    phases 1 (fun _ => tally (fun i => fin (through ((2 * i + n % 2) / 3) (last D (2 * i + n % 2)))) m) % 2 ≠ (n / 2 - 1) % 2 ↔ fin (through ((n - 2) / 3) (last D (n - 2))) := by
  have r := (work J D h1 h2).bell1 fin h (enter w n) (n / 2 - 1) m hm (fun i => through ((2 * i + n % 2) / 3) (last D (2 * i + n % 2))) not_yet
    (fun i f => last_back J D h1 h2 fin h _ f _ (by omega))
    (by
      by_cases c : n < 4
      · exact Or.inl (by omega)
      · right
        have a := enter_needs J D h1 h2 fin h w (n - 2) (by omega) (h.2 _ _ (h.2 _ _ (laid_back J D h1 h2 fin h w _ here (n - 2) (by omega)) (.lays _ _)) (.looks _ _))
        rw [show 2 * (n / 2 - 1 - 1) + n % 2 = n - 2 - 2 by omega]; exact a)
    (fun f => by
      rw [show 2 * (n / 2 - 1 + 1) + n % 2 = n by omega] at f
      exact h.2 _ _ (h.2 _ _ (h.2 _ _ (last_needs J D h1 h2 fin h _ f) (.afull w _ hw)) (.lays _ _)) (.looks _ _))
  rw [show 2 * (n / 2 - 1) + n % 2 = n - 2 by omega] at r; exact r
/-- the starter before the second convolution of run n: `afull[n&1]`, phase n>>1, 8 members -/
theorem bell_afull (n m : Nat) (hm : n / 2 < m) (here : n = 0 ∨ fin (second (n - 1))) (not_yet : ¬ fin (second n)) :
    phases 8 (fun w => tally (fun i => fin (lay w (2 * i + n % 2))) m) % 2 ≠ n / 2 % 2 ↔ ∀ w, w < 8 → fin (lay w n) := by
  have r := (work J D h1 h2).bell fin h (second n) 8 (n / 2) m (by decide) hm (fun w i => lay w (2 * i + n % 2)) not_yet
    (fun w _ i f => laid_back J D h1 h2 fin h w _ f _ (by omega))
    (fun w hw => by
      by_cases c : n < 2
      · exact Or.inl (by omega)
      · right
        rcases here with x | x
        · omega
        · have a := h.2 _ _ (seconds_back J D h1 h2 fin h _ x (n - 2) (by omega)) (.afull w _ hw)
          rw [show 2 * (n / 2 - 1) + n % 2 = n - 2 by omega]; exact a)
    (fun w _ f => by
      rw [show 2 * (n / 2 + 1) + n % 2 = n + 2 by omega] at f
      have a := enter_needs J D h1 h2 fin h w (n + 2) (by omega) (h.2 _ _ (h.2 _ _ f (.lays _ _)) (.looks _ _))
      exact last_needs J D h1 h2 fin h _ a)
  rw [show 2 * (n / 2) + n % 2 = n by omega] at r; exact r
/-- a reading warp before layer z of region j: `done[z]`, phase j -/
theorem bell_done (v j z m : Nat) (hv : v < 8) (hz : z < D) (p : z % 2 = v / 4) (hm : j < m) (here : j = 0 ∨ fin (took v (j - 1) 2)) (not_yet : ¬ fin (see v j z)) :
    phases 1 (fun _ => tally (fun i => fin (through i (upto D z))) m) % 2 ≠ j % 2 ↔ fin (through j (upto D z)) :=
  (work J D h1 h2).bell1 fin h (see v j z) j m hm (fun i => through i (upto D z)) not_yet
    (fun i f => through_back J D h1 h2 fin h _ _ f _ _ (by unfold upto; omega) (Or.inl (by omega)))
    (by
      rcases here with x | x
      · exact Or.inl x
      · right
        have a := h.2 _ _ (h.2 _ _ x (.takes v (j - 1) 2 (D - 2 + (D - 2 + v / 4) % 2) (by omega) (by omega) (by unfold range; omega))) (.done _ _ _)
        exact layers_back J D h1 h2 fin h _ _ a _ (by unfold upto; omega))
    (fun f => by
      have a := seconds_back J D h1 h2 fin h _ (h.2 _ _ f (.second_done _ _)) (3 * (j + 1) + range z) (by unfold upto range; omega)
      have b := h.2 _ _ a (.freed v (j + 1) (range z) hv (by unfold range; omega) (by omega))
      rw [show j + 1 - 1 = j by omega] at b
      exact h.2 _ _ b (.takes v j _ z hz p rfl))
/-- the starter before the second convolution of run g of region j: `freed[g]`, phase j-1, 8 members -/
theorem bell_freed (j g m : Nat) (hj : 1 ≤ j) (hg : g < 3) (hm : j - 1 < m) (here : fin (second (3 * j + g - 1))) (not_yet : ¬ fin (second (3 * j + g))) :
    phases 8 (fun v => tally (fun i => fin (took v i g)) m) % 2 ≠ (j - 1) % 2 ↔ ∀ v, v < 8 → fin (took v (j - 1) g) :=
  have down1 : ∀ v i, v < 8 → fin (took v i g) → fin (second (3 * i + g)) := fun v i hv f => by
    obtain ⟨z, hz, p, e⟩ := both_sets D v g h1 hv hg
    have a := h.2 _ _ (h.2 _ _ (h.2 _ _ f (.takes v i g z hz p e)) (.done _ _ _)) (.second_done _ _)
    exact seconds_back J D h1 h2 fin h _ a _ (by unfold upto; unfold range at e; omega)
  (work J D h1 h2).bell fin h (second (3 * j + g)) 8 (j - 1) m (by decide) hm (fun v i => took v i g) not_yet
    (fun v hv i f => by
      have a := h.2 _ _ (down1 v (i + 1) hv f) (.freed v (i + 1) g hv hg (by omega))
      rw [show i + 1 - 1 = i by omega] at a; exact a)
    (fun v hv => by
      by_cases c : j - 1 = 0
      · exact Or.inl c
      · right
        exact h.2 _ _ (seconds_back J D h1 h2 fin h _ here (3 * (j - 1) + g) (by omega)) (.freed v (j - 1) g hv hg (by omega)))
    (fun v hv f => by rw [show j - 1 + 1 = j by omega] at f; exact down1 v j hv f)
end Start
end Second

/-! ## 6. The hand-over in start.cu, `alone` -/
namespace Second
namespace Alone
/-! ### start.cu, `alone` (only the averages of the first convolution): two loading warps, the starter, three sets of 4 reading warps. J regions of 8 runs (4 tiles x 2 halves of the layers); run n is read by set n%3 -/
inductive Act
  | refill (w j : Nat)    -- loading warp w has passed its wait for region j and begins to write half j%2 of the input
  | brought (w j : Nat) -- it is there: full[j%2]
  | start (n : Nat)
  | through (n : Nat)   -- the unit is done with run n: ready[n%3]; after a region's last run empty[j%2]
  | see (v n : Nat)     -- warp v of set n%3 has passed its wait for run n
  | took (v n : Nat)    -- it has read the answers: freed[n%3]
  | leave
open Act
def todo (J : Nat) : Act → Prop
  | refill w j | brought w j => w < 2 ∧ j < J
  | start n | through n => n < J * 8
  | see v n | took v n => v < 4 ∧ n < J * 8
  | leave => 0 < J
inductive Needs (J : Nat) : Act → Act → Prop
  | next_fill (w j) : 1 ≤ j → Needs J (refill w j) (brought w (j - 1))
  | empty (w j) : 2 ≤ j → Needs J (refill w j) (through ((j - 2) * 8 + 7))      -- if(j>=2) bar_wait(empty+(j&1),((j>>1)-1)&1)
  | brings (w j) : Needs J (brought w j) (refill w j)
  | next_start (n) : 1 ≤ n → Needs J (start n) (start (n - 1))
  | full (w j) : w < 2 → Needs J (start (j * 8)) (brought w j)                -- if(n%8==0) bar_wait(full+(j&1),(j>>1)&1)
  | freed (v n) : v < 4 → 3 ≤ n → Needs J (start n) (took v (n - 3))          -- if(n>=SETS) bar_wait(freed+n%SETS,(n/SETS-1)&1)
  | started (n) : Needs J (through n) (start n)
  | in_order (n) : 1 ≤ n → Needs J (through n) (through (n - 1))
  | next_see (v n) : 3 ≤ n → Needs J (see v n) (took v (n - 3))
  | ready (v n) : Needs J (see v n) (through n)                               -- bar_wait(ready+set,(n/SETS)&1)
  | takes (v n) : Needs J (took v n) (see v n)
  | last_start : Needs J leave (start (J * 8 - 1))
  | all_took (v n) : v < 4 → n < J * 8 → J * 8 ≤ n + 3 → Needs J leave (took v n)
def rank (J : Nat) : Act → Nat
  | refill _ j => 80 * j + 20
  | brought _ j => 80 * j + 21
  | start n => 10 * n + 25
  | through n => 10 * n + 26
  | see _ n => 10 * n + 27
  | took _ n => 10 * n + 28
  | leave => 80 * J + 30
theorem down (J : Nat) (a b : Act) (t : todo J a) (h : Needs J a b) : todo J b ∧ rank J b < rank J a := by
  cases h <;> simp only [todo, rank] at * <;> omega
def work (J : Nat) : Work Act := ⟨todo J, Needs J, rank J, down J⟩
/-- **`alone` never gets stuck** -/
theorem never_stuck (J : Nat) (fin : Act → Prop) (h : ∃ a, todo J a ∧ ¬ fin a) : ∃ a, todo J a ∧ ¬ fin a ∧ ∀ b, Needs J a b → fin b := (work J).never_stuck fin h
variable (J : Nat) (fin : Act → Prop) (h : (work J).Possible fin)
include h
theorem through_back (n : Nat) (f : fin (through n)) : ∀ d, d ≤ n → fin (through d) := by
  induction n with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ n ih => intro d hd; by_cases c : d = n + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.in_order _ (by omega))) d (by omega)
theorem starts_back (n : Nat) (f : fin (start n)) : ∀ d, d ≤ n → fin (start d) := by
  induction n with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ n ih => intro d hd; by_cases c : d = n + 1; rw [c]; exact f; exact ih (h.2 _ _ f (.next_start _ (by omega))) d (by omega)
theorem brought_back (w j : Nat) (f : fin (brought w j)) : ∀ d, d ≤ j → fin (brought w d) := by
  induction j with
  | zero => intro d hd; rw [show d = 0 by omega]; exact f
  | succ j ih => intro d hd; by_cases c : d = j + 1; rw [c]; exact f; exact ih (h.2 _ _ (h.2 _ _ f (.brings _ _)) (.next_fill _ _ (by omega))) d (by omega)
/-- a half of the input is written again only when all 8 runs of the region in it are through; a run starts only when its input is there -/
theorem input_not_too_early (w j n : Nat) (hj : 2 ≤ j) (hn : n < (j - 1) * 8) (f : fin (refill w j)) : fin (through n) := through_back J fin h _ (h.2 _ _ f (.empty w _ hj)) n (by omega)
theorem input_there (w n : Nat) (hw : w < 2) (f : fin (start n)) : fin (brought w (n / 8)) := h.2 _ _ (starts_back J fin h n f (n / 8 * 8) (by omega)) (.full w _ hw)
/-- a set's part of the unit's memory gets the next answers only when all its warps have read the ones before; answers are read only when they are complete -/
theorem answers_not_too_early (v n : Nat) (hv : v < 4) (hn : 3 ≤ n) (f : fin (start n)) : fin (took v (n - 3)) := h.2 _ _ f (.freed v n hv hn)
theorem answers_there (v n : Nat) (f : fin (see v n)) : fin (through n) := h.2 _ _ f (.ready v n)
theorem bell_empty (w j m : Nat) (hw : w < 2) (hj : 2 ≤ j) (hm : j / 2 - 1 < m) (here : fin (brought w (j - 1))) (not_yet : ¬ fin (refill w j)) :
    phases 1 (fun _ => tally (fun i => fin (through ((2 * i + j % 2) * 8 + 7))) m) % 2 ≠ (j / 2 - 1) % 2 ↔ fin (through ((j - 2) * 8 + 7)) := by
  have r := (work J).bell1 fin h (refill w j) (j / 2 - 1) m hm (fun i => through ((2 * i + j % 2) * 8 + 7)) not_yet
    (fun i f => through_back J fin h _ f _ (by omega))
    (by
      by_cases c : j < 4
      · exact Or.inl (by omega)
      · right
        have a := h.2 _ _ (h.2 _ _ (brought_back J fin h w _ here (j - 2) (by omega)) (.brings _ _)) (.empty _ _ (by omega))
        rw [show 2 * (j / 2 - 1 - 1) + j % 2 = j - 2 - 2 by omega]; exact a)
    (fun f => by
      rw [show 2 * (j / 2 - 1 + 1) + j % 2 = j by omega] at f
      exact h.2 _ _ (h.2 _ _ (starts_back J fin h _ (h.2 _ _ f (.started _)) (j * 8) (by omega)) (.full w _ hw)) (.brings _ _))
  rw [show 2 * (j / 2 - 1) + j % 2 = j - 2 by omega] at r; exact r
theorem bell_full (j m : Nat) (hm : j / 2 < m) (here : j = 0 ∨ fin (start (j * 8 - 1))) (not_yet : ¬ fin (start (j * 8))) :
    phases 2 (fun w => tally (fun i => fin (brought w (2 * i + j % 2))) m) % 2 ≠ j / 2 % 2 ↔ ∀ w, w < 2 → fin (brought w j) := by
  have r := (work J).bell fin h (start (j * 8)) 2 (j / 2) m (by decide) hm (fun w i => brought w (2 * i + j % 2)) not_yet
    (fun w _ i f => brought_back J fin h w _ f _ (by omega))
    (fun w hw => by
      by_cases c : j < 2
      · exact Or.inl (by omega)
      · right
        rcases here with x | x
        · omega
        · have a := h.2 _ _ (starts_back J fin h _ x ((j - 2) * 8) (by omega)) (.full w _ hw)
          rw [show 2 * (j / 2 - 1) + j % 2 = j - 2 by omega]; exact a)
    (fun w _ f => by
      rw [show 2 * (j / 2 + 1) + j % 2 = j + 2 by omega] at f
      have a := h.2 _ _ (h.2 _ _ f (.brings _ _)) (.empty _ _ (by omega))
      exact h.2 _ _ (through_back J fin h _ a (j * 8) (by omega)) (.started _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
theorem bell_ready (v n m : Nat) (hv : v < 4) (hm : n / 3 < m) (here : n < 3 ∨ fin (took v (n - 3))) (not_yet : ¬ fin (see v n)) :
    phases 1 (fun _ => tally (fun i => fin (through (3 * i + n % 3))) m) % 2 ≠ n / 3 % 2 ↔ fin (through n) := by
  have r := (work J).bell1 fin h (see v n) (n / 3) m hm (fun i => through (3 * i + n % 3)) not_yet
    (fun i f => through_back J fin h _ f _ (by omega))
    (by
      rcases here with x | x
      · exact Or.inl (by omega)
      · by_cases c : n < 3
        · exact Or.inl (by omega)
        · right; rw [show 3 * (n / 3 - 1) + n % 3 = n - 3 by omega]; exact h.2 _ _ (h.2 _ _ x (.takes _ _)) (.ready _ _))
    (fun f => by
      rw [show 3 * (n / 3 + 1) + n % 3 = n + 3 by omega] at f
      have a := h.2 _ _ (h.2 _ _ f (.started _)) (.freed v _ hv (by omega))
      rw [show n + 3 - 3 = n by omega] at a; exact h.2 _ _ a (.takes _ _))
  rw [show 3 * (n / 3) + n % 3 = n by omega] at r; exact r
theorem bell_freed (n m : Nat) (hn : 3 ≤ n) (hm : n / 3 - 1 < m) (here : fin (start (n - 1))) (not_yet : ¬ fin (start n)) :
    phases 4 (fun v => tally (fun i => fin (took v (3 * i + n % 3))) m) % 2 ≠ (n / 3 - 1) % 2 ↔ ∀ v, v < 4 → fin (took v (n - 3)) := by
  have r := (work J).bell fin h (start n) 4 (n / 3 - 1) m (by decide) hm (fun v i => took v (3 * i + n % 3)) not_yet
    (fun v _ i f => by
      have a := h.2 _ _ (h.2 _ _ f (.takes _ _)) (.next_see _ _ (by omega))
      rw [show 3 * (i + 1) + n % 3 - 3 = 3 * i + n % 3 by omega] at a; exact a)
    (fun v hv => by
      by_cases c : n < 6
      · exact Or.inl (by omega)
      · right
        have a := h.2 _ _ (starts_back J fin h _ here (n - 3) (by omega)) (.freed v _ hv (by omega))
        rw [show 3 * (n / 3 - 1 - 1) + n % 3 = n - 3 - 3 by omega]; exact a)
    (fun v _ f => by
      rw [show 3 * (n / 3 - 1 + 1) + n % 3 = n by omega] at f
      exact h.2 _ _ (h.2 _ _ (h.2 _ _ f (.takes _ _)) (.ready _ _)) (.started _))
  rw [show 3 * (n / 3 - 1) + n % 3 = n - 3 by omega] at r; exact r
end Alone
end Second

/-! ## 7. Steps that change places, the bend, the distance to today's maps, roundings -/
namespace Second
open Lean.Grind
section
variable {K : Type} [CommRing K]
theorem sum_times (n : Nat) (c : K) (f : Nat → K) : sum n (fun i => f i * c) = sum n f * c := by
  induction n with
  | zero => show (0 : K) = 0 * c; grind
  | succ n ih => show sum n (fun i => f i * c) + f n * c = (sum n f + f n) * c; rw [ih]; grind
/-! ### steps that may change places or be left out in exact arithmetic -/
/-- **a convolution's shift cancels** in an average per channel: with N places, N times the distance from the mean ... -/
theorem shift_cancels (n : Nat) (x : Nat → K) (b : K) (i : Nat) :
    sum n (fun _ => 1) * (x i + b) - sum n (fun j => x j + b) = sum n (fun _ => 1) * x i - sum n x := by
  have h : sum n (fun j => x j + b) = sum n x + sum n (fun _ => 1) * b := by
    rw [sum_add, ← sum_times]; congr 1; exact sum_congr n (fun i _ => by grind)
  rw [h]; grind
/-- ... and the spread are the same with it and without it -/
theorem shift_spread (n : Nat) (x : Nat → K) (b : K) :
    sum n (fun _ => 1) * sum n (fun j => (x j + b) * (x j + b)) - sum n (fun j => x j + b) * sum n (fun j => x j + b)
      = sum n (fun _ => 1) * sum n (fun j => x j * x j) - sum n x * sum n x := by
  have h : sum n (fun j => x j + b) = sum n x + sum n (fun _ => 1) * b := by
    rw [sum_add, ← sum_times]; congr 1; exact sum_congr n (fun i _ => by grind)
  have q : sum n (fun j => (x j + b) * (x j + b)) = sum n (fun j => x j * x j) + (sum n x * (2 * b) + sum n (fun _ => 1) * (b * b)) := by
    rw [← sum_times, ← sum_times, ← sum_add, ← sum_add]; exact sum_congr n (fun i _ => by grind)
  rw [h, q]; grind
/-- **the shortcut past two convolutions**: the mean of 2 x 2 places, then a 1x1 convolution, is one 2 x 2 convolution whose four weights are a quarter of it (q = 1/4) -/
theorem mean_then_1x1 (C : Nat) (q : K) (w : Nat → K) (x : Nat → Nat → K) :
    sum C (fun c => sum 4 (fun d => x c d) * q * w c) = sum 4 (fun d => sum C (fun c => x c d * (w c * q))) := by
  rw [sum_swap]; exact sum_congr C (fun c _ => by rw [show (sum 4 fun d => x c d) * q * w c = (sum 4 fun d => x c d) * (w c * q) by grind, ← sum_times])
/-- **enlarging and the 1x1 convolution behind it change places**: an enlarged place is a weighted sum (e) of places p, the same for every channel; the A channels that come from below may go through their part of the 1x1 first. The other B channels are taken as they are -/
theorem larger_after_1x1 (A B N : Nat) (e : Nat → K) (y : Nat → Nat → K) (k w : Nat → K) :
    sum (A + B) (fun c => (if c < A then sum N (fun p => e p * y c p) else k (c - A)) * w c)
      = sum N (fun p => e p * sum A (fun c => y c p * w c)) + sum B (fun c => k c * w (A + c)) := by
  rw [sum_split]; congr 1
  · rw [show sum N (fun p => e p * sum A (fun c => y c p * w c)) = sum N (fun p => sum A (fun c => e p * y c p * w c)) from sum_congr N (fun p _ => by
      rw [show e p * sum A (fun c => y c p * w c) = sum A (fun c => y c p * w c) * e p by grind, ← sum_times]; exact sum_congr A (fun c _ => by grind)), sum_swap]
    exact sum_congr A (fun c hc => by rw [ite_eq_left hc, ← sum_times])
  · exact sum_congr B (fun c _ => by rw [ite_eq_right (by omega), show A + c - A = c by omega])
/-- **worked out again = stored**: an answer of the first convolution doesn't depend on which run of layers it was worked out in, on the box, or on what was in the unit's memory before. (first, n, R, k, r, box): one run; (first', ...): another one that meets the same layer, channel and place -/
theorem again_same (D : Nat) (x : Nat → Int → Int → K) (w : Nat → Nat → Nat → K) (o : Nat) (ho : o < 16)
    (R y0 x0 first n k c0 u r : Nat) (T : Nat → Nat → K) (R' y0' x0' first' n' k' c0' u' r' : Nat) (T' : Nat → Nat → K)
    (hu : u < n) (hk : k < 2) (hr : r < 128) (fits : first + n + 2 ≤ from8 first n + 16) (low : from8 first n ≤ first) (hR : first - from8 first n + n ≤ R) (hc : (k * 128 + r) / 24 < 10) (hy : (k * 128 + r) % 24 < 18)
    (hu' : u' < n') (hk' : k' < 2) (hr' : r' < 128) (fits' : first' + n' + 2 ≤ from8 first' n' + 16) (low' : from8 first' n' ≤ first') (hR' : first' - from8 first' n' + n' ≤ R') (hc' : (k' * 128 + r') / 24 < 10) (hy' : (k' * 128 + r') % 24 < 18)
    (layer : first + u = first' + u') (line : y0 + (k * 128 + r) % 24 = y0' + (k' * 128 + r') % 24) (place : x0 + (k * 128 + r) / 24 = x0' + (k' * 128 + r') / 24) :
    run1 D R y0 x0 first n k c0 x w T r (c0 + u * 16 + o) = run1 D R' y0' x0' first' n' k' c0' x w T' r' (c0' + u' * 16 + o) := by
  rw [run1_is_convolution D R y0 x0 first n k c0 x w T u o r hu ho hk hr fits low hR hc hy, run1_is_convolution D R' y0' x0' first' n' k' c0' x w T' u' o r' hu' ho hk' hr' fits' low' hR' hc' hy']
  rw [layer, show (y0 : Int) + ((k * 128 + r) % 24 : Nat) = (y0' : Int) + ((k' * 128 + r') % 24 : Nat) by omega, show (x0 : Int) + ((k * 128 + r) / 24 : Nat) = (x0' : Int) + ((k' * 128 + r') / 24 : Nat) by omega]
end

/-! ### the bend -/
/-- **LeakyReLU is a maximum**: for every slope p/q up to 1, max(y, y*p/q), written without the division -/
theorem leaky (y p q : Int) (h' : p ≤ q) : max (y * q) (y * p) = if 0 ≤ y then y * q else y * p := by
  by_cases c : 0 ≤ y
  · rw [ite_eq_left c]; have := Int.mul_le_mul_of_nonneg_left h' c; omega
  · rw [ite_eq_right c]
    have := Int.mul_le_mul_of_nonneg_left h' (show 0 ≤ -y by omega)
    rw [Int.neg_mul, Int.neg_mul] at this; omega

/-! ### how far the new maps can lie from today's -/
/-- **|new - today| <= |new - exact| + |today - exact|**: whatever is measured against the exact answer bounds the difference between the two (numbers as whole multiples of a small unit) -/
theorem between (new today exact : Int) : (new - today).natAbs ≤ (new - exact).natAbs + (today - exact).natAbs := by omega
/-- the same added up over all places of a map (new, today, exact) -/
theorem between_all (l : List (Int × Int × Int)) :
    (l.map (fun p => (p.1 - p.2.1).natAbs)).sum ≤ (l.map (fun p => (p.1 - p.2.2).natAbs)).sum + (l.map (fun p => (p.2.1 - p.2.2).natAbs)).sum := by
  induction l with
  | nil => simp
  | cons a t ih => simp only [List.map_cons, List.sum_cons]; have := between a.1 a.2.1 a.2.2; omega

/-! ### how often a value is rounded to 16 bits on its way through a layer -/
inductive Step | convolve | average | bend | add_rest | put_down        -- put_down: the value is rounded to 16 bits
deriving DecidableEq
open Step
def exact (l : List Step) : List Step := l.filter (· ≠ put_down)
def rounds (l : List Step) : Nat := l.count put_down
/-- two convolutions of the planar nets with what goes past them (InstanceNorm and LeakyReLU in 16 bits): today; first writing (average, rest and bend in one go, `cn` in ten.py); second writing (`stage`: the same steps as a flow) -/
def planar_today : List Step := [convolve, put_down, average, put_down, bend, put_down, convolve, put_down, average, put_down, add_rest, put_down, bend, put_down]
def planar_first : List Step := [convolve, put_down, average, bend, put_down, convolve, put_down, average, add_rest, bend, put_down]
def planar_second : List Step := planar_first
/-- the first two convolutions of the planar net; second writing: start.cu, `two` -/
def begin_today : List Step := [convolve, put_down, average, put_down, bend, put_down, convolve, put_down, average, put_down, bend, put_down]
def begin_first : List Step := [convolve, put_down, average, bend, put_down, convolve, put_down, average, bend, put_down]
def begin_second : List Step := [convolve, average, bend, put_down, convolve, put_down, average, bend, put_down]
/-- a block of the deep net (GroupNorm and SiLU in 32 bits, then the convolution's 16-bit input): today; first writing (`res`: `gather` puts the sum down); second writing (`chain`: the rest is added before the answer is put down) -/
def deep_today : List Step := [average, bend, put_down, convolve, put_down, average, bend, put_down, convolve, put_down, add_rest, put_down]
def deep_first : List Step := deep_today
def deep_second : List Step := [average, bend, put_down, convolve, put_down, average, bend, put_down, convolve, add_rest, put_down]
/-- **the same work in the same order, with fewer roundings**: 7, 4, 4 for a planar block; 6, 4, 3 for the planar net's first two convolutions; 5, 5, 4 for a deep block -/
theorem roundings :
    (exact planar_today = exact planar_first ∧ exact planar_first = exact planar_second ∧ (rounds planar_today, rounds planar_first, rounds planar_second) = (7, 4, 4)) ∧
    (exact begin_today = exact begin_first ∧ exact begin_first = exact begin_second ∧ (rounds begin_today, rounds begin_first, rounds begin_second) = (6, 4, 3)) ∧
    (exact deep_today = exact deep_first ∧ exact deep_first = exact deep_second ∧ (rounds deep_today, rounds deep_first, rounds deep_second) = (5, 5, 4)) := by decide
end Second

/-! ## 8. Three wrong statements -/
namespace Second
/-! ### the planted mistakes (Wrong.lean) are mistakes: each has a counterexample -/
/-- turning lines and columns round in the start of a neighbour reads another place: tile 0, row 0, neighbour 1 -/
theorem planted_neighbour : ¬ ∀ k r q : Nat, k < 2 → r < 128 → q < 9 → (k * 128 + (q / 3 * 24 + q % 3) + (r / 8 * 8 + r % 8) = puts ((k * 128 + r) / 24 + q % 3) ((k * 128 + r) % 24 + q / 3)) :=
  fun h => absurd (h 0 0 1 (by decide) (by decide) (by decide)) (by decide)
/-- without the first carry 0xFFFFFFFF + 1 gives 0 -/
theorem planted_carry : ¬ ∀ a b c z : Nat, value96 ((a + z % 2^32) % 2^32) ((b + z / 2^32) % 2^32) ((c + 0 + (b + z / 2^32) / 2^32) % 2^32) = (value96 a b c + z) % 2^96 :=
  fun h => absurd (h (2^32 - 1) 0 0 1) (by decide)
/-- with 14 layers the reading warps of the even layers have none in the last range -/
theorem planted_layers : ¬ ∀ D v g : Nat, 14 ≤ D → v < 8 → g < 3 → ∃ z, z < D ∧ z % 2 = v / 4 ∧ Start.range z = g :=
  fun h => Start.fourteen_would_wait (h 14 0 2 (by decide) (by decide) (by decide))
end Second

#print axioms Second.sum_congr
#print axioms Second.sum_zero
#print axioms Second.sum_add
#print axioms Second.sum_mul
#print axioms Second.sum_swap
#print axioms Second.sum_split
#print axioms Second.sum_pairs
#print axioms Second.sum_one
#print axioms Second.sum_match
#print axioms Second.sum_turn
#print axioms Second.fill_is
#print axioms Second.digit
#print axioms Second.flat_is_deep
#print axioms Second.answer_is_there
#print axioms Second.padding_not_counted
#print axioms Second.laid_down
#print axioms Second.three_pictures
#print axioms Second.two_zeros
#print axioms Second.reads_neighbour
#print axioms Second.loaders_once
#print axioms Second.places_onto
#print axioms Second.places_once
#print axioms Second.cut_once
#print axioms Second.units_once
#print axioms Second.digit_next
#print axioms Second.up_to
#print axioms Second.next_is_spot
#print axioms Second.loop_view
#print axioms Second.loop_none
#print axioms Second.loop_only
#print axioms Second.loop_same
#print axioms Second.loop_add
#print axioms Second.one_instruction
#print axioms Second.loop_good
#print axioms Second.loop_true
#print axioms Second.nine
#print axioms Second.region1_is_convolution
#print axioms Second.covers
#print axioms Second.cell_unit
#print axioms Second.region3_is_convolution
#print axioms Second.pieces_of_8
#print axioms Second.run_of_layers
#print axioms Second.runs_fit
#print axioms Second.column_box
#print axioms Second.column_box_onto
#print axioms Second.rows_of_lanes
#print axioms Second.box_filled
#print axioms Second.unit_same
#print axioms Second.unit_split
#print axioms Second.loop_split
#print axioms Second.singles
#print axioms Second.start_layer
#print axioms Second.loop_first
#print axioms Second.loop_both
#print axioms Second.layer2_is
#print axioms Second.two_is_convolution
#print axioms Second.slots
#print axioms Second.slot_holds
#print axioms Second.slot_read
#print axioms Second.two_with_slots
#print axioms Second.columns_apart
#print axioms Second.run1_is_convolution
#print axioms Second.stem_box
#print axioms Second.strip_start
#print axioms Second.six_add
#print axioms Second.depth_is_convolution
#print axioms Second.flow_one_keeps
#print axioms Second.start_keeps
#print axioms Second.look0_keeps
#print axioms Second.order_not_promised
#print axioms Second.sum_single
#print axioms Second.first_of_all
#print axioms Second.window_is_convolution
#print axioms Second.window_table
#print axioms Second.unit_elsewhere
#print axioms Second.windows_keep
#print axioms Second.one_layer_at_a_time
#print axioms Second.add96_is
#print axioms Second.fold_round
#print axioms Second.add96_all
#print axioms Second.sum_at_most
#print axioms Second.never_round
#print axioms Second.two_totals
#print axioms Second.pieces96
#print axioms Second.four_rows
#print axioms Second.fewer_rows
#print axioms Second.square_or
#print axioms Second.each_look
#print axioms Second.look_every_two
#print axioms Second.pairs_look
#print axioms Second.quick_test
#print axioms Second.clipped_is_seen
#print axioms Second.marks
#print axioms Second.mark
#print axioms Second.small_enough
#print axioms Second.huge_halves
#print axioms Second.signs_off
#print axioms Second.top_bits
#print axioms Second.huge_is
#print axioms Second.near16_is
#print axioms Second.chunks_any_order
#print axioms Second.pour_is
#print axioms Second.pour_small
#print axioms Second.handed_in
#print axioms Second.same_total
#print axioms Second.chunk_fits
#print axioms Second.chunks_never_round
#print axioms Second.sum_against_squares
#print axioms Second.chunk_once
#print axioms Second.chunk_onto
#print axioms Second.Work.start
#print axioms Second.Work.step
#print axioms Second.Work.never_stuck
#print axioms Second.nsum_between
#print axioms Second.parity_is_enough
#print axioms Second.tally_is
#print axioms Second.bell
#print axioms Second.Work.bell
#print axioms Second.Work.bell1
#print axioms Second.Flow.down
#print axioms Second.Flow.never_stuck
#print axioms Second.Flow.runs_back
#print axioms Second.Flow.starts_back
#print axioms Second.Flow.loads_back
#print axioms Second.Flow.reads_back
#print axioms Second.Flow.asks_back
#print axioms Second.Flow.inputs_not_too_early
#print axioms Second.Flow.inputs_there
#print axioms Second.Flow.answers_not_too_early
#print axioms Second.Flow.answers_there
#print axioms Second.Flow.weights_not_too_early
#print axioms Second.Flow.weights_there
#print axioms Second.Flow.given_back_last
#print axioms Second.Flow.bell_empty
#print axioms Second.Flow.bell_full
#print axioms Second.Flow.region_mono
#print axioms Second.Flow.region_step
#print axioms Second.Flow.bell_done
#print axioms Second.Flow.bell_freed
#print axioms Second.Flow.bell_got
#print axioms Second.Flow.bell_used
#print axioms Second.Start.shapes
#print axioms Second.Start.both_sets
#print axioms Second.Start.fourteen_would_wait
#print axioms Second.Start.replaced
#print axioms Second.Start.down
#print axioms Second.Start.never_stuck
#print axioms Second.Start.need
#print axioms Second.Start.todo_of
#print axioms Second.Start.firsts_back
#print axioms Second.Start.starts_back
#print axioms Second.Start.seconds_back
#print axioms Second.Start.layers_back
#print axioms Second.Start.through_back
#print axioms Second.Start.laid_back
#print axioms Second.Start.brought_back
#print axioms Second.Start.input_not_too_early
#print axioms Second.Start.input_there
#print axioms Second.Start.firsts_not_too_early
#print axioms Second.Start.firsts_there
#print axioms Second.Start.bent_not_too_early
#print axioms Second.Start.bent_there
#print axioms Second.Start.answers_not_too_early
#print axioms Second.Start.answers_there
#print axioms Second.Start.given_back_last
#print axioms Second.Start.bell_xempty
#print axioms Second.Start.bell_xfull
#print axioms Second.Start.bell_yready
#print axioms Second.Start.bell_yfree
#print axioms Second.Start.last_back
#print axioms Second.Start.last_needs
#print axioms Second.Start.enter_needs
#print axioms Second.Start.bell_aempty
#print axioms Second.Start.bell_afull
#print axioms Second.Start.bell_done
#print axioms Second.Start.bell_freed
#print axioms Second.Alone.down
#print axioms Second.Alone.never_stuck
#print axioms Second.Alone.through_back
#print axioms Second.Alone.starts_back
#print axioms Second.Alone.brought_back
#print axioms Second.Alone.input_not_too_early
#print axioms Second.Alone.input_there
#print axioms Second.Alone.answers_not_too_early
#print axioms Second.Alone.answers_there
#print axioms Second.Alone.bell_empty
#print axioms Second.Alone.bell_full
#print axioms Second.Alone.bell_ready
#print axioms Second.Alone.bell_freed
#print axioms Second.sum_times
#print axioms Second.shift_cancels
#print axioms Second.shift_spread
#print axioms Second.mean_then_1x1
#print axioms Second.larger_after_1x1
#print axioms Second.again_same
#print axioms Second.leaky
#print axioms Second.between
#print axioms Second.between_all
#print axioms Second.roundings
#print axioms Second.planted_neighbour
#print axioms Second.planted_carry
#print axioms Second.planted_layers
