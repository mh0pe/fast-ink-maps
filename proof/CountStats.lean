/-!
The ink step needs, for every window of 8-bit values: the 1% and 99% points, the median after
clamping to them, and the median distance from that median. The first version sorted the window
(`sheets.py`, `infer`); the faster one only counts how often each value occurs (`fast.py`, `stats`).
Here `Sorted` numbers are what sorting gives and `atCount` is what the counting code computes.
No library is used beyond Lean's own.
-/
namespace CountStats

/-- how many values are at most `v`: the running total of the value counts -/
def le (l : List Nat) (v : Nat) : Nat := l.countP (· ≤ v)
/-- `(c <= i).sum()` over the 256 possible values -/
def atCount (l : List Nat) (i : Nat) : Nat := (List.range 256).countP (fun v => le l v ≤ i)
/-- the sorted window -/
def srt (l : List Nat) : List Nat := l.mergeSort (· ≤ ·)
/-- entry `i` of the sorted window -/
def kth (l : List Nat) (i : Nat) : Nat := (srt l).getD i 0

theorem srt_pairwise (l : List Nat) : (srt l).Pairwise (· ≤ ·) := by
  have h := List.pairwise_mergeSort (le := fun a b : Nat => decide (a ≤ b))
    (by intro a b c; simp; omega) (by intro a b; simp; omega) l
  simpa [srt] using h

theorem le_srt (l : List Nat) (v : Nat) : le (srt l) v = le l v :=
  (List.mergeSort_perm l _).countP_eq _

theorem srt_length (l : List Nat) : (srt l).length = l.length := List.length_mergeSort l

/-- in a sorted list, at most `i` values are `≤ v` exactly when `v` is below entry `i` -/
theorem sorted_le_iff : ∀ (s : List Nat) (_ : s.Pairwise (· ≤ ·)) (i v : Nat) (_ : i < s.length),
    (le s v ≤ i ↔ v < s.getD i 0)
  | [], _, i, v, h => by simp at h
  | a :: s, hp, i, v, h => by
    have ⟨ha, hs⟩ := List.pairwise_cons.1 hp
    by_cases hv : a ≤ v
    · have e : le (a :: s) v = le s v + 1 := by simp [le, List.countP_cons, hv]
      cases i with
      | zero => simp [e]; omega
      | succ i =>
        have := sorted_le_iff s hs i v (by simpa using h)
        rw [e]; simpa using this
    · have z : le s v = 0 := by
        simp only [le, List.countP_eq_zero]; intro x hx; have := ha x hx; simp; omega
      have e : le (a :: s) v = 0 := by simp [le, List.countP_cons, hv]; simpa [le] using z
      rw [e]
      cases i with
      | zero => simp; omega
      | succ i =>
        have hi : i < s.length := by simpa using h
        have := ha s[i] (List.getElem_mem hi)
        simp [List.getD, hi]; omega

theorem countP_lt_range (n k : Nat) (h : k ≤ n) : (List.range n).countP (fun v => decide (v < k)) = k := by
  induction n generalizing k with
  | zero => simp; omega
  | succ n ih =>
    rw [List.range_succ, List.countP_append]
    by_cases hk : k ≤ n
    · rw [ih k hk]; simp; omega
    · have : k = n + 1 := by omega
      subst this
      have : (List.range n).countP (fun v => decide (v < n + 1)) = (List.range n).countP (fun v => decide (v < n)) := by
        apply List.countP_congr; intro x hx; have := List.mem_range.1 hx; simp; omega
      rw [this, ih n (Nat.le_refl n)]; simp

/-- counting finds the same entry as sorting, for any list of 8-bit values -/
theorem atCount_eq_kth (l : List Nat) (hb : ∀ x ∈ l, x < 256) (i : Nat) (hi : i < l.length) :
    atCount l i = kth l i := by
  have hs : i < (srt l).length := by rw [srt_length]; exact hi
  have key : ∀ v, (le l v ≤ i ↔ v < kth l i) := by
    intro v; rw [← le_srt]; exact sorted_le_iff _ (srt_pairwise l) i v hs
  have hk : kth l i ≤ 256 := by
    have : (srt l)[i] ∈ l := (List.mergeSort_perm l _).mem_iff.1 (List.getElem_mem hs)
    have := hb _ this; simp [kth, List.getD, hs]; omega
  unfold atCount
  have e : (List.range 256).countP (fun v => decide (le l v ≤ i)) = (List.range 256).countP (fun v => decide (v < kth l i)) := by
    apply List.countP_congr; intro x _; simp [key x]
  rw [e]; exact countP_lt_range 256 _ hk

/-- clamping to `[lo, hi]` -/
def cl (lo hi x : Nat) : Nat := min (max x lo) hi

theorem srt_map_cl (l : List Nat) (lo hi : Nat) : srt (l.map (cl lo hi)) = (srt l).map (cl lo hi) := by
  have p : (srt (l.map (cl lo hi))).Perm ((srt l).map (cl lo hi)) :=
    (List.mergeSort_perm _ _).trans ((List.mergeSort_perm l _).symm.map _)
  refine p.eq_of_pairwise (le := (· ≤ ·)) (fun a b _ _ h1 h2 => Nat.le_antisymm h1 h2) (srt_pairwise _) ?_
  rw [List.pairwise_map]
  exact (srt_pairwise l).imp (by intro a b h; simp only [cl]; omega)

/-- the median of the clamped window is the clamped median: `at(m).clamp(lo, hi)` -/
theorem median_clamped (l : List Nat) (hb : ∀ x ∈ l, x < 256) (lo hi m : Nat) (hm : m < l.length) :
    cl lo hi (atCount l m) = kth (l.map (cl lo hi)) m := by
  have hs : m < (srt l).length := by rw [srt_length]; exact hm
  rw [atCount_eq_kth l hb m hm]; simp [kth, srt_map_cl, List.getD, hs]

/-- the code's `F`: running total of the clamped window, for any whole number `v` -/
def F (l : List Nat) (lo hi : Nat) (v : Int) : Nat :=
  if v ≥ hi then l.length else if v < lo then 0 else le l v.toNat

theorem F_eq (l : List Nat) (lo hi : Nat) (h : lo ≤ hi) (v : Int) :
    F l lo hi v = l.countP (fun x => decide ((cl lo hi x : Int) ≤ v)) := by
  unfold F
  split
  · symm; rw [List.countP_eq_length]; intro x _; generalize hy : cl lo hi x = y; simp only [cl] at hy; simp; omega
  · split
    · symm; rw [List.countP_eq_zero]; intro x _; generalize hy : cl lo hi x = y; simp only [cl] at hy; simp; omega
    · unfold le; apply List.countP_congr; intro x _; generalize hy : cl lo hi x = y; simp only [cl] at hy; simp; omega

/-- distance between two values -/
def dist (md x : Nat) : Nat := (x - md) + (md - x)

theorem countP_split (l : List Nat) (p q r : Nat → Bool) (h : ∀ x, p x = (q x || r x)) (d : ∀ x, ¬(q x = true ∧ r x = true)) :
    l.countP p = l.countP q + l.countP r := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.countP_cons, ih, h a]; have := d a
    cases hq : q a <;> cases hr : r a <;> simp_all <;> omega

/-- `F(md+d) - F(md-d-1)` counts the clamped values within `d` of `md` -/
theorem window_count (l : List Nat) (lo hi md d : Nat) (h : lo ≤ hi) :
    F l lo hi (md + d) - F l lo hi (md - d - 1) = le ((l.map (cl lo hi)).map (dist md)) d := by
  rw [F_eq l lo hi h, F_eq l lo hi h,
    countP_split l (fun x => decide ((cl lo hi x : Int) ≤ md + d)) (fun x => decide ((cl lo hi x : Int) ≤ md - d - 1))
      (fun x => decide (dist md (cl lo hi x) ≤ d))
      (by intro x; generalize cl lo hi x = y; rw [Bool.eq_iff_iff]; simp only [decide_eq_true_eq, Bool.or_eq_true]; unfold dist; omega)
      (by intro x; generalize cl lo hi x = y; simp only [decide_eq_true_eq]; unfold dist; omega)]
  simp [le, List.countP_map, Function.comp_def]

/-- the median distance found by counting is the one found by sorting the distances -/
theorem mad_eq (l : List Nat) (lo hi md m : Nat) (h : lo ≤ hi) (hh : hi < 256) (hmd : md < 256)
    (hm : m < l.length) :
    (List.range 256).countP (fun d : Nat => decide (F l lo hi (md + d) - F l lo hi (md - d - 1) ≤ m))
      = kth ((l.map (cl lo hi)).map (dist md)) m := by
  have hb' : ∀ x ∈ (l.map (cl lo hi)).map (dist md), x < 256 := by
    intro x hx; simp only [List.mem_map] at hx; obtain ⟨y, ⟨z, _, rfl⟩, rfl⟩ := hx; simp only [dist, cl]; omega
  rw [← atCount_eq_kth _ hb' m (by simpa using hm)]
  unfold atCount; apply List.countP_congr; intro d _; simp only [window_count l lo hi md d h]

/-- counts of the four 64-pixel blocks add up to the counts of the window they make -/
theorem blocks (a b c d : List Nat) (v : Nat) : le (a ++ b ++ c ++ d) v = le a v + le b v + le c v + le d v := by
  simp [le, List.countP_append, Nat.add_assoc]
end CountStats
