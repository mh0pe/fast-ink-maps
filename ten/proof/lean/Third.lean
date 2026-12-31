import Second
/-!
The start of the planar net as lane planar wrote it anew (`start.cu`, `start.py` of 15:25 UTC, in the program since 15:28). What it shares with the older writing is in `Second.lean`.
-/

/-! ## 9. Both convolutions, `two`: groups, windows, buffers, the hand-over -/
namespace Second
namespace Planar
/-! ### start.cu as lane planar has it (15:16 UTC): 17 layers, the second convolution in 17 groups a region. J regions; run m (0..5) of the first convolution gives layers 3m, 3m+1, 3m+2 -/
/-- `layer_of`: the input layer group g works on: 1 4 7 10 13 16, then 2 5 8 11 14, then 0 3 6 9 12 15 -/
def layer (g : Nat) : Nat := if g < 6 then 3 * g + 1 else if g < 11 then 3 * (g - 6) + 2 else 3 * (g - 11)
/-- every layer has one group -/
theorem layers_once : (∀ g, g < 17 → layer g < 17) ∧ ∀ z, z < 17 → ((List.range 17).filter (fun g => layer g = z)).length = 1 := by decide
/-- first answer layer and number of answer layers of a group's window -/
def start0 (g : Nat) : Nat := max (layer g - 1) 0
def wide (g : Nat) : Nat := if layer g % 16 = 0 then 2 else 3
/-- the window is exactly the answers that need the group's layer -/
theorem window_right (g e : Nat) (hg : g < 17) (he : e < 17) : (start0 g ≤ e ∧ e < start0 g + wide g) ↔ (layer g ≤ e + 1 ∧ e ≤ layer g + 1) := by
  unfold start0 wide layer; split <;> (try split) <;> (try split) <;> omega
/-- the first six groups cover every answer layer once and share no column: so they may replace, in any order -/
theorem first_class : (∀ g, g < 6 → ∀ g', g' < 6 → g ≠ g' → start0 g + wide g ≤ start0 g' ∨ start0 g' + wide g' ≤ start0 g) ∧ ∀ e, e < 17 → ((List.range 6).filter (fun g => start0 g ≤ e ∧ e < start0 g + wide g)).length = 1 := by decide
/-- `buffer_of`: where the bent layer of group g of region j lies: three rings of 6, 7 and 9 -/
def bufferof (j g : Nat) : Nat := if g < 6 then g else if g < 11 then 6 + (5 * j + g - 6) % 7 else 13 + (6 * j + g - 11) % 9
/-- the group a bending warp waits for before it writes a buffer (`passed`); none in the first turn(s) -/
def before (j g : Nat) : Option (Nat × Nat) :=
  if g < 6 then (if 1 ≤ j then some (j - 1, g) else none)
  else if g < 11 then (if g < 8 then (if 2 ≤ j then some (j - 2, g + 3) else none) else (if 1 ≤ j then some (j - 1, g - 2) else none))
  else (if g < 14 then (if 2 ≤ j then some (j - 2, g + 3) else none) else (if 1 ≤ j then some (j - 1, g - 3) else none))
/-- a group's place in its ring -/
def turn (j g : Nat) : Nat := if g < 6 then 6 * j + g else if g < 11 then 5 * j + g - 6 else 6 * j + g - 11
def ring (g : Nat) : Nat := if g < 6 then 6 else if g < 11 then 7 else 9
def class3 (g : Nat) : Nat := if g < 6 then 0 else if g < 11 then 1 else 2
/-- **that group is the one that used the same buffer last**: same class, exactly one turn of the ring earlier; if there is none, nobody has used the buffer yet -/
theorem before_is_last_user (j g j' g' : Nat) (hg : g < 17) (h : before j g = some (j', g')) :
    g' < 17 ∧ class3 g' = class3 g ∧ turn j g = turn j' g' + ring g ∧ bufferof j' g' = bufferof j g := by
  unfold before at h
  repeat' split at h
  all_goals (first | (simp at h; done) | skip)
  all_goals (simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h; unfold turn ring class3 bufferof; refine ⟨by omega, ?_, ?_, ?_⟩ <;> (repeat' split) <;> omega)
theorem nobody_before (j g : Nat) (hg : g < 17) (h : before j g = none) : turn j g < ring g := by
  unfold before at h
  repeat' split at h
  all_goals (first | (simp at h; done) | skip)
  all_goals (unfold turn ring; (repeat' split) <;> omega)
/-- two groups of one class share a buffer only if they are a whole turn of the ring apart -/
theorem ring_apart (j g j' g' : Nat) (hg : g < 17) (c : class3 g = class3 g') (b : bufferof j g = bufferof j' g') : turn j g = turn j' g' ∨ turn j g + ring g ≤ turn j' g' ∨ turn j' g' + ring g ≤ turn j g := by
  unfold class3 at c; unfold turn ring; unfold bufferof at b
  repeat' split at c
  all_goals (first | (simp at c; done) | skip)
  all_goals ((repeat' split at b) <;> (repeat' split) <;> omega)
inductive Act
  | refill (w j h : Nat)    -- input warp w has passed its waits and begins to write half h of region j's input (runs 3h, 3h+1, 3h+2)
  | refilled (w j h : Nat)  -- it is there: input[h]
  | sfirst (j m : Nat)    -- run m of the first convolution is started
  | ffirst (j m : Nat)     -- the unit is through with it: first[m]
  | lay (w j m u : Nat)   -- bending warp w has passed the waits for its u-th layer of run m (groups m, 6+m, 11+m) and begins to write that buffer
  | saw (w j m : Nat)     -- it has read the last of run m's answers: seen[m%2]
  | bent (w j m : Nat)    -- and written the three layers: bent[j%2][m]
  | group (j g : Nat)     -- group g of the second convolution is started
  | done (j g : Nat)      -- the unit is through with it: done[j%2][g]
  | see (v j k : Nat)     -- reading warp v (of the set for windows k of one parity) has passed its wait for answers 3k-1 .. 3k+1
  | took (v j k : Nat)    -- it has read them: read[j%2][k]
  | leave
open Act
def todo (J : Nat) : Act → Prop
  | refill w j h | refilled w j h => w < 2 ∧ j < J ∧ h < 2
  | sfirst j m | ffirst j m => j < J ∧ m < 6
  | lay w j m u => w < 6 ∧ j < J ∧ m < 6 ∧ u < 3
  | saw w j m | bent w j m => w < 6 ∧ j < J ∧ m < 6
  | group j g | done j g => j < J ∧ g < 17
  | see v j k | took v j k => v < 4 ∧ j < J ∧ k < 6
  | leave => 0 < J
/-- the group of a run's u-th layer; layer 17 (run 5, u = 1) isn't there -/
def grp (m u : Nat) : Nat := if u = 0 then m else if u = 1 then 6 + m else 11 + m
inductive Needs (J : Nat) : Act → Act → Prop
  | fill_next (w j) : Needs J (refill w j 1) (refilled w j 0)
  | fill_region (w j) : 1 ≤ j → Needs J (refill w j 0) (refilled w (j - 1) 1)
  | fill_wait (w j h v) : 1 ≤ j → h < 2 → v < 3 → Needs J (refill w j h) (ffirst (j - 1) (3 * h + v))                 -- bar_wait(first+3*h+v,(j-1)&1)
  | fills (w j h) : Needs J (refilled w j h) (refill w j h)
  | first_next (j m) : 1 ≤ m → Needs J (sfirst j m) (sfirst j (m - 1))
  | first_region (j) : 1 ≤ j → Needs J (sfirst j 0) (sfirst (j - 1) 5)
  | input (w j h) : w < 2 → h < 2 → Needs J (sfirst j (3 * h)) (refilled w j h)                                      -- bar_wait(input+m/3,j&1)
  | seen (w j m) : w < 6 → 2 ≤ m → Needs J (sfirst j m) (saw w j (m - 2))                                         -- bar_wait(seen+(r&1),((r>>1)-1)&1)
  | seen_before (w j m) : w < 6 → m < 2 → 1 ≤ j → Needs J (sfirst j m) (saw w (j - 1) (m + 4))
  | first_done (j m) : Needs J (ffirst j m) (sfirst j m)
  | lay_first (w j m) : Needs J (lay w j m 0) (ffirst j m)                                                          -- bar_wait(first+m,j&1)
  | lay_run (w j m) : 1 ≤ m → Needs J (lay w j m 0) (bent w j (m - 1))
  | lay_region (w j) : 1 ≤ j → Needs J (lay w j 0 0) (bent w (j - 1) 5)
  | lay_next (w j m u) : 1 ≤ u → Needs J (lay w j m u) (lay w j m (u - 1))
  | buffer (w j m u j' g') : m < 6 → u < 3 → ¬ (m = 5 ∧ u = 1) → before j (grp m u) = some (j', g') → Needs J (lay w j m u) (done j' g')   -- passed(...)
  | sees (w j m) : Needs J (saw w j m) (lay w j m 2)
  | laid (w j m) : Needs J (bent w j m) (saw w j m)
  | group_next (j g) : 3 ≤ g → Needs J (group j g) (group j (g - 3))                                               -- three warps take the groups in turn
  | group_region (j g) : g < 3 → 1 ≤ j → Needs J (group j g) (group (j - 1) (g + 14))
  | bents (w j k u) : w < 6 → u < 3 → k < 6 → ¬ (k = 5 ∧ u = 1) → Needs J (group j (grp k u)) (bent w j k)          -- bar_wait(bent+(j&1)*6+k,(j>>1)&1)
  | reads (v j g) : v < 4 → g < 6 → 1 ≤ j → Needs J (group j g) (took v (j - 1) g)                                 -- bar_wait(read+((j-1)&1)*6+k, ...)
  | reads_next (v j g) : v < 4 → g < 5 → 1 ≤ j → Needs J (group j g) (took v (j - 1) (g + 1))
  | second_a (j k) : k < 5 → Needs J (group j (6 + k)) (done j k)                                                  -- passed(j,k), passed(j,k+1)
  | second_b (j k) : k < 5 → Needs J (group j (6 + k)) (done j (k + 1))
  | third_a (j k) : 1 ≤ k → k < 6 → Needs J (group j (11 + k)) (done j (5 + k))                                    -- passed(j,5+k), passed(j,6+k)
  | third_b (j k) : k < 5 → Needs J (group j (11 + k)) (done j (6 + k))
  | group_done (j g) : Needs J (done j g) (group j g)
  | see_next (v j k) : 2 ≤ k → Needs J (see v j k) (took v j (k - 2))
  | see_region (v j k) : k < 2 → 1 ≤ j → Needs J (see v j k) (took v (j - 1) (k + 4))
  | through (v j k) : k < 6 → Needs J (see v j k) (done j (11 + k))                                                -- passed(j,11+k)
  | takes (v j k) : Needs J (took v j k) (see v j k)
  | last (v k) : v < 4 → k < 6 → Needs J leave (took v (J - 1) k)
def rank (J : Nat) : Act → Nat
  | refill _ j h => 1700 * j + 300 * h + 1010
  | refilled _ j h => 1700 * j + 300 * h + 1011
  | sfirst j m => 1700 * j + 100 * m + 1020
  | ffirst j m => 1700 * j + 100 * m + 1030
  | lay _ j m u => 1700 * j + 100 * m + 1040 + u
  | saw _ j m => 1700 * j + 100 * m + 1048
  | bent _ j m => 1700 * j + 100 * m + 1050
  | group j g => 1700 * j + 100 * g + 1060
  | done j g => 1700 * j + 100 * g + 1070
  | see _ j k => 1700 * j + 100 * (11 + k) + 1080
  | took _ j k => 1700 * j + 100 * (11 + k) + 1085
  | leave => 1700 * J + 9000
theorem before_small (j g j' g' : Nat) (hg : g < 17) (h : before j g = some (j', g')) : g' < 17 ∧ 17 * j' + g' + 6 ≤ 17 * j + g ∧ j' < j ∧ (g < 6 → 17 * j' + g' + 17 = 17 * j + g) ∧ (6 ≤ g → g < 11 → 17 * j' + g' + 19 ≤ 17 * j + g) ∧ (11 ≤ g → 17 * j' + g' + 20 ≤ 17 * j + g) := by
  unfold before at h
  repeat' split at h
  all_goals (first | (simp at h; done) | skip)
  all_goals (simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h; omega)
theorem down (J : Nat) (a b : Act) (t : todo J a) (h : Needs J a b) : todo J b ∧ rank J b < rank J a := by
  cases h with
  | buffer w j m u j' g' hm hu hx hb =>
    have g17 : grp m u < 17 := by unfold grp; (repeat' split) <;> omega
    have b := before_small j (grp m u) j' g' g17 hb
    have e : (u = 0 ∧ grp m u = m) ∨ (u = 1 ∧ grp m u = 6 + m) ∨ (u = 2 ∧ grp m u = 11 + m) := by unfold grp; (repeat' split) <;> omega
    simp only [todo, rank] at t ⊢; omega
  | bents w j k u hw hu hk hx =>
    have e : (u = 0 ∧ grp k u = k) ∨ (u = 1 ∧ grp k u = 6 + k) ∨ (u = 2 ∧ grp k u = 11 + k) := by unfold grp; (repeat' split) <;> omega
    simp only [todo, rank] at t ⊢; omega
  | _ => all_goals (simp only [todo, rank] at t ⊢; omega)
def work (J : Nat) : Work Act := ⟨todo J, Needs J, rank J, down J⟩
/-- **the new `two` never gets stuck** -/
theorem never_stuck (J : Nat) (fin : Act → Prop) (h : ∃ a, todo J a ∧ ¬ fin a) : ∃ a, todo J a ∧ ¬ fin a ∧ ∀ b, Needs J a b → fin b := (work J).never_stuck fin h
section
variable (J : Nat) (fin : Act → Prop) (h : (work J).Possible fin)
include h
/-- half of a region's input is written again only when the three runs that read it are through -/
theorem input_not_too_early (w j k v : Nat) (hj : 1 ≤ j) (hk : k < 2) (hv : v < 3) (f : fin (refill w j k)) : fin (ffirst (j - 1) (3 * k + v)) := h.2 _ _ f (.fill_wait w j k v hj hk hv)
/-- a run of the first convolution starts only when its input is there -/
theorem input_there (w j m : Nat) (hw : w < 2) (hm : m < 6) (f : fin (sfirst j m)) : fin (refilled w j (m / 3)) := by
  have back : ∀ d, d ≤ m → fin (sfirst j (m - d)) := by
    intro d; induction d with
    | zero => intro _; exact f
    | succ d ih => intro hd; have a := h.2 _ _ (ih (by omega)) (.first_next _ _ (by omega)); rw [show m - d - 1 = m - (d + 1) by omega] at a; exact a
  have a := back (m - 3 * (m / 3)) (by omega)
  rw [show m - (m - 3 * (m / 3)) = 3 * (m / 3) by omega] at a
  exact h.2 _ _ a (.input w j (m / 3) hw (by omega))
/-- the first convolution's answers (two places in turn, run 6j+m in place m%2) are replaced only when all bending warps have read the run before the last -/
theorem firsts_not_too_early (w j m : Nat) (hw : w < 6) (f : fin (sfirst j m)) : (2 ≤ m → fin (saw w j (m - 2))) ∧ (m < 2 → 1 ≤ j → fin (saw w (j - 1) (m + 4))) :=
  ⟨fun a => h.2 _ _ f (.seen w j m hw a), fun a b => h.2 _ _ f (.seen_before w j m hw a b)⟩
/-- a buffer of bent numbers is written again only when the group that used it last is through (`before_is_last_user`: it is the one exactly one turn of the ring earlier) -/
theorem bent_not_too_early (w j m u j' g' : Nat) (hm : m < 6) (hu : u < 3) (hx : ¬ (m = 5 ∧ u = 1)) (b : before j (grp m u) = some (j', g')) (f : fin (lay w j m u)) : fin (done j' g') := h.2 _ _ f (.buffer w j m u j' g' hm hu hx b)
/-- a group starts only when all bending warps have laid down its layer -/
theorem bent_there (w j k u : Nat) (hw : w < 6) (hu : u < 3) (hk : k < 6) (hx : ¬ (k = 5 ∧ u = 1)) (f : fin (group j (grp k u))) : fin (bent w j k) := h.2 _ _ f (.bents w j k u hw hu hk hx)
/-- a group of the second class is started: both groups of the first class it overlaps are through -/
theorem second_needs (j k : Nat) (hk : k < 5) (f : fin (group j (6 + k))) : fin (done j k) ∧ fin (done j (k + 1)) := ⟨h.2 _ _ f (.second_a j k hk), h.2 _ _ f (.second_b j k hk)⟩
theorem third_needs (j k : Nat) (hk : k < 6) (f : fin (group j (11 + k))) :
    (1 ≤ k → fin (done j (5 + k)) ∧ fin (done j (k - 1))) ∧ fin (done j k) ∧ (k < 5 → fin (done j (6 + k)) ∧ fin (done j (k + 1))) := by
  have a : 1 ≤ k → fin (done j (5 + k)) := fun x => h.2 _ _ f (.third_a j k x hk)
  have b : k < 5 → fin (done j (6 + k)) := fun x => h.2 _ _ f (.third_b j k x)
  have a' : 1 ≤ k → fin (done j (k - 1)) ∧ fin (done j k) := fun x => by
    have y := a x; rw [show 5 + k = 6 + (k - 1) by omega] at y
    have z := second_needs J fin h j (k - 1) (by omega) (h.2 _ _ y (.group_done _ _)); rw [show k - 1 + 1 = k by omega] at z; exact z
  have b' : k < 5 → fin (done j k) ∧ fin (done j (k + 1)) := fun x => second_needs J fin h j k x (h.2 _ _ (b x) (.group_done _ _))
  refine ⟨fun x => ⟨a x, (a' x).1⟩, ?_, fun x => ⟨b x, (b' x).2⟩⟩
  by_cases x : k < 5
  · exact (b' x).1
  · exact (a' (by omega)).2
/-- **windows that overlap wait for each other**: of two groups of a region whose windows share an answer layer, the later one starts only when the earlier one is through. So the handbook's rule on order is never needed between groups -/
theorem overlap_waits (j g g' : Nat) (hg' : g' < 17) (lt : g < g') (o : start0 g < start0 g' + wide g' ∧ start0 g' < start0 g + wide g) (f : fin (group j g')) : fin (done j g) := by
  have cases3 : g' < 6 ∨ (∃ k, k < 5 ∧ g' = 6 + k) ∨ (∃ k, k < 6 ∧ g' = 11 + k) := by
    by_cases a : g' < 6
    · exact Or.inl a
    · by_cases b : g' < 11
      · exact Or.inr (Or.inl ⟨g' - 6, by omega, by omega⟩)
      · exact Or.inr (Or.inr ⟨g' - 11, by omega, by omega⟩)
  rcases cases3 with c | ⟨k, hk, rfl⟩ | ⟨k, hk, rfl⟩
  · exact absurd (first_class.1 g (by omega) g' c (by omega)) (by omega)
  · have n := second_needs J fin h j k hk f
    have e : g = k ∨ g = k + 1 := by
      have : ∀ k, k < 5 → ∀ g, g < 17 → g < 6 + k → (start0 g < start0 (6 + k) + wide (6 + k) ∧ start0 (6 + k) < start0 g + wide g) → g = k ∨ g = k + 1 := by decide
      exact this k hk g (by omega) lt o
    rcases e with e | e <;> rw [e]; exact n.1; exact n.2
  · have n := third_needs J fin h j k hk f
    have e : (1 ≤ k ∧ (g = 5 + k ∨ g = k - 1)) ∨ g = k ∨ (k < 5 ∧ (g = 6 + k ∨ g = k + 1)) := by
      clear n f h
      have w : start0 (11 + k) = 3 * k - 1 ∧ start0 (11 + k) + wide (11 + k) = 3 * k + 2 := by unfold start0 wide layer; (repeat' split) <;> omega
      have r := window_right g (3 * k - 1) (by omega) (by omega)
      have t : start0 g = layer g - 1 ∧ start0 g + wide g ≤ layer g + 2 ∧ (g < 6 ∧ layer g = 3 * g + 1 ∨ 6 ≤ g ∧ g < 11 ∧ layer g = 3 * (g - 6) + 2 ∨ 11 ≤ g ∧ layer g = 3 * (g - 11)) := by unfold start0 wide layer; (repeat' split) <;> omega
      omega
    rcases e with ⟨x, e | e⟩ | e | ⟨x, e | e⟩ <;> rw [e]
    · exact (n.1 x).1
    · exact (n.1 x).2
    · exact n.2.1
    · exact (n.2.2 x).1
    · exact (n.2.2 x).2
/-- **answers are read only when they are complete**: before answers 3k-1 .. 3k+1 are read, every group whose window touches them is through -/
theorem answers_there (v j k g : Nat) (hk : k < 6) (hg : g < 17) (o : start0 g ≤ 3 * k + 1 ∧ 3 * k ≤ start0 g + wide g) (f : fin (see v j k)) : fin (done j g) := by
  have d := h.2 _ _ f (.through v j k hk)
  by_cases e : g = 11 + k
  · rw [e]; exact d
  · have : ∀ k, k < 6 → ∀ g, g < 17 → g ≠ 11 + k → (start0 g ≤ 3 * k + 1 ∧ 3 * k ≤ start0 g + wide g) → g < 11 + k ∧ (start0 g < start0 (11 + k) + wide (11 + k) ∧ start0 (11 + k) < start0 g + wide g) := by decide
    have t := this k hk g hg e o
    exact overlap_waits J fin h j g (11 + k) (by omega) t.1 t.2 (h.2 _ _ d (.group_done _ _))
/-- **and replaced only when they are read**: group g < 6 of the next region replaces answers 3g .. 3g+2; they belong to windows g and g+1, and both have been read by all four warps -/
theorem answers_not_too_early (v j g : Nat) (hv : v < 4) (hj : 1 ≤ j) (hg : g < 6) (f : fin (group j g)) : fin (took v (j - 1) g) ∧ (g < 5 → fin (took v (j - 1) (g + 1))) :=
  ⟨h.2 _ _ f (.reads v j g hv hg hj), fun x => h.2 _ _ f (.reads_next v j g hv x hj)⟩
end
end Planar
end Second

/-! ## 9. Its first convolution -/
namespace Second
open Lean.Grind
namespace Planar
/-- the words a loading warp takes for run m (`b=(m&1?(3*m-1)/2:3*m/2)-4*h`, h = m/3, out of the eight words 4h .. 4h+7 it has at hand; word w holds numbers 2w and 2w+1): two whole words from number 3m + m%2 on, and the single number that is left, 3m or 3m+4 -/
theorem run_words (m : Nat) (hm : m < 6) : let h := m / 3; let b := (if m % 2 = 1 then (3 * m - 1) / 2 else 3 * m / 2) - 4 * h
    2 * (4 * h + (b + m % 2)) = 3 * m + m % 2 ∧ b + 1 + m % 2 < 8 ∧ (m % 2 = 1 → 2 * (4 * h + b) + 1 = 3 * m) ∧ (m % 2 = 0 → 2 * (4 * h + (b + 2)) = 3 * m + 4 ∧ b + 2 < 8) := by
  have c : m = 0 ∨ m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 := by omega
  rcases c with c | c | c | c | c | c <;> subst c <;> decide
section
variable {K : Type} [CommRing K]
/-- one entry of the first convolution's input for run m: entry e (20 lines of 10, from line -2, place -2 of the tile on), its 16 numbers: four of each of three places side by side, then the three single ones. num c l p: number c of the place in line l, place p of the 20 x 12 brought -/
def gathered (num : Nat → Nat → Nat → K) (m e i : Nat) : K :=
  if i < 12 then num (3 * m + m % 2 + i % 4) (e / 10) (e % 10 + i / 4) else if i < 15 then num (if m % 2 = 1 then 3 * m else 3 * m + 4) (e / 10) (e % 10 + (i - 12)) else 0
/-- `two_table`: for runs with odd (o = 1) or even first number, line dy, answer a (3 layers x 16): input layer j of the five at place dx stands at 4*dx+j-o, or at 12+dx when that is outside 0 .. 3 -/
def table2 (w : Nat → Nat → Nat → Nat → K) (o dy a i : Nat) : K :=
  let j := if i < 12 then i % 4 + o else if o = 1 then 0 else 4
  let dx := if i < 12 then i / 4 else i - 12
  if i < 15 ∧ a / 16 ≤ j ∧ j ≤ a / 16 + 2 then w (a % 16) (j - a / 16) dy dx else 0
/-- **the first convolution of the new `two`**: after the three instructions (lines dy, the start moved by ten entries each) entry E of the box holds, for layer 3m+l, every product once -/
theorem run3_is_convolution (num : Nat → Nat → Nat → K) (w : Nat → Nat → Nat → Nat → K) (m l n E : Nat) (v0 : K) (hl : l < 3) (hn : n < 16) (_ : E < 180) :
    loop 3 (fun dy v => (if decide (dy > 0) = true then v else 0) + sum 16 (fun i => gathered num m (E + dy * 10) i * table2 w (m % 2) dy (l * 16 + n) i)) v0
      = sum 3 (fun dy => sum 3 (fun dx => sum 3 (fun kd => num (3 * m + l + kd) (E / 10 + dy) (E % 10 + dx) * w n kd dy dx))) := by
  have step : ∀ dy, sum 16 (fun i => gathered num m (E + dy * 10) i * table2 w (m % 2) dy (l * 16 + n) i) = sum 3 (fun dx => sum 3 (fun kd => num (3 * m + l + kd) (E / 10 + dy) (E % 10 + dx) * w n kd dy dx)) := by
    intro dy
    have d := digit 16 l n hn
    have a : (E + dy * 10) / 10 = E / 10 + dy ∧ (E + dy * 10) % 10 = E % 10 := by omega
    unfold gathered table2; rw [d.1, d.2, a.1, a.2]
    have o : m % 2 = 0 ∨ m % 2 = 1 := by omega
    have c : l = 0 ∨ l = 1 ∨ l = 2 := by omega
    rcases o with o | o <;> rw [o] <;> rcases c with c | c | c <;> subst c <;> simp [sum] <;> grind
  rw [loop_same 3 _ (fun dy v => (if decide (dy > 0) = true then v else 0) + sum 3 (fun dx => sum 3 (fun kd => num (3 * m + l + kd) (E / 10 + dy) (E % 10 + dx) * w n kd dy dx))) (fun dy _ v => by rw [step dy])]
  simp [loop, sum] <;> grind
end
/-- where entry e's place p of three lies: the box of answers starts one line and one place before the tile, the input two; so line E/10+dy, place E%10+dx of the input is neighbour (dy-1, dx-1) of the answer's place; rows k*128+r of the two instructions hold all 180 entries, and the starts stay inside the 200 -/
theorem run3_places (E dy dx : Nat) (hE : E < 180) (hy : dy < 3) (hx : dx < 3) :
    ((E / 10 + dy : Nat) : Int) - 2 = ((E / 10 : Nat) - 1 : Int) + dy - 1 ∧ ((E % 10 + dx : Nat) : Int) - 2 = ((E % 10 : Nat) - 1 : Int) + dx - 1 ∧ E / 10 + dy < 20 ∧ E % 10 + dx < 12 ∧ E + dy * 10 < 200 ∧ E = E / 128 * 128 + E % 128 ∧ E / 128 < 2 := by omega
/-- the first convolution's windows: two runs in turn, two instructions' rows each, 48 columns; they share nothing with one another or with the second convolution's (from 192 on) -/
theorem run3_windows (r k r' k' z : Nat) (hk : k < 2) : Keeps (r % 2 * 96 + k * 48) 48 (r' % 2 * 96 + k' * 48) 48 ∧ r % 2 * 96 + k * 48 + 48 ≤ 192 + max (z - 1) 0 * 16 := by unfold Keeps; omega
end Planar
end Second

/-! ## 9. Its second convolution -/
namespace Second
open Lean.Grind
namespace Planar
section
variable {K : Type} [CommRing K]
/-- 17 groups in the new order, seen at one answer layer e: those whose window holds e add, the first class replaces -/
theorem groups_add (P : Nat → K) (v0 : K) (e : Nat) (he : e < 17) :
    loop 17 (fun g a => if start0 g ≤ e ∧ e < start0 g + wide g then (if decide (g > 5) = true then a else 0) + P (layer g) else a) v0
      = sum 3 (fun kd => if 1 ≤ e + kd ∧ e + kd < 18 then P (e + kd - 1) else 0) := by
  have c : e = 0 ∨ e = 1 ∨ e = 2 ∨ e = 3 ∨ e = 4 ∨ e = 5 ∨ e = 6 ∨ e = 7 ∨ e = 8 ∨ e = 9 ∨ e = 10 ∨ e = 11 ∨ e = 12 ∨ e = 13 ∨ e = 14 ∨ e = 15 ∨ e = 16 := by omega
  rcases c with c | c | c | c | c | c | c | c | c | c | c | c | c | c | c | c | c <;> subst c <;> simp [loop, start0, wide, layer, sum] <;> grind
/-- the nine instructions of group g: the buffer with its layer (`slot g`; `lay g s`: what lies in slot s meanwhile), weights from 16 on for layer 0, start and width of its window -/
def nineOf (y0 x0 to1 : Nat) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (lay : Nat → Nat) (slot g : Nat) (T : Nat → Nat → K) : Nat → Nat → K :=
  loop 9 (fun q T => unit (shelf u lay y0 x0) (weights3 16 W 0) 180 48 10 (to1 + start0 g * 16) (slot * 360 + (q / 3 * 10 + q % 3)) ((if layer g = 0 then 16 else 0) + q * 96) (wide g * 16) (decide (g > 5) || decide (q > 0)) T) T
/-- **the second convolution of the new `two`** (17 groups in the order 1 4 7 .. 16, 2 5 .. 14, 0 3 .. 15): every answer holds every product once, nothing of what was there before -/
theorem groups_are_convolution (y0 x0 to1 : Nat) (u : Nat → Int → Int → Nat → K) (W : Nat → Nat → Nat → Nat → K) (lay : Nat → Nat → Nat) (slot : Nat → Nat) (hl : ∀ g, g < 17 → lay g (slot g) = layer g)
    (T0 : Nat → Nat → K) (e n r : Nat) (he : e < 17) (hn : n < 16) (hr : r < 128) :
    loop 17 (fun g T => nineOf y0 x0 to1 u W (lay g) (slot g) g T) T0 r (to1 + e * 16 + n) = wanted (Two 17 y0 x0 to1) 3 u W e (y0 + r / 8 : Nat) (x0 + r % 8 : Nat) n := by
  let F : Nat → Nat → K := fun z q => sum 16 (fun i => u z (((y0 + r / 8 : Nat) : Int) + ((q / 3 : Nat) : Int) - 1) (((x0 + r % 8 : Nat) : Int) + ((q % 3 : Nat) : Int) - 1) (0 * 16 + i) * W n (0 * 16 + i) (z + 1 - e) q)
  have one : ∀ g, g < 17 → ∀ T : Nat → Nat → K, nineOf y0 x0 to1 u W (lay g) (slot g) g T r (to1 + e * 16 + n)
      = if start0 g ≤ e ∧ e < start0 g + wide g then (if decide (g > 5) = true then T r (to1 + e * 16 + n) else 0) + sum 9 (F (layer g)) else T r (to1 + e * 16 + n) := by
    intro g hg T
    unfold nineOf
    rw [loop_view (fun T : Nat → Nat → K => T r (to1 + e * 16 + n)) 9 _ (fun q a => if start0 g ≤ e ∧ e < start0 g + wide g then (if (!(!(decide (g > 5)) && q == 0)) = true then a else 0) + F (layer g) q else a) (fun q hq T => ?_)]
    · by_cases c : start0 g ≤ e ∧ e < start0 g + wide g
      · rw [ite_eq_left c, ← nine]; exact loop_same 9 _ _ (fun q _ a => by rw [ite_eq_left c]) _
      · rw [ite_eq_right c]; exact loop_none 9 _ (fun q _ a => by rw [ite_eq_right c]) _
    · have k : (decide (g > 5) || decide (q > 0)) = (!(!(decide (g > 5)) && q == 0)) := by
        cases decide (g > 5) <;> cases q <;> simp
      show unit _ _ _ _ _ _ _ _ _ _ _ _ _ = _
      rw [k, cell_unit _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hn hr]
      by_cases c : start0 g ≤ e ∧ e < start0 g + wide g
      · rw [ite_eq_left c, ite_eq_left c]; congr 1
        apply sum_congr; intro i hi
        congr 1
        · unfold shelf
          have p : slot g * 360 + (q / 3 * 10 + q % 3) + i / 8 * 180 + (r / 8 * 10 + r % 8) = slot g * 360 + (i / 8 * 180 + ((q / 3 + r / 8) * 10 + (q % 3 + r % 8))) := by omega
          have d := digit 360 (slot g) (i / 8 * 180 + ((q / 3 + r / 8) * 10 + (q % 3 + r % 8))) (by omega)
          have d2 := digit 180 (i / 8) ((q / 3 + r / 8) * 10 + (q % 3 + r % 8)) (by omega)
          have d3 := digit 10 (q / 3 + r / 8) (q % 3 + r % 8) (by omega)
          rw [p, d.1, d.2, hl g hg, d2.1, d2.2, d3.1, d3.2]
          congr 1 <;> omega
        · unfold weights3
          have w := (window_right g e hg he).1 c
          have s : (if layer g = 0 then 16 else 0) + (e - start0 g) * 16 = (e + 1 - layer g) * 16 := by
            unfold start0 at c ⊢; split <;> omega
          have p : (if layer g = 0 then 16 else 0) + q * 96 + i / 8 * 48 + ((e - start0 g) * 16 + n) = q * 96 + (i / 8 * 48 + ((e + 1 - layer g) * 16 + n)) := by omega
          have d := digit 96 q (i / 8 * 48 + ((e + 1 - layer g) * 16 + n)) (by omega)
          have d2 := digit 48 (i / 8) ((e + 1 - layer g) * 16 + n) (by omega)
          have d3 := digit 16 (e + 1 - layer g) n hn
          show W (_ % 96 % 48 % 16) (0 * 16 + _ % 96 / 48 * 8 + _) (2 - _ % 96 % 48 / 16) (_ / 96) = _
          rw [p, d.1, d.2, d2.1, d2.2, d3.1, d3.2]
          congr 1 <;> omega
      · rw [ite_eq_right c, ite_eq_right c]
  rw [loop_view (fun T : Nat → Nat → K => T r (to1 + e * 16 + n)) 17 _ (fun g a => if start0 g ≤ e ∧ e < start0 g + wide g then (if decide (g > 5) = true then a else 0) + (fun z => sum 9 (F z)) (layer g) else a) one, groups_add (fun z => sum 9 (F z)) _ e he]
  unfold wanted
  show _ = sum 1 _
  rw [sum_single]
  apply sum_congr; intro kd _
  show (if 1 ≤ e + kd ∧ e + kd < 18 then _ else _) = (if 1 ≤ e + kd ∧ e + kd < 17 + 1 then _ else _)
  by_cases c : 1 ≤ e + kd ∧ e + kd < 18
  · rw [ite_eq_left c, ite_eq_left c]
    apply sum_congr; intro q _
    show sum 16 _ = sum 16 _
    apply sum_congr; intro i _
    rw [show e + kd - 1 + 1 - e = kd by omega]; rfl
  · rw [ite_eq_right c, ite_eq_right c]
end
end Planar
end Second

/-! ## 9. Every wait looks at a parity only -/
namespace Second
namespace Planar
open Act
theorem before_near (j g j' g' : Nat) (b : before j g = some (j', g')) : j = j' + 1 ∨ j = j' + 2 := by
  unfold before at b
  repeat' split at b
  all_goals (first | (simp at b; done) | skip)
  all_goals (simp only [Option.some.injEq, Prod.mk.injEq] at b; obtain ⟨rfl, rfl⟩ := b; omega)
section
variable (J : Nat) (fin : Act → Prop) (h : (work J).Possible fin)
include h
theorem lays (w j m u : Nat) (hu : u < 3) (f : fin (bent w j m)) : fin (lay w j m u) := by
  have a := h.2 _ _ (h.2 _ _ f (.laid _ _ _)) (.sees _ _ _)
  have b := h.2 _ _ a (.lay_next _ _ _ _ (by omega))
  have c := h.2 _ _ b (.lay_next _ _ _ _ (by omega))
  have e : u = 0 ∨ u = 1 ∨ u = 2 := by omega
  rcases e with e | e | e <;> subst e; exact c; exact b; exact a
theorem bents_back (w : Nat) : ∀ R j m, 6 * j + m = R → fin (bent w j m) → ∀ j' m', m' < 6 → 6 * j' + m' ≤ R → fin (bent w j' m') := by
  intro R; induction R with
  | zero => intro j m e f j' m' _ l; rw [show j' = j by omega, show m' = m by omega]; exact f
  | succ R ih =>
    intro j m e f j' m' hm l
    have t := (h.1 _ f).2.2
    by_cases c : 6 * j' + m' = R + 1
    · rw [show j' = j by omega, show m' = m by omega]; exact f
    · have a := lays J fin h w j m 0 (by omega) f
      by_cases z : m = 0
      · subst z; exact ih (j - 1) 5 (by omega) (h.2 _ _ a (.lay_region _ _ (by omega))) j' m' hm (by omega)
      · exact ih j (m - 1) (by omega) (h.2 _ _ a (.lay_run _ _ _ (by omega))) j' m' hm (by omega)
theorem bent_done (w j m k : Nat) (hj : 1 ≤ j) (hk : k ≤ m) (f : fin (bent w j m)) : fin (done (j - 1) k) := by
  have t := (h.1 _ f).2.2
  have a := lays J fin h w j k 0 (by omega) (bents_back J fin h w _ j m rfl f j k (by omega) (by omega))
  exact h.2 _ _ a (.buffer w j k 0 (j - 1) k (by omega) (by omega) (by omega) (by unfold before grp; rw [ite_eq_left rfl, ite_eq_left (by omega), ite_eq_left hj]))
theorem took_done (v j k : Nat) (f : fin (took v j k)) : fin (done j (11 + k)) := h.2 _ _ (h.2 _ _ f (.takes _ _ _)) (.through _ _ _ (h.1 _ f).2.2)
/-- a first-class group that is through: the region before has been read there, and the groups around it are through -/
theorem around (j k : Nat) (hj : 1 ≤ j) (hk : k < 6) (f : fin (done j k)) :
    (∀ v, v < 4 → fin (took v (j - 1) k)) ∧ fin (done (j - 1) (11 + k)) ∧ (1 ≤ k → fin (done (j - 1) (5 + k)) ∧ fin (done (j - 1) (k - 1))) ∧ fin (done (j - 1) k) ∧ (k < 5 → fin (done (j - 1) (6 + k)) ∧ fin (done (j - 1) (k + 1))) := by
  have a : ∀ v, v < 4 → fin (took v (j - 1) k) := fun v hv => h.2 _ _ (h.2 _ _ f (.group_done _ _)) (.reads v j k hv hk hj)
  have b := took_done J fin h 0 _ k (a 0 (by decide))
  exact ⟨a, b, third_needs J fin h (j - 1) k hk (h.2 _ _ b (.group_done _ _))⟩
/-- of every group g: the first-class group with the same number k is started before it (or is g itself) -/
theorem first_of (j g k : Nat) (hk : k < 6) (e : g = k ∨ (g = 6 + k ∧ k < 5) ∨ g = 11 + k) (f : fin (done j g)) : fin (done j k) := by
  rcases e with e | ⟨e, l⟩ | e <;> subst e
  · exact f
  · exact (second_needs J fin h j k l (h.2 _ _ f (.group_done _ _))).1
  · exact (third_needs J fin h j k hk (h.2 _ _ f (.group_done _ _))).2.1
theorem same_before (j g k : Nat) (hj : 1 ≤ j) (hk : k < 6) (e : g = k ∨ (g = 6 + k ∧ k < 5) ∨ g = 11 + k) (f : fin (done j k)) : fin (done (j - 1) g) := by
  have a := around J fin h j k hj hk f
  rcases e with e | ⟨e, l⟩ | e <;> subst e
  · exact a.2.2.2.1
  · exact (a.2.2.2.2 l).1
  · exact a.2.1
theorem number (g : Nat) (hg : g < 17) : ∃ k, k < 6 ∧ (g = k ∨ (g = 6 + k ∧ k < 5) ∨ g = 11 + k) := by
  have := h; by_cases a : g < 6
  · exact ⟨g, a, Or.inl rfl⟩
  · by_cases b : g < 11
    · exact ⟨g - 6, by omega, by omega⟩
    · exact ⟨g - 11, by omega, by omega⟩
/-- a group's bell rings region after region -/
theorem done_step (j g : Nat) (hj : 1 ≤ j) (f : fin (done j g)) : fin (done (j - 1) g) := by
  obtain ⟨k, hk, e⟩ := number J fin h g (h.1 _ f).2
  exact same_before J fin h j g k hj hk e (first_of J fin h j g k hk e f)
theorem done_two (i r g : Nat) (f : fin (done (2 * (i + 1) + r) g)) : fin (done (2 * i + r) g) := by
  have a := done_step J fin h _ g (by omega) (done_step J fin h _ g (by omega) f)
  rw [show 2 * (i + 1) + r - 1 - 1 = 2 * i + r by omega] at a; exact a
theorem tooks_back (v j k : Nat) (hj : 1 ≤ j) (f : fin (took v j k)) : fin (took v (j - 1) k) := by
  have t := h.1 _ f
  have d := third_needs J fin h j k t.2.2 (h.2 _ _ (took_done J fin h v j k f) (.group_done _ _))
  exact (around J fin h j k hj t.2.2 d.2.1).1 v t.1
/-! every wait of the new `two` looks at a parity only; `here`: what the same thread did just before -/
/-- a bending warp before it writes a buffer (`passed(j',g')`): done[(j'&1)*17+g'], phase j'>>1 -/
theorem bell_done_bend (w j m u j' g' n : Nat) (hw : w < 6) (hm : m < 6) (hu : u < 3) (hx : ¬ (m = 5 ∧ u = 1)) (b : before j (grp m u) = some (j', g')) (hn : j' / 2 < n)
    (here : fin (bent w (j - 1) 5)) (not_yet : ¬ fin (lay w j m u)) :
    phases 1 (fun _ => tally (fun i => fin (done (2 * i + j' % 2) g')) n) % 2 ≠ j' / 2 % 2 ↔ fin (done j' g') := by
  have g17 : grp m u < 17 := by unfold grp; (repeat' split) <;> omega
  have s := before_small j (grp m u) j' g' g17 b
  have nr := before_near j (grp m u) j' g' b
  have jj : j' = j - 1 ∨ j' = j - 2 := by omega
  have r := (work J).bell1 fin h (lay w j m u) (j' / 2) n hn (fun i => done (2 * i + j' % 2) g') not_yet (fun i f => done_two J fin h i _ g' f)
    (by
      by_cases c : j' < 2
      · exact Or.inl (by omega)
      · right
        obtain ⟨k, hk, e⟩ := number J fin h g' s.1
        have a := bent_done J fin h w (j - 1) 5 k (by omega) (by omega) here
        have b := same_before J fin h (j - 1 - 1) g' k (by omega) hk e a
        rw [show 2 * (j' / 2 - 1) + j' % 2 = j' - 2 by omega]
        rcases jj with x | x
        · rw [show j' - 2 = j - 1 - 1 - 1 by omega]; exact b
        · rw [show j' - 2 = j - 1 - 1 - 1 - 1 by omega]; exact done_step J fin h _ g' (by omega) b)
    (fun f => by
      rw [show 2 * (j' / 2 + 1) + j' % 2 = j' + 2 by omega] at f
      have gr := h.2 _ _ f (.group_done _ _)
      have e : (u = 0 ∧ grp m u = m) ∨ (u = 1 ∧ grp m u = 6 + m) ∨ (u = 2 ∧ grp m u = 11 + m) := by unfold grp; (repeat' split) <;> omega
      have cl := before_is_last_user j (grp m u) j' g' g17 b
      have cc : (g' < 6 ∧ grp m u < 6) ∨ (6 ≤ g' ∧ g' < 11 ∧ 6 ≤ grp m u ∧ grp m u < 11) ∨ (11 ≤ g' ∧ 11 ≤ grp m u) := by have := cl.2.1; unfold class3 at this; (repeat' split at this) <;> omega
      have q : ∃ k u', k < 6 ∧ u' < 3 ∧ ¬ (k = 5 ∧ u' = 1) ∧ grp k u' = g' ∧ 6 * j + m ≤ 6 * (j' + 2) + k := by
        have tn := cl.2.2.1; unfold turn ring at tn
        rcases cc with c | c | c
        · exact ⟨g', 0, by omega, by omega, by omega, by unfold grp; simp, by (repeat' split at tn) <;> omega⟩
        · exact ⟨g' - 6, 1, by omega, by omega, by omega, by unfold grp; simp; omega, by (repeat' split at tn) <;> omega⟩
        · exact ⟨g' - 11, 2, by omega, by omega, by omega, by unfold grp; simp; omega, by (repeat' split at tn) <;> omega⟩
      obtain ⟨k, u', hk, hu', hx', eg, l⟩ := q
      rw [← eg] at gr
      exact lays J fin h w j m u hu (bents_back J fin h w _ _ _ rfl (h.2 _ _ gr (.bents w _ k u' hw hu' hk hx')) j m hm (by omega)))
  rw [show 2 * (j' / 2) + j' % 2 = j' by omega] at r; exact r
end
end Planar
end Second

/-! ## 9. The other bells -/
namespace Second
namespace Planar
open Act
section
variable (J : Nat) (fin : Act → Prop) (h : (work J).Possible fin)
include h
theorem lay_starts (w j m : Nat) (f : fin (lay w j m 0)) : fin (sfirst j m) := h.2 _ _ (h.2 _ _ f (.lay_first _ _ _)) (.first_done _ _)
theorem saw_starts (w j m : Nat) (f : fin (saw w j m)) : fin (lay w j m 0) := by
  have a := h.2 _ _ f (.sees _ _ _)
  exact h.2 _ _ (h.2 _ _ a (.lay_next _ _ _ _ (by omega))) (.lay_next _ _ _ _ (by omega))
theorem starts_back : ∀ R j m, 6 * j + m = R → fin (sfirst j m) → ∀ j' m', m' < 6 → 6 * j' + m' ≤ R → fin (sfirst j' m') := by
  intro R; induction R with
  | zero => intro j m e f j' m' _ l; rw [show j' = j by omega, show m' = m by omega]; exact f
  | succ R ih =>
    intro j m e f j' m' hm l
    have t := (h.1 _ f).2
    by_cases c : 6 * j' + m' = R + 1
    · rw [show j' = j by omega, show m' = m by omega]; exact f
    · by_cases z : m = 0
      · subst z; exact ih (j - 1) 5 (by omega) (h.2 _ _ f (.first_region _ (by omega))) j' m' hm (by omega)
      · exact ih j (m - 1) (by omega) (h.2 _ _ f (.first_next _ _ (by omega))) j' m' hm (by omega)
theorem saws_back (w j m j' m' : Nat) (hm : m' < 6) (l : 6 * j' + m' ≤ 6 * j + m) (f : fin (saw w j m)) : fin (saw w j' m') := by
  have t := (h.1 _ f).2.2
  by_cases c : 6 * j' + m' = 6 * j + m
  · rw [show j' = j by omega, show m' = m by omega]; exact f
  · have a := saw_starts J fin h w j m f
    by_cases z : m = 0
    · subst z; exact h.2 _ _ (bents_back J fin h w _ (j - 1) 5 rfl (h.2 _ _ a (.lay_region _ _ (by omega))) j' m' hm (by omega)) (.laid _ _ _)
    · exact h.2 _ _ (bents_back J fin h w _ j (m - 1) rfl (h.2 _ _ a (.lay_run _ _ _ (by omega))) j' m' hm (by omega)) (.laid _ _ _)
theorem start_saw (w j m j' m' : Nat) (hw : w < 6) (hm : m' < 6) (l : 6 * j' + m' + 2 ≤ 6 * j + m) (f : fin (sfirst j m)) : fin (saw w j' m') := by
  have t := (h.1 _ f).2
  by_cases c : 2 ≤ m
  · exact saws_back J fin h w j (m - 2) j' m' hm (by omega) (h.2 _ _ f (.seen w j m hw c))
  · exact saws_back J fin h w (j - 1) (m + 4) j' m' hm (by omega) (h.2 _ _ f (.seen_before w j m hw (by omega) (by omega)))
theorem firsts_back (j m j' m' : Nat) (hm : m' < 6) (l : 6 * j' + m' + 2 ≤ 6 * j + m) (f : fin (ffirst j m)) : fin (ffirst j' m') :=
  h.2 _ _ (saw_starts J fin h 0 j' m' (start_saw J fin h 0 j m j' m' (by decide) hm l (h.2 _ _ f (.first_done _ _)))) (.lay_first _ _ _)
theorem refills_back (w j k j' k' : Nat) (hk : k' < 2) (l : 2 * j' + k' ≤ 2 * j + k) (f : fin (refill w j k)) : fin (refill w j' k') := by
  have key : ∀ R j k, 2 * j + k = R → fin (refill w j k) → ∀ j' k', k' < 2 → 2 * j' + k' ≤ R → fin (refill w j' k') := by
    intro R; induction R with
    | zero => intro j k e f j' k' _ l; rw [show j' = j by omega, show k' = k by omega]; exact f
    | succ R ih =>
      intro j k e f j' k' hk l
      have t := (h.1 _ f).2.2
      by_cases c : 2 * j' + k' = R + 1
      · rw [show j' = j by omega, show k' = k by omega]; exact f
      · have z : k = 0 ∨ k = 1 := by omega
        rcases z with z | z <;> subst z
        · exact ih (j - 1) 1 (by omega) (h.2 _ _ (h.2 _ _ f (.fill_region _ _ (by omega))) (.fills _ _ _)) j' k' hk (by omega)
        · exact ih j 0 (by omega) (h.2 _ _ (h.2 _ _ f (.fill_next _ _)) (.fills _ _ _)) j' k' hk (by omega)
  exact key _ j k rfl f j' k' hk l
/-- a bending warp before it reads run m: bar_wait(first+m, j&1) -/
theorem bell_first_bend (w j m n : Nat) (hw : w < 6) (hm : m < 6) (hn : j < n) (here : j = 0 ∨ fin (bent w (j - 1) 5)) (not_yet : ¬ fin (lay w j m 0)) :
    phases 1 (fun _ => tally (fun i => fin (ffirst i m)) n) % 2 ≠ j % 2 ↔ fin (ffirst j m) :=
  (work J).bell1 fin h (lay w j m 0) j n hn (fun i => ffirst i m) not_yet
    (fun i f => firsts_back J fin h (i + 1) m i m hm (by omega) f)
    (here.imp id (fun f => h.2 _ _ (lays J fin h w (j - 1) m 0 (by omega) (bents_back J fin h w _ (j - 1) 5 rfl f (j - 1) m hm (by omega))) (.lay_first _ _ _)))
    (fun f => saw_starts J fin h w j m (start_saw J fin h w (j + 1) m j m hw hm (by omega) (h.2 _ _ f (.first_done _ _))))
/-- an input warp before it overwrites half k of the input: bar_wait(first+3*k+v, (j-1)&1) -/
theorem bell_first_fill (w j k v n : Nat) (hj : 1 ≤ j) (hk : k < 2) (hv : v < 3) (hn : j - 1 < n) (hw : w < 2) (here : fin (refill w (j - 1) 1)) (not_yet : ¬ fin (refill w j k)) :
    phases 1 (fun _ => tally (fun i => fin (ffirst i (3 * k + v))) n) % 2 ≠ (j - 1) % 2 ↔ fin (ffirst (j - 1) (3 * k + v)) :=
  (work J).bell1 fin h (refill w j k) (j - 1) n hn (fun i => ffirst i (3 * k + v)) not_yet
    (fun i f => firsts_back J fin h (i + 1) (3 * k + v) i (3 * k + v) (by omega) (by omega) f)
    (by
      by_cases c : j - 1 = 0
      · exact Or.inl c
      · exact Or.inr (h.2 _ _ (refills_back J fin h w (j - 1) 1 (j - 1) k hk (by omega) here) (.fill_wait _ _ _ _ (by omega) hk hv)))
    (fun f => by
      rw [show j - 1 + 1 = j by omega] at f
      have a := starts_back J fin h _ j (3 * k + v) rfl (h.2 _ _ f (.first_done _ _)) j (3 * k) (by omega) (by omega)
      exact h.2 _ _ (h.2 _ _ a (.input w j k hw hk)) (.fills _ _ _))
/-- the starting thread before runs 3k .. 3k+2: bar_wait(input+k, j&1), rung by two warps -/
theorem bell_input (j k n : Nat) (hk : k < 2) (hn : j < n) (here : 6 * j + 3 * k = 0 ∨ ∃ j' m', m' < 6 ∧ 6 * j' + m' + 1 = 6 * j + 3 * k ∧ fin (sfirst j' m')) (not_yet : ¬ fin (sfirst j (3 * k))) :
    phases 2 (fun w => tally (fun i => fin (refilled w i k)) n) % 2 ≠ j % 2 ↔ ∀ w, w < 2 → fin (refilled w j k) :=
  (work J).bell fin h (sfirst j (3 * k)) 2 j n (by decide) hn (fun w i => refilled w i k) not_yet
    (fun w _ i f => by
      have a := refills_back J fin h w (i + 1) k (i + 1) 0 (by omega) (by omega) (h.2 _ _ f (.fills _ _ _))
      have b := h.2 _ _ a (.fill_region _ _ (by omega)); rw [show i + 1 - 1 = i by omega] at b
      have z : k = 0 ∨ k = 1 := by omega
      rcases z with z | z <;> subst z
      · exact h.2 _ _ (h.2 _ _ b (.fills _ _ _)) (.fill_next _ _)
      · exact b)
    (fun w hw => by
      by_cases c : j = 0
      · exact Or.inl c
      · rcases here with e | ⟨j', m', hm, e, f⟩
        · omega
        · exact Or.inr (h.2 _ _ (starts_back J fin h _ j' m' rfl f (j - 1) (3 * k) (by omega) (by omega)) (.input w (j - 1) k hw hk)))
    (fun w hw f => by
      have a := h.2 _ _ (h.2 _ _ f (.fills _ _ _)) (.fill_wait w (j + 1) k 0 (by omega) hk (by omega))
      rw [show j + 1 - 1 = j by omega] at a
      exact h.2 _ _ a (.first_done _ _))
/-- run r = 6j+m as a pair -/
theorem saw_pair (w r : Nat) (f : fin (saw w (r / 6) (r % 6))) (r' : Nat) (l : r' ≤ r) : fin (saw w (r' / 6) (r' % 6)) := saws_back J fin h w _ _ _ _ (by omega) (by omega) f
/-- the starting thread before run r: bar_wait(seen+(r&1), ((r>>1)-1)&1), rung by six warps -/
theorem bell_seen (r n : Nat) (hr : 2 ≤ r) (hn : r / 2 - 1 < n) (here : fin (sfirst ((r - 1) / 6) ((r - 1) % 6))) (not_yet : ¬ fin (sfirst (r / 6) (r % 6))) :
    phases 6 (fun w => tally (fun i => fin (saw w ((2 * i + r % 2) / 6) ((2 * i + r % 2) % 6))) n) % 2 ≠ (r / 2 - 1) % 2 ↔ ∀ w, w < 6 → fin (saw w ((r - 2) / 6) ((r - 2) % 6)) := by
  have e := (work J).bell fin h (sfirst (r / 6) (r % 6)) 6 (r / 2 - 1) n (by decide) hn (fun w i => saw w ((2 * i + r % 2) / 6) ((2 * i + r % 2) % 6)) not_yet
    (fun w _ i f => saw_pair J fin h w _ f _ (by omega))
    (fun w hw => by
      by_cases c : r / 2 - 1 = 0
      · exact Or.inl c
      · exact Or.inr (start_saw J fin h w _ _ _ _ hw (by omega) (by omega) here))
    (fun w hw f => by
      rw [show 2 * (r / 2 - 1 + 1) + r % 2 = r by omega] at f
      exact lay_starts J fin h w _ _ (saw_starts J fin h w _ _ f))
  rw [show 2 * (r / 2 - 1) + r % 2 = r - 2 by omega] at e; exact e
theorem group_bent (w j g k : Nat) (hw : w < 6) (hk : k < 6) (e : g = k ∨ (g = 6 + k ∧ k < 5) ∨ g = 11 + k) (f : fin (group j g)) : fin (bent w j k) := by
  rcases e with e | ⟨e, l⟩ | e <;> subst e
  · exact h.2 _ _ f (.bents w j _ 0 hw (by decide) hk (by omega))
  · exact h.2 _ _ f (.bents w j _ 1 hw (by decide) hk (by omega))
  · exact h.2 _ _ f (.bents w j _ 2 hw (by decide) hk (by omega))
/-- a starting warp before group g with run number k: bar_wait(bent+(j&1)*6+k, (j>>1)&1), rung by six warps -/
theorem bell_bent (j g k n : Nat) (hk : k < 6) (eg : g = k ∨ (g = 6 + k ∧ k < 5) ∨ g = 11 + k) (hn : j / 2 < n) (here : j < 2 ∨ ∃ g', g' < 17 ∧ fin (group (j - 1) g')) (not_yet : ¬ fin (group j g)) :
    phases 6 (fun w => tally (fun i => fin (bent w (2 * i + j % 2) k)) n) % 2 ≠ j / 2 % 2 ↔ ∀ w, w < 6 → fin (bent w j k) := by
  have e := (work J).bell fin h (group j g) 6 (j / 2) n (by decide) hn (fun w i => bent w (2 * i + j % 2) k) not_yet
    (fun w _ i f => bents_back J fin h w _ _ _ rfl f _ k hk (by omega))
    (fun w hw => by
      rcases here with c | ⟨g', hg, f⟩
      · exact Or.inl (by omega)
      · by_cases c : j < 2
        · exact Or.inl (by omega)
        · right
          obtain ⟨k', hk', e⟩ := number J fin h g' hg
          have b := group_bent J fin h w (j - 1) g' k' hw hk' e f
          exact bents_back J fin h w _ _ _ rfl b _ k hk (by omega))
    (fun w hw f => by
      rw [show 2 * (j / 2 + 1) + j % 2 = j + 2 by omega] at f
      have a := bent_done J fin h w (j + 2) k k (by omega) (by omega) f
      have b := same_before J fin h (j + 2 - 1) g k (by omega) hk eg a
      rw [show j + 2 - 1 - 1 = j by omega] at b
      exact h.2 _ _ b (.group_done _ _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at e; exact e
def Number (g k : Nat) : Prop := g = k ∨ (g = 6 + k ∧ k < 5) ∨ g = 11 + k
/-- a group two regions on is through: so are the groups of region j with the same number and its neighbours' -/
theorem two_regions (j g g' k k2 : Nat) (hk : k < 6) (hk2 : k2 < 6) (e : Number g k) (e2 : Number g' k2) (near : k = k2 ∨ k = k2 + 1 ∨ k + 1 = k2) (f : fin (done (j + 2) g')) : fin (done j g) := by
  have b := around J fin h (j + 2) k2 (by omega) hk2 (first_of J fin h (j + 2) g' k2 hk2 e2 f)
  rw [show j + 2 - 1 = j + 1 by omega] at b
  have c : fin (done (j + 1) k) := by
    rcases near with x | x | x
    · rw [x]; exact b.2.2.2.1
    · rw [x]; exact (b.2.2.2.2 (by omega)).2
    · have y := (b.2.2.1 (by omega)).2; rw [show k2 - 1 = k by omega] at y; exact y
  have d := same_before J fin h (j + 1) g k (by omega) hk e c
  rw [show j + 1 - 1 = j by omega] at d; exact d
/-- a starting warp before group g (number k) asks for group g' of the same region that it overlaps: bar_wait(done+(j&1)*17+g', (j>>1)&1); `here`: it has just seen that run k's layers are laid down -/
theorem bell_passed (j g g' k k2 n : Nat) (hk : k < 6) (hk2 : k2 < 6) (e : Number g k) (e2 : Number g' k2) (near : k = k2 ∨ k = k2 + 1 ∨ k + 1 = k2) (hg' : g' < 11) (c10 : g' = 10 → 1 ≤ k) (hn : j / 2 < n)
    (here : fin (bent 0 j k)) (not_yet : ¬ fin (group j g)) :
    phases 1 (fun _ => tally (fun i => fin (done (2 * i + j % 2) g')) n) % 2 ≠ j / 2 % 2 ↔ fin (done j g') := by
  have r := (work J).bell1 fin h (group j g) (j / 2) n hn (fun i => done (2 * i + j % 2) g') not_yet (fun i f => done_two J fin h i _ g' f)
    (by
      by_cases c : j < 2
      · exact Or.inl (by omega)
      · right
        rw [show 2 * (j / 2 - 1) + j % 2 = j - 2 by omega]
        by_cases a : g' < 6
        · have b := bent_done J fin h 0 (j - 1) 5 g' (by omega) (by omega) (bents_back J fin h 0 _ _ _ rfl here (j - 1) 5 (by decide) (by omega))
          rw [show j - 1 - 1 = j - 2 by omega] at b; exact b
        · by_cases d : g' < 9
          · have b := lays J fin h 0 (j - 1) (g' - 4) 1 (by decide) (bents_back J fin h 0 _ _ _ rfl here (j - 1) (g' - 4) (by omega) (by omega))
            exact h.2 _ _ b (.buffer 0 (j - 1) (g' - 4) 1 (j - 2) g' (by omega) (by decide) (by omega) (by
              have q : grp (g' - 4) 1 = g' + 2 := by unfold grp; simp; omega
              rw [q]; unfold before; rw [ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]; congr 1))
          · have b := lays J fin h 0 j (g' - 9) 1 (by decide) (bents_back J fin h 0 _ _ _ rfl here j (g' - 9) (by omega) (by omega))
            exact h.2 _ _ b (.buffer 0 j (g' - 9) 1 (j - 2) g' (by omega) (by decide) (by omega) (by
              have q : grp (g' - 9) 1 = g' - 3 := by unfold grp; simp; omega
              rw [q]; unfold before; rw [ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_left (by omega), ite_eq_left (by omega)]; congr 2; omega)))
    (fun f => by
      rw [show 2 * (j / 2 + 1) + j % 2 = j + 2 by omega] at f
      exact h.2 _ _ (two_regions J fin h j g g' k k2 hk hk2 e e2 near f) (.group_done _ _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
/-- a reading warp before it reads window k: passed(j, 11+k); `here`: it read the same window two regions ago -/
theorem bell_through (v j k n : Nat) (hv : v < 4) (hk : k < 6) (hn : j / 2 < n) (here : j < 2 ∨ fin (took v (j - 2) k)) (not_yet : ¬ fin (see v j k)) :
    phases 1 (fun _ => tally (fun i => fin (done (2 * i + j % 2) (11 + k))) n) % 2 ≠ j / 2 % 2 ↔ fin (done j (11 + k)) := by
  have r := (work J).bell1 fin h (see v j k) (j / 2) n hn (fun i => done (2 * i + j % 2) (11 + k)) not_yet (fun i f => done_two J fin h i _ _ f)
    (by
      rcases here with c | f
      · exact Or.inl (by omega)
      · by_cases c : j < 2
        · exact Or.inl (by omega)
        · right; rw [show 2 * (j / 2 - 1) + j % 2 = j - 2 by omega]; exact took_done J fin h v _ k f)
    (fun f => by
      rw [show 2 * (j / 2 + 1) + j % 2 = j + 2 by omega] at f
      have a := (around J fin h (j + 2) k (by omega) hk (first_of J fin h (j + 2) (11 + k) k hk (Or.inr (Or.inr rfl)) f)).1 v hv
      have b := tooks_back J fin h v (j + 2 - 1) k (by omega) a
      rw [show j + 2 - 1 - 1 = j by omega] at b
      exact h.2 _ _ b (.takes _ _ _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
/-- a reading warp takes its windows region after region -/
theorem tooks_region (v j k k' : Nat) (hj : 1 ≤ j) (hk : k' < 6) (p : k' % 2 = k % 2) (f : fin (took v j k)) : fin (took v (j - 1) k') := by
  have t := (h.1 _ f).2.2
  have down1 : ∀ i a, a < 6 → fin (took v i a) → 2 ≤ a → fin (took v i (a - 2)) := fun i a _ x y => h.2 _ _ (h.2 _ _ x (.takes _ _ _)) (.see_next _ _ _ y)
  have low : fin (took v j (k % 2)) := by
    have z : k = k % 2 ∨ k = k % 2 + 2 ∨ k = k % 2 + 4 := by omega
    rcases z with z | z | z
    · rw [← z]; exact f
    · have a := down1 j k t f (by omega); rw [show k - 2 = k % 2 by omega] at a; exact a
    · have a := down1 j k t f (by omega); have b := down1 j (k - 2) (by omega) a (by omega); rw [show k - 2 - 2 = k % 2 by omega] at b; exact b
  have top := h.2 _ _ (h.2 _ _ low (.takes _ _ _)) (.see_region _ _ _ (by omega) hj)
  have z : k' = k % 2 + 4 ∨ k' = k % 2 + 2 ∨ k' = k % 2 := by omega
  have a := down1 _ _ (by omega) top (by omega)
  rcases z with z | z | z
  · rw [z]; exact top
  · rw [z, show k % 2 + 2 = k % 2 + 4 - 2 by omega]; exact a
  · have b := down1 _ _ (by omega) a (by omega); rw [z, show k % 2 = k % 2 + 4 - 2 - 2 by omega]; exact b
/-- what a starting warp did just before group (j, g): three groups earlier in the order -/
def Before (fin : Act → Prop) (j g : Nat) : Prop := (3 ≤ g ∧ fin (group j (g - 3))) ∨ (g < 3 ∧ 1 ≤ j ∧ fin (group (j - 1) (g + 14)))
theorem read_long_ago (v j g k : Nat) (hv : v < 4) (hk : k < 6) (hj : 3 ≤ j) (hg : g < 6) (b : Before fin j g) : fin (took v (j - 3) k) := by
  have both : ∀ i, 1 ≤ i → ∀ m, m < 5 → fin (took v i m) → fin (took v i (m + 1)) → fin (took v (i - 1) k) := by
    intro i hi m _ x y
    by_cases p : k % 2 = m % 2
    · exact tooks_region J fin h v i m k hi hk p x
    · exact tooks_region J fin h v i (m + 1) k hi hk (by omega) y
  rcases b with ⟨g3, f⟩ | ⟨g3, _, f⟩
  · have a := both (j - 1) (by omega) (g - 3) (by omega) (h.2 _ _ f (.reads v j (g - 3) hv (by omega) (by omega))) (h.2 _ _ f (.reads_next v j (g - 3) hv (by omega) (by omega)))
    have c := tooks_back J fin h v (j - 1 - 1) k (by omega) a
    rw [show j - 1 - 1 - 1 = j - 3 by omega] at c; exact c
  · rw [show g + 14 = 11 + (g + 3) by omega] at f
    have d := (third_needs J fin h (j - 1) (g + 3) (by omega) f).1 (by omega)
    have x := h.2 _ _ d.2 (.group_done _ _)
    have a := both (j - 1 - 1) (by omega) (g + 3 - 1) (by omega) (h.2 _ _ x (.reads v (j - 1) _ hv (by omega) (by omega))) (h.2 _ _ x (.reads_next v (j - 1) _ hv (by omega) (by omega)))
    rw [show j - 1 - 1 - 1 = j - 3 by omega] at a; exact a
/-- a starting warp before group g < 6 replaces answers: bar_wait(read+((j-1)&1)*6+k, ((j-1)>>1)&1) for k = g and k = g+1, rung by four warps -/
theorem bell_read (j g k n : Nat) (hj : 1 ≤ j) (hg : g < 6) (hk : k = g ∨ (k = g + 1 ∧ g < 5)) (hn : (j - 1) / 2 < n) (here : j < 3 ∨ Before fin j g) (not_yet : ¬ fin (group j g)) :
    phases 4 (fun v => tally (fun i => fin (took v (2 * i + (j - 1) % 2) k)) n) % 2 ≠ (j - 1) / 2 % 2 ↔ ∀ v, v < 4 → fin (took v (j - 1) k) := by
  have r := (work J).bell fin h (group j g) 4 ((j - 1) / 2) n (by decide) hn (fun v i => took v (2 * i + (j - 1) % 2) k) not_yet
    (fun v _ i f => by
      have a := tooks_back J fin h v _ k (by omega) (tooks_back J fin h v _ k (by omega) f)
      rw [show 2 * (i + 1) + (j - 1) % 2 - 1 - 1 = 2 * i + (j - 1) % 2 by omega] at a; exact a)
    (fun v hv => by
      by_cases c : j < 3
      · exact Or.inl (by omega)
      · rcases here with e | b
        · exact absurd e c
        · right; rw [show 2 * ((j - 1) / 2 - 1) + (j - 1) % 2 = j - 3 by omega]; exact read_long_ago J fin h v j g k hv (by omega) (by omega) hg b)
    (fun v _ f => by
      rw [show 2 * ((j - 1) / 2 + 1) + (j - 1) % 2 = j + 1 by omega] at f
      have d := first_of J fin h (j + 1) (11 + k) k (by omega) (Or.inr (Or.inr rfl)) (took_done J fin h v _ k f)
      have a := around J fin h (j + 1) k (by omega) (by omega) d
      rw [show j + 1 - 1 = j by omega] at a
      have e : fin (done j g) := by
        rcases hk with x | ⟨x, _⟩ <;> subst x
        · exact a.2.2.2.1
        · have y := (a.2.2.1 (by omega)).2; rw [show g + 1 - 1 = g by omega] at y; exact y
      exact h.2 _ _ e (.group_done _ _))
  rw [show 2 * ((j - 1) / 2) + (j - 1) % 2 = j - 1 by omega] at r; exact r
/-- the closing thread before it gives the columns back: bar_wait(read+((J-1)&1)*6+k, ((J-1)>>1)&1); `here`: it has started the last run -/
theorem bell_last (k n : Nat) (hJ : 1 ≤ J) (hk : k < 6) (hn : (J - 1) / 2 < n) (here : fin (sfirst (J - 1) 5)) :
    phases 4 (fun v => tally (fun i => fin (took v (2 * i + (J - 1) % 2) k)) n) % 2 ≠ (J - 1) / 2 % 2 ↔ ∀ v, v < 4 → fin (took v (J - 1) k) := by
  have none : ∀ v i, J ≤ i → ¬ fin (took v i k) := fun v i l f => by have := (h.1 _ f).2.1; omega
  have r := Second.bell fin 4 ((J - 1) / 2) n (by decide) hn (fun v i => took v (2 * i + (J - 1) % 2) k)
    (fun v _ i f => by
      have a := tooks_back J fin h v _ k (by omega) (tooks_back J fin h v _ k (by omega) f)
      rw [show 2 * (i + 1) + (J - 1) % 2 - 1 - 1 = 2 * i + (J - 1) % 2 by omega] at a; exact a)
    (fun v hv => by
      by_cases c : J < 3
      · exact Or.inl (by omega)
      · right; rw [show 2 * ((J - 1) / 2 - 1) + (J - 1) % 2 = J - 1 - 1 - 1 by omega]
        have a := start_saw J fin h 0 (J - 1) 5 (J - 1) 3 (by decide) (by decide) (by omega) here
        have low := h.2 _ _ a (.sees _ _ _)
        by_cases l : k < 4
        · have b := saw_starts J fin h 0 (J - 1) k (saws_back J fin h 0 (J - 1) 3 (J - 1) k hk (by omega) a)
          have d : fin (done (J - 1 - 1) k) := h.2 _ _ b (.buffer 0 (J - 1) k 0 (J - 1 - 1) k hk (by omega) (by omega) (by unfold before grp; rw [ite_eq_left rfl, ite_eq_left (by omega), ite_eq_left (by omega)]))
          exact (around J fin h (J - 1 - 1) k (by omega) hk d).1 v hv
        · have b := h.2 _ _ low (.lay_next _ _ _ _ (by decide))
          have d : fin (done (J - 1 - 1) 7) := h.2 _ _ b (.buffer 0 (J - 1) 3 1 (J - 1 - 1) 7 (by decide) (by decide) (by decide) (by
            show before (J - 1) 9 = _; unfold before; rw [ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]))
          have e : fin (group (J - 1 - 1) 4) := h.2 _ _ (h.2 _ _ d (.group_done _ _)) (.group_next _ 7 (by decide))
          have z : k = 4 ∨ k = 5 := by omega
          rcases z with z | z <;> subst z
          · exact h.2 _ _ e (.reads v _ 4 hv (by decide) (by omega))
          · exact h.2 _ _ e (.reads_next v _ 4 hv (by decide) (by omega)))
    (fun v _ f => none v _ (by omega) f)
  rw [show 2 * ((J - 1) / 2) + (J - 1) % 2 = J - 1 by omega] at r; exact r
end
end Planar
/-- `alone` in start.cu of 14:30: a run's answers (every second layer, 16 columns each) stay inside their set of 160 columns up to 20 layers .. -/
theorem alone_columns (D m c : Nat) (hD : D ≤ 20) (hc : c < (D + 1) / 2 * 16) : m * 160 + c < (m + 1) * 160 := by omega
/-- .. and not with 21 or 22, which its handle lets through -/
theorem alone_columns_22 : ¬ ∀ m c, c < (22 + 1) / 2 * 16 → m * 160 + c < (m + 1) * 160 := fun h => by have := h 0 160 (by decide); omega
end Second

/-! ## 10. The averages alone, `alone` -/
namespace Second
open Lean.Grind
namespace Halves
/-! ### `alone` as lane planar has it (start.cu of 15:25, in use since 15:28): a region is 32 lines x 16 places, the even and the odd places of a line apart; ten sets a region (eight without a 17th layer) -/
/-- `slot`: where place x of a line lies; here for x1 = x+1 = 0 .. 17 -/
def slot (x1 : Nat) : Nat := if x1 % 2 = 0 then 7 + x1 / 2 else 16 + x1 / 2
/-- the program's own formula: x&1 ? 8+(x-1)/2 : 16+x/2 -/
theorem slot_is (x1 : Nat) : (slot x1 : Int) = if ((x1 : Int) - 1) % 2 = 1 then 8 + ((x1 : Int) - 1 - 1) / 2 else 16 + ((x1 : Int) - 1) / 2 := by unfold slot; (repeat' split) <;> omega
/-- no two of the 34 x 18 places share an entry (place 16 lies in the first slot of the next line, which that line doesn't use), and none leaves the 824 -/
theorem slots_apart (y y' x x' : Nat) (hy : y < 34) (hx : x < 18) (hx' : x' < 18) (e : y * 24 + slot x = y' * 24 + slot x') : y = y' ∧ x = x' ∧ y * 24 + slot x < 824 := by
  unfold slot at *
  repeat' split at e
  all_goals ((repeat' split) <;> omega)
theorem slot_back (x : Nat) (hx : x < 18) : (if slot x - 7 < 9 then 2 * ((slot x - 7 : Nat) : Int) - 1 else 2 * ((slot x - 7 : Nat) : Int) - 18) = (x : Int) - 1 := by
  have c : x % 2 = 0 ∨ x % 2 = 1 := by omega
  rcases c with c | c
  · have e : slot x = 7 + x / 2 := by unfold slot; rw [ite_eq_left c]
    rw [e, ite_eq_left (by omega)]; omega
  · have e : slot x = 16 + x / 2 := by unfold slot; rw [ite_eq_right (by omega)]
    rw [e, ite_eq_right (by omega)]; omega
section
variable {K : Type} [CommRing K]
/-- the box: entry p, number e. f c y x: number c of place (y, x) of the picture; the region starts at (y0, x0) -/
def boxOf (f : Nat → Int → Int → K) (y0 x0 : Nat) (p e : Nat) : K :=
  f (p / 824 * 8 + e) ((y0 : Int) + ((p % 824 - 7) / 24 : Nat) - 1) ((x0 : Int) + (if (p % 824 - 7) % 24 < 9 then 2 * (((p % 824 - 7) % 24 : Nat) : Int) - 1 else 2 * (((p % 824 - 7) % 24 : Nat) : Int) - 18))
omit [CommRing K] in
/-- **set k (< 8), neighbour q: the moved start reads exactly the neighbour**, for the even and the odd places: column r is line k%2*16 + r/8, place 2*(r%8) + k/2%2; the 16 numbers are those from (k/4)*8 on -/
theorem half_start (f : Nat → Int → Int → K) (y0 x0 k q r i : Nat) (hq : q < 9) (hr : r < 128) :
    boxOf f y0 x0 (k / 4 * 824 + i / 8 * 824 + (k % 2 * 16 * 24 + (r / 8 * 24 + r % 8)) + (q / 3 * 24 + slot (k / 2 % 2 + q % 3))) (i % 8)
      = f (k / 4 * 8 + i) ((y0 + (k % 2 * 16 + r / 8) : Nat) + (q / 3 : Nat) - 1 : Int) ((x0 + (2 * (r % 8) + k / 2 % 2) : Nat) + (q % 3 : Nat) - 1 : Int) := by
  have s : slot (k / 2 % 2 + q % 3) + r % 8 = slot (2 * (r % 8) + (k / 2 % 2 + q % 3)) ∧ 7 ≤ slot (k / 2 % 2 + q % 3) ∧ slot (2 * (r % 8) + (k / 2 % 2 + q % 3)) ≤ 24 := by unfold slot; (repeat' split) <;> omega
  have p : k / 4 * 824 + i / 8 * 824 + (k % 2 * 16 * 24 + (r / 8 * 24 + r % 8)) + (q / 3 * 24 + slot (k / 2 % 2 + q % 3)) = (k / 4 + i / 8) * 824 + ((k % 2 * 16 + r / 8 + q / 3) * 24 + slot (2 * (r % 8) + (k / 2 % 2 + q % 3))) := by omega
  have d := digit 824 (k / 4 + i / 8) ((k % 2 * 16 + r / 8 + q / 3) * 24 + slot (2 * (r % 8) + (k / 2 % 2 + q % 3))) (by omega)
  unfold boxOf; rw [p, d.1, d.2]
  have e := digit 24 (k % 2 * 16 + r / 8 + q / 3) (slot (2 * (r % 8) + (k / 2 % 2 + q % 3)) - 7) (by omega)
  rw [show (k % 2 * 16 + r / 8 + q / 3) * 24 + slot (2 * (r % 8) + (k / 2 % 2 + q % 3)) - 7 = (k % 2 * 16 + r / 8 + q / 3) * 24 + (slot (2 * (r % 8) + (k / 2 % 2 + q % 3)) - 7) by omega, e.1, e.2]
  congr 1
  · omega
  · omega
  · rw [slot_back _ (by omega)]; omega
/-- `alone_table`: neighbour q, 128 answers (8 layers x 16 outputs) from 16 numbers -/
def heavy (w : Nat → Nat → Nat → K) (p e : Nat) : K := if p % 128 / 16 ≤ p % 256 / 128 * 8 + e ∧ p % 256 / 128 * 8 + e < p % 128 / 16 + 3 then w (p % 128 % 16) (p % 256 / 128 * 8 + e - p % 128 / 16) (p / 256) else 0
/-- **after the nine instructions of set k every answer (layer (k/4)*8+l, output n) holds the convolution at its place**, nothing of what was there: the unit's rows are the answers here, its columns the places -/
theorem half_is_convolution (f : Nat → Int → Int → K) (w : Nat → Nat → Nat → K) (y0 x0 k l n r : Nat) (v0 : K) (hl : l < 8) (hn : n < 16) (hr : r < 128) :
    loop 9 (fun q v => (if decide (q > 0) = true then v else 0) + sum 16 (fun i => heavy w (q * 256 + i / 8 * 128 + (l * 16 + n)) (i % 8) *
        boxOf f y0 x0 (k / 4 * 824 + i / 8 * 824 + (k % 2 * 16 * 24 + (r / 8 * 24 + r % 8)) + (q / 3 * 24 + slot (k / 2 % 2 + q % 3))) (i % 8))) v0
      = sum 9 (fun q => sum 3 (fun kd => w n kd q * f (k / 4 * 8 + l + kd) ((y0 + (k % 2 * 16 + r / 8) : Nat) + (q / 3 : Nat) - 1 : Int) ((x0 + (2 * (r % 8) + k / 2 % 2) : Nat) + (q % 3 : Nat) - 1 : Int))) := by
  have step : ∀ q, q < 9 → sum 16 (fun i => heavy w (q * 256 + i / 8 * 128 + (l * 16 + n)) (i % 8) *
        boxOf f y0 x0 (k / 4 * 824 + i / 8 * 824 + (k % 2 * 16 * 24 + (r / 8 * 24 + r % 8)) + (q / 3 * 24 + slot (k / 2 % 2 + q % 3))) (i % 8))
      = sum 3 (fun kd => w n kd q * f (k / 4 * 8 + l + kd) ((y0 + (k % 2 * 16 + r / 8) : Nat) + (q / 3 : Nat) - 1 : Int) ((x0 + (2 * (r % 8) + k / 2 % 2) : Nat) + (q % 3 : Nat) - 1 : Int)) := by
    intro q hq
    rw [sum_congr 16 (g := fun i => if l ≤ i ∧ i < l + 3 then w n (i - l) q * f (k / 4 * 8 + i) ((y0 + (k % 2 * 16 + r / 8) : Nat) + (q / 3 : Nat) - 1 : Int) ((x0 + (2 * (r % 8) + k / 2 % 2) : Nat) + (q % 3 : Nat) - 1 : Int) else 0) (fun i hi => ?_)]
    · have c : l = 0 ∨ l = 1 ∨ l = 2 ∨ l = 3 ∨ l = 4 ∨ l = 5 ∨ l = 6 ∨ l = 7 := by omega
      rcases c with c | c | c | c | c | c | c | c <;> subst c <;> simp [sum] <;> grind
    · rw [half_start f y0 x0 k q r i hq hr]
      unfold heavy
      have p : q * 256 + i / 8 * 128 + (l * 16 + n) = q * 256 + (i / 8 * 128 + (l * 16 + n)) := by omega
      have d := digit 256 q (i / 8 * 128 + (l * 16 + n)) (by omega)
      have d2 := digit 128 (i / 8) (l * 16 + n) (by omega)
      have m : (q * 256 + (i / 8 * 128 + (l * 16 + n))) % 128 = l * 16 + n := by omega
      have d3 := digit 16 l n hn
      rw [p, d.1, d.2, d2.1, m, d3.1, d3.2, show i / 8 * 8 + i % 8 = i by omega]
      by_cases c : l ≤ i ∧ i < l + 3
      · rw [ite_eq_left c, ite_eq_left c]
      · rw [ite_eq_right c, ite_eq_right c]; grind
  have one : ∀ q, q < 9 → ∀ v : K, (if decide (q > 0) = true then v else 0) + sum 16 (fun i => heavy w (q * 256 + i / 8 * 128 + (l * 16 + n)) (i % 8) *
        boxOf f y0 x0 (k / 4 * 824 + i / 8 * 824 + (k % 2 * 16 * 24 + (r / 8 * 24 + r % 8)) + (q / 3 * 24 + slot (k / 2 % 2 + q % 3))) (i % 8)) = (if decide (q > 0) = true then v else 0) + sum 3 (fun kd => w n kd q * f (k / 4 * 8 + l + kd) ((y0 + (k % 2 * 16 + r / 8) : Nat) + (q / 3 : Nat) - 1 : Int) ((x0 + (2 * (r % 8) + k / 2 % 2) : Nat) + (q % 3 : Nat) - 1 : Int)) := fun q hq v => by rw [step q hq]
  rw [loop_same 9 _ _ one]
  simp [loop, sum] <;> grind
/-- sets 0..7 cover 16 layers x 2 halves x 32 lines once -/
theorem sets_once (z p y : Nat) (hz : z < 16) (hp : p < 2) (hy : y < 32) : ∃ k, (k < 8 ∧ k / 4 = z / 8 ∧ k / 2 % 2 = p ∧ k % 2 = y / 16) ∧ ∀ k', k' < 8 ∧ k' / 4 = z / 8 ∧ k' / 2 % 2 = p ∧ k' % 2 = y / 16 → k' = k := ⟨z / 8 * 4 + p * 2 + y / 16, by omega, by omega⟩
/-- **the 17th layer** (sets 8 and 9): 18 gathered words (two numbers each: half e/9, neighbour e%9) and zeros, three instructions with the small table; answer n (half n/16, output n%16) holds the convolution (its third number is a zero of the padding) -/
theorem last_layer (g : Nat → Nat → Nat → K) (w : Nat → Nat → Nat → K) (n : Nat) (hn : n < 32) :
    sum 3 (fun run => sum 16 (fun i => (if run * 8 + i / 2 < 18 ∧ (run * 8 + i / 2) / 9 = n / 16 then w (n % 16) (i % 2) ((run * 8 + i / 2) % 9) else 0) * (if run * 8 + i / 2 < 18 then g ((run * 8 + i / 2) / 9) ((run * 8 + i / 2) % 9) (i % 2) else 0)))
      = sum 9 (fun q => sum 2 (fun kd => w (n % 16) kd q * g (n / 16) q kd)) := by
  have c : n / 16 = 0 ∨ n / 16 = 1 := by omega
  rcases c with c | c <;> rw [c] <;> simp [sum] <;> grind
end
/-! the hand-over: set n = j*N + k (N sets a region, 10 or 8), two warps bring the input, two start the sets in turn, 16 read -/
inductive Act
  | bring (w j : Nat)   -- input warp w begins to write region j's input into buffer j%2
  | full (w j : Nat)
  | go (n : Nat)        -- set n is started, into columns n%4*128 ..
  | ready (n : Nat)
  | look (w n : Nat)    -- reading warp w begins to read it
  | freed (w n : Nat)
  | leave
open Act
def todo (J N : Nat) : Act → Prop
  | bring w j | full w j => w < 2 ∧ j < J
  | go n | ready n => n < J * N
  | look w n | freed w n => w < 16 ∧ n < J * N
  | leave => 0 < J
inductive Needs (J N : Nat) : Act → Act → Prop
  | bring_next (w j) : 1 ≤ j → Needs J N (bring w j) (full w (j - 1))
  | bring_wait (w j k) : 2 ≤ j → k < N → Needs J N (bring w j) (ready ((j - 2) * N + k))      -- rung(ready,j-2,k)
  | brings (w j) : Needs J N (full w j) (bring w j)
  | go_full (w n) : w < 2 → Needs J N (go n) (full w (n / N))                                  -- bar_wait(full+(j&1), ..)
  | go_freed (w n) : w < 16 → 4 ≤ n → Needs J N (go n) (freed w (n - 4))                       -- rung(freed,j,k-4)
  | go_next (n) : 2 ≤ n → Needs J N (go n) (go (n - 2))
  | goes (n) : Needs J N (ready n) (go n)
  | look_ready (w n) : Needs J N (look w n) (ready n)                                          -- bar_wait(ready+(j&1)*10+k, ..)
  | look_next (w n) : 1 ≤ n → Needs J N (look w n) (freed w (n - 1))
  | looks (w n) : Needs J N (freed w n) (look w n)
  | last (w k) : w < 16 → k < N → Needs J N leave (freed w ((J - 1) * N + k))
def rank (J N : Nat) : Act → Nat
  | bring _ j => 100 * (j * N) + 10
  | full _ j => 100 * (j * N) + 11
  | go n => 100 * n + 40
  | ready n => 100 * n + 50
  | look _ n => 100 * n + 60
  | freed _ n => 100 * n + 61
  | leave => 100 * (J * N) + 100
theorem down (J N : Nat) (hN : N = 8 ∨ N = 10) (a b : Act) (t : todo J N a) (h : Needs J N a b) : todo J N b ∧ rank J N b < rank J N a := by
  rcases hN with rfl | rfl <;> cases h <;> simp only [todo, rank] at t ⊢ <;> omega
def work (J N : Nat) (hN : N = 8 ∨ N = 10) : Work Act := ⟨todo J N, Needs J N, rank J N, down J N hN⟩
/-- **the new `alone` never gets stuck** -/
theorem never_stuck (J N : Nat) (hN : N = 8 ∨ N = 10) (fin : Act → Prop) (h : ∃ a, todo J N a ∧ ¬ fin a) : ∃ a, todo J N a ∧ ¬ fin a ∧ ∀ b, Needs J N a b → fin b := (work J N hN).never_stuck fin h
section
variable (J N : Nat) (hN : N = 8 ∨ N = 10) (fin : Act → Prop) (h : (work J N hN).Possible fin)
include h
/-- a region's input is written over only when all sets of the region that lay there are through -/
theorem input_not_too_early (w j k : Nat) (hj : 2 ≤ j) (hk : k < N) (f : fin (bring w j)) : fin (ready ((j - 2) * N + k)) := h.2 _ _ f (.bring_wait w j k hj hk)
/-- a set starts only when its region's input is there -/
theorem input_there (w n : Nat) (hw : w < 2) (f : fin (go n)) : fin (full w (n / N)) := h.2 _ _ f (.go_full w n hw)
/-- a set's columns are used again (four sets later) only when all sixteen warps have read them -/
theorem answers_not_too_early (w n : Nat) (hw : w < 16) (hn : 4 ≤ n) (f : fin (go n)) : fin (freed w (n - 4)) := h.2 _ _ f (.go_freed w n hw hn)
/-- answers are read only when the unit is through with their set -/
theorem answers_there (w n : Nat) (f : fin (look w n)) : fin (ready n) := h.2 _ _ f (.look_ready w n)
theorem freed_back (w n : Nat) (f : fin (freed w n)) : ∀ n', n' ≤ n → fin (freed w n') := by
  have key : ∀ d, d ≤ n → fin (freed w (n - d)) := by
    intro d; induction d with
    | zero => intro _; exact f
    | succ d ih => intro l; have a := h.2 _ _ (h.2 _ _ (ih (by omega)) (.looks _ _)) (.look_next _ _ (by omega)); rw [show n - d - 1 = n - (d + 1) by omega] at a; exact a
  intro n' l; have a := key (n - n') (by omega); rw [show n - (n - n') = n' by omega] at a; exact a
theorem freed_ready (w n : Nat) (f : fin (freed w n)) : fin (ready n) := h.2 _ _ (h.2 _ _ f (.looks _ _)) (.look_ready _ _)
theorem go_long_ago (w n n' : Nat) (hw : w < 16) (l : n' + 4 ≤ n) (f : fin (go n)) : fin (freed w n') := freed_back J N hN fin h w (n - 4) (h.2 _ _ f (.go_freed w n hw (by omega))) n' (by omega)
theorem full_back (w j j' : Nat) (l : j' ≤ j) (f : fin (full w j)) : fin (full w j') := by
  have key : ∀ d, d ≤ j → fin (full w (j - d)) := by
    intro d; induction d with
    | zero => intro _; exact f
    | succ d ih => intro l; have a := h.2 _ _ (h.2 _ _ (ih (by omega)) (.brings _ _)) (.bring_next _ _ (by omega)); rw [show j - d - 1 = j - (d + 1) by omega] at a; exact a
  have a := key (j - j') (by omega); rw [show j - (j - j') = j' by omega] at a; exact a
/-! every wait looks at a parity only; set n = j*N + k has the bells (j%2)*10+k -/
/-- a starting warp before set j*N+k: bar_wait(full+(j&1), (j>>1)&1), rung by two warps -/
theorem bell_full (j k m : Nat) (hk : k < N) (hm : j / 2 < m) (here : j < 2 ∨ fin (go (j * N + k - 2))) (not_yet : ¬ fin (go (j * N + k))) :
    phases 2 (fun w => tally (fun i => fin (full w (2 * i + j % 2))) m) % 2 ≠ j / 2 % 2 ↔ ∀ w, w < 2 → fin (full w j) := by
  have r := (work J N hN).bell fin h (go (j * N + k)) 2 (j / 2) m (by decide) hm (fun w i => full w (2 * i + j % 2)) not_yet
    (fun w _ i f => full_back J N hN fin h w _ _ (by omega) f)
    (fun w hw => by
      rcases here with c | f
      · exact Or.inl (by omega)
      · by_cases c : j < 2
        · exact Or.inl (by omega)
        · exact Or.inr (full_back J N hN fin h w _ _ (by rcases hN with rfl | rfl <;> omega) (h.2 _ _ f (.go_full w _ hw))))
    (fun w _ f => by
      rw [show 2 * (j / 2 + 1) + j % 2 = j + 2 by omega] at f
      have a := h.2 _ _ (h.2 _ _ f (.brings _ _)) (.bring_wait w (j + 2) k (by omega) hk)
      rw [show j + 2 - 2 = j by omega] at a; exact h.2 _ _ a (.goes _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
theorem ready_step (n : Nat) (f : fin (ready (n + 2 * N))) : fin (ready n) := freed_ready J N hN fin h 0 n (go_long_ago J N hN fin h 0 _ n (by decide) (by rcases hN with rfl | rfl <;> omega) (h.2 _ _ f (.goes _)))
/-- a reading warp before set j*N+k: bar_wait(ready+(j&1)*10+k, (j>>1)&1) -/
theorem bell_ready (w j k m : Nat) (hw : w < 16) (hm : j / 2 < m) (here : j * N + k = 0 ∨ fin (freed w (j * N + k - 1))) (not_yet : ¬ fin (look w (j * N + k))) :
    phases 1 (fun _ => tally (fun i => fin (ready ((2 * i + j % 2) * N + k))) m) % 2 ≠ j / 2 % 2 ↔ fin (ready (j * N + k)) := by
  have r := (work J N hN).bell1 fin h (look w (j * N + k)) (j / 2) m hm (fun i => ready ((2 * i + j % 2) * N + k)) not_yet
    (fun i f => by rw [show (2 * (i + 1) + j % 2) * N + k = (2 * i + j % 2) * N + k + 2 * N by rcases hN with rfl | rfl <;> omega] at f; exact ready_step J N hN fin h _ f)
    (by
      by_cases c : j < 2
      · exact Or.inl (by omega)
      · rcases here with e | f
        · exact absurd e (by rcases hN with rfl | rfl <;> omega)
        · exact Or.inr (freed_ready J N hN fin h w _ (freed_back J N hN fin h w _ f _ (by rcases hN with rfl | rfl <;> omega))))
    (fun f => h.2 _ _ (go_long_ago J N hN fin h w _ (j * N + k) hw (by rcases hN with rfl | rfl <;> omega) (h.2 _ _ f (.goes _))) (.looks _ _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
/-- an input warp before region j+2: rung(ready, j, k) -/
theorem bell_ready_bring (w j k m : Nat) (hw : w < 2) (hk : k < N) (hm : j / 2 < m) (here : fin (full w (j + 1))) (not_yet : ¬ fin (bring w (j + 2))) :
    phases 1 (fun _ => tally (fun i => fin (ready ((2 * i + j % 2) * N + k))) m) % 2 ≠ j / 2 % 2 ↔ fin (ready (j * N + k)) := by
  have r := (work J N hN).bell1 fin h (bring w (j + 2)) (j / 2) m hm (fun i => ready ((2 * i + j % 2) * N + k)) not_yet
    (fun i f => by rw [show (2 * (i + 1) + j % 2) * N + k = (2 * i + j % 2) * N + k + 2 * N by rcases hN with rfl | rfl <;> omega] at f; exact ready_step J N hN fin h _ f)
    (by
      by_cases c : j < 2
      · exact Or.inl (by omega)
      · right
        have a := h.2 _ _ (h.2 _ _ (full_back J N hN fin h w _ j (by omega) here) (.brings _ _)) (.bring_wait w j k (by omega) hk)
        rw [show 2 * (j / 2 - 1) + j % 2 = j - 2 by omega]; exact a)
    (fun f => by
      rw [show 2 * (j / 2 + 1) + j % 2 = j + 2 by omega] at f
      have a := h.2 _ _ (h.2 _ _ f (.goes _)) (.go_full w _ hw)
      rw [show ((j + 2) * N + k) / N = j + 2 by rcases hN with rfl | rfl <;> omega] at a; exact h.2 _ _ a (.brings _ _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
/-- a starting warp before set j*N+k+4: rung(freed, ..), rung by sixteen warps -/
theorem bell_freed (j k m : Nat) (hm : j / 2 < m) (here : j * N + k + 2 < 4 ∨ fin (go (j * N + k + 2))) (not_yet : ¬ fin (go (j * N + k + 4))) :
    phases 16 (fun w => tally (fun i => fin (freed w ((2 * i + j % 2) * N + k))) m) % 2 ≠ j / 2 % 2 ↔ ∀ w, w < 16 → fin (freed w (j * N + k)) := by
  have r := (work J N hN).bell fin h (go (j * N + k + 4)) 16 (j / 2) m (by decide) hm (fun w i => freed w ((2 * i + j % 2) * N + k)) not_yet
    (fun w _ i f => freed_back J N hN fin h w _ f _ (by rcases hN with rfl | rfl <;> omega))
    (fun w hw => by
      by_cases c : j < 2
      · exact Or.inl (by omega)
      · rcases here with e | f
        · exact absurd e (by rcases hN with rfl | rfl <;> omega)
        · exact Or.inr (go_long_ago J N hN fin h w _ _ hw (by rcases hN with rfl | rfl <;> omega) f))
    (fun w _ f => h.2 _ _ (freed_ready J N hN fin h w _ (freed_back J N hN fin h w _ f (j * N + k + 4) (by rcases hN with rfl | rfl <;> omega))) (.goes _))
  rw [show 2 * (j / 2) + j % 2 = j by omega] at r; exact r
/-- the closing warp before it gives the columns back: the last region's bells -/
theorem bell_last (k m : Nat) (hJ : 1 ≤ J) (hk : k < N) (hm : (J - 1) / 2 < m) (here : fin (go (J * N - 2))) :
    phases 16 (fun w => tally (fun i => fin (freed w ((2 * i + (J - 1) % 2) * N + k))) m) % 2 ≠ (J - 1) / 2 % 2 ↔ ∀ w, w < 16 → fin (freed w ((J - 1) * N + k)) := by
  have r := Second.bell fin 16 ((J - 1) / 2) m (by decide) hm (fun w i => freed w ((2 * i + (J - 1) % 2) * N + k))
    (fun w _ i f => freed_back J N hN fin h w _ f _ (by rcases hN with rfl | rfl <;> omega))
    (fun w hw => by
      by_cases c : J < 3
      · exact Or.inl (by omega)
      · exact Or.inr (go_long_ago J N hN fin h w _ _ hw (by rcases hN with rfl | rfl <;> omega) here))
    (fun w _ f => by have t := (h.1 _ f).2; rcases hN with rfl | rfl <;> omega)
  rw [show 2 * ((J - 1) / 2) + (J - 1) % 2 = J - 1 by omega] at r; exact r
end
end Halves
end Second

#print axioms Second.Planar.layers_once
#print axioms Second.Planar.window_right
#print axioms Second.Planar.first_class
#print axioms Second.Planar.before_is_last_user
#print axioms Second.Planar.nobody_before
#print axioms Second.Planar.ring_apart
#print axioms Second.Planar.before_small
#print axioms Second.Planar.down
#print axioms Second.Planar.never_stuck
#print axioms Second.Planar.input_not_too_early
#print axioms Second.Planar.input_there
#print axioms Second.Planar.firsts_not_too_early
#print axioms Second.Planar.bent_not_too_early
#print axioms Second.Planar.bent_there
#print axioms Second.Planar.second_needs
#print axioms Second.Planar.third_needs
#print axioms Second.Planar.overlap_waits
#print axioms Second.Planar.answers_there
#print axioms Second.Planar.answers_not_too_early
#print axioms Second.Planar.run_words
#print axioms Second.Planar.run3_is_convolution
#print axioms Second.Planar.run3_places
#print axioms Second.Planar.run3_windows
#print axioms Second.Planar.groups_add
#print axioms Second.Planar.groups_are_convolution
#print axioms Second.Planar.before_near
#print axioms Second.Planar.lays
#print axioms Second.Planar.bents_back
#print axioms Second.Planar.bent_done
#print axioms Second.Planar.took_done
#print axioms Second.Planar.around
#print axioms Second.Planar.first_of
#print axioms Second.Planar.same_before
#print axioms Second.Planar.number
#print axioms Second.Planar.done_step
#print axioms Second.Planar.done_two
#print axioms Second.Planar.tooks_back
#print axioms Second.Planar.bell_done_bend
#print axioms Second.Planar.lay_starts
#print axioms Second.Planar.saw_starts
#print axioms Second.Planar.starts_back
#print axioms Second.Planar.saws_back
#print axioms Second.Planar.start_saw
#print axioms Second.Planar.firsts_back
#print axioms Second.Planar.refills_back
#print axioms Second.Planar.bell_first_bend
#print axioms Second.Planar.bell_first_fill
#print axioms Second.Planar.bell_input
#print axioms Second.Planar.saw_pair
#print axioms Second.Planar.bell_seen
#print axioms Second.Planar.group_bent
#print axioms Second.Planar.bell_bent
#print axioms Second.Planar.two_regions
#print axioms Second.Planar.bell_passed
#print axioms Second.Planar.bell_through
#print axioms Second.Planar.tooks_region
#print axioms Second.Planar.read_long_ago
#print axioms Second.Planar.bell_read
#print axioms Second.Planar.bell_last
#print axioms Second.alone_columns
#print axioms Second.alone_columns_22
#print axioms Second.Halves.slot_is
#print axioms Second.Halves.slots_apart
#print axioms Second.Halves.slot_back
#print axioms Second.Halves.half_start
#print axioms Second.Halves.half_is_convolution
#print axioms Second.Halves.sets_once
#print axioms Second.Halves.last_layer
#print axioms Second.Halves.down
#print axioms Second.Halves.never_stuck
#print axioms Second.Halves.input_not_too_early
#print axioms Second.Halves.input_there
#print axioms Second.Halves.answers_not_too_early
#print axioms Second.Halves.answers_there
#print axioms Second.Halves.freed_back
#print axioms Second.Halves.freed_ready
#print axioms Second.Halves.go_long_ago
#print axioms Second.Halves.full_back
#print axioms Second.Halves.bell_full
#print axioms Second.Halves.ready_step
#print axioms Second.Halves.bell_ready
#print axioms Second.Halves.bell_ready_bring
#print axioms Second.Halves.bell_freed
#print axioms Second.Halves.bell_last
