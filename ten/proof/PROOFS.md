# What is proven about the second writing of the two readers
24 December 2026. Lean 4.37.1 and the public TurboLean, nothing beyond Lean's own library. In `lean/`: `Second.lean` (202 statements), `Third.lean` (84, the start of the planar net as it is since 15:28), `Rewrite.lean` (43, from the first writing) and, since 23:58 UTC, `Fourth.lean` (27, the A100's wide 3D step, section 11) and, since 25 December, 00:45 UTC, `Fifth.lean` (10, a level of the A100's way up as one convolution, section 12). **All of them hold in exact arithmetic; what rounding does is measured, not proven** (last section).

Read against the programs of this folder: `flow.cu` (15:09), `unit.h` (15:40), `base.h` (13:10), `ten.cu` (14:35), `ten.py` (15:40), `alone` and `two` of `start.cu` and `start.py` (15:39; unchanged since 15:28), and `stem`, `strips` and `look0` of `begin.cu` (15:12). Compared last at 15:42 UTC. `start_v1.cu` is the start of 14:30, `flow_v2.cu` the flow before 15:09; what is said about them is kept because it was asked for and because other steps are built the same way.

Check it: in `lean/`, `lake build`, then `turbo-lean check` on each of the five files. Without working it out again: `turbo-lean --cache-dir EMPTY import --trust-domain trusted --allow-unattested-trusted proofs.tlpack`, then the same checks with `--cache-dir EMPTY`. No `sorry`, no `native_decide`, no axioms of our own; `#print axioms` at the end of each file shows only Lean's three (`propext`, `Classical.choice`, `Quot.sound`).

## 1. Layers side by side
- `flat_is_deep`: the picture-wise convolution with several layers side by side gives, in part e of picture i, exactly layer i*m+e of the convolution over depth; for every number of layers, step, padding and g (ten.py, class Conv (L, step, pad, imgs, m, off))
- `answer_is_there`: every layer of the answer has a picture and a part: o/m and o%m (class Conv, Stack)
- `laid_down`: every place of every picture gets exactly one layer: the right one, or zeros where the stack has none (ten.cu `apply` (to, zeros), under the two conditions `applyx` asks for)
- `three_pictures`: a layer goes to at most three pictures (ten.cu `apply`, y[3])
- `two_zeros`: a thread has at most two places to fill with zeros (ten.cu `apply`, e[2])
- `padding_not_counted`: averages count every real layer of every place once and padding never (ten.cu `gather`, `deep`)

## 2. The shifted start reads the neighbour
- `reads_neighbour`: row r of tile k with the start moved by q/3 lines and q%3 places reads exactly neighbour q, in the right layer, and never leaves the box; any number of tiles in a box (flow.cu lines 212-216 and 380-384 (BW, BOX); start_v1.cu `alone` (2 x 2 tiles) and the second convolution of `two` (one tile))
- `loaders_once`: the loading threads write every piece of the box once (flow.cu, loaders (ST, KL))
- `column_box`: the box laid down column by column (24 a column): row r of instruction k is column (k*128+r)/24, line (k*128+r)%24, and reads neighbour q from exactly where it was put; largest index 305 of 312 (start_v1.cu `two`, k*128+q%3*CS+q/3)
- `column_box_onto`: the two instructions' rows hold all 18 x 10 places wanted (start_v1.cu `two`)
- `box_filled`: the 240 places brought go to 240 different spots, all inside the box (start_v1.cu `two`, loading warp (at=k%12*CS+k/12))
- `rows_of_lanes`: every lane of the bending warps has one row, every row one lane (start_v1.cu `two`, r=w/4*128+w%4*32+t%32)
- `stem_box`: a tile of 32 lines x 8 places as 256 columns: the same (begin.cu `stem`)
- `strip_start`: the first level laid down in strips, even and odd places apart: all nine starts read the neighbour and stay inside the 18 lines x 9 places of a strip's box (begin.cu `strips`, `look0` (v=px+q%3, (v+1)%2, v/2))

## 3. Every product once
- `region1_is_convolution`: after a region's instructions every answer holds every product once, whatever turning start c0, k0; what lay in the unit's memory before is gone, so only the first instruction for an answer replaces (flow.cu lines 208-216 and 376-384; every layer goes this way since 15:09)
- `region3_is_convolution`: the same when one instruction fills up to three layers of answers, also at the first and last layer (flow_v2.cu lines 196-212, RK = 3, no longer used. Needs an order the handbook does not promise, see `order_not_promised`)
- `one_instruction`: what one instruction reads: the right 16 inputs, layer and neighbour (flow.cu, unit(...))
- `run1_is_convolution`: the first convolution in runs of layers: every product once, zeros above and below the stack (start_v1.cu `two`, first convolution; weights: start_v1.py `firsts2`, `table`)
- `two_is_convolution`: the second convolution in `two`'s own order (add to the layers that have something, replace the others, then eight neighbours) gives the convolution (start_v1.cu lines 103-108, no longer used; weights: start_v1.py `seconds2`. **Needs an order the handbook does not promise, see `order_not_promised`**)
- `two_with_slots`: the same with the real slots of the bent numbers (half n%2, slot z%6) (start_v1.cu `two`)
- `layer2_is`: layer by layer that order leaves the same as flow.cu's order (start_v1.cu lines 103-107)
- `slot_holds`: the slot the unit reads for layer z holds layer z (start_v1.cu, (k&1)*GL+z-g*GL)
- `columns_apart`: the two convolutions' answers never share a column of the unit's memory (start_v1.cu, col and to1)
- `depth_is_convolution`: the six instructions for four layers of answers are the depth convolution: every product once, the first one replaces, zeros beyond the stack (begin.cu `deep4`; weights: begin.py `deepz`)
- `flow_one_keeps`: any two instructions of a region either share no column of the unit's memory or have the same start and width, so the handbook promises their order (flow.cu, all layers since 15:09)
- `start_keeps`: the same (start_v1.cu: first convolution of `two`; `alone`)
- `look0_keeps`: the same (begin.cu `look0`)
- `order_not_promised`: **here it is not so**: the replacing instruction and the adding ones behind it have another start and width (both no longer used: flow_v2.cu lines 205-208 (RK = 3), start_v1.cu lines 103-107)
- `window_is_convolution`: **a safe form**: a window of M answer layers whose instructions all have the same start and width, the weights between zeros: every product once, the first instruction replaces (not in the code yet; `deep4` in begin.cu is this without neighbours)
- `one_layer_at_a_time`: the same for M = 1 with the weight tables flow.cu already has: one answer layer at a time, three input layers, nine neighbours each (a proposal, not needed now: flow.cu went to one layer of answers an instruction, start.cu to windows that wait)
- `window_table`: where the zeros and the three layer steps lie in such a table (the same)
- `windows_keep`: windows side by side keep the handbook's order (the same)
- `unit_elsewhere`: an instruction changes nothing outside its own columns, so other layers' instructions may come in between (unit.h `unit`)

## 4. Every place once
- `places_onto`: every place of every layer, square and part of the outputs lies in one region, tile and row (flow.cu `spot`, `rest`, `base`)
- `places_once`: and in no other (the same)
- `units_once`: the split i*items/n to (i+1)*items/n gives every region to exactly one unit (flow.cu, start.cu, begin.cu: i0, i1)
- `cut_once`: the same for any cut whose borders only go up (the same)
- `next_is_spot`: the short way to the next region gives the same region, start c0 and k0 as working it out anew (flow.cu `next`)

## 5. Sums
- `add96_is`: 96-bit adding with carry is adding, and its three pieces stay 32 bits (flow.cu, start.cu `add96`)
- `add96_all`: all squares of a thread one after the other: the true total (flow.cu, start.cu)
- `never_round`: at most 2^22 numbers a group: far below 2^96 and, handed in, far below 2^63 (flow.cu, base.h)
- `two_totals`: the total comes back exactly from the two halves handed in (base.h `finish`)
- `pieces96`: what is handed in are the two halves of the three pieces (flow.cu, `hand_over`)
- `four_rows`: four rows added in 32 bits, coming round if need be, give the true signed sum (flow.cu, s8[8])
- `fewer_rows`: the last, shorter turn too (flow.cu)
- `quick_test`: if no running sum of squares reached 2^58, no number was 8192 or more: the quick test misses nothing (base.h `seen`, flow.cu f>>26)
- `each_look`: looking after every row, nothing can come round unseen (base.h)
- `look_every_two`: looking after every two rows is enough (flow.cu, if(u&1))
- `pairs_look`: the same for a whole column of numbers (flow.cu)
- `clipped_is_seen`: a number too large even for 32 bits is always seen (flow.cu, __float2int_rn)
- `mark`: the mark f>>26 says exactly whether the sum reached 2^58 (base.h, flow.cu)
- `marks`: joined marks lose none (flow.cu, f|=)
- `small_enough`: a number below 8192 becomes a whole number below 2^29 (base.h, UP)
- `huge_is`: the slow test looks at two 16-bit numbers at once and is right for both kinds (base.h `huge`)
- `near16_is`: rounding to 16 bits on the bits: the nearest, halves to even (base.h `near16`)
- `chunks_any_order`: a total depends only on the chunks, not on their order (start.cu `fix16`, `fix32`, flow.cu `whole64` (second kernel), begin.cu `piece`, start_v1.cu `whole`)
- `pour_is`: a thread's three pieces hold the sum of its chunks (the same)
- `handed_in`: all threads together hand in the sum over all chunks (start.cu, start_v1.cu `hand_over`; flow.cu sum[..])
- `same_total`: the same chunks dealt out in two different ways give the same total: a square's averages are the same bytes whatever stands beside it (start.cu, flow.cu, begin.cu)
- `chunk_once`: which numbers a chunk holds is worked out from the place in the square alone; every layer of every place is in one chunk only (start_v1.cu `two`, reading warps)
- `chunk_onto`: and in at least one (the same)
- `chunk_fits`: a chunk whose squares stay below 2^30 is at most 2^62 after times 2^32 and rounding: it fits a signed 64-bit number (start.cu `whole16` and `alone`, flow.cu far, start_v1.cu `whole`: < 1073741824.f)
- `chunks_never_round`: the 96-bit total of all chunks can't come round (the same)
- `sum_against_squares`: a chunk's sum is small when its squares are (the same, times 2^16)

## 6. The hand-over
- `Work.never_stuck`: if waiting never goes round in a circle, something can always go on (the frame for all steps below)
- `parity_is_enough`: a bell's parity tells the truth as long as no member is a whole phase ahead (unit.h `bar_wait`)
- `Work.bell`: the same seen from the waiting thread; every wait below is checked with it (unit.h)
- `Flow.never_stuck`: flow.cu never gets stuck, for any number of loaders, readers, regions, 1 or 2 parts of the unit's memory, weights that stay or run past in 2 or more buffers (flow.cu)
- `Flow.inputs_not_too_early`: a half of the inputs is written again only when the unit is done with it (flow.cu, empty)
- `Flow.inputs_there`: the unit reads inputs only when all loaders have written them (full)
- `Flow.answers_not_too_early`: answers are replaced only when all readers have read them (freed)
- `Flow.answers_there`: readers read only finished regions (done)
- `Flow.weights_not_too_early`: a buffer of weights is filled again only when the piece in it has been used (used)
- `Flow.weights_there`: a piece starts only when its weights have come (got)
- `Flow.given_back_last`: the unit's memory is given back last (flow.cu lines 226 and 394)
- `Flow.bell_empty`: every wait looks at the right parity: empty (flow.cu lines 102 and 279)
- `Flow.bell_full`: full (lines 208 and 376)
- `Flow.bell_done`: done (lines 147 and 317)
- `Flow.bell_freed`: freed (lines 205 and 373)
- `Flow.bell_got`: got (lines 209 and 377)
- `Flow.bell_used`: used (lines 223 and 391)
- `Start.never_stuck`: `two` never gets stuck, for 15 to 18 layers (start_v1.cu `two`)
- `Start.shapes`: these are exactly the shapes its handle takes on (start_v1.cu `twox`)
- `Start.both_sets`: then both sets of reading warps have a layer in every range (start_v1.cu, freed)
- `Start.fourteen_would_wait`: with 14 layers one set would have none in the last range and the step would hang; the handle refuses it (start_v1.cu `twox`, (D-1)%GL<2)
- `Start.input_not_too_early`: input: written again only when the unit has read it (xempty)
- `Start.input_there`: read only when it is there (xfull)
- `Start.firsts_not_too_early`: first convolution's answers: replaced only when all bending warps have read them (yfree)
- `Start.firsts_there`: read only when finished (yready)
- `Start.bent_not_too_early`: bent numbers: written again only when the unit is done with every layer that lay there (aempty)
- `Start.bent_there`: read only when all warps have written (afull)
- `Start.answers_not_too_early`: second convolution's answers: replaced only when both sets have read the layers of that range (freed)
- `Start.answers_there`: a layer is read only when every input layer that adds to it is through (done)
- `Start.replaced`: the answers a run replaces lie in its own range (freed+g)
- `Start.given_back_last`: the unit's memory is given back last (start_v1.cu line 110)
- `Start.bell_xempty`: every wait looks at the right parity: xempty (start_v1.cu line 111)
- `Start.bell_xfull`: xfull (line 96)
- `Start.bell_yready`: yready (line 78)
- `Start.bell_yfree`: yfree (line 96)
- `Start.bell_aempty`: aempty (line 78)
- `Start.bell_afull`: afull (line 102)
- `Start.bell_done`: done (line 89)
- `Start.bell_freed`: freed (line 102)
- `Alone.never_stuck`: `alone` never gets stuck (start_v1.cu `alone`)
- `Alone.input_not_too_early`: its input is written again only when all 8 runs are through (empty)
- `Alone.input_there`: and read only when it is there (full)
- `Alone.answers_not_too_early`: a set's answers are replaced only when its four warps have read them (freed)
- `Alone.answers_there`: and read only when finished (ready)
- `Alone.bell_empty`: every wait looks at the right parity: empty (start_v1.cu line 58)
- `Alone.bell_full`: full (line 52)
- `Alone.bell_ready`: ready (line 46)
- `Alone.bell_freed`: freed (line 52)

## 7. Steps that change places, and the distance to today's maps
- `shift_cancels`: a convolution's shift cancels in an average per channel: distance from the mean unchanged (ten.py `stage`, `start2` (bias left out))
- `shift_spread`: and the spread unchanged (the same)
- `leaky`: LeakyReLU is max(y, .01 y), for every slope up to 1 (base.h `bend`)
- `mean_then_1x1`: the mean of 2 x 2 and a 1x1 convolution behind it are one 2 x 2 convolution with a quarter of the weights (ten.py `skip`)
- `larger_after_1x1`: enlarging and the 1x1 convolution behind it may change places; the channels kept from the way down go through their own part of it (ten.py `larger`, ten.cu `larger`)
- `again_same`: an answer of the first convolution is the same in whatever run, box or region it is worked out: worked out again = stored (start_v1.cu: `alone`, then `two`)
- `run_of_layers`: 16 of a place's 24 numbers, read from place 0 or 8, give every layer of a run its three input layers (start_v1.cu `from8`, start_v1.py `firsts2`; begin.cu `stem`, `look0`)
- `runs_fit`: the runs of `two` (up to 20 layers) and `alone` (12 to 22 layers) never need more than those 16 (start_v1.cu)
- `between`: |new - today| <= |new - exact| + |today - exact| (how the measured distances are read)
- `between_all`: the same added up over a map (the same)
- `roundings`: the same work in the same order with fewer roundings to 16 bits: 7, 4, 4 for a planar block (today, first, second writing), 6, 4, 3 for the planar net's first two convolutions, 5, 5, 4 for a deep block (ten.py `cn`, `stage`, `res`, `chain`; start_v1.cu `two`. The lists of steps are typed in by hand from reading the programs)

## 8. Three wrong statements
- `planted_neighbour`: lines and columns turned round in a neighbour's start: false (Wrong.lean, wrong_neighbour)
- `planted_carry`: 96-bit adding without the first carry: false (Wrong.lean, wrong_carry)
- `planted_layers`: both sets have a layer in every range with 14 layers: false (Wrong.lean, wrong_layers)

**Helper statements** (sums, loops, "done earlier too"; nothing of their own to say): `sum_congr`, `sum_zero`, `sum_add`, `sum_mul`, `sum_swap`, `sum_split`, `sum_pairs`, `sum_one`, `sum_match`, `sum_turn`, `fill_is`, `digit`, `digit_next`, `up_to`, `loop_view`, `loop_none`, `loop_only`, `loop_same`, `loop_add`, `loop_good`, `loop_true`, `nine`, `covers`, `cell_unit`, `pieces_of_8`, `unit_same`, `unit_split`, `loop_split`, `singles`, `start_layer`, `loop_first`, `loop_both`, `slots`, `slot_read`, `six_add`, `sum_single`, `first_of_all`, `fold_round`, `sum_at_most`, `square_or`, `huge_halves`, `signs_off`, `top_bits`, `pour_small`, `Work.start`, `Work.step`, `nsum_between`, `tally_is`, `bell`, `Work.bell1`, `Flow.down`, `Flow.runs_back`, `Flow.starts_back`, `Flow.loads_back`, `Flow.reads_back`, `Flow.asks_back`, `Flow.region_mono`, `Flow.region_step`, `Start.down`, `Start.need`, `Start.todo_of`, `Start.firsts_back`, `Start.starts_back`, `Start.seconds_back`, `Start.layers_back`, `Start.through_back`, `Start.laid_back`, `Start.brought_back`, `Start.last_back`, `Start.last_needs`, `Start.enter_needs`, `Alone.down`, `Alone.through_back`, `Alone.starts_back`, `Alone.brought_back`, `sum_times`.

## 9. The start of the planar net as it is now: both convolutions, `two` (Third.lean)
- `Planar.run_words`: the words taken for a run hold its numbers 3m .. 3m+4 of three places, in two whole words and one half (start.cu `two`, loading warps, b=(m&1?(3*m-1)/2:3*m/2)-4*h)
- `Planar.run3_is_convolution`: first convolution, three layers of answers from five layers x three places at once: every product once, nothing left of before (start.cu, last thread; start.py `two_table`)
- `Planar.run3_places`: the moved starts read the neighbours, inside the 20 lines x 12 places brought (A+k*128+d*QE)
- `Planar.run3_windows`: two runs in turn, their windows share nothing with one another or with the second convolution's (col+(r&1)*96+k*48, col+192+..)
- `Planar.layers_once`: the 17 groups take every layer once (1 4 7 .. 16, 2 5 .. 14, 0 3 .. 15) (`layer_of`)
- `Planar.window_right`: a group's window is exactly the answers that need its layer (max(z-1,0), order<T>(z%16?48:32))
- `Planar.first_class`: the first six windows cover all 17 answers and share nothing: so they may replace (unit_in(.., g>5||q>0))
- `Planar.groups_are_convolution`: second convolution in that order: every answer holds every product once, nothing left of before (start.cu, warps 16 to 18; weights: start.py `seconds2`)
- `Planar.overlap_waits`: **of two groups whose windows overlap the later one starts only when the earlier one is through**: the handbook's rule on order isn't needed between groups (passed(j,k), passed(j,k+1), passed(j,5+k), passed(j,6+k))
- `Planar.before_is_last_user`: the group a bending warp waits for is the one that used its buffer last (`buffer_of`, passed(..) in warps 0 to 5)
- `Planar.nobody_before`: where it waits for none, nobody has used the buffer (the same)
- `Planar.ring_apart`: two groups share a buffer only a whole turn of the ring apart (`buffer_of`)
- `Planar.never_stuck`: this hand-over never gets stuck (all waits of `two`)
- `Planar.input_not_too_early`: half a region's input is written over only when its three runs of the region before are through (first+3*h+v)
- `Planar.input_there`: a run starts only when its input is there (input+m/3)
- `Planar.firsts_not_too_early`: a run's answers are replaced only when all six warps have read them (seen+(r&1))
- `Planar.bent_not_too_early`: a buffer of bent numbers is written over only when its group is through (passed(..))
- `Planar.bent_there`: a group starts only when its layer is laid down (bent+(j&1)*6+k)
- `Planar.answers_there`: answers are read only when every group that adds to them is through (passed(j,11+k))
- `Planar.answers_not_too_early`: and replaced only when all four warps have read them (read+((j-1)&1)*6+k)
- `Planar.bell_first_bend`: every wait of `two` looks at the right parity: a run is through, before it is read (first+m)
- `Planar.bell_first_fill`: the same, before its input is written over (first+3*h+v)
- `Planar.bell_input`: input (input+m/3)
- `Planar.bell_seen`: seen (seen+(r&1))
- `Planar.bell_bent`: bent (bent+(j&1)*6+k)
- `Planar.bell_done_bend`: a group is through, before its buffer is written over (done, warps 0 to 5)
- `Planar.bell_passed`: the same, before an overlapping group (done, warps 16 to 18)
- `Planar.bell_through`: the same, before the answers are read (done, warps 8 to 15)
- `Planar.bell_read`: read (this one needs that three warps take the groups in turn, as they do) (read)
- `Planar.bell_last`: the last region's, before the columns are given back (the same) (last thread)
- `alone_columns`: the older `alone`: a run stays inside its 160 columns up to 20 layers (start_v1.cu, to=col+n%SETS*160)
- `alone_columns_22`: and not with 21 or 22, which its handle let through (start_v1.cu `alonex`)

## 10. The averages alone as they are now, `alone` (Third.lean)
- `Halves.slot_is`: where a place of a line lies: the program's own formula (start.cu `slot`)
- `Halves.slots_apart`: no two of the 34 x 18 places brought share an entry, none leaves the box (start.cu `alone`, at=(y+1)*24+slot(x))
- `Halves.half_start`: the even and the odd places of a line apart: the moved start reads exactly the neighbour (B0+(q/3*24+slot((k>>1&1)+q%3-1)))
- `Halves.half_is_convolution`: after a set's nine instructions its eight layers hold the convolution, nothing left of before (start.cu `alone`; start.py `alone_table`)
- `Halves.sets_once`: sets 0 to 7 cover 16 layers x 2 halves x 32 lines once ((k>>2), (k>>1&1), (k&1))
- `Halves.last_layer`: layer 16 from the gathered words with three instructions: the convolution (S+AB, A2; `alone_table`)
- `Halves.never_stuck`: this hand-over never gets stuck (all waits of `alone`)
- `Halves.input_not_too_early`: input is written over only when all sets of the region that lay there are through (rung(ready,j-2,k))
- `Halves.input_there`: a set starts only when its input is there (full+(j&1))
- `Halves.answers_not_too_early`: a set's columns are used again only when all sixteen warps have read them (rung(freed,j,k-4))
- `Halves.answers_there`: answers are read only when the unit is through (ready+(j&1)*10+k)
- `Halves.bell_full`: every wait of `alone` looks at the right parity: full (full)
- `Halves.bell_ready`: ready, before reading (ready)
- `Halves.bell_ready_bring`: ready, before the input is written over (rung(ready,j-2,k))
- `Halves.bell_freed`: freed (rung(freed,j,k-4))
- `Halves.bell_last`: freed, before the columns are given back (last lines)

Helper statements: `Planar.before_small`, `Planar.down`, `Planar.second_needs`, `Planar.third_needs`, `Planar.groups_add`, `Planar.before_near`, `Planar.lays`, `Planar.bents_back`, `Planar.bent_done`, `Planar.took_done`, `Planar.around`, `Planar.first_of`, `Planar.same_before`, `Planar.number`, `Planar.done_step`, `Planar.done_two`, `Planar.tooks_back`, `Planar.lay_starts`, `Planar.saw_starts`, `Planar.starts_back`, `Planar.saws_back`, `Planar.start_saw`, `Planar.firsts_back`, `Planar.refills_back`, `Planar.saw_pair`, `Planar.group_bent`, `Planar.two_regions`, `Planar.tooks_region`, `Planar.read_long_ago`, `Halves.slot_back`, `Halves.down`, `Halves.freed_back`, `Halves.freed_ready`, `Halves.go_long_ago`, `Halves.full_back`, `Halves.ready_step`.

## 11. The A100's wide 3D step, `flown` in ../a100/flow80.cu (Fourth.lean, 27 statements, 24 December, 23:58 UTC)
- `Flown.rows_right`: the four registers that hold rows of places: every matrix instruction of a run finds the row it needs, although each row is loaded once and used up to three times (`mult`, q, b, y, places(..))
- `Flown.rows_once`, `Flown.loads_18`: in every step the four rows of answers come once each; 18 loads a turn instead of 36
- `Flown.neighbour_is`, `Flown.neighbours_once`: the weights' neighbour s%3*3+s/3 is the one the places are moved by, each of the nine once
- `Flown.leaves_right`, `Flown.last_right`: **a layer of answers leaves its register slot with every product once**: layers z-1, z, z+1 of the inputs with their own weights, nothing beyond the stack, for every number of layers (`M_`, shift, `gone`, `leave`)
- `Flown.starts_empty`, `Flown.two_layers`: a slot starts with nothing of an earlier answer in it; the same for stacks of two layers
- `Flown.reads_neighbour`, `Flown.places_once`, `Flown.asked_once`: where a place and its neighbour lie in the 18 x 18 piece; every place has one lane; every piece is asked for by one thread, once
- `Flown.edges_right`: the border flags mark exactly the places outside the picture, for every picture and region (`area` eb, `ask`, `slice`)
- `Flown.area_is`: a region's number taken apart into part, square, row, column and put together again
- `Flown.buffers_apart`, `Flown.buffer_free`, `Flown.next_runs`: asked for, bent, multiplied: always three different buffers; a buffer is asked for again only when the turn that read it is over; the two runs to come are the right ones, also across layers (`NEXT`, `LAST`)
- `Flown.copies_there`: when every thread waits for its own copies and then goes to the meeting point, every copy of every thread is there before any thread reads. `Flown.copies_late`: the other way round it isn't so. **That was the fault behind the piece that came out differently when drawn twice** (../a100/README.md)
- `Flown.exchange_is`: the two exchanges between four lanes turn their words round, so that each lane writes 16 bytes side by side (`gone`)
- `Flown.cut_loses`, `Flown.cutz_loses`: cutting a number to 24 digits toward zero loses less than a part in 2^23
- `Flown.run_off`, `Flown.instructions`, `Flown.adding_off`: n instructions on one sum that lose at most a part in u each leave the answer at most n*M/u off (M: the largest running sum); 48 channels: 81 instructions, so 81*M/2^23
- `Flown.far_below`: that is less than a fiftieth of what the one rounding to 16 bits behind it may be. Measured: `../a100/README.md` (the unit cuts off, about .29 parts in 2^24 an instruction)

Read off the program by hand, as above. That the unit cuts off once an instruction and to 24 digits is measured, not promised by NVIDIA. Two of these statements with one thing changed (`Wrong4.lean`: two instructions taking each other's rows, a border one row early) are refused by Lean and turbo-lean.

## 12. A level of the planar nets' way up in one step, `climb` in ../a100/climb80.cu (Fifth.lean, 10 statements, 25 December, 00:45 UTC)
The nets have a 1x1 convolution whose answers go to four places each (a shift is added), and a 3x3 convolution over that picture of twice the size. The step takes both at once, with weights multiplied out beforehand (`joined`, `climbs` in ../a100/lift80.py).
- `Climb.one_step_is`: **both ways give the same answer** at every place, edges included, for every size and number of channels, over any numbers that can be added and multiplied: an answer takes 2 x 2 places below, with one of four sets of weights (its line and its place in the line even or odd); the shift counts only for neighbours that lie inside
- `Climb.below`, `Climb.cls_two`: which place below a neighbour comes from: always one of the two in each direction
- `Climb.neighbour`, `Climb.up_is`: one neighbour's products, gathered by input; outside the picture there is nothing to add
- `Climb.every_place`: every place of the large picture is an answer of exactly this form
- `Climb.products`: products for one answer from C channels: 17 C instead of 20 C where the number of channels halves, 14 C instead of 19.25 C at the lowest level (320 to 256)

Between the two convolutions the separate steps round to 16 bits twice, the one step not at all; its own rounding is the weights', once. Measured: a tenth to a seventh closer to 64-bit arithmetic (`../a100/README.md`). Two of the statements with one thing changed (`Wrong5.lean`: the middle neighbour of an even line taken from the place before, even and odd lines exchanged) are refused by Lean and by TurboLean.

## From the first writing (Rewrite.lean, 43 statements)
Still true of the second writing:
- `place_onto`: every place is read by somebody (ten.cu, b*rows*J+t/K)
- `place_once`: and by nobody else (the same)
- `sum_any_order`: whole numbers may be added in any order (all averages)
- `sum_parts`: and in any parts (all averages)
- `sum_fits`: a sum of n numbers up to B is at most n*B (averages)
- `halves_exact`: the two halves of the squares together lose nothing (base.h)
- `no_overflow`: every sum stays inside a signed 64-bit number (shown for 2^31; the second writing stays below 2^29) (base.h)
- `spread_fits`: the spread stays inside 128 bits on the way (base.h `finish`)
- `held_exactly`: a 16-bit number that isn't tiny is held exactly in steps of 2^-16 (base.h UP)
- `spread_exact`: N*sum(q^2) - sum(q)^2 is the sum of the squared distances from the mean (base.h `finish`)
- `spread_nonneg`: it is never negative (`finish`)
- `spread_zero`: an even square gives exactly zero (`finish`)
- `mean_bound`: rounding to the nearest step moves the mean by at most half a step (base.h UP)
- `joined_norm`: average, spread, scale and shift in one go: a*x+b (base.h `line`)
- `joined_rest`: the same with what is added (ten.cu `apply`, flow.cu RES)
- `focus_place`: moving layers onto the sheet: the same place (ten.cu, layers moved onto the sheet)
- `focus_line`: straight between two layers (the same)
- `four_neighbours`: enlarging in one go or in two steps (ten.cu `larger`)
- `softmax_shift`: taking the largest value off first changes nothing (ten.cu `choose`)
- `sum_scaled`: a factor may be taken out of a sum (ten.cu `choose`)
- `neighbour`: which neighbour and which share an enlarged place takes (ten.cu `larger`)
- `neighbour_inside`: always inside the picture (`larger`)
- `side_by_side`: squares in one call don't touch each other (ten.py)
- `skip_is_zero`: leaving out places beyond the edge = counting them as 0 (first convolutions)
- `centred`: where a centred convolution with a step reads (first convolutions)
- `places_3_1`: places of the answer, 3 wide, step 1 (first convolutions)
- `places_5_2`: places of the answer, 5 wide, step 2 (first convolutions)
- `four`: four numbers in another order (2 x 2 means)
- `lanes`: who holds which number of a load (ten.cu `look`, `choose`)
- `lanes_once`: every number one lane (the same)
- `blend_any_order`: blending the squares in whole numbers: any order gives the same (both6.py)
- `blend_fits`: 16 squares over a spot fit (both6.py)
- `blend_between`: a blended value lies between 0 and the largest (both6.py)
- `empty_counted`: far from papyrus every number is the same constant and may be counted instead of worked out (leaving out empty papyrus)
- Only about the first writing (its running sums down a column; the second writing adds the three products directly): `run_is`, `column`, `column_end`.
- Helper statements: `self_mul_nonneg`, `square_small`, `halves_small`, `deviations`, `sum_sq_nonneg`, `const_sums`.

## Does the checker refuse nonsense?
`lean/Wrong.lean` holds three right statements with one thing changed and the same proof: the start of a neighbour turned round, a missing carry, 14 layers in `two`. Lean and turbo-lean refuse all three; section 8 proves that they are false.

## Not proven
- **Rounding.** Every statement is about exact numbers (whole numbers, or any numbers that can be added and multiplied). How far rounding moves a map has to be measured; `between` only says how to read such measurements, and `roundings` only counts how often a value is rounded, not by how much.
- **The order of the matrix unit's instructions.** The handbook (PTX ISA 9.7.18.6.2) promises that two matrix instructions keep their order only if they have the same start and the same width in the unit's memory. The steps read here now keep to that or wait in between: `flow.cu` since 15:09 (`flow_one_keeps`; also the sets of `alone`, 128 columns each), `look0` in `begin.cu` (`look0_keeps`), `two` in `start.cu` since 15:28 (`Planar.run3_windows`, `Planar.overlap_waits`). The versions before did not: for `flow_v2.cu` with RK = 3 and for the second convolution in `start_v1.cu`, `region3_is_convolution` and `two_is_convolution` hold only if the card keeps the order all the same. Whether it ever turned it round isn't measured.
- **The card.** That a matrix instruction adds what its handbook says, that a bell set after an instruction rings when all instructions up to it are done, that copies arrive before their bell rings.
- **That the code is what I say it is.** I read the index formulas, the loops and the waits off the programs by hand and wrote them down again in Lean. A slip there, or a later change of the programs, isn't noticed. The programs' own tests have to do that.
- **Left out of the model of waiting:** the readers' own rounds of a region in `flow.cu` (the same threads, which all meet between the steps), the tables of averages when a new square begins (all loaders meet there too), the counters `permit`, `seen`, `free` of the unit's memory, the hand-over in `begin.cu`.
- **Not in here at all:** softmax and SiLU as the card works them out, NVIDIA's own convolutions, the weights' own rounding to 16 bits (the same in all three writings), the packing of the weights by the host (`Wide`, `firsts2`, `two_table`, `alone_table`, `seconds2`, `deepz`: the tables are written down here as the unit reads them), and the steps written meanwhile: `up.cu`, `down.cu`, `small.cu`, the later parts of `begin.cu`, the depth of the planar net (`mix`).
