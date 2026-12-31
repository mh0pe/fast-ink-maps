# The same readers on an A100 (25 December 2026, 01:05 UTC)

The owner asked for the same level of optimization on the A100. Its matrix instruction works on registers (16 places x 8 outputs x 16 inputs), it has 160 KB of shared memory a unit, 1.555 TB/s and 400 W, so the B300's steps don't run on it; these are its own. Same names and arguments as the B300's steps, only the weight tables lie differently.

| both readers, a pair of squares (front and back), A100-SXM4-40GB, torch 2.16.0+cu132 | V5 | V3 | together |
|---|---|---|---|
| today, its fastest way (8 squares at a time), measured 17:13 UTC | 63.6 | 10.2 | 73.7 ms |
| 19:23 UTC, first complete version | 18.5 ms | 2.6 | 21.1 (3.5x); 21.06 in the drawing run |
| 19:33 UTC, with pickx, the middle of the focus nets and the small grids | 18.28 | 2.63 | 20.9 (3.5x) |
| 20:08 UTC, the wide 3D step written anew, the focus nets' first convolution, start and end, steps down version 2 | 16.23 | 2.66 | 18.9 (3.9x) |
| 20:13 UTC, V5's way up and lower depth choices, the last layer of a level in the new 3D step too | 15.13 | 2.66 | 17.8 (4.2x) |
| 23:38 UTC, the flat layers and the end of the planar net's way up; 16 squares at a time | 14.26 | 2.35 | 16.6 (4.4x) |
| the same, 32 squares at a time | 13.98 | 2.23 | 16.2 (4.5x) |
| 25 December, 00:31 UTC, flat layers with 96, 128 and 256 channels written again for fewer joules (lean80.cu); 16 squares at a time | 14.16 | 2.32 | 16.5 (4.5x) |
| the same, 32 squares at a time | 13.92 | 2.21 | 16.1 (4.6x) |
| 00:51 UTC, every level of the planar net's way up in one step (climb80.cu), 24 channels in strips (strip80.cu); 16 squares at a time | 14.01 | 2.22 | 16.2 (4.5x) |
| **the same, 32 squares at a time** | **13.79** | **2.12** | **15.9 (4.6x)** |

**The version for real maps** (01:33 UTC; hand-over for the map queue: `MAPS.md`), real squares in the drawing program's own recorded passes, `tests/replay80.py`: **16.1 ms** at 32 squares at a time (V5 13.95, V3 2.16), 16.4 at 16, 16.8 at 8; today 73.7, so 4.6 times. .2 ms more than the table's last line, because NVIDIA's own convolutions now always get the pictures of eight squares (`eights.py`): they choose their way of adding by the number of pictures, so the last digits of a map depended on how many squares were drawn at a time (up to 9 of 65,535). Found by the test of the whole route from traced sheets, where one run had room for 8 squares and the next for 4. Now 8, 16 and 32 give the same bytes: those of the approved drawing, which ran with 8.

Distance to 32-bit arithmetic (mean / most, squares of 841), 00:51 UTC: V5 1.7e-5 / 2.4e-4, V3 6.8e-5 / 1.3e-3; the general way (ten.cu and the library's convolutions) gives 3.9e-5 / 3.5e-4 and 8.8e-5 / 9.6e-4. Testing numbers.

The first drawing of 841 and 814 on an A100 (19:23 UTC) held all 12 limits against today's maps, but a piece drawn twice was not the same bytes (one batch, at most 2 of 65,535). Cause: in flow80.cu a thread went to the barrier first and waited for its own copies into shared memory afterwards, so another warp could read a place before the copy had arrived. Found with tests/again80.py (checksums of every step while the other reader runs beside it: 4 of 105 passes differed), repaired (line 143: wait, then the barrier), 98 passes without a difference afterwards. The later drawings show it too.

**The drawing of 25 December, 00:57 UTC, with everything in this folder** (`../run/compared/2026-12-25_0057/`, Colab's A100, another job on the card now and then): all 12 limits hold for 841 and 814 against today's maps, which are from a B300. Match: at most .0003 less in the median; false ink at most .01 points more, faint ink at most .02 points less; numbers differ by .00035 (V5) and .00005 (V3) on average and by .0057 at most, on the scale 0 to 1. A piece drawn a second time among other squares: the same bytes in all nine files. One V5 square of 7,200 held a number too large and was drawn by today's program. It ran with 8 squares at a time and 17 GB, because the other job needed the rest of the memory: 17.3 ms a pair of the run, reading files and cutting out layers included. An earlier state drew everything twice (24 December, 23:49 UTC, and 25 December, 00:17 UTC): 81 files, all the same bytes.

| step | before (general steps and the library's convolutions), 8 squares | now | file |
|---|---|---|---|
| 48 channels, 3x3x3, 8 layers, with averages and bend (6 a pass) | about 7.1 ms | 2.45 ms, 2.58 with something added (first version 2.96 / 3.42) | flow80.cu, known80.cu |
| 96 channels, 4 layers (8 a pass) | about 2.3 | 1.17 / 1.22 (1.45 / 1.50) | the same |
| 256 channels, 2 layers (8 a pass) | about .96 | .84 / .85 (.94 / 1.01) | the same |
| V5's first look, first step down and averages | 6.46 | 2.21 | begin80.cu |
| the choice between the layers, from the picture itself | 2.89 | 1.57 | begin80.cu |
| steps down, 48 to 96 and 96 to 256 channels | 2.36, .91 | 1.15, .63 | down80.cu |
| the lower depth choices, all three levels | about 3.4 | 1.7 | low80.cu |
| V5's way up: numbers of the places, joining, bending, end | about 4.6 | 1.7 | rise80.cu |
| a focus net's first convolution and its three steps down | about 3.3 | 1.05 | stem80.cu, down80.cu |
| flat 3x3 layers with averages, bends and what is added: 48 channels at 192x192, 64, 320 at 24x24 | .41, .24, .11 | .18, .13, .06 | flat80.cu, flat80_3.cu |
| the same, 24 channels at 384x384, without and with something added | .70, .86 | .23, .30 | strip80.cu |
| the same, 96 channels, 128, 256 (SiLU, two pictures a square), 256 | .24, .17, .26, .15 | .16, .13, .24, .11 | lean80.cu |
| the planar net's way up: 256, 128, 64, 32 channels, each level in one step (.28, .36, .38, .35 with lift80.cu's two levels) | .28, .36, .50, .86 | .19, .23, .24, .29 | climb80.cu |
| its end | .21 | .07 | lift80.cu |
| start and end of a focus net's middle | about .5 | .13 | pos80.cu, tail80.cu |
| the four 3D layers of a focus net | about 1.0 | .74 | mid80.cu |
| planar start of a reader, up to the step down | V5 8.99, V3 7.77 | 3.38 | start80.cu |
| a block of the bottom (24x24 places, 384 channels), 16 squares | .42 | .25 | small80.cu |

`names80.py` gives the A100's maps names of their own (`__v5r1h__`, `__v3h__`) and changes copies of the run programs for Colab; `maps80.py` is the one call from traced sheets to maps. `edit80.py` makes the B300 version's `ten.py` card-aware: `HAS` names the parts that have steps of their own on the card at hand, everything else goes the general way. `build80.sh` compiles and packs everything from this repository alone (`N=<folder with bin/nvcc> ./build80.sh <work folder> run`, about five minutes on four processors); `pick80.py` tests both whole readers on a card; `compare80.py` draws 841 and 814 and scores them, `draw80.sh` is that run as it was made on Colab, with a cap on the memory it takes.

What made the wide 3D step 15 to 25% faster (20:07 UTC): everything that isn't a matrix instruction goes in slices between the matrix instructions of the next turn (asking for numbers, writing a finished layer, asking for what is added); where a thread's pieces lie is worked out once; the sizes are known when it is compiled; every row of places is loaded once for the three rows of answers that need it (18 instead of 36 loads a turn). The matrix units are now 74% busy instead of 58, at 1,335 MHz and 400 W.

Measured on the card (tests/probe80.py): a matrix instruction keeps a quarter unit busy for 8.15 clocks; with real numbers it costs 4.35 nJ, with zeros 1.1 (measured again more exactly, tests/probe82.py, with the card's standing power in it: 5.44 nJ, 5.29 when one of its two operands stays the same, 4.94 when both do, 2.31 with zeros: no order of the instructions saves more than 3%); the readers' matrix instructions are 1.75 J of the 5.95 J a pair of squares takes.

Tried without gain in the planar start (01:05 UTC): each line of places loaded once instead of up to three times. `two` takes 1.47 instead of 1.50 ms, the whole readers the same time and joules, so it stayed out.

Two teams of warps half a turn apart (tried at 23:36 UTC, 48 channels) take the waiting away (6,094 instead of about 6,440 clocks a turn), but cost .97 instead of .94 J and so the same 2.43 ms: at 400 W only joules count. Of the .94 J of such a layer about .62 are the matrix instructions, .2 the card's standing power, .12 everything else.

How the matrix unit adds (measured): it cuts sums off toward zero instead of rounding them. After 18, 72, 144, 288 instructions in a row on one sum the answer is too small by 5.7, 21.5, 42.5, 84.4 times 2^-24 of its usual size: 5e-6 after 288, a hundredth of the last digit of a 16-bit number.

**Every step on the strict stand-in** (tests/strict, 25 December, 00:20 UTC). A processor plays the card: every access to shared memory is checked, copies arrive only when they are waited for, groups of threads run at different paces, answers are compared with 64-bit arithmetic. The sources are the ones here:

| step | random cases | broken rules | wrong answers |
|---|---|---|---|
| flow80.cu, known sizes (`flown`) | 9 forms | 0 after one repair: at the end of a block copies nobody needs could still be on their way | 0 |
| flow80.cu, any size (`flow`) | 48, 96, 256 channels: 24, 22, 16 | 0 | 0 |
| start80.cu | 24 | 0 | 0 |
| begin80.cu: pick, fall | 14, and odd numbers | 0 | 0 |
| low80.cu | 16, and odd numbers | 0 | 0 |
| rise80.cu | 24, and odd numbers | 0 | 0 in fp16; in bf16, which the readers don't use, one average 6.8e-6 off where the test allows 4e-6 |
| down80.cu, mid80.cu, stem80.cu, pos80.cu | 27, 18, 20, 10, and odd numbers | 0 | 0 |
| tail80.cu | 6 | 0 | 0 |
| flat80.cu, flat80_3.cu, lean80.cu | every width, every way numbers can lie | 0 | 0 |
| lift80.cu | 18 | 0 | 0 |
| climb80.cu | 64, 128, 256, 320 channels below: 23, 15, 11, 4, and odd numbers | 0 | 0 |
| strip80.cu (24 channels) | small pictures and 384x384, with and without something added | 0 | 0 |

- Five steps load numbers whose results are thrown away (a piece that only fills up a group, places outside the picture, a group without a cell of its own). The checker names them. Shown harmless by their addresses, or by putting not-a-number there and getting the same answers: start80, rise80 with 24 channels, climb80, tail80 (12 lines behind the last group).
- Does the checker see faults? In lift80.cu six were planted (a wait left out, a bell rung before the last read, a wait behind the meeting point, one copy too few waited for, a buffer too few): all six seen, three of them with right answers all the same, so no comparison of answers would have shown them. In flown a planted late wait was seen too.
- small80.cu has only plain meeting points; read by hand, not run there.
- What the stand-in can't show: the card's own instructions and how the compiler orders ordinary loads.

bf16 on this card (found by the review, 20:14 UTC): base.h rounded to bf16 by adding and shifting, which turns the card's own not-a-number into -0, so the 3D step didn't count one. base.h here uses the card's own instruction. The readers run in fp16, where it was right all along.

**The same level as on the B300?** Measured by the cards, yes. At full clock the B300's matrix units do about 1,230 million million multiplications a second (148 units, 4,096 a clock, 2,032 MHz: measured, `../NOTES.md`), the A100's 156: 7.9 times. Its memory is 5 times as fast, its power limit 2.75 times as high. The new program is 4.6 times faster there (3.46 against 15.9 ms); a pair of squares costs about 3.6 J there and 6.1 J here. Against today's program the gain is larger on the B300 (8.2 times against 4.6), because today's program leaves more of that card unused.

What decides on this card: it runs into its 400 W long before the matrix units are full. The wide 3D layers do 108 of the 156 million million multiplications a second its matrix units could do at full clock (69%; layers beyond the edge aren't counted, they aren't computed), and their matrix instructions alone need 72% of the joules. bf16 saves only 3%. Fewer multiplications by Winograd's scheme were worked out twice and don't fit: the loads for each matrix instruction rise 2.4 to 3.3 times, the weights of a 48-channel layer grow from 124 to 221 KB (160 are there), the rounding error doubles, and at most 10-12% of the 3D layers could be won.
