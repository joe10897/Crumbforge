# CrumbForge research notes

Measured results only. Test set is reported after search; search uses train.

## 2026-12-29 — reproduction & pilot

- Cranmer 154-byte program reproduced literally: MNIST test 9,511/10,000
  = 95.11%, 0.57 ms/image (Python 3.12.3, NumPy 1.26.4).
  Shift down 1px: 91.29%. Down 3px: 53.56%. Inverted: 39.66%.
  Scaled 0–1: unchanged.
- Same 57 features + continuous softmax (20k train): MNIST 96.42% test,
  Fashion-MNIST 79.36% test. Features do not transfer across datasets.
- FFT-magnitude features (100 dims): 77.34% test, 76.39% after 3px shift.
  Robustness is available; it costs ~18 points.

## 2026-12-29 — search is the hard part

- Snap continuous weights to power-overflow codebook (direction only):
  15.41% test. Magnitude mismatch dominates.
- Snap (magnitude-aware) + hill-climb on train 10k, from scratch:
  MNIST 87.50% test; Fashion-MNIST 66.56% test.
  Well below the 96.42% / 79.36% ceilings and below Cranmer's 95.11%.
  Single-trajectory hill-climbing is not enough.
- Hill-climbing the published key barely moves it (train 94.87→94.99%,
  test 95.05%): the published key sits near a local optimum that naive
  search does not reach from scratch.
- Truncating to 40 / 32 key bytes + hill-climb: 80.02% / 66.83% test.
  Shorter published versions changed feature selection, not just the key.

## 2026-12-29 — differentiable sin key: negative result (so far)

- Continuous sin(theta_j*(c+1)) key trained by gradient descent:
  58.15% train before rounding, 14.85% after rounding to bytes.
  sin is too sensitive to byte quantization at multiplier (c+1).
- Straight-through (quantization-aware) variant: ~10% (sin) / 43.46%
  test (sin((c+1)/7)). Not viable as-is.
- Lesson: generator choice is a research variable, not a detail.
  Codebook geometry (direction diversity + magnitude control +
  quantization sensitivity) decides whether search can work at all.

## Open

- Generator comparison (pow / sin / cos / mod family), snap + hill-climb,
  MNIST + Fashion-MNIST: running.
- Population / evolutionary search with crossover (memetic: evolution +
  hill-climb) vs single trajectory.
- Feature-subset selection inside the byte budget (not just first-k).
- Bytes–accuracy–robustness Pareto frontier.

## 2026-12-29 — generator comparison, snap bug, evolution

- First generator comparison was invalid: snap scale selection minimized
  unnormalized error, collapsing to smallest-norm codewords (several
  generators snapped to identical keys). Fixed to relative error.
  Lesson recorded in code; earlier table discarded.
- Corrected snap starting points (test, no search): MNIST mod89 45.95%,
  cos 39.13%, sin2 31.51%, pow 12.88%. Fashion sin 54.64%, pow 46.65%.
  Snap quality does not predict hill-climb outcome.
- Hill-climb from corrected snap (MNIST): mod89 86.84%, pow 80.21%,
  sin2 73.60%, cos 68.31% test.
- Evolution (pop 128, 60 generations, fitness on train 5k) + hill-climb:
  pow 88.17%, mod89 88.27% test (MNIST, 57 features, from scratch).
  Better than any single trajectory, still ~7 points below Cranmer's
  95.11% and ~8 below the continuous ceiling.
- Open levers: more generations/population, restarts, feature-subset
  selection, larger byte budgets (Pareto), better transforms.

## 2026-12-29 — first benchmark (strict split, evolution + hill-climb)

| config | bytes | val | test | shift1 | shift3 |
|---|---|---|---|---|---|
| MNIST pow 57f | 154 | 89.45 | 89.00 | 84.03 | 47.18 |
| MNIST mod89 57f | 161 | 90.64 | 90.23 | 86.10 | 49.29 |
| MNIST pow 100f | 198 | 92.36 | 93.11 | 89.70 | 52.46 |
| Fashion pow 57f | 154 | 65.62 | 65.95 | 63.60 | 52.84 |

Ceilings (val): MNIST 57f 96.19, MNIST 100f 96.72, Fashion 57f 80.40.
+44 bytes (57->100 features) bought +4.11 test points on MNIST:
the bytes-accuracy frontier is measurable and not yet flat.
Emitted programs verified by literal execution (exact match with
search-side scoring on 1,000 test images).
Name check: "crumbforge" is taken on PyPI; rename before publishing.

## 2026-12-29 — Pareto sweep (200 generations) + 20k polish

MNIST test: pow 129B 77.41 / 154B 87.98 / 198B 92.66 / 248B 91.82;
mod89 136B 76.01 / 161B 88.37 / 205B 92.88 / 255B 90.90.
Fashion test: pow 154B 67.25 / 198B 76.35; mod89 161B 70.66 / 205B 75.64.
Findings:
- Frontier flattens near 200 bytes on MNIST and turns down at 248-255B:
  more key bytes make search harder faster than capacity helps.
- Fashion frontier is steep (154->198B: +9 points): dataset difficulty
  sets frontier shape.
- 200-generation sweep did NOT beat the 60-generation benchmark on MNIST
  (154B: 87.98 vs 89.00; 198B: 92.66 vs 93.11) but did on Fashion.
  Generations alone are not the lever; run-to-run variance is ~1-2
  points, so multi-seed restarts with val selection is the honest
  scaling axis. Fitness-subset choice also differed between protocols.
- mod89 is more shift-robust than pow at similar bytes
  (205B shift-3px 60.57 vs 198B pow 50.49).
Chart: experiments/pareto.png. Raw: pareto_results.json,
pareto_polished.json.

## 2026-12-29 — multi-seed restarts at 154 bytes (MNIST pow 57f)

12 restarts (seed/mutation/fitness-subset varied, half snap-seeded),
val selection, top-3 polished on 20k, test touched once for the winner.
Pool val: 91.40, 90.62, 89.86, 89.45 (previous best), 89.40, 88.12,
87.87, 84.35, 79.84, 74.10, 74.07, 73.83, 66.95.
Winner seed 10: 154 bytes, val 91.40%, test 91.77% (shift1 86.83,
shift3 48.54), verified by literal execution on full test set.
Up from 89.00% single-run best. Gap to Cranmer 95.11% now 3.34 points.
Snap-seeded restarts took every top slot; purely random restarts
collapsed (66.95-84.35 val). Initialization is the lever, restarts
sample its basins. Next scaling: more snap-seeded restarts, varied
snap variants (direction-only vs magnitude-aware), crossover between
top pool keys.
Program: experiments/multiseed_result.json.

## 2026-12-29 — round 2/3: all-snap restarts + crossover breeding

Round 2: 16 all-snap restarts (magnitude/direction snap, varied softmax
subset/epochs) peaked at val 90.27, none beat round-1 winner 91.40.
Direct crossover children hill-climbed poorly (86.13-89.02), but
evolution seeded with crossover children + parents reached val 91.44.
20k polish then DROPPED val to 91.28 (fit-set overfitting / val noise)
and overwrote the better key: protocol bug, fixed by keeping both.
Round 3: 6 cross-evolve runs converged to the same basin
(val 91.21-91.44, three at 91.44); polish again 91.44 -> 91.28.
Winner cross-evolve-r1: 154 bytes, val 91.44%, test 91.99%
(shift1 87.60, shift3 49.71), literal-execution verified.
Gap to Cranmer 95.11% now 3.12 points. Restarts/crossover have
plateaued in this basin; next lever is feature transform/subset
search, not more restarts of the same kind.

## 2026-12-29 — feature-transform search at fixed 154 bytes (negative)

14 variants screened at equal byte budget (expression length trades
against key length). Ceilings: grad2_T3 96.19 (original), offset20
95.73, T4 95.53, T6 95.02, T2 94.59, rfftmag_T3 93.66; no-transpose /
no-X / pooling collapse (68-88).
Top-5 variants searched (3 snap restarts + 2 crossover-evolve each):
best T4 val 88.84, offset20 88.37, T6 83.16, T2 83.48, rfftmag 68.21.
None approached T3's 91.44. Ceiling and snap quality do NOT predict
searchability (T6 snap 46.97 yet searched worst among grad2 variants).
The original T3 slice is genuinely special; basin-hopping via nearby
transforms is a dead end at this budget.
Remaining gap hypotheses: search algorithm quality (Astra+PySR vs our
evolution), and training-set size — we fit on 20k of 60k train images
to keep a clean val slice; the original likely used all of it.
Next lever: fit on 50k, val on last 10k, larger fitness subsets.

## 2026-12-29 — fit on 50k train images (val = last 10k)

Ceiling rose 96.19 -> 96.66 val (different slice, indicative only).
Current best key on new val: 91.52. Six snap restarts peaked 89.84;
crossover-evolve reached val 91.65 (cross2), test 91.93, shift1 88.49,
shift3 51.74. Test is statistically tied with the 20k-fit winner
(91.99); robustness slightly better. More training data is not the
missing lever at this scale either. Remaining gap to 95.11 is search
algorithm quality. The 154B research arc is at a natural stopping
point: 89.00 -> 91.99 via restarts + crossover, with transform and
data-size hypotheses tested and rejected.

## 2026-12-30 — margin-shaped fitness (negative)

evolve() gained margin_lambda: fitness = acc + lambda * mean tanh(
normalized margin). Crossover-seeded runs, lambda in {0, .02, .05, .1}
x2 seeds: val 91.35/91.36 (control), 91.44/91.36, 91.35/91.36,
91.44/91.32. Best ties the existing 91.44 basin (same key). Margin
shaping does not escape this basin either. Next candidates: pair
mutations in hill-climb, island model with migration, differentiable
relaxation of the pow generator.

## 2026-12-30 — pair mutations + island model (negative)

Pair-mutation annealing from the best key (20k steps x3 seeds, fit10k
91.85) returned to val 91.44 every time. Island model (4 islands,
migration crossover) reached val 91.23/91.37. The 91.44 basin is
attracting every local method we have. Remaining untested lever:
differentiable relaxation of the pow generator (continuous bytes +
straight-through rounding), and symbolic program search proper.

## 2026-12-30 — differentiable relaxation

Soft assignment over chars (logits per position, softmax temperature
annealed 1.0->0.05, CE loss on -scores, Adam). Hard keys straight
from gradient: val 80.4-84.7 (vs snap 12.8); after hill-climb:
best-init 90.93/90.29, snap-init 85.75/84.48, random-init
88.51/89.82. Still below the 91.44 basin, but gradient search finds
decent keys from random init — a genuinely different basin family.
Crossover with evolution parents tested next.
Crossover of differentiable-relaxation keys with evolution parents:
val 91.00/91.34/91.44/91.32 — ties the basin, does not break it.
Six levers tested, basin holds. Next: generalization (EMNIST/KMNIST)
and paper framing around the basin/negative-results story.

## 2026-12-30 — KMNIST generalization + distribution-shift caveat

Full pipeline on KMNIST 154B: ceiling val 82.05, searched val 70.89,
test 52.57. Not a bug: ceiling test is 66.37 and raw-pixel linear
drops val 80.87 -> test 68.73. KMNIST train/test shift is real;
within-train val selection overestimates by ~18 points here, vs ~1
point on MNIST/Fashion. datasets.py gained kmnist loader (https +
UA header; codh 403s plain urllib).
