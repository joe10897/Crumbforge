# CrumbForge benchmark — all measured results

Protocol unless noted: fit/search on MNIST/Fashion-MNIST train[:20000],
validation on train[20000:30000] (selection only), official test touched
once per reported config. Byte count = UTF-8 length of emitted program,
import included, no trailing newline; Python/NumPy not counted.
All numbers measured 2026-12-29/30 on one CPU VM; raw JSON in
`experiments/`, narrative log in `RESEARCH_NOTES.md`.

## Reference

| program | bytes | val | test | shift 1px | shift 3px |
|---|---|---|---|---|---|
| Cranmer published (verified here) | 154 | — | 95.11 | — | 53.56 |
| Continuous softmax ceiling, 57 grad2 features | — | 96.19 | — | — | — |

## Bytes–accuracy–robustness frontier (best known, val-selected)

| dataset | generator | features | bytes | val | test | shift 1px | shift 3px |
|---|---|---|---|---|---|---|---|
| MNIST | pow | 32 | 129 | 76.99 | 77.41 | 70.05 | 37.74 |
| MNIST | pow | 57 | 154 | 91.44 | 91.99 | 87.60 | 49.71 |
| MNIST | mod89 | 57 | 161 | 90.64 | 90.23 | 86.10 | 49.29 |
| MNIST | pow | 100 | 198 | 92.36 | 93.11 | 89.70 | 52.46 |
| MNIST | mod89 | 100 | 205 | 92.83 | 92.88 | 89.64 | 60.57 |
| MNIST | pow | 150 | 248 | 90.80 | 91.82 | 87.83 | 52.83 |
| MNIST | mod89 | 150 | 255 | 90.66 | 90.90 | 87.54 | 53.54 |
| Fashion | pow | 57 | 154 | 67.49 | 67.25 | 64.64 | 49.75 |
| Fashion | mod89 | 57 | 161 | 71.76 | 70.66 | 66.74 | 51.34 |
| Fashion | pow | 100 | 198 | 76.25 | 76.35 | 73.53 | 59.90 |
| Fashion | mod89 | 100 | 205 | 76.37 | 75.64 | 71.82 | 57.60 |

Frontier flattens near 200 B and reverses by ~250 B. mod89 is more
shift-robust than pow at similar size (shift3 60.57 vs 50.49).

## 154-byte MNIST search arc

| method | val | test | note |
|---|---|---|---|
| snap + hill-climb (single) | — | 87.50 | direction snap |
| snap + evolve 60 gen + hill | 89.45 | 89.00 | first benchmark |
| evolve 200 gen + polish | 87.42 | 87.98 | more generations ≠ better |
| 12 multi-seed restarts, val select | 91.40 | 91.77 | snap seeds took all top slots |
| + crossover breeding, evolve seeded | **91.44** | **91.99** | current best |
| fit on 50k instead of 20k | 91.65* | 91.93 | *different val slice; tied |
| feature-transform variants (5) | ≤88.84 | — | all lose to original T3 |
| margin-shaped fitness λ∈{.02,.05,.1} | ≤91.44 | — | ties basin |
| pair-mutation annealing ×3 | 91.44 | — | returns to same basin |
| island model ×2 | ≤91.37 | — | worse |
| differentiable relaxation (soft assign + anneal) | 90.93 | — | hard key alone 80–84 val; random init 89.82 |

Gap to published 95.11: **3.12 points**. Six independent levers
(transform, data size, fitness shaping, pair moves, islands,
differentiable relaxation) fail to
escape the val-91.44 basin; it attracts every local method tried.

## Generalization: KMNIST (Kuzushiji, 10 classes)

| bytes | ceiling val | ceiling test | val | test | shift 1px | shift 3px |
|---|---|---|---|---|---|---|
| 154 | 82.05 | 66.37 | 70.89 | 52.57 | 50.40 | 39.27 |
| 198 | 88.38 | — | 77.58 | 65.07 | 62.14 | 46.39 |

KMNIST train/test distribution shift is large even for raw-pixel
linear models (val 80.87 -> test 68.73), so within-train validation
selection overestimates test accuracy here by ~18 points. On MNIST
and Fashion-MNIST val/test agree within ~1 point. Protocol lesson:
report the ceiling's val->test gap alongside any searched program.

## Snap quality by generator (57 features, test, research comparison)

Magnitude-aware snap, MNIST: mod89 45.95, cos 39.13, sin2 31.51,
sin 29.04, mod97 22.52, sin3 16.72, mod251 13.86, pow 12.88.
Fashion: sin 54.64, mod97 34.16 (direction 50.84), pow 46.65.
Snap quality does not predict post-search accuracy.

## Negative results worth citing

- Differentiable sin key: 58.15 train → 14.85 after byte rounding;
  quantization-aware variants ≤43.46 test. Generator geometry matters.
- Transform ceiling/snap do not predict searchability (T6 snap 46.97
  searched to val 83.16; offset20 snap 41.47 → 88.37; T3 snap 12.80
  → 91.44).
- 20k-fit polish hurts at the top (91.44 → 91.28 repeatedly): keep
  pre- and post-polish candidates, let val select.
- Random restarts collapse (val 66.95–84.35); initialization basin
  is the lever, restarts sample basins.

## Best program (154 B, 91.99% MNIST test, literal execution verified)

```python
from numpy import*
d=gradient
p=argmin([*b"K(AtD.hE>Vy-raj$_ZT|JI@xvGcU,KH+y|SsNfw;ixF}jH-d,W>qQ~mzP"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```
