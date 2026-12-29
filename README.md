# CrumbForge

![crumbforge — 154 bytes, 91.99% MNIST](assets/hero.png)

**Search for ultra-compact classifier programs — a few hundred bytes, weights included.**

In December 2026, Miles Cranmer published a 154-byte Python program that
classifies MNIST digits at 95.11% (verified independently here). It was a
one-off: found with a frontier model + symbolic regression, for one dataset,
with undisclosed search data.

CrumbForge asks the reusable question:

> How small can a classifier be, can search find it automatically for a new
> dataset, and where exactly does it break?

## What it does

Given a small dataset, CrumbForge searches over

- **feature transforms** (short expressions: gradient/FFT slices, pooling, …),
- **weight generators** (a byte key expands into a full weight matrix:
  power-overflow, `sin`, modular arithmetic, …),
- **key bytes** (snap-from-continuous, hill-climbing, annealing, and —
  for differentiable generators — direct gradient descent on the key),

and emits a standalone program like:

```python
from numpy import*
d=gradient
p=argmin([*b"<57-byte key>"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

## Honest accounting

- Byte count = UTF-8 length of the emitted program, import included,
  no trailing newline. Python/NumPy and image preparation are **not**
  counted, and we say so wherever a number appears.
- Strict split: fitting and search see train only, validation selects,
  the official test set is touched once at the end.
- Robustness is measured, not assumed: translation, inversion, scaling.

## Quick start

```sh
pip install -e .
crumbforge forge --dataset mnist --generator pow --features 57 --evolve 60 --robustness
crumbforge forge --dataset fashion --generator pow --features 57 --evolve 60
```

## Measured so far (2026-12-29, from scratch, search on train only)

| config | bytes | val | test | shift 3px |
|---|---|---|---|---|
| Cranmer published program (reference, not searched here) | 154 | — | 95.11% MNIST | 53.56% |
| Continuous softmax ceiling, same 57 features | — | 96.19% | — | — |
| CrumbForge pow, 57 features | 154 | 89.45% | 89.00% MNIST | 47.18% |
| CrumbForge mod89, 57 features | 161 | 90.64% | 90.23% MNIST | 49.29% |
| CrumbForge pow, 100 features | 198 | 92.36% | 93.11% MNIST | 52.46% |
| CrumbForge pow, 57 features | 154 | 65.62% | 65.95% Fashion-MNIST | 52.84% |

Search: snap + evolution (128 pop, 60 generations, fitness on train 5k)
+ hill-climb on train 20k. Validation is a held-out train slice; test is
the official set, touched once. Raw results: `experiments/benchmark_results.json`.

The gap between searched-from-scratch and the published key is the
research problem, not a footnote: single-trajectory hill-climbing gets
stuck, differentiable sin keys collapse under byte quantization, and
generator geometry decides whether search can work at all.
Full log, including negative results: `RESEARCH_NOTES.md`.

A 200-generation Pareto sweep (32-150 features, MNIST + Fashion-MNIST,
pow + mod89):

![Bytes vs accuracy Pareto frontier](experiments/pareto.png)
 the MNIST frontier flattens
near 200 bytes and turns down at ~250 bytes (search gets harder faster
than capacity helps), Fashion's frontier is steep, and mod89 is
noticeably more shift-robust than pow at similar size. Scaling
generations alone did not beat the 60-generation benchmark on MNIST;
run-to-run variance is 1-2 points, so multi-seed restarts with
validation selection is the next scaling axis.

Multi-seed restarts at 154 bytes (12 restarts, val selection, top-3
polished) reached **91.99% test** (val 91.44%, after crossover breeding), up from 89.00%
single-run — gap to the published 95.11% program is now 3.12 points.
Snap-seeded restarts took every top slot; random restarts collapsed.
Raw pool: `experiments/multiseed_pool.json`.

## Status

Prototype (v0.1). Benchmarks are filled in from measured runs only —
see `experiments/` and `PROPOSAL.md`.

## The 154-byte arc, closed (2026-12-29)

Chasing the published 154-byte MNIST result from scratch, with strict
train/val/test separation throughout:

- Single run: 89.00% test. Multi-seed restarts + validation selection:
  91.77%. Crossover breeding of top keys, then evolution seeded with
  the children: **91.99% test** (val 91.44%, shift 1px 87.60%).
- Feature-transform variants at the same 154-byte budget (offset
  slices, wider/narrower FFT slices, magnitude features): all lost to
  the original transform by 2.6+ val points. Ceiling and snap quality
  do not predict searchability.
- Fitting on 50k instead of 20k train images: val 91.65%, test 91.93%
  — statistically tied. More data is not the missing lever either.

Best program found (154 bytes, 91.99% MNIST test):

```python
from numpy import*
d=gradient
p=argmin([*b"K(AtD.hE>Vy-raj$_ZT|JI@xvGcU,KH+y|SsNfw;ixF}jH-d,W>qQ~mzP"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

The remaining 3.12-point gap points at search algorithm quality
(symbolic program search vs. the evolution here), which is the open
research question this repo leaves on the table — with the negative
results documented so nobody has to re-run them.
