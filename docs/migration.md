# Migrating from 1.x

modcma 1.x contained two implementations: the original **pure-Python** one (`modcma.ModularCMAES`,
`modcma.AskTellCMAES`, ...) and the **C++** one (`modcma.c_maes`). Version 2.0 keeps only the C++
implementation, and makes it the top-level package.

## From the C++ version (`modcma.c_maes`)

The user-facing API of `modcma.c_maes` (`Settings`, `ModularCMAES`, `fmin`, the options of
`Modules`, the top-level functions) is the same (it is checked against a dump of the 1.2.0 release
from PyPI), and the same names are now also available as `modcma.ModularCMAES`, `modcma.Settings`,
... What is new is
additive: [ask–tell](getting-started/ask-tell.md), vectorized objectives, `Settings(seed=...)`,
`fast_sampling`, LAPACK in high dimension, presets (`modcma.preset`), warm starting
(`Settings(C0=...)`, `modcma.warm_start`), [gradient injection](guide/gradients.md),
[saving and resuming a run](guide/checkpointing.md) with `pickle`, and the record of every run in
`es.p.stats.centers`; see the [changelog](changelog.md).

The exceptions are `c_maes.utils`, a few misspelled names, `Modules.repelling_restart`, the
derived fields of `Settings`, the values that `Settings` now rejects, and the `x0` of `fmin`:

| 1.x | 2.0 |
|---|---|
| `c_maes.utils.set_seed(s)`, `c_maes.utils.build_info()`, `c_maes.utils.compute_ert(...)` | `modcma.set_seed(s)`, `modcma.build_info()`, `modcma.compute_ert(...)` (also in `modcma.c_maes`); the old names still work, with a `DeprecationWarning` |
| `utils.cdf`, `utils.ppf` | `scipy.stats.norm.cdf`, `scipy.stats.norm.ppf` |
| `utils.random_uniform`, `utils.random_normal` | removed: the global generator only seeds new optimizers |
| `utils.i8_sobol`, `utils.Shuffler`, `utils.CachedShuffleSequence`, `sampling.Sobol.cache` | removed: internals of the Sobol sampler (`scipy.stats.qmc.Sobol` for Sobol points) |
| `selection.Elitsm`, `selection.NoElitsm`, `Strategy.elitsm` | `selection.Elitism`, `selection.NoElitism`, `Strategy.elitism` (the old names still work, with a `DeprecationWarning`) |
| `repelling.euclidian`, `repelling.mahanolobis` | `repelling.euclidean`, `repelling.mahalanobis` (likewise) |
| `Adaptation.adapt_evolution_paths_innner` | `Adaptation.adapt_evolution_paths_inner` (likewise) |
| `SequentialSelection(mirror, mu, seq_cuttoff_factor=...)` (internal) | `SequentialSelection(mirror, seq_cutoff_factor=...)`: `mu` is an argument of `break_conditions`, and the factor is keyword-only, so the old positional `mu` raises `TypeError`; `seq_cuttoff_factor=` still works, with a `DeprecationWarning` |
| `Modules.repelling_restart = True` / `False`, also in `settings_from_dict` and `fmin` | `Modules.repelling_type = RepellingType.COVERAGE` / `NONE` (the old name still works, with a `DeprecationWarning`) |
| `AdaptiveRepelling.target_rejection_rate`, `local_target_rejection_rate` | deprecated: they never had an effect |
| `Settings(mu0=m, lambda0=l)` with m > l: µ = l // 2 | `ValueError` naming both (a (1+1)-ES, `lambda0=1`, still uses µ = 1) |
| `Settings(target=nan)`: never stops | `ValueError` |
| other invalid values were accepted, or crashed the process later: `lambda0=0`, `mu0=0`, `sigma0` ≤ 0, `x0`, `lb` or `ub` of the wrong length, `lb` above `ub`, a NaN bound, a budget below one generation, `max_generations=0`, `sampler=SOBOL` with d > 1111 (it ended the process), learning rates out of range (`cs=3`, `damps=-1`, `c1=0.6` with `cmu=0.6`) | `ValueError` naming the field, from the constructor. A setter checks its own field; the checks between fields (`lb` above `ub`, the budget against the first generation, `c1 + cmu`) run in the constructor and when an optimizer is created ([settings](guide/settings.md#changing-the-settings)) |
| `fmin(func, x0, ...)` used only the length of `x0` and started at the origin | starts at `x0` |
| setting `Settings.db`, `center`, `diameter` or `has_bounds` | read-only: they are derived from `lb` and `ub`, which recompute them; set those (and `x0` for the starting point) |

A removed name raises an `AttributeError` that says what to use instead. (Imported with
`from ... import name`, Python reports only that the name cannot be imported.)

The internals, the methods and helpers of the module objects (samplers, step-size and matrix
adaptations, selection, repelling, `Parameters`), changed without deprecation where 2.0 changed how
they work; the [changelog](changelog.md) lists them. For example, `Parameters.perform_restart` is
gone: to force a restart, append a restart criterion that is met to `es.p.criteria.items`, and the
next generation starts with the restart.

Results are not bit-identical to 1.x: the linear algebra is batched and high dimensions use
LAPACK, which changes the last bits; these differences are statistically indistinguishable on the
BBOB functions. Results also change where a bug was fixed (integer variables, the active update,
restart criteria, ...) and where a module now follows its source (elitism is (µ + λ) selection;
MSR, PSR, SR, TPA's test points, CSA's learning rate, the xNES rates, BIPOP's population sizes,
...; the [changelog](changelog.md) lists each with its effect; how much the results change:
[compared with 1.2.0](#results-compared-with-120)). Pin `modcma<2` to reproduce old results
exactly.

## Results compared with 1.2.0

How much the fixes and the modules that now follow their sources change the results, on the BBOB
grid of the statistical tier ([the test tiers](maintainers/testing.md#the-statistical-tier)):

| | |
|---|---|
| Problems | BBOB f1, f2, f8, f10, f12, f15, f21 (sphere, ellipsoid, Rosenbrock, rotated ellipsoid, bent cigar, rotated Rastrigin, Gallagher's 101 peaks), instance 1, d = 5 and 20, from ioh 0.4.2 |
| Runs | 25 seeds per cell, a budget of 3000·d evaluations, a target 1e-8 above the optimum, the box [−5, 5]^d (±4 for the TPA configurations with a bound correction), no `x0`, the default `sigma0` |
| Configurations | 111 of the 122 configurations of `tests/statistical.py`: those whose options exist in 1.2.0, by name; `repelling_type=COVERAGE` runs as 1.2.0's `repelling_restart=True`. Left out: the `UTILITY` weights, `TPA_INPLACE`, `ADAPTIVE` repelling and a run limit `max_iter`, which 1.2.0 resets at every restart |
| Builds | modcma 1.2.0 (the wheel from PyPI) and 2.0.0 (commit f96b40b), each in its own venv with Python 3.12.14 and numpy 2.5.5; macOS 27, Apple M5; 2026-11-29 |

**In short.** Of the 38,850 runs of each version, 1.2.0 reached the target in 21,204 and 2.0 in
24,832. Per cell, 2.0 solves more runs in 163 of the 1554 cells and fewer in 9 (Fisher's exact test,
p < 0.01); 147 more and 4 fewer after a Bonferroni correction over the 1554 cells. Of the 111
configurations, 54 solve within 5 runs (of 350) of what they solved in 1.2.0, 47 more than 5 runs
more, and 10 more than 5 runs fewer. On the 643 cells that both versions solve in every run, 2.0
needs within 10 % of the evaluations of 1.2.0 (the median of the cell) in 452 cells, fewer in 133
and more in 58 (median ratio 0.98).

Runs that reached the target, of 25, 1.2.0 → 2.0, for the default, the 30 configurations of one
option (one of them `lambda0 = 1`), and three combinations; in bold where the counts differ with
p < 0.01:

| configuration | f1 d5 | f1 d20 | f2 d5 | f2 d20 | f8 d5 | f8 d20 | f10 d5 | f10 d20 | f12 d5 | f12 d20 | f15 d5 | f15 d20 | f21 d5 | f21 d20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `default` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 24 | 23 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 1 | 5 → 6 |
| `active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 23 | 23 → 20 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 0 → 0 | 0 → 0 | 1 → 3 | 6 → 6 |
| `elitist` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 20 | 22 → 19 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 3 | 5 → 6 |
| `matrix` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 23 | 22 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 2 | 8 → 6 |
| `cholesky` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 22 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 2 | 7 → 6 |
| `separable` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 1 | 6 → 7 |
| `cmsa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 19 | 21 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 1 → 0 | 0 → 0 | 0 → 0 | 2 → 2 | 2 → 5 |
| `natural_gradient` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 21 | 23 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 9 → 12 | 0 → 0 | 0 → 0 | 1 → 1 | 9 → 5 |
| `bipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 3 → 4 | 0 → 0 | 3 → 1 | 20 → 20 |
| `mirrored_pairwise` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 24 | 25 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 1 → 0 | 0 → 0 | 1 → 1 | 6 → 6 |
| `orthogonal` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 18 → 23 | 23 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 4 → 1 | 5 → 7 |
| `ipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 14 → 11 | 0 → 0 | 1 → 3 | 20 → 21 |
| `msr` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 24 | 25 → 20 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 22 | 0 → 0 | 0 → 0 | 3 → 4 | 5 → 5 |
| `psr` | **4 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 19** | **0 → 21** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 15** | 0 → 0 | 0 → 0 | 0 → 3 | 0 → 6 |
| `sr` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 24 | 23 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 23 | 0 → 0 | 0 → 0 | 1 → 2 | 2 → 2 |
| `one_plus_one` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 17 → 18 | 20 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 23 | 0 → 0 | 0 → 0 | 0 → 1 | 1 → 4 |
| `sequential` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 23 | 21 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 3 → 2 | 3 → 3 |
| `tpa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 21 | 21 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 0 → 3 |
| `tpa_elitist` | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 20** | **0 → 20** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 24** | 0 → 0 | 0 → 0 | 0 → 2 | 0 → 6 |
| `threshold` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 24 | 21 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 5 → 2 | 6 → 2 |
| `restart` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 12 → 14 | 24 → 24 |
| `xnes` | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | **0 → 20** | 0 → 0 | 25 → 25 | 0 → 0 | **0 → 10** | 0 → 0 | 0 → 0 | 0 → 0 | 3 → 2 | 4 → 8 |
| `lpxnes` | 25 → 25 | 25 → 25 | **25 → 15** | **0 → 22** | 25 → 19 | 0 → 4 | **0 → 17** | **0 → 20** | 0 → 4 | 0 → 5 | 0 → 0 | 0 → 0 | 2 → 1 | 3 → 4 |
| `mirrored` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 5 → 8 |
| `halton` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 23 | 24 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 7 → 8 |
| `sobol` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 24 | 22 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 3 | 6 → 4 |
| `scaled_uniform` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 23 | 23 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 4 → 0 | 6 → 7 |
| `laplace` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 13 → 22 | 19 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 1 | 6 → 7 |
| `logistic` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 22 | 24 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 7 → 10 |
| `double_weibull` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 22 | 22 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 3 → 1 | 7 → 5 |
| `sa` | 25 → 25 | **0 → 25** | 25 → 25 | 0 → 0 | 25 → 21 | 0 → 1 | **0 → 25** | 0 → 0 | **0 → 25** | 0 → 0 | 0 → 0 | 0 → 0 | 2 → 0 | 7 → 3 |
| `sample_sigma` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 21 | 25 → 22 | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 2 → 0 | 5 → 4 |
| `elitist_active` | 25 → 25 | 25 → 25 | 19 → 25 | 25 → 25 | 14 → 19 | 20 → 20 | 20 → 25 | 25 → 25 | **4 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 2 → 1 | 8 → 6 |
| `restart_coverage` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 2 → 1 | 0 → 0 | 17 → 19 | 24 → 25 |

??? note "All 111 configurations"

    | configuration | f1 d5 | f1 d20 | f2 d5 | f2 d20 | f8 d5 | f8 d20 | f10 d5 | f10 d20 | f12 d5 | f12 d20 | f15 d5 | f15 d20 | f21 d5 | f21 d20 |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    | `default` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 24 | 23 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 1 | 5 → 6 |
    | `active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 23 | 23 → 20 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 0 → 0 | 0 → 0 | 1 → 3 | 6 → 6 |
    | `elitist` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 20 | 22 → 19 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 3 | 5 → 6 |
    | `matrix` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 23 | 22 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 2 | 8 → 6 |
    | `cholesky` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 22 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 2 | 7 → 6 |
    | `separable` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 1 | 6 → 7 |
    | `cmsa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 19 | 21 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 1 → 0 | 0 → 0 | 0 → 0 | 2 → 2 | 2 → 5 |
    | `natural_gradient` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 21 | 23 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 9 → 12 | 0 → 0 | 0 → 0 | 1 → 1 | 9 → 5 |
    | `no_eigv_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 23 | 23 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 2 | 6 → 6 |
    | `matrix_elitist_active` | 25 → 25 | 25 → 25 | 19 → 25 | **6 → 25** | 19 → 24 | 24 → 20 | **18 → 25** | **16 → 25** | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 1 → 7 | 5 → 6 |
    | `ipop_uniform_center` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 13 → 12 | 0 → 0 | 8 → 3 | 15 → 17 |
    | `bipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 3 → 4 | 0 → 0 | 3 → 1 | 20 → 20 |
    | `tpa_mirrored_orthogonal` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 24 | 24 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 0 → 0 | 0 → 0 | 3 → 1 | 4 → 3 |
    | `sequential_resample` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 22 | 22 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 3 → 3 | 4 → 5 |
    | `exponential_weights_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 18 → 21 | 22 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 1 | 0 → 0 | 2 → 1 | 5 → 6 |
    | `mirrored_pairwise` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 24 | 25 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 1 → 0 | 0 → 0 | 1 → 1 | 6 → 6 |
    | `orthogonal` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 18 → 23 | 23 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 4 → 1 | 5 → 7 |
    | `ipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 14 → 11 | 0 → 0 | 1 → 3 | 20 → 21 |
    | `sequential_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 23 | 23 → 23 | 25 → 25 | 25 → 25 | 21 → 25 | 25 → 25 | 0 → 1 | 0 → 0 | 0 → 3 | 7 → 8 |
    | `msr` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 24 | 25 → 20 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 22 | 0 → 0 | 0 → 0 | 3 → 4 | 5 → 5 |
    | `psr` | **4 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 19** | **0 → 21** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 15** | 0 → 0 | 0 → 0 | 0 → 3 | 0 → 6 |
    | `sr` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 24 | 23 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 23 | 0 → 0 | 0 → 0 | 1 → 2 | 2 → 2 |
    | `one_plus_one` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 17 → 18 | 20 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 23 | 0 → 0 | 0 → 0 | 0 → 1 | 1 → 4 |
    | `pairwise_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 24 | 22 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 6 → 5 |
    | `elitist_sa_cmsa` | 25 → 25 | 25 → 25 | 25 → 25 | **16 → 0** | **10 → 21** | 0 → 3 | **0 → 25** | 0 → 0 | **0 → 25** | 0 → 3 | 0 → 0 | 0 → 0 | 1 → 1 | 6 → 4 |
    | `sequential` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 23 | 21 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 3 → 2 | 3 → 3 |
    | `sequential_mirrored` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 24 | 24 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 0 → 0 | 10 → 10 |
    | `sequential_pairwise` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 22 | 23 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 2 | 5 → 6 |
    | `sequential_mirrored_ipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 14 → 19 | 2 → 1 | 0 → 0 | 24 → 23 |
    | `tpa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 21 | 21 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 0 → 3 |
    | `tpa_elitist` | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 20** | **0 → 20** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 24** | 0 → 0 | 0 → 0 | 0 → 2 | 0 → 6 |
    | `tpa_ipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 24 | 25 → 25 | 25 → 25 | 25 → 24 | 24 → 25 | 5 → 8 | 0 → 0 | 3 → 6 | 9 → 14 |
    | `threshold` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 24 | 21 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 5 → 2 | 6 → 2 |
    | `threshold_bipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 1 → 1 | 0 → 0 | 4 → 6 | 18 → 21 |
    | `restart` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 12 → 14 | 24 → 24 |
    | `ipop_msr` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 22 | **0 → 12** | 0 → 0 | 5 → 4 | 9 → 17 |
    | `ipop_matrix` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 7 → 10 | 0 → 0 | 4 → 3 | **15 → 24** |
    | `ipop_separable` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 10 → 7 | 0 → 0 | 1 → 2 | 22 → 22 |
    | `ipop_cholesky` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 15 → 10 | 0 → 0 | 3 → 4 | 21 → 23 |
    | `ipop_cmsa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 23 | 25 → 25 | 25 → 25 | 24 → 23 | 1 → 0 | 5 → 8 | 0 → 0 | 6 → 9 | 21 → 24 |
    | `ipop_natural_gradient` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 9 → 12 | 4 → 3 | 0 → 0 | 1 → 2 | 19 → 19 |
    | `ipop_none` | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 6 → 4 | 0 → 0 | 2 → 1 | 18 → 20 |
    | `natural_gradient_xnes` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 20 → 20 | **22 → 9** | 25 → 24 | 25 → 25 | 9 → 9 | 1 → 5 | 0 → 0 | 0 → 0 | 1 → 0 | 9 → 3 |
    | `natural_gradient_lpxnes` | **0 → 25** | **0 → 25** | **0 → 15** | **0 → 25** | 0 → 5 | 0 → 0 | **0 → 21** | **0 → 25** | 0 → 0 | 0 → 1 | 0 → 0 | 0 → 0 | 1 → 0 | 0 → 3 |
    | `natural_gradient_mxnes` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 19 | 25 → 21 | 25 → 25 | 25 → 25 | 25 → 21 | 17 → 14 | 0 → 0 | 0 → 0 | 1 → 3 | 9 → 5 |
    | `xnes` | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | **0 → 20** | 0 → 0 | 25 → 25 | 0 → 0 | **0 → 10** | 0 → 0 | 0 → 0 | 0 → 0 | 3 → 2 | 4 → 8 |
    | `lpxnes` | 25 → 25 | 25 → 25 | **25 → 15** | **0 → 22** | 25 → 19 | 0 → 4 | **0 → 17** | **0 → 20** | 0 → 4 | 0 → 5 | 0 → 0 | 0 → 0 | 2 → 1 | 3 → 4 |
    | `lpxnes_ipop` | 25 → 25 | 25 → 25 | 25 → 24 | **0 → 22** | 25 → 24 | 0 → 4 | **0 → 25** | **0 → 20** | 0 → 2 | 0 → 5 | 3 → 9 | 0 → 0 | 2 → 2 | **3 → 15** |
    | `mxnes_matrix` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 14 → 20 | 18 → 20 | 25 → 25 | 25 → 25 | 23 → 25 | 19 → 20 | 0 → 0 | 0 → 0 | 2 → 2 | 6 → 6 |
    | `separable_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 1 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 2 | 6 → 6 |
    | `ipop_separable_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 1 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 7 → 6 | 0 → 0 | 1 → 4 | 23 → 22 |
    | `matrix_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 24 | 21 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 1 | 7 → 5 |
    | `cholesky_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 23 | 21 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 1 | 6 → 6 |
    | `cmsa_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 19 | 19 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 2 → 0 | 0 → 0 | 0 → 0 | 4 → 2 | 4 → 5 |
    | `mu_low_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 20 → 24 | 23 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 3 | 6 → 7 |
    | `mu_high_active` | **0 → 25** | 25 → 25 | **0 → 25** | **0 → 25** | **0 → 24** | **0 → 23** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 0 → 0 | 8 → 6 |
    | `matrix_elitist` | 25 → 25 | 25 → 25 | **1 → 25** | **0 → 25** | 15 → 20 | **0 → 19** | **4 → 25** | **0 → 25** | **0 → 25** | **0 → 24** | 0 → 0 | 0 → 0 | 2 → 2 | 6 → 6 |
    | `bipop_pairwise` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 6 → 5 | 0 → 0 | 1 → 2 | 22 → 18 |
    | `mirrored` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 5 → 8 |
    | `mirrored_resample` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 20 | 24 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 1 | 0 → 0 | 2 → 1 | 5 → 3 |
    | `pairwise_msr` | 25 → 25 | 25 → 25 | **0 → 25** | **0 → 25** | **0 → 23** | **0 → 24** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 0 → 0 | 6 → 6 |
    | `pairwise_psr` | **7 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 21** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 22** | 0 → 0 | 0 → 0 | 0 → 1 | **0 → 7** |
    | `orthogonal_mirrored` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 25 | 21 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 3 → 0 | 11 → 5 |
    | `orthogonal_pairwise` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 25 | 24 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 0 → 0 | 7 → 7 |
    | `halton` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 22 → 23 | 24 → 24 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 7 → 8 |
    | `sobol` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 24 | 22 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 3 | 6 → 4 |
    | `scaled_uniform` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 23 | 23 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 4 → 0 | 6 → 7 |
    | `laplace` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 13 → 22 | 19 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 1 | 6 → 7 |
    | `logistic` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 22 | 24 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 2 → 1 | 7 → 10 |
    | `double_weibull` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 22 | 22 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 3 → 1 | 7 → 5 |
    | `ipop_mu0` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 11 → 8 | 0 → 0 | 3 → 2 | 22 → 22 |
    | `bipop_mu0` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 2 → 3 | 0 → 0 | 7 → 5 | 23 → 16 |
    | `ipop_sa` | 25 → 25 | **0 → 25** | 25 → 25 | 0 → 0 | 25 → 25 | 0 → 1 | **0 → 25** | 0 → 0 | **0 → 13** | 0 → 0 | 1 → 9 | 0 → 0 | 2 → 5 | **7 → 22** |
    | `sa` | 25 → 25 | **0 → 25** | 25 → 25 | 0 → 0 | 25 → 21 | 0 → 1 | **0 → 25** | 0 → 0 | **0 → 25** | 0 → 0 | 0 → 0 | 0 → 0 | 2 → 0 | 7 → 3 |
    | `sa_cmsa_equal` | 25 → 25 | **0 → 25** | 25 → 22 | 0 → 0 | **0 → 19** | 0 → 0 | **0 → 24** | 0 → 0 | **0 → 7** | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 0 | 3 → 5 |
    | `sa_elitist` | 25 → 25 | 25 → 25 | 25 → 25 | 2 → 0 | 22 → 20 | 0 → 2 | **0 → 25** | 0 → 0 | **0 → 24** | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 1 | 6 → 4 |
    | `sample_sigma` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 21 | 25 → 22 | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 2 → 0 | 5 → 4 |
    | `sample_sigma_tpa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 19 | 23 → 23 | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 17** | 0 → 0 | 0 → 0 | 0 → 1 | 2 → 3 |
    | `tpa_saturate` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 19 | 20 → 20 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 1 → 1 | 0 → 0 | 3 → 3 | 4 → 4 |
    | `tpa_mirror` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 21 | 21 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 5 → 7 | 3 → 5 |
    | `tpa_cotn` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 18 | 21 → 20 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 0 → 2 | 5 → 6 |
    | `tpa_toroidal` | 25 → 25 | 25 → 25 | 25 → 25 | 15 → 19 | 19 → 22 | 20 → 19 | 21 → 22 | 0 → 0 | 14 → 20 | 7 → 7 | 0 → 0 | 0 → 0 | 2 → 0 | 9 → 7 |
    | `tpa_uniform_resample` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 19 → 24 | 20 → 18 | 23 → 25 | 1 → 1 | 25 → 24 | 8 → 10 | 0 → 0 | 0 → 0 | 0 → 0 | 5 → 10 |
    | `tpa_resample` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 22 | 21 → 22 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | 0 → 0 | 1 → 0 | 10 → 6 |
    | `psr_elitist` | **10 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 19** | **0 → 21** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 1 → 4 | 0 → 5 |
    | `one_plus_one_tpa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 16 → 18 | 18 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 23 | 0 → 0 | 0 → 0 | 2 → 1 | 4 → 4 |
    | `one_plus_one_sa` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 16 → 18 | 18 → 21 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 23 | 0 → 0 | 0 → 0 | 2 → 1 | 4 → 4 |
    | `elitist_active` | 25 → 25 | 25 → 25 | 19 → 25 | 25 → 25 | 14 → 19 | 20 → 20 | 20 → 25 | 25 → 25 | **4 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 2 → 1 | 8 → 6 |
    | `no_eigv_elitist_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 21 → 22 | 19 → 20 | 25 → 25 | 25 → 25 | **11 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 4 → 3 | 5 → 5 |
    | `cholesky_elitist_active` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 17 | 20 → 22 | 25 → 25 | 25 → 25 | 24 → 25 | **0 → 25** | 0 → 0 | 0 → 0 | 4 → 3 | 5 → 6 |
    | `separable_elitist_active` | 25 → 25 | 25 → 25 | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 0 | 7 → 6 |
    | `natural_gradient_elitist_active` | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 25** | **0 → 22** | **0 → 11** | **0 → 25** | **0 → 25** | **0 → 25** | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 3 | 0 → 6 |
    | `xnes_elitist` | 25 → 25 | 25 → 25 | **0 → 25** | 0 → 0 | **1 → 20** | 0 → 0 | **0 → 25** | 0 → 0 | **0 → 17** | 0 → 0 | 1 → 0 | 0 → 0 | 2 → 3 | 5 → 7 |
    | `natural_gradient_xnes_elitist` | 25 → 25 | 25 → 25 | **3 → 24** | **0 → 24** | **3 → 22** | 1 → 0 | **2 → 25** | **0 → 24** | **0 → 12** | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 3 | 11 → 6 |
    | `matrix_xnes` | **0 → 25** | 25 → 25 | **0 → 9** | 0 → 0 | **0 → 15** | 0 → 0 | **0 → 7** | 0 → 0 | 0 → 3 | 0 → 2 | 0 → 0 | 0 → 0 | 0 → 3 | 2 → 7 |
    | `cholesky_xnes` | 25 → 25 | 25 → 25 | 25 → 25 | **12 → 0** | 25 → 22 | 1 → 0 | 25 → 25 | **8 → 0** | **25 → 9** | 1 → 0 | 1 → 0 | 0 → 0 | 1 → 4 | 5 → 7 |
    | `matrix_sa` | 25 → 25 | **0 → 25** | 25 → 25 | 0 → 0 | 24 → 18 | 0 → 1 | **0 → 25** | 0 → 0 | **0 → 15** | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 1 | 0 → 3 |
    | `cholesky_sa` | 25 → 25 | **0 → 25** | 25 → 25 | 0 → 0 | 22 → 23 | 0 → 2 | **0 → 25** | 0 → 0 | **0 → 24** | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 0 | 7 → 3 |
    | `restart_coverage` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 2 → 1 | 0 → 0 | 17 → 19 | 24 → 25 |
    | `ipop_coverage` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 6 → 0 | 0 → 0 | 17 → 15 | 19 → 21 |
    | `xnes_active` | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | **0 → 22** | 0 → 0 | 25 → 25 | 0 → 0 | **0 → 16** | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 4 | 4 → 7 |
    | `xnes_active_exponential` | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | **0 → 20** | 0 → 1 | 24 → 25 | 0 → 0 | **0 → 11** | 0 → 0 | 0 → 0 | 0 → 0 | 2 → 6 | 4 → 9 |
    | `xnes_elitist_active` | 25 → 25 | 25 → 25 | **0 → 25** | 0 → 0 | **0 → 20** | 0 → 1 | **0 → 25** | 0 → 0 | **0 → 21** | 0 → 1 | 0 → 0 | 0 → 0 | 3 → 4 | 5 → 7 |
    | `separable_xnes_active` | 25 → 25 | 25 → 25 | 25 → 25 | **25 → 0** | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 2 → 3 | 6 → 8 |
    | `cholesky_xnes_active` | 25 → 25 | 25 → 25 | 25 → 25 | 0 → 0 | **11 → 21** | 0 → 0 | 25 → 25 | 0 → 0 | **1 → 19** | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 5 | 5 → 7 |
    | `matrix_xnes_active` | **0 → 25** | 25 → 25 | **0 → 23** | 0 → 0 | **0 → 18** | 0 → 0 | **0 → 24** | 0 → 0 | **0 → 14** | 0 → 1 | 0 → 0 | 0 → 0 | 0 → 4 | 4 → 7 |
    | `sequential_pairwise_mu3` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 24 | 21 → 19 | 25 → 25 | 25 → 25 | 25 → 25 | 24 → 25 | 1 → 0 | 0 → 0 | 0 → 1 | 3 → 4 |
    | `sequential_mirrored_1_2` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 20 → 24 | 20 → 18 | 25 → 25 | 25 → 25 | 17 → 14 | 14 → 18 | 0 → 0 | 0 → 0 | 2 → 1 | 3 → 0 |
    | `sequential_sa` | 25 → 25 | **0 → 25** | **25 → 3** | 0 → 0 | **24 → 12** | 0 → 0 | 0 → 2 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 2 | 3 → 2 |
    | `sr_elitist` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 18 → 22 | 23 → 23 | 25 → 25 | 25 → 25 | 25 → 25 | 9 → 11 | 0 → 0 | 0 → 0 | 2 → 0 | 6 → 6 |
    | `sr_ipop` | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 25 → 25 | 23 → 24 | 25 → 25 | 25 → 25 | 24 → 24 | 24 → 23 | 0 → 0 | 0 → 0 | 2 → 4 | 5 → 7 |

**Where 2.0 solves more.** The largest gains come from modules that diverged or stalled in 1.2.0:

* TPA with elitism, `tpa_elitist`: 0 → 247 of 350 runs (ties of TPA's points, #78; a generation
  that keeps every parent, #179).
* PSR, `psr`, `pairwise_psr`, `psr_elitist`: 4–11 → 239–251, mainly because 1.2.0's PSR read the
  ranks of the previous generation past the end of an array, undefined behaviour (fixed in
  d588cc1, after the release): 2.0 with 1.2.0's constants of PSR (cs = 0.9, damps = 2 − 2/d)
  still solves 25 of 25 on f1, f2 and f10 at d = 5 and on f1 at d = 20, where 1.2.0 solved 0–4.
  Also its ties (#120, `psr_elitist`) and the values of pairwise selection (#75,
  `pairwise_psr`).
* `mu_high_active` (λ = 10, µ = 7, `active`): 33 → 253; positive values among the negative
  weights for µ > λ/2 (#73).
* Elitism with the active update: `natural_gradient_elitist_active` 0 → 217, `elitist_active`
  187 → 246, `matrix_elitist_active` 158 → 257 (the negative weights on the worst points of the
  pool, #161); `matrix_elitist` 78 → 246 (the inverse of M, #74).
* `pairwise_msr`: 56 → 253 (the losers of the pairs keep their values, #75).
* The sampled step sizes (`sa`, `sample_sigma`, `lpxnes`, `ipop_sa`, `cholesky_sa`, `matrix_sa`,
  `sa_elitist`, `elitist_sa_cmsa`, ...): 46 to 94 runs more each (one step size per point, CMSA's
  learning rate, the mean shift divided by the recombined step size, #71).
* xNES: `natural_gradient_lpxnes` 1 → 145 and the XNES rules (#72); with elitism (#172), with
  the active update (#175), and `MATRIX` with `XNES` (#160).

**Where 2.0 solves fewer** (more than 5 runs fewer):

* `cholesky_xnes`: 179 → 142 (BBOB f12 at d = 5: 25 → 9; f2 and f10 at d = 20: 12 and 8 → 0).
  With a budget of 20,000·d, 2.0 solves 24, 25 and 25 of these runs, 1.2.0 still 25, 12 and 8:
  the 2.0 runs are slower (a median of 147,000 to 156,000 evaluations at d = 20) but no longer
  stall. Neither 1.2.0's XNES rate nor its cµ brings the runs within 3000·d back. The likely cause
  (not isolated): with XNES, 2.0 stalls the rank-one update of `CHOLESKY` by h_σ (#160).
* `separable_xnes_active`: 108 → 86 (f2 at d = 20: 25 → 0). Either 1.2.0's XNES rate (cs = 0.01,
  #72) or 1.2.0's learning rates of `SEPARABLE` (#73) brings it back to 25 of 25 (isolated); 2.0
  follows Krause et al. (2017) for the XNES rate and pycma for the rates of `SEPARABLE`.
* `natural_gradient_xnes` and `natural_gradient_mxnes`: 17 runs fewer each (f8 at d = 20:
  22 → 9 with `XNES`). The learning rates of `NATURAL_GRADIENT` changed (#72); with 1.2.0's rates
  set in 2.0, f8 at d = 20 solves 17 of 25 (measured in the review of PR #223), so #72 explains
  part of the loss, not all.
* `msr`: 257 → 250 (f8 and f12 at d = 20: 25 → 20 and 25 → 22): MSR follows Ait ElHara et al. and
  pycma (#83), faster on the sphere and the ellipsoids, less often successful on Rosenbrock and
  the bent cigar within the budget.
* `sequential_sa`: 78 → 71 (f2 at d = 5: 25 → 3, f8 at d = 5: 24 → 12, against a gain on f1 at
  d = 20: 0 → 25): sequential selection stops after µ points (#197), which leaves SA almost no
  signal (the [compatibility page](guide/compatibility.md)).
* `bipop_mu0`, `ipop_coverage`, `mirrored_resample`, `natural_gradient`: 6 or 7 runs fewer of
  350; none of their cells differs with p < 0.01.

Two configurations that solve more in total lose one cell each: `elitist_sa_cmsa` (f2 at d = 20:
16 → 0) and `lpxnes` (f2 at d = 5: 25 → 15).

The default configuration and most configurations of one module solve the same runs within a few
(CSA's learning rate, #138, and cµ, #205, change every CSA configuration a little).

**What was checked, and what not.** The counts are from one machine and one set of seeds; on another
platform the runs of 2.0 differ in the last bits ([reproducibility](guide/reproducibility.md)), and
the counts can move by a few runs. Some 1.2.0 counts do not repeat at all: a rerun changes every
cell of `psr`, `pairwise_psr`, `psr_elitist` and `tpa_cotn`, and `ipop_sa` on f15 at d = 5 (`psr` on
f1 at d = 5: 4, 3 or 11 runs), because of PSR's out-of-range read and because 1.2.0's normal sampler
(Box–Muller) keeps a state shared between optimizers, which depends on what ran before in the same
worker process; the PSR counts of 1.2.0 above are one draw. Not compared: other functions,
instances, dimensions and budgets; the options that 1.2.0 lacks. The evaluations are compared only
where both versions solve every run: 2.0 ends every run with an evaluation of its center of mass
(#111), so a run that uses the whole budget takes one evaluation more than in 1.2.0, and the
evaluations of an unsolved cell say nothing. Each cause of a loss above is marked as isolated by an
experiment or not. To repeat it:

```bash
# in a venv with modcma==1.2.0 and ioh, and in one with modcma 2.0 and ioh
python -I tests/statistical_1x.py configs > configs.txt
python -I tests/statistical_1x.py run --output v1.json          # 1.2.0, about 6 minutes on 10 cores
python -I tests/statistical.py run --configs "$(cat configs.txt)" --output v2.json   # 2.0
python -I tests/statistical_1x.py summary v1.json v2.json
python -I tests/statistical_1x.py table v1.json v2.json
```

## From the pure-Python version

| modcma 1.x (Python) | modcma 2.0 |
|---|---|
| `ModularCMAES(func, d, budget=..., active=True, ...)` then `.run()` | `es = modcma.ModularCMAES(modcma.settings_from_dict(d, budget=..., active=True, ...))` then `es.run(func)` |
| `fmin(func, x0, budget=None, **kwargs)`, returns `xopt, fopt, evaluations` | `modcma.fmin(func, x0, sigma0, budget, **kwargs)`: `sigma0` and `budget` are required, and the optimizer is returned as a fourth value |
| `AskTellCMAES(d, ...)`, `ask()` one point, `tell(x, f)` | `es.ask()` returns a `(k, d)` array, `es.tell(f)` takes its values ([ask–tell](getting-started/ask-tell.md)) |
| `evaluate_bbob(fid, d, ...)` | `ioh.get_problem(...)` and `es.run(problem)` ([BBOB example](examples/bbob.md)) |
| `BIPOPParameters`, `local_restart="BIPOP"` | `restart_strategy="BIPOP"` |
| `base_sampler="sobol"` / `"halton"` | `sampler="SOBOL"` / `"HALTON"` |
| `weights_option="1/2^lambda"` | `weights="EXPONENTIAL"` |
| `mirrored="mirrored pairwise"` | `mirrored="PAIRWISE"` |
| `step_size_adaptation="csa"` | `ssa="CSA"` |
| `bound_correction="saturate"` | `bound_correction="SATURATE"` |
| `orthogonal=True`, `sequential=True` | `orthogonal=True`, `sequential_selection=True` |
| `parameters.xopt`, `parameters.fopt` | `es.p.stats.global_best.x`, `.y` |
| `parameters.sigma`, `parameters.m`, `parameters.C` | `es.p.mutation.sigma`, `es.p.adaptation.m`, `es.p.adaptation.C` |
| `utils.set_seed(s)` / `np.random.seed(s)` | `modcma.set_seed(s)`, or `Settings(seed=s)` |
| `python -m modcma` | the [examples](examples/index.md) |

Module options are enums (`modcma.options`), or their names as strings in `fmin` and
`settings_from_dict`; the full list is in [modules](guide/modules.md).

Constructing `modcma.ModularCMAES` the 1.x way, or using a name that was removed, raises an error
that points here. The Python implementation remains installable as `pip install "modcma<2"`, and its
source is on the [`legacy-python`](https://github.com/IOHprofiler/ModularCMAES/tree/legacy-python)
branch.
