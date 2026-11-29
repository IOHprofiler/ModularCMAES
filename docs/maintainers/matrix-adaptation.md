# Matrix adaptation internals

The eight matrix adaptations share one interface, `matrix_adaptation::Adaptation`
(`include/matrix_adaptation.hpp`, `src/matrix_adaptation.cpp`). Each keeps a sampling factor A,
with which a sample is y = A z, and the inverse operation z = A⁻¹ y. Factorizations that are
expensive are cached and computed again only when the factor has changed. This page explains the
interface, what each adaptation keeps, the caches, and the LAPACK/BLAS dispatch. What the
adaptations do is on the pages [Matrix adaptation](../guide/matrix-adaptation.md) and
[Matrix adaptations](../deep-dives/matrix-adaptations.md).

## How it works

### The interface

`Adaptation` holds what every adaptation has: the mean `m`, the previous mean `m_old`, the mean
shift `dm`, the path `ps` and its input `dz`, the diagonal of C (`coordinate_wise_variances`), and
`factor_version` (below). The virtual functions:

| function | called by | what it does |
|---|---|---|
| `compute_y_into`, `compute_y_batch` | `mutation::Strategy::sample_batch` | y = A z; the batch version is one matrix product where the adaptation has one |
| `invert_y_into` | bound repair, `Parameters::inject`, the parents of elitism (`selection.cpp`), TPA_INPLACE, repelling (`Adaptation::distance`) | z = A⁻¹ y |
| `apply_transpose_into` | `Parameters::inject_gradient` | Aᵀ v |
| `adapt_evolution_paths_inner` | `adapt_evolution_paths`, which first computes `dm` and `dz` | the paths |
| `adapt_matrix_inner` | `adapt_matrix` | the update of the matrix; returns false when it fails |
| `metric` | the restart criteria, `Parameters::tell_center_of_mass` | the eigendecomposition of the sampled C (below) |
| `keeps_metric` | `longest_axis` and `shortest_axis` in `restart_criteria.cpp` (MaxSigma, MaxDSigma, MinDSigma) | whether `metric()` costs nothing; if not, these criteria use the diagonal of C instead |
| `rank_one_path` | TolX | the path p_c, or null |
| `restart`, `start_from` | `Parameters::finish_restart`, the constructor of `Parameters` | back to the initial distribution; start from C0 (warm starting, #89) |

In a generation, `Parameters::adapt` calls `adapt_evolution_paths`, then the step-size adaptation,
then `adapt_matrix`. `adapt_matrix` skips a generation of the (1+1)-ES without improvement, calls
`adapt_matrix_inner`, and returns false also when `coordinate_wise_variances` is not finite: every
adaptation derives it from all entries of its matrix, so a NaN anywhere shows up there. The result
becomes `Parameters::successful_adaptation`, which the restart criterion `UnableToAdapt` reads.

### What each adaptation keeps

`matrix_adaptation::get` creates the adaptation of `Modules::matrix_adaptation`.

| class (option) | keeps | samples with A = | z = A⁻¹ y | `keeps_metric` |
|---|---|---|---|---|
| `None` (NONE) | `ones` | I | y | yes |
| `CovarianceAdaptation` (COVARIANCE) | C, its eigendecomposition `B`, `d`, and `A` = B diag(d); `pc` | `A` | Bᵀ y / d | yes |
| `SeparableAdaptation` (SEPARABLE) | the variances `c`, `d` = √c; `pc` | diag(d) | y / d | yes |
| `MatrixAdaptation` (MATRIX) | `M`, `M_inv` | `M` | `M_inv` y | no |
| `CholeskyAdaptation` (CHOLESKY) | the lower triangular `A`; `pc` | `A` | triangular solve | no |
| `SelfAdaptation` (CMSA) | C, its Cholesky factor `A` | `A` | triangular solve | no |
| `CovarianceNoEigvAdaptation` (COVARIANCE_NO_EIGV) | as COVARIANCE, but `A` is the Cholesky factor of C | `A` | triangular solve | no |
| `NaturalGradientAdaptation` (NATURAL_GRADIENT) | `A`, `A_inv`, the state of the natural gradient | `A` | `A_inv` y | no |

The triangular factors must stay lower triangular: from `constants::blas_min_dim` on,
`compute_y_batch` multiplies the whole matrix with BLAS, while `compute_y_into` uses only its lower
part. A full matrix written from Python makes the two disagree.

### Cached factorizations

**`factor_version`** counts the changes of the sampling factor. It increases at a restart, at
`start_from`, at the start of every matrix update of SEPARABLE, MATRIX, CHOLESKY, CMSA and
NATURAL_GRADIENT, at every eigendecomposition of COVARIANCE (also one that fails), and at every
Cholesky factorization of COVARIANCE_NO_EIGV (its `perform_eigendecomposition`).

**`metric()`** returns the eigendecomposition of the sampled covariance, C = B diag(d)² Bᵀ, as a
`Metric` (a view; the guide's page on [matrix adaptation](../guide/matrix-adaptation.md) describes
what it is for). COVARIANCE, SEPARABLE and NONE keep it up to date anyway (`keeps_metric()` is
true), so it costs nothing. The others compute it on request in `computed_metric`: they form
S = F Fᵀ of their factor, decompose it (`decompose_sampled_covariance`) into `metric_d` and
`metric_B`, and record `metric_version = factor_version`. A second request with the same
`factor_version` reuses it. `restart::Criteria::get` creates the criteria that read the metric
(ConditionC, NoEffectAxis) only for the adaptations that keep it, so that the others do not
decompose every generation (#80).

**The eigendecomposition of COVARIANCE** is lazy (and so is the Cholesky factorization of
COVARIANCE_NO_EIGV, which inherits `adapt_matrix_inner`): C is updated every generation, but
decomposed only every `Weights::lazy_update_interval` generations (pycma's rule), counted with
`stats.t` and `stats.last_update`. Between decompositions the samples, `invert_y` and `metric()`
follow the last decomposition, not the current C. A decomposition fails when the solver fails or an
eigenvalue is not positive; the update then returns false.

**The inverse factors.** MATRIX keeps `M_inv` and NATURAL_GRADIENT keeps `A_inv`. Each has a flag,
`outdated_M_inv` and `outdated_A_inv`: an update sets it, and `invert_y_into` computes the inverse
first when it is set (`invert_factor`: an LU inverse with LAPACK from the BLAS threshold on, the
pseudo-inverse otherwise or when the factor is singular).

**The Woodbury update of `M_inv`** (#74, #159). With elitism, or with TPA_INPLACE, MA-ES needs z of
points that it did not sample (the parents, the test points) every generation, so recomputing the
inverse every generation would cost O(d³). There `MatrixAdaptation::adapt_matrix_inner` updates
`M_inv` with the same low-rank update as `M`: M ← M F with F = a I + U D Uᵀ, so M⁻¹ ← F⁻¹ M⁻¹, where
F⁻¹ follows from the Woodbury identity (`update_inverse`). When the update cannot be applied (a
decay a ≤ 0, an ill-conditioned small system), `inverse_fallbacks` increases and the inverse is
marked outdated. Rounding errors of the update grow in small dimensions, so up to
`inverse_recompute_max_dim` (30) the inverse is recomputed exactly every
`inverse_recompute_interval` (400) generations of a run. Above 30 there is no scheduled
recomputation, by design: the drift measured there stayed below 1e-10, the criterion of the limit
(6.3e-13 at d = 40, below 1e-13 from d = 50; the comments of the two constants give the
measurements). After a fallback the inverse is computed when `invert_y` needs it. Both constants,
`inverse_fallbacks` and `M_inv` can be read from Python (`es.p.adaptation.inverse_fallbacks`).
Without elitism and TPA_INPLACE, and for the (1+1)-ES, the inverse is just marked outdated after
every update.

**Python writes do not invalidate caches.** Writing `M`, `A`, `C`, `M_inv` or `A_inv` from Python
does not change `factor_version` or the `outdated_*` flags. A computed metric and the inverse
factors stay as they were until the next update or restart.

### The shared update code

The matrix updates share static helpers in `src/matrix_adaptation.cpp` (#206):

* `update_weights` and `matrix_update_weights`: the weights of the update for the population as it
  is (sequential selection, pairwise selection, the points elitism dropped), with negative weights
  stalled when the update must not shrink (#175). A generation that sequential selection stopped
  with fewer than µ ranked points (after µ points with `PAIRWISE`: µ/2 winners) gives the losers
  among the first µ points positive weights (#197, #219);
* `weighted_steps` and `active_steps`: the steps the weights apply to, including the points that
  elitism dropped, which get the negative weights (#161);
* `adapt_rank_one_paths`, with the enum `HSigma` for the rule of h_σ;
* `invert_factor`, `cholesky_of`, `symmetric_root`, `symmetric_eigen`, `gram`, `sample_product`.

### LAPACK, BLAS and Eigen

Dense linear algebra uses Eigen in low dimension and LAPACK/BLAS from a threshold on, where they are
faster (`include/lapack.hpp`). Where the routines come from is `lapack::source()`: `linked` (built
with `MODCMA_LAPACK`, the default on macOS: Accelerate), `scipy` (the Python package hands over
scipy's routines at import, `_use_scipy_lapack`), or `none`. The choice:

* `lapack::solver(choice, n)` for the eigendecomposition (`constants::eigen_solver`) and Cholesky
  (`constants::cholesky_solver`): Eigen when LAPACK is not available; the choice when it is set;
  otherwise LAPACK from `constants::lapack_min_dim` on;
* `lapack::use_blas(d)` for products and inverses (`constants::blas`, `constants::blas_min_dim`).

The thresholds are process-wide `constants`, not part of the settings or of a saved state. Results
differ in the last bits between Eigen and LAPACK, so the golden runs use the dimensions below the
thresholds.

## How to change it

### Add a member to an adaptation

A member that changes during a run is saved: a line in the `io()` of its class in
`src/serialization.cpp` (see [Saving and resuming runs](serialization.md)). A cached value needs a
rule for when it is stale: tie it to `factor_version`, as `computed_metric` does, or to a flag that
every update sets.

### Change an update

The update of a matrix is in its `adapt_matrix_inner`; the paths in `adapt_evolution_paths_inner`.
An update that changes the factor increases `factor_version` (the existing ones do it at their
start). An update that changes `M` keeps `M_inv` consistent: either the Woodbury update or the
outdated flag. Check the change against its source (the paper of the adaptation, Hansen's tutorial,
pycma), cite it in a comment, and run the statistical tier ([The test tiers](testing.md)): a change
of an update changes results.

### Add a matrix adaptation

1. The option: a value appended last to `MatrixAdaptationType` (`include/modules.hpp`), its name in
   `include/to_string.hpp`, its binding with a docstring in `bindings/module.cpp`.
2. The class and its `case` in `matrix_adaptation::get`. The factory's `default:` falls through to
   COVARIANCE, so a missing `case` silently gives COVARIANCE.
3. The serialization: an `io()`, a registry entry, the new last value in `io(Modules)`, and the
   check in `create()` that the data can hold the matrices (`square`).
4. The binding of the class in `bindings/algorithm.cpp`, with `def_pickle`.
5. `restart::Criteria::get` lists the adaptations that keep the metric, separately from
   `keeps_metric()`; `tests/test_c_restart_criteria.py` checks that the two agree.
6. The adjustments in `Settings` (active, COVARIANCE without the eigendecomposition), the learning
   rates in `src/weights.cpp` when they differ, the conditions of `get_configspace`
   (`modcma/c_maes/__init__.py`), `tools/count_variants.py`.
7. The stubs and option tables, the user docs (the compatibility page, the guide, the deep dive),
   the changelog, and the three golden fixtures: the covering set changes.

## When it breaks

### A run restarts with `UnableToAdapt`

`UnableToAdapt` holds when the last matrix update failed (`successful_adaptation` is false) or σ is
not finite. Find which update failed: the decomposition of COVARIANCE (an eigenvalue not positive),
the Cholesky factorization of CMSA or COVARIANCE_NO_EIGV, a NaN in the matrix (it reaches
`coordinate_wise_variances`). `verbose=True` in the settings prints the failed decomposition of
COVARIANCE with C. The tests `TestNonFiniteMatrixRestarts` (`tests/test_c_regressions.py`) cover
these paths.

### The inverse drifts

`M @ M_inv` far from I in a long elitist run of MA-ES: look at `inverse_fallbacks` (updates that
could not be applied) and at the dimension (above `inverse_recompute_max_dim`, 30, there is no
scheduled recomputation). For scale: MATRIX with elitism and active at d = 50, on a rotated
ellipsoid of condition 1e6, seed 1, 1500 generations, gave a largest |M M_inv − I| of 1.2e-14 and no
fallback (measured during the review of #190). A matrix written from Python is not seen by the
Woodbury update: `M_inv` then stays stale. `TestFactorUpdates` in `tests/test_c_adaptation.py`
measures the drift.

### Results differ between machines with the same compiler

The LAPACK/BLAS dispatch depends on the dimension, the `constants`, and on whether LAPACK is
available (`modcma.build_info()["lapack"]`). A machine with scipy's LAPACK and one without use
different routines above the thresholds.

### The metric seems stale

For MATRIX, CHOLESKY, CMSA, COVARIANCE_NO_EIGV and NATURAL_GRADIENT, `metric()` is recomputed only
when `factor_version` changed. A matrix written from Python is not seen until the next update. For
COVARIANCE and COVARIANCE_NO_EIGV, the metric follows the last factorization, up to
`lazy_update_interval` generations behind C. The tests are in `tests/test_c_metric.py`.
