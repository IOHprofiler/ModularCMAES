# Restarts

A CMA-ES run converges to one optimum. On multimodal problems, restarting from elsewhere, often with
a larger population, is the most effective way to find a better one. Four parts work together: the
restart criteria (when a run ends), the restart strategy (what happens then, and with which
population size), the center placement (where the next run starts) and repelling restarts (where
it should not go). At the start of every generation:

```mermaid
flowchart TD
    stopq{"stop_conditions()?<br>budget (also: no room for a new run), target,<br>max_generations; with STOP, a restart criterion"}
    criteria{"a restart criterion met?<br>(es.p.criteria)"}
    next["next generation"]
    stop["evaluate the final center of mass;<br>the optimizer stops"]
    strategy["restart strategy: λ and σ of the new run"]
    com["evaluate the run's center of mass;<br>record the run in es.p.stats.centers"]
    hv["repelling restarts: hill–valley tests;<br>the run's result joins the archive,<br>or the basin of a point already there"]
    place["new run: C reset to the identity (or C0),<br>the mean from center_placement"]
    stopq -- "yes" --> stop
    stopq -- "no" --> criteria
    criteria -- "no" --> next
    criteria -- "yes" --> strategy --> com --> place
    com -- "repelling_type" --> hv --> place
    place --> next
```

## Restart strategies

| `restart_strategy` | when a criterion holds |
|---|---|
| `NONE` | nothing happens; the run continues until the budget is used (default). Only `UnableToAdapt`, a matrix that cannot be updated, restarts it, with the same λ |
| `STOP` | the run ends, and the optimizer stops (`stop_conditions()`, then `break_conditions()`). Setting `es.p.settings.modules.restart_strategy` to `RESTART` afterwards continues it with a restart, which evaluates the run's center of mass again and records the run a second time in `stats.centers` and `stats.solutions`. Switched to `IPOP` or `BIPOP` in place, it restarts without growing λ: the restart strategy was built for `STOP` |
| `RESTART` | restart with the same λ |
| `IPOP` | restart with λ doubled, up to 2⁹ λ₀ (Auger & Hansen 2005) |
| `BIPOP` | alternate between a regime of large populations (doubling, up to 2⁹ λ₀ as IPOP) and one of small populations with a random size between λ₀ and the latest large one: each restart uses the regime that has used fewer evaluations so far (Hansen 2009; the population sizes as pycma's `fmin`) |

IPOP and BIPOP are the strongest choices on multimodal functions with a global structure (such as
Rastrigin); see the [multimodal example](../examples/multimodal.md).

When a restart changes λ, µ is the default of the new λ: λ/2, or λ/4 with `ssa=SA` or
`matrix_adaptation=CMSA`, rounded down, as in pycma's `fmin` (`popsize // 2`). When `mu0` was
given, µ keeps its ratio to λ instead: µ₀λ/λ₀, rounded. Before 2.0 µ kept the ratio µ₀/λ₀ in every
case, rounded by IPOP and truncated by BIPOP: with an odd λ₀ (d = 3: λ₀ = 7) the doubled λ = 14
had µ = 6, against pycma's 7.

## Restart criteria

A restart happens when any criterion in `es.p.criteria.items` is met. With `NONE` only
`UnableToAdapt` is used (the matrix could not be updated); with the other strategies the list
contains the stopping criteria of pycma: `MinSigma`, `MaxSigma`, `ExceededMaxIter`,
`NoImprovement`, `Stagnation`, `MinDSigma`, `MaxDSigma`, `FlatFitness`, `TolX`, `NoEffectCoord`
and, for `COVARIANCE`, `SEPARABLE` and `NONE`, `ConditionC` and `NoEffectAxis`; and
`TooMuchRepelling` with repelling restarts. The other matrix adaptations would need an O(d³)
decomposition per update for `ConditionC` and `NoEffectAxis`, and use the diagonal of C where the
σ criteria need its largest or smallest eigenvalue
([compatibility](compatibility.md#combinations-that-change-the-meaning-of-an-option)). Each
criterion is described in the [reference](../reference/restart.md).

The criteria measure the current run: `ExceededMaxIter` ends a run after `max_iter` generations
(pycma's `maxiter`), and `TolX`, `MaxSigma`, `MaxDSigma` and `MinDSigma` compare σ with the step
size the run started with, which is smaller than `sigma0` in the small runs of BIPOP.

```python
import numpy as np
import modcma

def rastrigin(X):
    return 10 * X.shape[1] + np.sum(X**2 - 10 * np.cos(2 * np.pi * X), axis=1)

settings = modcma.settings_from_dict(
    5, restart_strategy="IPOP", x0=np.full(5, 3.0), budget=20_000, seed=1
)
es = modcma.ModularCMAES(settings)
print([criterion.name for criterion in es.p.criteria.items])
es.run(rastrigin, vectorized=True)
print("runs:", len(es.p.stats.centers), "final lambda:", es.p.lamb)
```

The tolerances are class attributes, shared by all optimizers (set them before creating one):

```python
modcma.restart.MinSigma.tolerance = 1e-12   # restart once sigma < 1e-12 (default 1e-20)
modcma.restart.MinSigma.tolerance = 1e-20   # back to the default
```

The list can be changed per optimizer: remove criteria, or add your own by subclassing
`Criterion`:

```python
class BudgetPerRun(modcma.restart.Criterion):
    """Restart every 1000 evaluations."""

    def __init__(self):
        super().__init__("BudgetPerRun")
        self.start = 0

    def on_reset(self, parameters):
        self.start = parameters.stats.evaluations

    def update(self, parameters):
        self.met = parameters.stats.evaluations - self.start >= 1000

es = modcma.ModularCMAES(modcma.settings_from_dict(5, restart_strategy="RESTART", budget=5_000, seed=1))
es.p.criteria.items = [BudgetPerRun()]
es.run(rastrigin, vectorized=True)
print("runs:", len(es.p.stats.centers))
```

Every run ends with an evaluation of its center of mass (the mean; clipped to the bounds when a
bound correction is used, with the integer variables rounded), at a restart and when the optimizer
stops, as pycma's `eval_final_mean`. `es.p.stats.centers` holds a record of every run (`Center`):
the evaluated point (`x`, `y`), the step size `sigma` and the shape `metric` the run ended with,
the `reasons` it ended, and `std`, σ times the longest axis of the shape, which tells how far the
run converged:

```python
for center in es.p.stats.centers:
    print(f"y = {center.y:9.3g}  std = {center.std:.1e}  reasons = {center.reasons}")
```

* Evaluating the center of mass costs one evaluation per run; the budget always keeps it.
* Repelling restarts archive the better of the center of mass and the best solution of the run.
* The center of the new run, chosen by `center_placement`, is not evaluated.

## Where a restart begins

`center_placement` chooses the mean of each new run: `X0` (the starting point, default), `ZERO`
(the origin), `UNIFORM` (a uniform random point in the bounds), `CENTER` (the center of the
bounds), or, with repelling restarts, `NOVELTY_WEIGHTED` and `MAXIMIN_TABOO`, which favour points
far from the optima found so far.

`UNIFORM`, `NOVELTY_WEIGHTED` and `MAXIMIN_TABOO` sample their points in the box `[lb, ub]`. In a
coordinate with an infinite bound there is no uniform distribution; they sample uniformly in
[x0 − 2σ0, x0 + 2σ0] instead, with x0 the starting point (`Settings.x0`, or `Settings.center`,
the [rule for infinite bounds](bound-correction.md#where-the-search-starts)). With one finite bound the interval is shifted so that it
starts at lb (or ends at ub) when it would cross it. `NOVELTY_WEIGHTED` and `MAXIMIN_TABOO`
divide the distances in such a coordinate by the width of this interval, 4σ0, as they divide
the others by ub − lb.

## Repelling restarts

Repelling restarts keep each new run away from the optima found before (de Nobel et al. 2024): the
centers of mass of earlier runs (or their best points, when better) become *taboo points*, with a
region around each, and samples in a taboo region are rejected. Hill–valley tests run when a run
ends with a restart: they decide whether its result is a new taboo point or lies in the basin of
one already in the archive.
This helps to find *different* optima, for example when several good solutions are wanted, and
avoids spending restarts on optima that are already known.

* `repelling_type`: `NONE` (default), `COVERAGE` (the size of the taboo regions follows the
  fraction of the space covered) or `ADAPTIVE` (the size adapts to the rate of rejected samples;
  experimental, see below). It replaces the bool `repelling_restart` of 1.2.0, which still works
  with a `DeprecationWarning`: `True` sets `COVERAGE`, the repelling of 1.2.0 (with a coverage of
  2 instead of 20, and the radius below), `False` sets `NONE`.
* `repelling_metric`: the distance to a taboo point: `CURRENT` (default: in the metric of the
  current covariance matrix, the Mahalanobis distance of the paper's Eq. (8), as in the releases
  1.0.8 to 1.2), `EUCLIDEAN` (the default of the development branch from July 2026 to #158, in no
  release) or `ARCHIVED` (in the metric of the run that found the point).

They change what `ask()` returns: the points of the hill–valley tests are asked one at a time.

**The radius of `COVERAGE`** (de Nobel et al. 2024, Eqs. (10) and (11)). The distance to a taboo
point is divided by the current σ, so the radius δ is in units of σ. It is set from the volume of
the box in σ₀ units: δ = (S n_T / (c σ₀^d N))^(1/d) Γ(d/2 + 1)^(1/d) / √π, with S the volume of the
box (10^d with an infinite bound), c the coverage (`es.p.repelling.coverage`, 2), N the runs so far
and n_T the runs that ended in the basin of the point, so the taboo regions cover 1/c of the box.

* σ₀ is the problem's (`Settings.sigma0`), also in BIPOP's small runs, which start with
  σ₀·10^(−2U): Eq. (10) has one σ₀, the input of the algorithm.
* δ grows with the width of the box over σ₀, and so does the volume of the taboo regions in σ
  units. A large box with a small σ₀ gives a radius of many σ, which rejects every sample near a
  taboo point, and `TooMuchRepelling` then ends the run.
* For large d, δ tends to √(d/(2πe))·(width/σ₀), about 0.24√d times the ratio. With σ₀ = 2 in
  [−5, 5]^d it is 2.7 at d = 5, 4.0 at d = 10 and 5.6 at d = 20 for a point found in one of two
  runs, about 1.25√d, while a sample lies about √d σ from the mean (in the Mahalanobis distance of
  `CURRENT`): while the mean is near a taboo point, most samples are rejected. δ is computed in
  logarithms and stays finite at large d (S = 10^500 for d = 500).
* Before #158 the volume was divided by σ₀ instead of σ₀^d, as the paper's Eq. (10) writes it, so
  δ changed when the box and σ₀ were scaled together, and δ had an extra factor 1/√d. In the
  experiment of #158 (BBOB f19, f21 and f22, d = 5, 10 and 20) the new radius with `CURRENT`
  solved 128 of 270 runs, against 109 with the former radius and 101 without repelling.

**`ADAPTIVE` is experimental**: modcma's own work in progress, without a published source. In the
experiment of #158 (BBOB f21 and f22, d = 5 to 40, `RESTART` and `IPOP`) it solved 99 of 240
runs, against 107 without repelling and 144 with `COVERAGE` and `CURRENT`.

## The options

<!-- options: RestartStrategy -->
**`modcma.options.RestartStrategy`**: When the optimizer restarts, and with which population size (`Modules.restart_strategy`; default NONE). A restart happens when a restart criterion (`Parameters.criteria`, module `restart`) is met: the run ends with the evaluation of its center of mass, the mean is placed again (`CenterPlacement`), sigma is reset to sigma0 (BIPOP: possibly smaller) and the adaptation starts over. Except for NONE, the strategies use the full set of criteria (see `restart.Criteria`). With lambda0 = 1, IPOP and BIPOP become RESTART.

| value | |
|---|---|
| `NONE` | No restart criteria other than `restart.UnableToAdapt`, the default: the optimizer only restarts (with the same population size) when its adaptation fails. |
| `STOP` | Use the restart criteria as stopping criteria: the run ends when one of them is met, without a restart. |
| `RESTART` | Restart with the same population size whenever a restart criterion is met. |
| `IPOP` | IPOP-CMA-ES (Auger & Hansen 2005): every restart multiplies lambda by `restart.IPOP.ipop_factor` (2), up to 2^9 lambda0 (`restart.IPOP.max_lambda_factor`); mu is the default of the new lambda, or the ratio of a given mu0. Larger populations help on multimodal functions with a global structure. |
| `BIPOP` | BIPOP-CMA-ES (Hansen 2009): alternates between a large population, which doubles every time it is used up to 2^9 lambda0 (as IPOP), and a small one with a random size between lambda0 and the latest large population (as pycma; Hansen 2009 has half of it, #140) and a smaller initial sigma, sigma0 10^(-2 U) with U uniform in (0, 1). Each restart uses the regime that has used fewer evaluations so far (the first run counts as small), so both get about half of the evaluations; a small run takes at most half of what the large regime has used. mu as with IPOP. See `restart.BIPOP`. |
<!-- /options -->

<!-- options: RepellingType -->
**`modcma.options.RepellingType`**: Repelling restarts (`Modules.repelling_type`; default NONE): de Nobel et al. 2024, "Avoiding redundant restarts in multimodal global optimization" (doi:10.1007/978-3-031-70068-2_17). After a restart, the result of the run (the better of its best point and its final center of mass) joins an archive of taboo points, unless hill-valley tests (which evaluate the objective at up to 10 points per taboo point) show that it lies in the basin of a point already there. A new sample whose distance to a taboo point (`RepellingMetric`, divided by the current sigma) is below the point's radius is rejected and drawn again; the radius shrinks by 0.95^(1/d) with every rejection in a generation, and only the taboo points near the mean are checked. This steers later runs away from the basins already found. Only useful with restarts; with a restart strategy other than NONE it adds the restart criterion `restart.TooMuchRepelling`.

| value | |
|---|---|
| `NONE` | No repelling, the default. |
| `COVERAGE` | Radii from a coverage of the search volume (de Nobel et al. 2024, Eqs. (10), (11)): r = (n_T S / (c sigma0^d N))^(1/d) Gamma(d/2 + 1)^(1/d) / sqrt(pi), in units of the current sigma, with S the volume of the box (10^d with an infinite bound), c = `Repelling.coverage` (2), N the runs so far and n_T the runs that ended in the basin of the point. sigma0 is the problem's, also in BIPOP's small runs; the paper divides by sigma0 instead of sigma0^d (#158). See `repelling.CoverageRepelling`. |
| `ADAPTIVE` | Experimental (modcma's own, without a published source): radii adapted from the rejection rate of the samples and the evaluations the runs need, between a minimum and a maximum radius. In the experiment of #158 (BBOB f21 and f22, d = 5 to 40, RESTART and IPOP) it solved 99 of 240 runs, 107 without repelling and 144 with COVERAGE (the compatibility page). |
<!-- /options -->
