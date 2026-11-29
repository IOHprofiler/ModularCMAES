"""
The C++ ModularCMAES library: a modular CMA-ES in which every module (matrix adaptation, step-size adaptation, sampling, selection, restarts, bound correction, ...) is an option that combines freely with the others.

Use it through `modcma.c_maes`, which re-exports these names. The classes you need most are `ModularCMAES`, `parameters.Settings` and `parameters.Modules`, with the options in `options`. Submodules: `options` (the module options), `parameters` (settings, modules, weights, statistics), `sampling`, `mutation` (step-size adaptation), `matrix_adaptation`, `selection`, `bounds`, `center`, `repelling`, `restart` (criteria and strategies) and `es` (a (1+1)-ES and a (mu, lambda)-ES); the class `constants` (global switches); `set_seed`, `build_info` and `compute_ert`.
"""

from collections.abc import Callable, Sequence
from typing import Annotated, Any, ClassVar, overload

import numpy
import numpy.typing
from numpy.typing import NDArray

from modcma.c_maes.cmaescpp import (
    bounds as bounds,
    center as center,
    es as es,
    matrix_adaptation as matrix_adaptation,
    mutation as mutation,
    options as options,
    parameters as parameters,
    repelling as repelling,
    restart as restart,
    sampling as sampling,
    selection as selection
)


class constants:
    """
    Global switches of the library, as static properties (`constants.eigen_solver = 0`).

    They are process-wide: a change applies to every optimizer, also to ones that exist already, except for the cache settings, which are read when a sampler is created. Set them before creating optimizers, and not while optimizers run in other threads. They are not part of the saved state of an optimizer (pickle): a loaded run continues with the values of the process that loads it.
    """

    cache_max_doubles: ClassVar[int] = ...
    """
    The number of floats a sample cache may hold (default 2000000).

    A cache (the Sobol sampler, and `cache_samples`) holds max(cache_min_samples, the largest power of 2 <= cache_max_doubles / d) points of dimension d. Read when a sampler is created.
    """

    cache_min_samples: ClassVar[int] = ...
    """
    The least number of points a sample cache holds (default 128); see `cache_max_doubles`.
    """

    cache_samples: ClassVar[bool] = ...
    """
    Whether new optimizers cache their samples (default False).

    When True, the sampler of an optimizer created afterwards is wrapped in a `sampling.CachedSampler`: the first n samples (n from `cache_max_doubles` and `cache_min_samples`) are drawn and then repeated in the same cyclic order. Faster sampling, at the cost of a finite set of samples. Not applied to the SOBOL sampler, which caches its points itself.
    """

    clip_sigma: ClassVar[bool] = ...
    """
    Whether the step size is clipped after every adaptation (default False).

    When True, sigma is kept in [restart.MinSigma.tolerance, restart.MaxSigma.tolerance] (default [1e-20, 1e4]), as step sizes (the criterion MaxSigma reads its tolerance as a growth factor).
    """

    use_box_muller: ClassVar[bool] = ...
    """
    Whether the GAUSSIAN sample transformation uses the Box-Muller transform (default False).

    False: every uniform number is mapped to a normal one with the inverse normal CDF. True: pairs of uniform numbers are mapped with Box-Muller, a different random stream. No effect with `Settings.fast_sampling`, whose sampler (UNIFORM with GAUSSIAN) draws normal numbers with a ziggurat.
    """

    eigen_solver: ClassVar[int] = ...
    """
    The eigendecomposition of the covariance matrix (COVARIANCE) (default -1).

    Also used for `Adaptation.metric()` of the matrix adaptations that compute it when asked (all but COVARIANCE, SEPARABLE and NONE), and for the square root of `Settings.C0` of MATRIX and NATURAL_GRADIENT. -1: automatic, LAPACK dsyevd from `lapack_min_dim` on when LAPACK is available, Eigen below; 0: Eigen's SelfAdjointEigenSolver; 1: LAPACK dsyevd (divide and conquer); 2: LAPACK dsyevr (MRRR). 1 and 2 raise ValueError without LAPACK (`build_info()['lapack'] == 'none'`). LAPACK is several times faster in high dimension (d = 1000: 5.5 ms against 18.6 ms per generation, docs/performance.md); the results are not bit-identical to Eigen's.
    """

    cholesky_solver: ClassVar[int] = ...
    """
    The Cholesky factorization of CMSA and COVARIANCE_NO_EIGV (default -1).

    Also used for the factor of `Settings.C0` of CHOLESKY and CMSA. -1: automatic, LAPACK dpotrf from `lapack_min_dim` on when LAPACK is available, Eigen below; 0: Eigen's LLT; 1: LAPACK dpotrf (raises ValueError without LAPACK).
    """

    blas: ClassVar[int] = ...
    """
    The matrix products and the inverse of the matrix adaptations (default -1).

    Covers sampling a batch (Y = A Z), the updates of MATRIX (MA-ES) and NATURAL_GRADIENT (xNES), and the LU inverse of their matrix (dgetrf/dgetri). -1: automatic, BLAS/LAPACK from `blas_min_dim` on when available, Eigen below; 0: always Eigen; 1: always BLAS/LAPACK when available (Eigen otherwise).
    """

    blas_min_dim: ClassVar[int] = ...
    """
    The dimension from which `blas` = -1 uses BLAS and LAPACK (default 100).

    Below it, Eigen's products are faster (docs/performance.md, "LAPACK and BLAS in high dimension").
    """

    lapack_min_dim: ClassVar[int] = ...
    """
    The dimension from which `eigen_solver` = -1 and `cholesky_solver` = -1 use LAPACK (default 120).

    Below it, Eigen's decompositions are faster (docs/performance.md, "LAPACK and BLAS in high dimension").
    """

def build_info() -> dict[str, str]:
    """
    How the extension was built.

    Returns
    -------
    dict[str, str]
        'compiler': the compiler and its version, e.g. 'gcc 13.3.0';
        'fma': 'yes' when the code may use fused multiply-add instructions (which change
        the last bits of results), 'no' otherwise;
        'lapack': where LAPACK and BLAS come from: 'linked' (built with them, Accelerate
        on macOS), 'scipy' (scipy's, handed over at import) or 'none' (Eigen only).
    """

def set_seed(seed: int) -> None:
    """
    Seed the global random generator (mt19937).

    An optimizer without `Settings.seed` copies the global generator when it is created and then reseeds the global one from its next number, so that after set_seed(s) the optimizers created in the same order draw the same numbers. Samplers and bound corrections that are used on their own draw from the global generator directly. The global generator is not part of the saved state of an optimizer (pickle).

    Parameters
    ----------
    seed : int
        The seed.
    """

def compute_ert(running_times: Sequence[int], budget: int) -> tuple[float, int]:
    """
    The expected running time (ERT) of a set of runs.

    Parameters
    ----------
    running_times : list[int]
        The evaluations each run used; a run succeeded when it used fewer than budget.
    budget : int
        The budget of each run.

    Returns
    -------
    tuple[float, int]
        The sum of all running times divided by the number of successful runs (inf when no run succeeded, nan for an empty list), and the number of successful runs.
    """

class Population:
    """
    The individuals of one generation, as the columns of (d, capacity) buffers.

    The first n columns are the active individuals. Reading an array returns a view of the active columns that shares memory with the population: X, X_transformed, Z, Y and S are (d, n) matrices, f and t are (n,) vectors. Assigning an array replaces the whole buffer and leaves n unchanged. The buffers can hold more than n columns, e.g. after sequential selection stopped a generation early; those columns hold no population data, except the points that elitist selection dropped (see n_pool).

    A view is valid until the next generation: the optimizer then swaps pop and old_pop, and a restart or a larger population replaces the buffers (the view would read freed memory). Copy an array (`.copy()`) to keep its values.

    Create it as Population(d, n), n individuals with f = +inf and every other array 0, or as Population(X, Z, Y, f, S) from the arrays (d and n from the shape of X; t is 0).
    """

    @overload
    def __init__(self, dimension: int, n: int) -> None:
        """
        A population of n individuals in the given dimension.

        f is +inf for every individual; the other arrays are 0 (so a saved state holds no uninitialised memory, #91).
        """

    @overload
    def __init__(self, X: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], Z: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], Y: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], f: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], S: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')]) -> None:
        """
        A population from its arrays.

        Parameters
        ----------
        X : numpy.ndarray
            (d, n) the points; X_transformed is a copy of X.
        Z : numpy.ndarray
            (d, n) the samples of the sampler.
        Y : numpy.ndarray
            (d, n) the samples transformed by the matrix adaptation.
        f : numpy.ndarray
            (n,) the objective values.
        S : numpy.ndarray
            (d, n) the step sizes.

        t (the generation of each individual) is 0; d and n are the shape of X.
        """

    def sort(self) -> None:
        """
        Sort the active individuals by f, ascending, in every array.

        Ties keep their order and NaN values go last. Every individual is then ranked (n_ranked = n).
        """

    def resize_cols(self, size: int) -> None:
        """
        Reduce the number of active individuals to min(size, n).

        The buffers keep their capacity; this never adds individuals.
        """

    def keep_only(self, idx: Sequence[int]) -> None:
        """
        Keep only the given columns, in the given order.

        Every buffer becomes its columns idx (indices into the buffers, 0..capacity-1) and n and the capacity become len(idx).

        Parameters
        ----------
        idx : list of int
            The columns to keep; an index of capacity or more raises IndexError.
        """

    @property
    def n_finite(self) -> int:
        """
        The number of active individuals whose f is below +inf: neither +inf nor NaN.

        Unevaluated individuals have f = +inf. (Before 2.0, so had the worse individual of each pair under pairwise selection; it keeps its value now, see n_ranked. NaN values were counted, #208.)
        """

    @property
    def n_ranked(self) -> int:
        """
        The number of ranked individuals, the first ones; at most n.

        n, except after pairwise selection (`Mirror.PAIRWISE`): the winners of the mirrored pairs (and the parents, with elitism) come first, sorted by f, then the losers, sorted by f, with their real values. The losers get no negative weights in the active update, and MSR and PSR compare the ranked individuals only. Set by the selection; `sort`, `keep_only` and adding populations make every individual ranked again.
        """

    @n_ranked.setter
    def n_ranked(self, arg: int, /) -> None: ...

    @property
    def n_pool(self) -> int:
        """
        With elitism, the size of the sorted (mu + lambda) pool of which the selection kept the first n (0 or at most n: no point was dropped).

        The columns n..n_pool-1 of the buffers then hold the dropped points, the worst of the pool, in their order (they are not part of the arrays X, Z, Y, f, ...). The active update of the matrix gives its negative weights to the worst points of the pool, the last columns: these dropped points, and the worst kept ones when there are more negative weights than dropped points (the framework paper's "lambda - mu worst individuals", #161). Set by every selection; `keep_only` and adding populations reset it to 0.
        """

    @n_pool.setter
    def n_pool(self, arg: int, /) -> None: ...

    def __add__(self, other: Population) -> Population:
        """
        A new population with the active individuals of this one, then those of other.
        """

    def __iadd__(self, other: Population) -> Population:
        """Append the active individuals of other to this population (in place)."""

    @property
    def X(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')]:
        """
        (d, n) array: the sampled points, X = m + S * Y (elementwise), after bound correction.

        Points of the search space before the integer variables are rounded (see X_transformed).
        """

    @X.setter
    def X(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], /) -> None: ...

    @property
    def X_transformed(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')]:
        """
        (d, n) array: the points that are evaluated.

        X with the integer variables rounded (CoordinateMapping); equal to X without integer variables.
        """

    @X_transformed.setter
    def X_transformed(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], /) -> None: ...

    @property
    def Z(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')]:
        """
        (d, n) array: the samples drawn from the sampler (standard normal by default), lengthened by threshold convergence when it is on.
        """

    @Z.setter
    def Z(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], /) -> None: ...

    @property
    def Y(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')]:
        """
        (d, n) array: the samples Z transformed by the matrix adaptation (the shape of the search distribution), before scaling by the step size.
        """

    @Y.setter
    def Y(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], /) -> None: ...

    @property
    def S(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')]:
        """
        (d, n) array: the step size of every individual and coordinate.

        Every entry is sigma, unless sample_sigma is on (each individual draws its own step size around sigma, the same in its whole column) or the lower bound of an integer variable raises it.
        """

    @S.setter
    def S(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')], /) -> None: ...

    @property
    def f(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')]:
        """
        (n,) array: the objective values; +inf before an individual is evaluated.
        """

    @f.setter
    def f(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], /) -> None: ...

    @property
    def t(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')]:
        """
        (n,) array: the generation (Stats.t) in which each individual was sampled.
        """

    @t.setter
    def t(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], /) -> None: ...

    @property
    def d(self) -> int:
        """The dimension: the number of rows of the arrays."""

    @d.setter
    def d(self, arg: int, /) -> None: ...

    @property
    def n(self) -> int:
        """
        The number of active individuals: the columns 0..n-1 of the buffers (at most capacity; otherwise ValueError).
        """

    @n.setter
    def n(self, arg: int, /) -> None: ...

    @property
    def capacity(self) -> int:
        """The number of columns of the buffers (at least n)."""

    def __getstate__(self) -> object:
        """
        The state for pickle and copy (#91): the bytes of the object's C++ serialization (the format is described in the guide's page on saving and resuming a run), or (bytes, dict) with the attributes of a Python subclass. TypeError when the object holds a module that the library cannot save, such as a sampler defined in Python.
        """

    def __setstate__(self, state: object) -> None:
        """
        Restore the object from a state of __getstate__ (pickle and copy). ValueError when the state cannot be loaded: not a modcma state, written by a newer modcma, truncated, corrupted, or the state of another class; TypeError when it is not bytes.
        """

class Parameters:
    """
    The state of an optimizer: settings, module objects, populations and statistics.

    ModularCMAES works on a Parameters object (ModularCMAES.p). Every module choice of Settings.modules is an object here (adaptation, mutation, selection, sampler, bounds, ...), which can be inspected and, for experiments, changed. Every Parameters object has its own random generator: seeded with Settings.seed, or a copy of the global generator (set_seed) at creation.

    Create it as Parameters(settings), which copies the Settings and checks them (every field, the checks between fields and C0; ValueError), or Parameters(d), the same as Parameters(Settings(d)).
    """

    @overload
    def __init__(self, dimension: int) -> None:
        """
        Parameters with the default settings for this dimension (Settings(dimension)).
        """

    @overload
    def __init__(self, settings: parameters.Settings) -> None:
        """
        Parameters for the given settings (copied).

        The settings are checked first, every field and the checks between fields (ValueError, see Settings), and C0 again.
        """

    def adapt(self) -> None:
        """
        The adaptation at the end of a generation.

        Updates the evolution paths, the step size (clipped to the tolerances of the MinSigma and MaxSigma restart criteria when constants.clip_sigma is set), the matrix of the matrix adaptation and the restart criteria, then increments stats.t and stats.t_run. ModularCMAES.adapt calls it.
        """

    def resize_population(self, new_mu: int, new_lambda: int) -> None:
        """
        Change the population size now.

        Sets mu and lamb and resets the sampler and the weights. The populations keep their contents: the next generation compares with this one (elitism, MSR, PSR, sequential selection) and reserves the columns it needs. The restart strategies do not call it: they change mu and lamb, which the reset of the restart then uses. Setting mu or lamb calls it. Call it between generations.

        Parameters
        ----------
        new_mu : int
            The number of parents.
        new_lambda : int
            The number of offspring per generation.

        Raises
        ------
        ValueError
            Unless 1 <= new_mu <= new_lambda (#212); nothing changes then.
        """

    @property
    def settings(self) -> parameters.Settings:
        """
        The Settings of this optimizer, a copy of those it was created with.

        Setting a field of it checks that field alone: the checks between fields and the adjustments of the constructor do not run again, and the module objects are not rebuilt.
        """

    @settings.setter
    def settings(self, arg: parameters.Settings, /) -> None: ...

    @property
    def mu(self) -> int:
        """
        The current number of parents: settings.mu0 at first. A restart that changes lamb (IPOP, BIPOP, the cap of the first generation at the budget) sets it to the default of the new lambda, lamb // 2 (lamb // 4 with ssa SA or matrix_adaptation CMSA), or, when settings.mu0 was given, to mu0 / lambda0 of lamb, rounded half up, at least 1.

        Setting it calls resize_population(mu, lamb), so the weights and the sampler follow: until the next restart the run continues as one created with this mu0. settings.mu0 is not changed, so a restart that changes lamb (IPOP, BIPOP, the cap of the first generation at the budget) sets mu to the default of the new lambda, not to this mu's ratio to lamb. A value below 1 or above lamb raises ValueError (#212); to change both, call resize_population. Set it between generations.
        """

    @mu.setter
    def mu(self, arg: int, /) -> None: ...

    @property
    def lamb(self) -> int:
        """
        The current number of offspring per generation (lambda): settings.lambda0 at first, changed by IPOP and BIPOP restarts, and capped at a restart near the end of the budget (the first generation of the new run takes at most the rest).

        Setting it calls resize_population(mu, lamb), as setting mu does. A value below 1 or below mu raises ValueError (#212). Set it between generations. It is not the same as creating the optimizer with this lambda0 when the run has restart criteria (restart_strategy other than NONE): they keep the windows they computed from the lamb the run started with until the next restart, and some criteria exist only when the optimizer was created with lambda0 > 1. A restart strategy that changes the population sets it again.
        """

    @lamb.setter
    def lamb(self, arg: int, /) -> None: ...

    @property
    def adaptation(self) -> matrix_adaptation.Adaptation:
        """
        The matrix adaptation, a matrix_adaptation.Adaptation of the type chosen by modules.matrix_adaptation.

        Holds the mean m, the evolution paths and the matrix of the search distribution.
        """

    @adaptation.setter
    def adaptation(self, arg: matrix_adaptation.Adaptation, /) -> None: ...

    @property
    def criteria(self) -> restart.Criteria:
        """
        The restart criteria (restart.Criteria); its list items can be changed from Python.
        """

    @criteria.setter
    def criteria(self, arg: restart.Criteria, /) -> None: ...

    @property
    def stats(self) -> parameters.Stats:
        """The statistics of the run (Stats)."""

    @stats.setter
    def stats(self, arg: parameters.Stats, /) -> None: ...

    @property
    def weights(self) -> parameters.Weights:
        """The recombination weights and learning rates in use (Weights)."""

    @weights.setter
    def weights(self, arg: parameters.Weights, /) -> None: ...

    @property
    def pop(self) -> Population:
        """The population of the current generation."""

    @pop.setter
    def pop(self, arg: Population, /) -> None: ...

    @property
    def old_pop(self) -> Population:
        """
        The population of the previous generation, sorted: the parents for elitism, and the reference of MSR, PSR and sequential selection.
        """

    @old_pop.setter
    def old_pop(self, arg: Population, /) -> None: ...

    @property
    def sampler(self) -> sampling.Sampler:
        """
        The sampler of the samples z (sampling.Sampler), built from modules.sampler, sample_transformation and orthogonal (and settings.fast_sampling). The mutation forms the mirrored pairs, not the sampler.
        """

    @sampler.setter
    def sampler(self, arg: sampling.Sampler, /) -> None: ...

    @property
    def mutation(self) -> mutation.Strategy:
        """
        The mutation (mutation.Strategy, by modules.ssa): the step size sigma and its adaptation, threshold convergence, sequential selection and sampled step sizes.
        """

    @mutation.setter
    def mutation(self, arg: mutation.Strategy, /) -> None: ...

    @property
    def selection(self) -> selection.Strategy:
        """The selection (selection.Strategy): pairwise selection and elitism."""

    @selection.setter
    def selection(self, arg: selection.Strategy, /) -> None: ...

    @property
    def restart_strategy(self) -> restart.Strategy:
        """
        The restart strategy (restart.Strategy, by modules.restart_strategy): the population size and step size of the next run.
        """

    @restart_strategy.setter
    def restart_strategy(self, arg: restart.Strategy, /) -> None: ...

    @property
    def repelling(self) -> repelling.Repelling:
        """
        The repelling restarts (repelling.Repelling, by modules.repelling_type): the archive of taboo points.
        """

    @repelling.setter
    def repelling(self, arg: repelling.Repelling, /) -> None: ...

    @property
    def bounds(self) -> bounds.BoundCorrection:
        """
        The bound correction (bounds.BoundCorrection, by modules.bound_correction).
        """

    @bounds.setter
    def bounds(self, arg: bounds.BoundCorrection, /) -> None: ...

    @property
    def center_placement(self) -> center.Placement:
        """
        The placement of the mean after a restart (center.Placement, by modules.center_placement).
        """

    @center_placement.setter
    def center_placement(self, arg: center.Placement, /) -> None: ...

    @property
    def coordinate_mapping(self) -> parameters.CoordinateMapping:
        """The rounding of the integer variables (CoordinateMapping)."""

    @coordinate_mapping.setter
    def coordinate_mapping(self, arg: parameters.CoordinateMapping, /) -> None: ...

    def __getstate__(self) -> object:
        """
        The state for pickle and copy (#91): the bytes of the object's C++ serialization (the format is described in the guide's page on saving and resuming a run), or (bytes, dict) with the attributes of a Python subclass. TypeError when the object holds a module that the library cannot save, such as a sampler defined in Python.
        """

    def __setstate__(self, state: object) -> None:
        """
        Restore the object from a state of __getstate__ (pickle and copy). ValueError when the state cannot be loaded: not a modcma state, written by a newer modcma, truncated, corrupted, or the state of another class; TypeError when it is not bytes.
        """

class ModularCMAES:
    """
    The modular CMA-ES.

    Create it as ModularCMAES(settings), which copies the Settings; ModularCMAES(d), the same as ModularCMAES(Settings(d)); or ModularCMAES(parameters), which works on the given Parameters without copying them (p is parameters). The signature of 1.x, ModularCMAES(fitness_func, d, ...), raises TypeError. Then run it in one of two ways:

    - with an objective function: run() (or calling the object) until a break condition holds, step() for one generation, or mutate(), select(), recombine() and adapt() for the steps of a generation;
    - ask-tell, for an objective that is evaluated outside the optimizer (in parallel, on a cluster): ask() returns the points to evaluate, tell() takes their objective values.

    step() and run() are loops over ask() and tell(), so both ways give the same results, bit for bit. The state, including the statistics and the best solution (p.stats.global_best), is in p.

    With the gradient of the objective, run(f, gradient=g) (or, with ask-tell, inject_gradient()) puts a point along the negative gradient into every population (gradient injection).

    pickle, copy.deepcopy and copy.copy save and restore the whole state at any point of a run, also between ask() and tell(); the loaded optimizer continues bit for bit. The objective is not saved: pass it again (#91).
    """

    @overload
    def __init__(self, parameters: Parameters) -> None:
        """
        An optimizer that works on the given Parameters (shared, not copied: p is parameters).
        """

    @overload
    def __init__(self, dimension: int) -> None:
        """
        An optimizer with the default settings for this dimension: the same as ModularCMAES(Settings(dimension)).
        """

    @overload
    def __init__(self, settings: parameters.Settings) -> None:
        """An optimizer for the given Settings (copied)."""

    @overload
    def __init__(self, fitness_func: Callable, *args, **kwargs) -> None:
        """
        The signature of modcma 1.x (the pure-Python implementation): raises TypeError.
        """

    @property
    def center_of_mass(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')]:
        """
        The center of mass, (d,) array: the mean of the search distribution as a point of the objective (integer variables rounded; inside the bounds when a bound correction is used), pycma's `xfavorite`. The current mean: during a run it moves with every generation.

        Every run ends with its evaluation, recorded in `p.stats.centers` (#111). With a noisy objective the value of `p.stats.global_best` is biased low (it was selected for being low); the mean averages over the population and, with a large population, is often closer to the optimum.
        """

    def recombine(self) -> None:
        """
        Move the mean to the weighted mean of the mu best individuals.

        m_old = m, then m = m_old + sum_k positive[k] (X[:, k] - m_old) over the first mu columns of the (sorted) population; with the utility weights of NES/xNES, over every individual. The third step of a generation, after select(). Raises RuntimeError while the points of a generation wait for their values (after ask(), or an interrupted mutate() or step()).
        """

    def mutate(self, objective: Callable[[numpy.typing.NDArray[numpy.float64]], float], *, gradient: Callable[[numpy.typing.NDArray[numpy.float64]], numpy.typing.ArrayLike] | None = None) -> None:
        """
        Sample and evaluate a generation: the first step of a generation.

        Restarts first when a restart criterion holds (the run that ends evaluates its center of mass with objective, and repelling the points of its hill-valley tests). Then select(), recombine() and adapt() complete the generation. Every call samples a new generation, as in 1.x; only a generation that ask() started is completed instead (its points evaluated with objective). When the optimizer stops (stop_conditions()), it evaluates the final center of mass instead of a generation, and select(), recombine() and adapt() then do nothing: the 1.x loop `while not es.break_conditions(): es.mutate(f); es.select(); ...` ends as run() does. Once the optimizer has stopped (break_conditions()), mutate() evaluates nothing, and the steps after it do nothing, until the limit that stopped it is raised (see step()).

        Parameters
        ----------
        objective : callable
            The objective function, called with a (d,) array, returns a float.
        gradient : callable, optional
            The gradient of the objective, called with a (d,) array, returns d numbers: gradient injection, as for run().
        """

    def select(self) -> None:
        """
        Select the individuals of the evaluated generation: the second step.

        Applies elitism ((mu + lambda) selection: the parents join the offspring), sorts the population by f (with mirrored PAIRWISE, the losers of the pairs last), keeps at most lambda individuals and updates the statistics (current_avg, current_best, global_best, success_ratio); see selection.Strategy. Raises RuntimeError while the points of a generation wait for their values (after ask(), or an interrupted mutate() or step()).
        """

    def adapt(self) -> None:
        """
        Adapt the search distribution: the last step of a generation.

        Updates the evolution paths, the step size, the matrix and the restart criteria, and increments p.stats.t (Parameters.adapt). Raises RuntimeError while the points of a generation wait for their values (after ask(), or an interrupted mutate() or step()).
        """

    def step(self, objective: Callable[[numpy.typing.NDArray[numpy.float64]], Any], *, vectorized: bool = False, gradient: Callable[[numpy.typing.NDArray[numpy.float64]], numpy.typing.ArrayLike] | None = None) -> bool:
        """
        Run one generation (with a restart first, when one is due).

        When the optimizer stops (stop_conditions()), the call evaluates the final center of mass instead, one evaluation, and returns False. Once the optimizer has stopped (break_conditions()), step() evaluates nothing and returns False; the state is kept as it was at the stop. Raising the limit that stopped it (p.settings.budget, p.settings.max_generations, or a lower p.settings.target) continues the run from that state, with step(), ask() or run(); the budget is never exceeded.

        Parameters
        ----------
        objective : callable
            The objective function. Called with a (d,) array, it returns a float; with vectorized=True it is called with every batch of points as a (k, d) array and returns k values.
        vectorized : bool, default False
            Whether objective evaluates a batch of points in one call.
        gradient : callable, optional
            The gradient of the objective (gradient injection): called once per population with its center of mass, a (d,) array, it returns d numbers. A point along the negative gradient from the mean, at the length of a typical sample, replaces one point of the population (with mirrored sampling, a mirrored pair); see inject_gradient. Also with vectorized=True, gradient gets one point.

        Returns
        -------
        bool
            False when the optimizer has stopped (see break_conditions), True otherwise.
        """

    def __call__(self, objective: Callable[[numpy.typing.NDArray[numpy.float64]], Any], *, vectorized: bool = False, gradient: Callable[[numpy.typing.NDArray[numpy.float64]], numpy.typing.ArrayLike] | None = None) -> None:
        """Run until a break condition holds: the same as run()."""

    def run(self, objective: Callable[[numpy.typing.NDArray[numpy.float64]], Any], *, vectorized: bool = False, gradient: Callable[[numpy.typing.NDArray[numpy.float64]], numpy.typing.ArrayLike] | None = None) -> None:
        """
        Run generations while no break condition holds.

        The break conditions are checked before every generation, the first one too: the run never exceeds the budget, and an optimizer that has stopped does not run again. Every run ends with the evaluation of its center of mass, the last one too (#111). The result is in p.stats (global_best, evaluations, centers). A vectorized objective saves a Python call per evaluation.

        Parameters
        ----------
        objective : callable
            The objective function. Called with a (d,) array, it returns a float; with vectorized=True it is called with every batch of points as a (k, d) array and returns k values.
        vectorized : bool, default False
            Whether objective evaluates a batch of points in one call.
        gradient : callable, optional
            The gradient of the objective (gradient injection): called once per population with its center of mass, a (d,) array, it returns d numbers. A point along the negative gradient from the mean, at the length of a typical sample, replaces one point of the population (with mirrored sampling, a mirrored pair); see inject_gradient. Also with vectorized=True, gradient gets one point.
        """

    def ask(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C')]:
        """
        The points to evaluate next, a new (k, d) array (row i is point i).

        Starts a generation when none is in progress; until tell(), it returns the same points (call it again after inject_gradient()). k >= 1 is the largest batch that can be evaluated in any order:

        - usually lambda; with ssa=TPA lambda + 2, its two test points, except after a generation whose elitist selection kept every parent (#179). TPA_INPLACE adds no points.
        - with sequential selection, the points up to the first one after which the generation may stop (with TPA's two), then one point at a time (a pair with mirrored PAIRWISE).
        - one point, the center of mass, at the end of every run: a restart asks for it first and, with repelling restarts, then for the points of the hill-valley tests, one at a time; when the optimizer stops (stop_conditions()), the last ask() returns it, and break_conditions() holds after its tell().

        Once the optimizer has stopped (break_conditions()), ask() raises RuntimeError. Raising the limit that stopped it (p.settings.budget, p.settings.max_generations, or a lower p.settings.target) continues the run from the state of the stop.

        Returns
        -------
        numpy.ndarray
            (k, d), in the space of the objective; a copy, so changing it does not change the optimizer (give changed points to tell(f, X)).

        Raises
        ------
        RuntimeError
            The optimizer has stopped (break_conditions()); the message names the stop and the limit to raise, e.g. "the optimizer has stopped (budget); raise p.settings.budget to continue".
        """

    def tell(self, f: numpy.typing.ArrayLike, X: numpy.typing.ArrayLike | None = None) -> bool:
        """
        Give the objective values of the points of ask().

        Completing a generation runs select(), recombine() and adapt(); then break_conditions() tells whether to stop.

        Parameters
        ----------
        f : array_like
            (k,) the objective values of the k points of ask(), in the same order.
        X : array_like, optional
            (k, d), or (d,) for one point: the points that were evaluated, when they differ from the asked ones (repaired or injected solutions). A row that differs from the asked point replaces it; for an individual of the population, its y and z are derived from the row with its step size, as for elitism. Such an individual far outside the distribution enters the update clipped: z is shortened to a length of at most sqrt(d) + 2 d / (d + 2), and y and its x with it (Hansen 2011, "Injecting external solutions into CMA-ES"; pycma); the statistics keep the evaluated point and its value.

        Returns
        -------
        bool
            True when this completed a generation (or the final center of mass, when the optimizer stops), False when ask() has more points of this generation.

        Raises
        ------
        RuntimeError
            No points are pending (call ask() first; once the optimizer has stopped, the message names the stop and the limit to raise, as ask()'s).
        ValueError
            f or X does not match the points of ask().
        """

    @property
    def has_pending(self) -> bool:
        """Whether ask() has points that wait for tell()."""

    @property
    def accepts_gradient(self) -> bool:
        """
        Whether inject_gradient() can be called now: the points of ask() are the first batch of a new population, and no gradient was injected into it.

        True from the ask() that starts a population until its first tell(); False while ask() returns a center of mass, the points of a hill-valley test, or a later batch of a population (sequential selection).
        """

    def inject_gradient(self, g: numpy.typing.ArrayLike) -> None:
        """
        Inject the gradient at the center of mass (gradient injection, ask-tell).

        Between the ask() that returns a new population (accepts_gradient) and its tell(): individual 0 of the population becomes the point along the negative gradient from the mean m, at the length of a typical sample,

            x = m - sigma * c * C g / sqrt(g^T C g),

        with c = E||N(0, I)|| (the expected length of a sample z of the sampler, Weights.expected_length_z) and sigma^2 C the covariance of the samples (Hansen 2011, Eq. 14, with c for his sqrt(d)). With sampled step sizes or integer variables the point gets the step size of the individual it replaces. With mirrored sampling the next individual becomes its mirror, m + sigma * c * C g / sqrt(g^T C g), so the pair stays a pair. With a bound correction the point is moved into the box by `bounds.BoundCorrection.correct_point` (RESAMPLE clips it), and its integer variables are rounded; it then enters the update as a point given to tell(f, X): clipped when it is far outside the distribution. A point in a taboo region of the repelling archive is not injected. The samples are drawn as without injection, so a bad gradient costs the replaced sample (and its mirror).

        Call ask() again for the points with the gradient point; run(f, gradient=...) and step() do the same.

        Parameters
        ----------
        g : array_like
            (d,) the gradient of the objective at center_of_mass. A zero gradient changes nothing.

        Raises
        ------
        RuntimeError
            accepts_gradient is False: the points of ask() are not a new population, or a gradient was already injected into it.
        ValueError
            g does not have d finite entries (a gradient is then still accepted).
        """

    def break_conditions(self) -> bool:
        """
        Whether the optimizer has stopped; meaningful between generations (after tell() returned True).

        True when stop_conditions() hold and the final center of mass has been evaluated (the last ask() and tell(), or step()). While it holds, step() and mutate() evaluate nothing and ask() raises RuntimeError: the state stays as it was at the stop. False again when the stop conditions no longer hold, after p.settings.budget or p.settings.max_generations was raised or p.settings.target lowered: the run continues from that state. After a stop by a restart criterion with restart_strategy STOP, setting p.settings.modules.restart_strategy to RESTART continues with a restart (which records the run in p.stats.centers a second time, see Stats.centers).
        """

    def stop_conditions(self) -> bool:
        """
        Whether the optimizer should stop: then the next ask() (or step()) evaluates the final center of mass, and break_conditions() holds after it.

        True when one of these holds: p.stats.t reached settings.max_generations; the best objective value is at most settings.target; the next generation (lambda points, and with ssa=TPA its 2 test points, also when the generation skips them) would leave no evaluation of settings.budget for the final center of mass; a restart is due, but its center, the smallest first generation of the new run (2 points, and TPA's 2) and that run's center of mass would exceed settings.budget; or restart_strategy is STOP and a restart criterion holds.
        """

    @property
    def p(self) -> Parameters:
        """
        The Parameters: the state of the optimizer (settings, modules, population, statistics).
        """

    def __getstate__(self) -> object:
        """
        The state for pickle and copy (#91): the bytes of the object's C++ serialization (the format is described in the guide's page on saving and resuming a run), or (bytes, dict) with the attributes of a Python subclass. TypeError when the object holds a module that the library cannot save, such as a sampler defined in Python.
        """

    def __setstate__(self, state: object) -> None:
        """
        Restore the object from a state of __getstate__ (pickle and copy). ValueError when the state cannot be loaded: not a modcma state, written by a newer modcma, truncated, corrupted, or the state of another class; TypeError when it is not bytes.
        """
