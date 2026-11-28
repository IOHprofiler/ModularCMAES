// Bindings of the settings, the parameters, the population, the optimizer and the ES baselines.
#include "common.hpp"

namespace modcma_python
{
namespace
{
using RowMatrix = Eigen::Matrix<Float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

//! numpy.asarray(value, dtype="float64"): an array, a sequence or a number from Python
nb::object as_float64_array(nb::handle value)
{
    static const nb::object asarray = nb::module_::import_("numpy").attr("asarray");
    return asarray(value, nb::arg("dtype") = "float64");
}

//! Getter of a population array: a view of the active columns 0..n-1 (bound with
//! rv_policy::reference_internal, so the view keeps the population alive)
auto active_columns(Matrix Population::*member)
{
    return [member](Population &p) {
        Matrix &m = p.*member;
        const auto n = std::min<Eigen::Index>(static_cast<Eigen::Index>(p.n), m.cols());
        return Eigen::Map<Matrix>(m.data(), m.rows(), n);
    };
}

auto active_entries(Vector Population::*member)
{
    return [member](Population &p) {
        Vector &v = p.*member;
        const auto n = std::min<Eigen::Index>(static_cast<Eigen::Index>(p.n), v.size());
        return Eigen::Map<Vector>(v.data(), n);
    };
}

constexpr auto view = nb::rv_policy::reference_internal;

template <typename Buffer> auto assign_buffer(Buffer Population::*member)
{
    return [member](Population &p, const Buffer &value) { p.*member = value; };
}

//! Getter of a vector of Settings derived from lb and ub: a read-only view (bound with
//! rv_policy::reference_internal); set lb or ub instead (#136)
auto derived_vector(Vector parameters::Settings::*member)
{
    return [member](const parameters::Settings &s) {
        const Vector &v = s.*member;
        return Eigen::Map<const Vector>(v.data(), v.size());
    };
}

std::optional<Indices> to_indices(const std::optional<std::vector<int>> &idx)
{
    if (!idx)
        return std::nullopt;
    return Eigen::Map<const Indices>(idx->data(), static_cast<Eigen::Index>(idx->size()));
}

//! A matrix from Python (a 2-d numpy array, a list of lists, ...) for Settings.C0; None stays None
std::optional<Matrix> to_matrix(nb::handle value)
{
    if (value.is_none())
        return std::nullopt;
    const nb::object a = as_float64_array(value);
    if (nb::cast<size_t>(a.attr("ndim")) != 2)
        throw nb::value_error("Settings: C0 must be a 2-d (dim, dim) matrix");
    return Matrix(nb::cast<RowMatrix>(a));
}
} // namespace

void define_population(nb::module_ &main)
{
    nb::class_<Population>(
        main,
        "Population",
        "The individuals of one generation, as the columns of (d, capacity) buffers.\n\n"
        "The first n columns are the active individuals. Reading an array returns a view of the "
        "active columns that shares memory with the population: X, X_transformed, Z, Y and S are "
        "(d, n) matrices, f and t are (n,) vectors. Assigning an array replaces the whole buffer "
        "and leaves n unchanged. The buffers can hold more than n columns, e.g. after sequential "
        "selection stopped a generation early; those columns hold no population data, except "
        "the points that elitist selection dropped (see n_pool).\n\n"
        "A view is valid until the next generation: the optimizer then swaps pop and old_pop, "
        "and a restart or a larger population replaces the buffers (the view would read freed "
        "memory). Copy an array (`.copy()`) to keep its values.\n\n"
        "Create it as Population(d, n), n individuals with f = +inf and every other array 0, "
        "or as Population(X, Z, Y, f, S) from the arrays (d and n from the shape of X; t is "
        "0).")
        .def(nb::init<size_t, size_t>(),
             nb::arg("dimension"),
             nb::arg("n"),
             "A population of n individuals in the given dimension.\n\n"
             "f is +inf for every individual; the other arrays are 0 (so a saved state holds no "
             "uninitialised memory, #91).")
        .def(nb::init<Matrix, Matrix, Matrix, Vector, Matrix>(),
             nb::arg("X"),
             nb::arg("Z"),
             nb::arg("Y"),
             nb::arg("f"),
             nb::arg("S"),
             "A population from its arrays.\n\n"
             "Parameters\n"
             "----------\n"
             "X : numpy.ndarray\n"
             "    (d, n) the points; X_transformed is a copy of X.\n"
             "Z : numpy.ndarray\n"
             "    (d, n) the samples of the sampler.\n"
             "Y : numpy.ndarray\n"
             "    (d, n) the samples transformed by the matrix adaptation.\n"
             "f : numpy.ndarray\n"
             "    (n,) the objective values.\n"
             "S : numpy.ndarray\n"
             "    (d, n) the step sizes.\n\n"
             "t (the generation of each individual) is 0; d and n are the shape of X.")
        .def("sort",
             &Population::sort,
             "Sort the active individuals by f, ascending, in every array.\n\n"
             "Ties keep their order and NaN values go last. Every individual is then ranked "
             "(n_ranked = n).")
        .def("resize_cols",
             &Population::resize_cols,
             nb::arg("size"),
             "Reduce the number of active individuals to min(size, n).\n\n"
             "The buffers keep their capacity; this never adds individuals.")
        .def("keep_only",
             &Population::keep_only,
             nb::arg("idx"),
             "Keep only the given columns, in the given order.\n\n"
             "Every buffer becomes its columns idx (indices into the buffers, 0..capacity-1) and n "
             "and the capacity become len(idx).\n\n"
             "Parameters\n"
             "----------\n"
             "idx : list of int\n"
             "    The columns to keep; an index of capacity or more raises IndexError.")
        .def_prop_ro("n_finite",
                     &Population::n_finite,
                     "The number of active individuals whose f is below +inf: neither +inf "
                     "nor NaN.\n\n"
                     "Unevaluated individuals have f = +inf. (Before 2.0, so had the worse "
                     "individual of each pair under pairwise selection; it keeps its value now, "
                     "see n_ranked. NaN values were counted, #208.)")
        .def_prop_rw(
            "n_ranked",
            [](const Population &p) { return p.ranked(); },
            [](Population &p, const size_t value) { p.n_ranked = value; },
            "The number of ranked individuals, the first ones; at most n.\n\n"
            "n, except after pairwise selection (`Mirror.PAIRWISE`): the winners of the mirrored "
            "pairs (and the parents, with elitism) come first, sorted by f, then the losers, "
            "sorted by f, with their real values. The losers get no negative weights in the "
            "active update, and MSR and PSR compare the ranked individuals only. Set by the "
            "selection; `sort`, `keep_only` and adding populations make every individual "
            "ranked again.")
        .def_rw("n_pool",
                &Population::n_pool,
                "With elitism, the size of the sorted (mu + lambda) pool of which the selection "
                "kept the first n (0 or at most n: no point was dropped).\n\n"
                "The columns n..n_pool-1 of the buffers then hold the dropped points, the worst "
                "of the pool, in their order (they are not part of the arrays X, Z, Y, f, ...). "
                "The active update of the matrix gives its negative weights to the worst points "
                "of the pool, the last columns: these dropped points, and the worst kept ones "
                "when there are more negative weights than dropped points (the framework paper's "
                "\"lambda - mu worst individuals\", #161). Set by every selection; `keep_only` "
                "and adding populations reset it to 0.")
        .def(
            "__add__",
            [](const Population &self, const Population &other) {
                Population result = self;
                result += other;
                return result;
            },
            nb::arg("other"),
            "A new population with the active individuals of this one, then those of other.")
        .def("__iadd__",
             &Population::operator+=,
             nb::arg("other"),
             nb::rv_policy::none,
             "Append the active individuals of other to this population (in place).")
        // The arrays are views of the active columns 0..n-1 (fewer than the buffers hold after
        // sequential selection stopped a generation early); assigning replaces the buffer.
        .def_prop_rw("X",
                     active_columns(&Population::X),
                     assign_buffer(&Population::X),
                     view,
                     "(d, n) array: the sampled points, X = m + S * Y (elementwise), after bound "
                     "correction.\n\n"
                     "Points of the search space before the integer variables are rounded (see "
                     "X_transformed).")
        .def_prop_rw("X_transformed",
                     active_columns(&Population::X_transformed),
                     assign_buffer(&Population::X_transformed),
                     view,
                     "(d, n) array: the points that are evaluated.\n\n"
                     "X with the integer variables rounded (CoordinateMapping); equal to X "
                     "without integer variables.")
        .def_prop_rw("Z",
                     active_columns(&Population::Z),
                     assign_buffer(&Population::Z),
                     view,
                     "(d, n) array: the samples drawn from the sampler (standard normal by "
                     "default), lengthened by threshold convergence when it is on.")
        .def_prop_rw("Y",
                     active_columns(&Population::Y),
                     assign_buffer(&Population::Y),
                     view,
                     "(d, n) array: the samples Z transformed by the matrix adaptation (the "
                     "shape of the search distribution), before scaling by the step size.")
        .def_prop_rw("S",
                     active_columns(&Population::S),
                     assign_buffer(&Population::S),
                     view,
                     "(d, n) array: the step size of every individual and coordinate.\n\n"
                     "Every entry is sigma, unless sample_sigma is on (each individual draws its "
                     "own step size around sigma, the same in its whole column) or the lower "
                     "bound of an integer variable raises it.")
        .def_prop_rw("f",
                     active_entries(&Population::f),
                     assign_buffer(&Population::f),
                     view,
                     "(n,) array: the objective values; +inf before an individual is evaluated.")
        .def_prop_rw("t",
                     active_entries(&Population::t),
                     assign_buffer(&Population::t),
                     view,
                     "(n,) array: the generation (Stats.t) in which each individual was sampled.")
        .def_rw("d", &Population::d, "The dimension: the number of rows of the arrays.")
        .def_prop_rw(
            "n",
            [](const Population &p) { return p.n; },
            [](Population &p, const size_t n) {
                if (n > p.capacity())
                    throw nb::value_error(("Population.n: at most the capacity, " +
                                           std::to_string(p.capacity()))
                                              .c_str());
                p.n = n;
            },
            "The number of active individuals: the columns 0..n-1 of the buffers (at most "
            "capacity; otherwise ValueError).")
        .def_prop_ro("capacity",
                     &Population::capacity,
                     "The number of columns of the buffers (at least n).");

    // Pickling and copying (#91)
    def_pickle<Population>();
}

void define_parameters(nb::module_ &main)
{
    auto m = main.def_submodule(
        "parameters",
        "The configuration and the bookkeeping of the optimizer.\n\n"
        "Modules (the module choices) and Settings (dimension, budget, bounds, strategy "
        "parameters) configure a run; Weights holds the recombination weights and learning "
        "rates, Stats and Solution the progress of a run, Center the record of a finished run, "
        "CoordinateMapping the rounding of integer variables. The Parameters class itself is "
        "modcma.c_maes.Parameters.");
    using namespace parameters;

    nb::class_<Modules>(
        m,
        "Modules",
        "The module configuration: one choice per module.\n\n"
        "A bool attribute turns a module on or off; an enum attribute selects one option of an "
        "enum in modcma.c_maes.options. The defaults, Modules(), give the standard CMA-ES with "
        "cumulative step-size adaptation (CSA) and no restart strategy. Settings may adjust some "
        "choices so that they fit together (see Settings).")
        .def(nb::init<>(), "The default configuration: CMA-ES with CSA, every bool module off.")
        .def_prop_rw("elitist",
                     bool_getter(&Modules::elitist),
                     bool_setter(&Modules::elitist),
                     "bool, default False: (mu + lambda) selection.\n\n"
                     "The parents of the previous generation compete with the offspring. Can "
                     "speed up convergence on unimodal functions, at the cost of diversity. "
                     "Settings turns it on for a (1+1)-ES (lambda0 = 1).")
        .def_prop_rw("active",
                     bool_getter(&Modules::active),
                     bool_setter(&Modules::active),
                     "bool, default False: active covariance matrix update.\n\n"
                     "The worst individuals enter the update of the matrix with negative weights "
                     "(Jastrebski and Arnold), rescaled by d / ||A^-1 y||^2 as in Hansen (2016), "
                     "Eq. (46). With PAIRWISE the losers of the pairs get no negative weights; "
                     "with elitism they go to the worst points of the (mu + lambda) pool "
                     "(Population.n_pool).\n\n"
                     "Settings turns it on for weights UTILITY, and off for matrix_adaptation "
                     "NONE and CMSA (which has no active variant) and for a (1+1)-ES; these "
                     "win. With NATURAL_GRADIENT, active turns weights DEFAULT into UTILITY, "
                     "xNES's active form.\n\n"
                     "With StepSizeAdaptation.XNES (and weights other than UTILITY) a generation "
                     "with h_sigma = 0 has no negative weights (COVARIANCE, COVARIANCE_NO_EIGV, "
                     "SEPARABLE, CHOLESKY, MATRIX): xNES SA keeps sigma too small, "
                     "and there the negative weights undid the growth of C towards the optimum "
                     "(#175; modcma's rule, not the tutorial's or pycma's).")
        .def_prop_rw("orthogonal",
                     bool_getter(&Modules::orthogonal),
                     bool_setter(&Modules::orthogonal),
                     "bool, default False: orthogonal sampling.\n\n"
                     "The samples of a generation are made orthogonal to each other (by a QR "
                     "decomposition), keeping their lengths (Wang et al.): in blocks of at most "
                     "d, the first block starting with the generation. With mirrored sampling "
                     "the first sample of each pair. See `sampling.Orthogonal`.")
        .def_prop_rw("sequential_selection",
                     bool_getter(&Modules::sequential_selection),
                     bool_setter(&Modules::sequential_selection),
                     "bool, default False: sequential selection (Brockhoff et al.).\n\n"
                     "The evaluation of a generation stops at the first individual that "
                     "improves on the best of the previous generation, once at least mu "
                     "individuals are evaluated (the framework paper); the rest of the "
                     "generation is not evaluated. With PAIRWISE only after a complete pair: at "
                     "least mu individuals, rounded up to even. Not in the first generation of a "
                     "run, which has no previous one. Before 2.0 at least mu + 1, and 2 mu + 2 "
                     "with PAIRWISE (#197). Settings turns it off for a (1+1)-ES.")
        .def_prop_rw("threshold_convergence",
                     bool_getter(&Modules::threshold_convergence),
                     bool_setter(&Modules::threshold_convergence),
                     "bool, default False: threshold convergence (Piad-Morffis et al.).\n\n"
                     "A sample z shorter than the threshold t is lengthened to 2 t - ||z||. "
                     "t = init_threshold E||z|| ((budget - evaluations) / budget)^decay_factor "
                     "(`ThresholdConvergence`), computed once per generation: it decreases as the "
                     "budget is used, which prolongs the exploration phase.")
        .def_prop_rw("sample_sigma",
                     bool_getter(&Modules::sample_sigma),
                     bool_setter(&Modules::sample_sigma),
                     "bool, default False: every individual samples its own step size.\n\n"
                     "One step size per individual, the same in every coordinate, drawn from a "
                     "log-normal distribution around sigma, sigma exp(beta n) with n ~ N(0, 1) "
                     "and the learning rate beta = Weights.beta (self-adaptation). Always on "
                     "with ssa SA and LPXNES, also when this attribute is False.")
        .def_rw("weights",
                &Modules::weights,
                "options.RecombinationWeights, default DEFAULT: the recombination weights.\n\n"
                "See modcma.c_maes.options.RecombinationWeights for the choices. Settings sets "
                "EQUAL for a (1+1)-ES, and UTILITY for NATURAL_GRADIENT with active and DEFAULT "
                "weights.")
        .def_rw("sampler",
                &Modules::sampler,
                "options.BaseSampler, default UNIFORM: the generator of the base points in "
                "(0, 1)^d.\n\n"
                "Pseudo-random or a low-discrepancy sequence; sample_transformation turns the "
                "points into samples of the search distribution. See "
                "modcma.c_maes.options.BaseSampler.")
        .def_rw("mirrored",
                &Modules::mirrored,
                "options.Mirror, default NONE: mirrored sampling.\n\n"
                "Individuals 2i and 2i + 1 of a generation are mirror images, z and -z (an "
                "odd last individual is unpaired); PAIRWISE also ranks only the better point of "
                "each pair. See modcma.c_maes.options.Mirror. With PAIRWISE, Settings increases "
                "an odd lambda0 by one; for a (1+1)-ES it sets PAIRWISE to NONE.")
        .def_rw("ssa",
                &Modules::ssa,
                "options.StepSizeAdaptation, default CSA: the step-size adaptation.\n\n"
                "See modcma.c_maes.options.StepSizeAdaptation for the choices. Settings sets SR "
                "for a (1+1)-ES.")
        .def_rw("bound_correction",
                &Modules::bound_correction,
                "options.CorrectionMethod, default NONE: the correction of points outside the "
                "bounds lb and ub.\n\n"
                "See modcma.c_maes.options.CorrectionMethod for the choices.")
        .def_rw("restart_strategy",
                &Modules::restart_strategy,
                "options.RestartStrategy, default NONE: what happens when a restart criterion "
                "holds.\n\n"
                "Restart (with the same, an increasing or an alternating population size) or "
                "stop. See modcma.c_maes.options.RestartStrategy. With NONE the only criterion "
                "is UnableToAdapt (the update of the matrix failed, or sigma is not finite), and "
                "a run restarts when it holds; the other criteria need one of the other options. "
                "Settings sets IPOP and BIPOP to RESTART for a (1+1)-ES.")
        .def_rw("repelling_type",
                &Modules::repelling_type,
                "options.RepellingType, default NONE: repelling restarts.\n\n"
                "Restarts avoid the regions of the optima found by earlier runs (taboo "
                "points). No effect without restarts (restart_strategy STOP, or NONE unless "
                "UnableToAdapt holds). See modcma.c_maes.options.RepellingType.")
        .def_prop_rw(
            "repelling_restart",
            [](const Modules &m) {
                warn_deprecated("Modules.repelling_restart is deprecated; use "
                                "Modules.repelling_type (True: COVERAGE, False: NONE)");
                return m.repelling_type != RepellingType::NONE;
            },
            [](Modules &m, const bool on) {
                warn_deprecated("Modules.repelling_restart is deprecated; use "
                                "Modules.repelling_type (True: COVERAGE, False: NONE)");
                m.repelling_type = on ? RepellingType::COVERAGE : RepellingType::NONE;
            },
            "Deprecated (#195): the bool of 1.2.0, now repelling_type.\n\n"
            "Setting True sets repelling_type to COVERAGE, the coverage-based taboo regions "
            "that 1.2.0's repelling restarts used (de Nobel et al. 2024); False sets NONE. The "
            "getter returns whether repelling_type is not NONE. Both warn "
            "(DeprecationWarning).")
        .def_rw("repelling_metric",
                &Modules::repelling_metric,
                "options.RepellingMetric, default CURRENT: the distance between a sample and a "
                "taboo point of repelling restarts.\n\n"
                "See modcma.c_maes.options.RepellingMetric for the choices (#158).")
        .def_rw("matrix_adaptation",
                &Modules::matrix_adaptation,
                "options.MatrixAdaptationType, default COVARIANCE: the adaptation of the shape "
                "of the search distribution.\n\n"
                "Settings replaces COVARIANCE by COVARIANCE_NO_EIGV when ssa is not CSA, also "
                "for lambda0 = 1, which runs SR (unless always_compute_eigv). See "
                "modcma.c_maes.options.MatrixAdaptationType.")
        .def_rw("center_placement",
                &Modules::center_placement,
                "options.CenterPlacement, default X0: where the mean of the search distribution "
                "starts after a restart.\n\n"
                "The first run always starts at Settings.x0, or Settings.center without x0. See "
                "modcma.c_maes.options.CenterPlacement for the choices.")
        .def_rw("sample_transformation",
                &Modules::sample_transformation,
                "options.SampleTranformerType, default GAUSSIAN: the distribution of the "
                "samples.\n\n"
                "Transforms the base points of the sampler into samples of this distribution. "
                "See modcma.c_maes.options.SampleTranformerType.")
        .def(
            "__repr__",
            [](Modules &mod) { return to_string(mod); },
            "The module choices as text.");

    nb::class_<Solution>(m, "Solution", "A point with its objective value and when it was found.")
        .def(nb::init<>(), "An empty solution: x is empty, y is +inf, t and e are 0.")
        .def_prop_rw(
            "x",
            [](const Solution &s) { return s.x; },
            [](Solution &s, const Vector &x) { s.x = x; },
            "(d,) array: the point, as evaluated (integer variables rounded). A copy: it keeps its "
            "values when the optimizer finds a better point, and changing it does not change the "
            "optimizer.")
        .def_rw("y", &Solution::y, "The objective value of x; +inf for an empty solution.")
        .def_rw("t", &Solution::t, "The generation in which x was found.")
        .def_rw("e", &Solution::e, "The number of evaluations when x was found.")
        .def("__repr__", &Solution::repr, "x and y as text.");

    nb::class_<Center, Solution>(
        m,
        "Center",
        "The record of a finished run: its evaluated center of mass, with the distribution the "
        "run ended with, and why it ended (#111).\n\n"
        "Every run ends with an evaluation of its center of mass (`ModularCMAES.center_of_mass`), "
        "at a restart and when the optimizer stops: x and y are that point and its value, t the "
        "last generation of the run and e the evaluations after it. The run ended with the "
        "distribution N(m, sigma^2 C), C = B diag(d)^2 B^T, with d and B in `metric`; x is its "
        "mean m, clipped to the box when a bound correction is used and with the integer "
        "variables rounded. Every run is recorded, converged or not: `std` and `reasons` tell "
        "how it ended.")
        .def(nb::init<>(), "An empty record: x is empty, y is +inf, no metric, no reasons.")
        .def_ro("sigma", &Center::sigma, "The step size at the end of the run.")
        .def_ro("metric",
                &Center::metric,
                "The shape of the distribution at the end of the run, "
                "`matrix_adaptation.Metric` (the run's last `Adaptation.metric()`).")
        .def_ro("reasons",
                &Center::reasons,
                "list of str: why the run ended: the names of the restart criteria that were met, "
                "and \"budget\", \"target\" or \"max_generations\" when one of those ended it.")
        .def_prop_ro(
            "std",
            [](const Center &c) { return c.max_std(); },
            "sigma * max(metric.d): the longest semi-axis of the run's one-sigma ellipsoid, the "
            "radius of the smallest ball that contains it. How far the run converged (NaN for an "
            "empty record).")
        .def(
            "__repr__",
            [](const Center &c) {
                return repr("Center", [&](std::stringstream &ss) {
                    ss << " x: (" << c.x.transpose() << ") y: " << c.y << " std: " << c.max_std();
                });
            },
            "x, y and std as text.");

    nb::class_<Stats>(m,
                      "Stats",
                      "The progress of an optimizer: counters, the best solutions and the records "
                      "of the finished runs.")
        .def(nb::init<>(), "Empty statistics: no generation, no evaluation, no solution.")
        .def_rw("t",
                &Stats::t,
                "The generation counter, incremented at the end of every generation; restarts do "
                "not reset it.")
        .def_rw("t_run",
                &Stats::t_run,
                "The generations of the current run: reset at a restart. h_sigma's bias "
                "correction counts these.")
        .def_rw("evaluations",
                &Stats::evaluations,
                "The number of objective function evaluations so far.\n\n"
                "Includes the extra points of TPA, the center of mass that ends every run and the "
                "hill-valley tests of repelling restarts.")
        .def_rw("current_avg",
                &Stats::current_avg,
                "The mean objective value of the population after the last selection (+inf "
                "before the first).")
        // Copies (#176): def_rw gave references into the vectors, which the next run's entry
        // (reallocation) invalidated; a list held across a restart read freed memory
        .def_prop_rw(
            "solutions",
            [](const Stats &s) { return s.solutions; },
            [](Stats &s, const std::vector<Solution> &solutions) { s.solutions = solutions; },
            "list of Solution: the best solution of every finished run, appended when it "
            "ends, at a restart and when the optimizer stops (a copy of current_best, so with "
            "RESAMPLE possibly outside the box). Its center of mass, evaluated after it, can "
            "be better: see centers. A run that stopped and is continued with a restart is "
            "appended twice (see centers).\n\n"
            "Reading returns a copy of the list and its elements, which stays valid and does "
            "not follow the optimizer; assign a list to change it.")
        .def_prop_rw(
            "centers",
            [](const Stats &s) { return s.centers; },
            [](Stats &s, const std::vector<Center> &centers) { s.centers = centers; },
            "list of Center: the record of every finished run, appended when it ends, at a "
            "restart and when the optimizer stops: its evaluated center of mass, with sigma, "
            "the metric and why it ended. One per run, as solutions, except for a run that "
            "stopped and is continued with a restart (a restart criterion with restart_strategy "
            "STOP, then STOP switched to RESTART; or a stop by the budget while a restart was "
            "due, then a larger budget): the restart evaluates the run's center of mass again "
            "and records the run a second time, with the same x (#204).\n\n"
            "Reading returns a copy of the list and its elements, which stays valid and does "
            "not follow the optimizer; assign a list to change it.")
        .def_rw("current_best",
                &Stats::current_best,
                "The best solution of the current run (since the last restart), of every "
                "evaluated point; the success rules and the restarts read it. With RESAMPLE it "
                "can lie outside the box (see global_best).\n\n"
                "Reading returns the optimizer's own record, not a copy: an object held across "
                "a generation follows the optimizer (its x is a copy when read). copy.copy() "
                "keeps its values.")
        .def_rw("global_best",
                &Stats::global_best,
                "The best feasible solution found so far, over all runs: the result of a run "
                "(`run()` returns None and leaves it here), and what `fmin` returns.\n\n"
                "With a bound correction (not NONE) only a point inside [lb, ub] becomes "
                "global_best: RESAMPLE evaluates a point outside the box after 5 d rejected tries, "
                "and such a point is not returned (#168). Without a bound correction the box does "
                "not constrain the points, and every point counts. Before 2.0 it could lie "
                "outside the box.\n\n"
                "Reading returns the optimizer's own record, as current_best: copy.copy() keeps "
                "its values.")
        .def_rw("has_improved",
                &Stats::has_improved,
                "Whether the last selection improved current_best.")
        .def_rw("success_ratio",
                &Stats::success_ratio,
                "The smoothed rate of successful generations.\n\n"
                "A generation is a success when its best individual is better than the best of "
                "the run so far (with elitism, the parent); counted once per generation. "
                "An exponential moving average with weight 1/12 (`Stats.cp` in C++), starting at "
                "2/11: the constants of the (1+1)-CMA-ES (Igel, Suttorp & Hansen 2006, Table 1), "
                "for every lambda. Used by the "
                "success rule step-size adaptation (SR) and by the update of the evolution path "
                "in the (1+1) configuration (lambda0 = 1).")
        .def_rw("last_update",
                &Stats::last_update,
                "The generation of the last update of the sampling factor of the matrix "
                "adaptation.\n\n"
                "For COVARIANCE and COVARIANCE_NO_EIGV the last decomposition of C (every "
                "Weights.lazy_update_interval generations; C itself is updated every "
                "generation); for SEPARABLE, MATRIX, CHOLESKY, CMSA and NATURAL_GRADIENT the "
                "last update of the matrix; NONE does not set it.")
        .def_rw("n_updates",
                &Stats::n_updates,
                "The number of updates of the sampling factor so far, counted as last_update.")
        .def("__repr__", [](Stats &stats) {
            return repr("Stats", [&](std::stringstream &ss) {
                ss << " t: " << stats.t << " e: " << stats.evaluations;
                ss << " best: " << stats.global_best << " improved: " << stats.has_improved;
            });
        },
        "The generation, the evaluations, the best solution and has_improved as text.");

    nb::class_<Weights>(
        m,
        "Weights",
        "The recombination weights and the learning rates of a run.\n\n"
        "Computed when the Parameters are created, and again with the current mu and lambda at "
        "every restart and by Parameters.resize_population. A learning rate given in the "
        "Settings is used as is; the defaults below use d for the dimension.")
        .def(nb::init<Settings, Float>(),
             nb::arg("settings"),
             nb::arg("expected_length_z"),
             "The weights and learning rates for settings.mu0 and settings.lambda0.\n\n"
             "Parameters\n"
             "----------\n"
             "settings : Settings\n"
             "    The settings: dimension, modules and the learning rates given there.\n"
             "expected_length_z : float\n"
             "    The expected length of a sample of the sampler, E||z|| (Parameters pass the "
             "sampler's expected_length()).")
        .def_rw("mueff",
                &Weights::mueff,
                "The variance effective selection mass of the positive weights, "
                "1 / sum(positive^2).")
        .def_rw("mueff_mean",
                &Weights::mueff_mean,
                "The variance effective selection mass of the weights of the mean, "
                "1 / sum(w^2): `mueff`, except for UTILITY, where the mean uses all lambda "
                "utilities. Normalizes the evolution paths.")
        .def_rw("utility",
                &Weights::utility,
                "Whether the weights are the NES utilities (`RecombinationWeights.UTILITY`).")
        .def_rw("pairwise",
                &Weights::pairwise,
                "Whether the selection is pairwise (`Mirror.PAIRWISE`): the losers of the mirrored "
                "pairs (the individuals after `Population.n_ranked`) then get no negative "
                "weights in the active update, as in pycma.")
        .def_rw("mueff_neg",
                &Weights::mueff_neg,
                "The variance effective selection mass of the negative weights, "
                "sum(negative)^2 / sum(negative^2) (for DEFAULT with mu > lambda / 2: of the mu "
                "negative weights of a population of 2 mu, see `negative`).")
        .def_rw("c1",
                &Weights::c1,
                "The learning rate of the rank-one update of the matrix.\n\n"
                "Default acov / ((d + 1.3)^2 + mueff) (Hansen, arXiv:1604.00772v2, Table 1, "
                "Eq. (57)); for SEPARABLE pycma's separable rate "
                "1 / (d + 2 sqrt(d) + mueff / d) (c1_sep of CMA_diagonal, pycma 4.6.0); 2 / (d^2 "
                "+ 6) for a (1+1)-ES (lambda0 = 1).")
        .def_rw("cmu",
                &Weights::cmu,
                "The learning rate of the rank-mu update of the matrix.\n\n"
                "Default min(1 - c1, acov (1/4 + mueff + 1 / mueff - 2) / ((d + 2)^2 + acov "
                "mueff / 2)) (Hansen, arXiv:1604.00772v2, Table 1, Eq. (58); pycma 4.6, whose "
                "rankmu_offset is the 1/4). Before 2.0 the 1/4 was missing, as in `cmaes` 0.13 "
                "(#205). For SEPARABLE pycma's separable rate min(1 - "
                "c1, (0.25 + mueff + 1 / mueff - 2) / (d + 4 sqrt(d) + mueff / 2)) (cmu_sep of "
                "CMA_diagonal, pycma 4.6.0), so that c1 + cmu <= 1; 2 / (d^2 + 6) for lambda0 = "
                "1.")
        .def_rw("cc",
                &Weights::cc,
                "The learning rate of the evolution path pc.\n\n"
                "Default (4 + mueff / d) / (d + 4 + 2 mueff / d) (Hansen, arXiv:1604.00772v2, "
                "Table 1, Eq. (56)); 2 / (d + 2) for a (1+1)-ES. "
                "With NATURAL_GRADIENT the learning rate of A <- A expm(cc G): xNES's eta_B / 2 = "
                "(9 + 3 ln(d)) / (10 d sqrt(d)) (Glasmachers et al. 2010) with every ssa, or 1 / "
                "(4 d^1.5) for a (1+1)-ES.")
        .def_rw("cs",
                &Weights::cs,
                "The learning rate of the step-size adaptation.\n\n"
                "Default by ssa: CSA (mueff + 2) / (d + mueff + 5) (Hansen, The CMA Evolution "
                "Strategy: A Tutorial, arXiv:1604.00772v2, Table 1, Eq. (55); pycma uses d + "
                "mueff + 3 and caps cs at 1/2); SR 2 / (d + 2); XNES mueff / (2 ln(max(2, d)) "
                "sqrt(d)), or with NATURAL_GRADIENT xNES's eta_sigma = (9 + 3 ln(d)) / (5 d "
                "sqrt(d)) (Glasmachers et al. 2010); MXNES 1; LPXNES min(1, 9 mueff / (10 "
                "sqrt(d))); otherwise (TPA, TPA_INPLACE, MSR, PSR, SA) 0.3. The rates of XNES, "
                "MXNES and LPXNES are those of Krause, Glasmachers & Igel (2017), Table 3; the cap "
                "of LPXNES's at 1 is modcma's (above 1 its update overshoots). cs is also the rate "
                "of the path ps, at most 1 (see `cs_path`). SR and SA do not use cs in their "
                "update of sigma: for them it is only the rate of ps.")
        .def_rw("cs_path",
                &Weights::cs_path,
                "The learning rate of the evolution path ps: min(cs, 1).\n\n"
                "The default cs of XNES, mueff / (2 ln(max(2, d)) sqrt(d)), exceeds 1 for large "
                "populations (13.8 at d = 2, lambda = 100), and LPXNES's exceeded 2 before it was "
                "capped; as the rate of ps a cs above 2 made ps NaN. At 1 ps is the current step, "
                "sqrt(mueff_mean) dz, as with MXNES (cs = 1). ps is read by CSA, by MATRIX (its "
                "rank-one update), and by h_sigma of COVARIANCE, COVARIANCE_NO_EIGV and "
                "SEPARABLE, and of MATRIX and CHOLESKY with a step-size rule other than CSA "
                "(#160).")
        .def_rw("damps",
                &Weights::damps,
                "The damping of the step-size update.\n\n"
                "Default for CSA 1 + 2 max(0, sqrt((mueff - 1) / (d + 1)) - 1) + cs (Hansen, "
                "arXiv:1604.00772v2, Table 1, Eq. (55)); for SR 1 + d / 2; for MSR max(1, 2 - 2 / "
                "d); for TPA_INPLACE 0.7 + 2 ln(d) + 2 ln(max(1, lambda - d)) (pycma 4.6.0, "
                "CMAAdaptSigmaTPA); otherwise (PSR among them) 1. Used by CSA, MSR, PSR, SR and "
                "TPA_INPLACE; the other step-size rules have no damping.")
        .def_rw("sqrt_cc_mueff",
                &Weights::sqrt_cc_mueff,
                "sqrt(cc (2 - cc) mueff_mean): the normalisation of the update of the path pc "
                "(mueff_mean = mueff, or 1 / sum u_i^2 for the utilities of UTILITY).")
        .def_rw("sqrt_cs_mueff",
                &Weights::sqrt_cs_mueff,
                "sqrt(cs_path (2 - cs_path) mueff_mean): the normalisation of the update of the "
                "path ps (mueff_mean = mueff, or 1 / sum u_i^2 for the utilities of UTILITY).")
        .def_rw("lazy_update_interval",
                &Weights::lazy_update_interval,
                "The number of generations between two decompositions of the covariance matrix, "
                "1 / (c1 + cmu) / d / 10: the eigendecomposition of COVARIANCE, the Cholesky "
                "factorization of COVARIANCE_NO_EIGV. The matrix itself is updated every "
                "generation.\n\n"
                "At most 1 (with the default rates up to d = 82), the matrix is decomposed every "
                "generation.")
        .def_rw("expected_length_z",
                &Weights::expected_length_z,
                "The expected length of a sample of the sampler, E||z||.")
        .def_rw("expected_length_ps",
                &Weights::expected_length_ps,
                "(1.4 + 2 / (d + 1)) expected_length_z: the threshold of h_sigma (Hansen 2016, "
                "App. A, symbols of Fig. 6). When the length of ps, corrected for the generations "
                "of the run, is not below it, the rank-one update stalls (the update of the path "
                "pc; "
                "MATRIX's rank-one term).")
        .def_rw("beta",
                &Weights::beta,
                "The learning rate of the sampled step sizes (sample_sigma): the standard "
                "deviation of the logarithm of an individual's step size.\n\n"
                "1 / sqrt(2 d) with SA (CMSA's tau, Beyer & Sendhoff 2008); ln(2) / (sqrt(d) "
                "ln(max(d, 2))) with LPXNES (Krause et al. 2017, Table 3, with ln(max(d, 2)) "
                "for d = 1); 1 / sqrt(2 mueff) otherwise.")
        .def_rw("weights",
                &Weights::weights,
                "(lambda,) array: all weights by rank, positive followed by negative (with "
                "UTILITY the utilities, which sum to zero).")
        .def_rw("positive",
                &Weights::positive,
                "(mu,) array: the weights of the mu best individuals, normalised to sum 1.\n\n"
                "DEFAULT: ln((n + 1) / 2) - ln(i), i = 1..mu, with n = lambda for the default mu "
                "= lambda // 2 (Hansen 2016, Eq. (49)) and n = 2 mu for another mu (as pycma with "
                "CMA_mu). With UTILITY the non-negative utilities of the mu best, normalised: "
                "the convex weights of SA, CMSA and of XNES (without NATURAL_GRADIENT) and "
                "LPXNES.")
        .def_rw("negative",
                &Weights::negative,
                "(lambda - mu,) array: the weights of the other individuals, for the active "
                "update.\n\n"
                "Scaled so that their absolute values sum to max(0, min(1 + c1 / cmu, 1 + 2 "
                "mueff_neg / (mueff + 2), (1 - c1 - cmu) / (d cmu))) (Hansen 2016, Eq. (50) to "
                "(53)). DEFAULT with the default mu: ln((lambda + 1) / 2) - ln(i), i = mu + "
                "1..lambda. DEFAULT with another mu, as pycma with CMA_mu: the mu negative "
                "weights ln(mu + 1/2) - ln(i), i = mu + 1..2 mu, of a population of 2 mu go to "
                "the worst ranks; for lambda > 2 mu the ranks in between get 0, for lambda < 2 mu "
                "the worst lambda - mu ranks get the last lambda - mu of them (the scaling is "
                "that of all mu). With UTILITY the utilities are used as they are (they sum to "
                "zero, as in NES).")
        .def("for_population",
             &Weights::for_population,
             nb::arg("n"),
             "The weights for a population of n evaluated individuals.\n\n"
             "After sequential selection stopped a generation early (mu < n < lambda), the "
             "positive weights are unchanged and the negative weights of ranks mu..n-1 are scaled "
             "so that their sum equals the sum of all lambda - mu negative weights. For n >= "
             "lambda, these are the weights themselves; for n <= mu, the first n positive "
             "weights. With UTILITY, the utilities of min(n, lambda) points.\n\n"
             "Parameters\n"
             "----------\n"
             "n : int\n"
             "    The number of evaluated individuals.\n\n"
             "Returns\n"
             "-------\n"
             "numpy.ndarray\n"
             "    (min(n, lambda),) the weights.")
        .def("__repr__", [](Weights &w) {
            return repr("Weights", [&](std::stringstream &ss) {
                ss << " mueff: " << w.mueff << " mueff_neg: " << w.mueff_neg;
                ss << " c1: " << w.c1 << " cmu: " << w.cmu << " cc: " << w.cc;
                ss << " weights: " << w.weights.transpose();
                ss << " positive: " << w.positive.transpose();
                ss << " negative: " << w.negative.transpose();
            });
        },
        "The selection masses, learning rates and weights as text.");

    // dim and modules are positional; everything else is keyword-only (mu0 before lambda0, as
    // everywhere in modcma). A positional call with more arguments raises a TypeError instead of
    // silently assigning values to the wrong parameters.
    nb::class_<Settings>(
        m,
        "Settings",
        "The settings of a run: dimension, modules, stopping conditions, search space and "
        "strategy parameters.\n\n"
        "A strategy parameter left None gets its default when the Parameters are created (see "
        "Weights). The constructor computes the derived values (db, center, diameter, volume, "
        "has_bounds) and adjusts the modules.\n\n"
        "Setting a field afterwards checks that field alone (ValueError for a wrong length, NaN, "
        "a sign or a range) and recomputes what is derived from it: lb and ub the derived values "
        "of the box, sigma0 the center, lambda0 the default mu0. The fields can therefore be set "
        "in any order. The checks between fields (lb <= ub, the integer variables in the box, "
        "c1 + cmu <= 1, mu0 <= lambda0, the budget against the first generation, lambda0 with "
        "the modules) run in the constructor and again when an optimizer is created from the "
        "settings (ModularCMAES(settings), Parameters(settings)): ValueError naming the fields. "
        "Changing the modules afterwards, in place, does not adjust them.")
        .def(
            "__init__",
            [](Settings *self,
               size_t dim,
               std::optional<Modules> modules,
               std::optional<Float> target,
               size_to max_generations,
               size_to budget,
               std::optional<Float> sigma0,
               std::optional<size_t> mu0,
               std::optional<size_t> lambda0,
               std::optional<std::vector<Float>> x0,
               std::optional<std::vector<Float>> lb,
               std::optional<std::vector<Float>> ub,
               std::optional<std::vector<int>> integer_variables,
               std::optional<Float> cs,
               std::optional<Float> cc,
               std::optional<Float> cmu,
               std::optional<Float> c1,
               std::optional<Float> damps,
               std::optional<Float> acov,
               bool verbose,
               bool always_compute_eigv,
               std::optional<int> seed,
               bool fast_sampling,
               nb::handle C0) {
                new (self) Settings(dim,
                                    modules,
                                    target,
                                    max_generations,
                                    budget,
                                    sigma0,
                                    mu0,
                                    lambda0,
                                    to_vector(x0),
                                    to_vector(lb),
                                    to_vector(ub),
                                    to_indices(integer_variables),
                                    cs,
                                    cc,
                                    cmu,
                                    c1,
                                    damps,
                                    acov,
                                    verbose,
                                    always_compute_eigv);
                self->seed = seed;
                self->fast_sampling = fast_sampling;
                self->set_C0(to_matrix(C0));
            },
            // array_like for the vectors (numpy arrays, lists, ...), as accepted at run time
            nb::sig("def __init__(self, dim: int, modules: Modules | None = None, *, "
                    "target: float | None = None, max_generations: int | None = None, "
                    "budget: int | None = None, sigma0: float | None = None, "
                    "mu0: int | None = None, lambda0: int | None = None, "
                    "x0: numpy.typing.ArrayLike | None = None, "
                    "lb: numpy.typing.ArrayLike | None = None, "
                    "ub: numpy.typing.ArrayLike | None = None, "
                    "integer_variables: numpy.typing.ArrayLike | None = None, "
                    "cs: float | None = None, cc: float | None = None, cmu: float | None = None, "
                    "c1: float | None = None, damps: float | None = None, "
                    "acov: float | None = None, verbose: bool = False, "
                    "always_compute_eigv: bool = False, seed: int | None = None, "
                    "fast_sampling: bool = False, "
                    "C0: numpy.typing.ArrayLike | None = None) -> None"),
            nb::arg("dim"),
            nb::arg("modules") = nb::none(),
            nb::kw_only(),
            nb::arg("target") = nb::none(),
            nb::arg("max_generations") = nb::none(),
            nb::arg("budget") = nb::none(),
            nb::arg("sigma0") = nb::none(),
            nb::arg("mu0") = nb::none(),
            nb::arg("lambda0") = nb::none(),
            nb::arg("x0") = nb::none(),
            nb::arg("lb") = nb::none(),
            nb::arg("ub") = nb::none(),
            nb::arg("integer_variables") = nb::none(),
            nb::arg("cs") = nb::none(),
            nb::arg("cc") = nb::none(),
            nb::arg("cmu") = nb::none(),
            nb::arg("c1") = nb::none(),
            nb::arg("damps") = nb::none(),
            nb::arg("acov") = nb::none(),
            nb::arg("verbose") = false,
            nb::arg("always_compute_eigv") = false,
            nb::arg("seed") = nb::none(),
            nb::arg("fast_sampling") = false,
            nb::arg("C0") = nb::none(),
            "Settings for a problem of dimension dim.\n\n"
            "dim and modules are positional, every other argument is keyword-only. None means "
            "a default computed from the dimension and the modules.\n\n"
            "The constructor makes the configuration consistent:\n\n"
            "- with mirrored PAIRWISE, an odd lambda0 above 1 is increased by one;\n"
            "- with ssa SA or matrix_adaptation CMSA, the default mu0 is lambda0 // 4;\n"
            "- with matrix_adaptation NATURAL_GRADIENT and active, weights DEFAULT become "
            "UTILITY;\n"
            "- with weights UTILITY, active is turned on;\n"
            "- with matrix_adaptation NONE or CMSA, active is turned off;\n"
            "- lambda0 = 1 gives a (1+1)-ES (one_plus_one): mu0 = 1, elitist, ssa SR, EQUAL "
            "weights, no active update, no sequential selection, mirrored PAIRWISE becomes "
            "NONE, and IPOP or BIPOP become RESTART;\n"
            "- then, when ssa is not CSA (so also for lambda0 = 1), matrix_adaptation "
            "COVARIANCE becomes COVARIANCE_NO_EIGV (unless always_compute_eigv);\n"
            "- when the box lb..ub is not finite, has_bounds is False, diameter 10, volume "
            "10^dim; center is computed per coordinate (see `center`).\n\n"
            "Invalid values raise ValueError, naming the argument: dim 0, lambda0 0, mu0 0, a "
            "mu0 above lambda0 (except for lambda0 = 1, which uses mu0 = 1), a NaN target, "
            "max_generations 0, a sigma0 that is not positive and finite, x0, lb or ub of a "
            "length other than dim, a non-finite x0, NaN in lb or ub, +inf in lb or -inf in ub, "
            "lb above ub, an integer variable without an integer value in [lb, ub], a budget "
            "smaller than the first generation and the evaluation of the final center of mass, "
            "a learning rate out of its range (cs and cc in (0, 1], c1 and cmu in [0, 1], c1 + "
            "cmu above 1 when both are given, damps not positive, acov not positive and "
            "finite; #147), or a C0 that is not a symmetric positive definite (dim, dim) matrix "
            "(or with matrix_adaptation NONE). An index of integer_variables outside 0..dim-1 "
            "raises ValueError when the optimizer is created.\n\n"
            "Parameters\n"
            "----------\n"
            "dim : int\n"
            "    The dimension of the search space.\n"
            "modules : Modules, optional\n"
            "    The module configuration (copied). Default Modules(): CMA-ES with CSA.\n"
            "target : float, optional\n"
            "    Stop when the best objective value is at most target; not NaN. Default None: "
            "no target.\n"
            "max_generations : int, optional\n"
            "    Stop after this many generations, at least 1. Default None: no limit.\n"
            "budget : int, optional\n"
            "    The maximum number of evaluations, default 10000 * dim; at least the first "
            "generation (lambda0, and TPA's 2 points) and the final center of mass. A generation "
            "runs only when it leaves one evaluation: the run stops when the evaluations so far "
            "plus lambda (and TPA's 2 points, reserved also in a generation that skips them, "
            "#179) plus 1 would exceed it, and every run ends with the evaluation of its center "
            "of mass (#111).\n"
            "sigma0 : float, optional\n"
            "    The initial step size, default 2.0, positive and finite; also the step size "
            "after a restart (the small-population runs of BIPOP use sigma0 * 10^(-2 u), u "
            "uniform in (0, 1)).\n"
            "mu0 : int, optional\n"
            "    The number of parents, default lambda0 // 2 (lambda0 // 4 with ssa SA or "
            "matrix_adaptation CMSA); at least 1 and at most lambda0.\n"
            "lambda0 : int, optional\n"
            "    The number of offspring per generation, default 4 + floor(3 ln(dim)); at least 1 "
            "(1 is the (1+1)-ES). Many modules fail with 2, a few with 3 (see the compatibility "
            "page).\n"
            "x0 : array_like, optional\n"
            "    (dim,) the initial mean of the search distribution. Default None: `center`, the "
            "midpoint of the box (see `center` for infinite bounds); after a restart, "
            "center_placement X0 uses the same point.\n"
            "lb : array_like, optional\n"
            "    (dim,) the lower bounds, default -5 in every coordinate.\n"
            "ub : array_like, optional\n"
            "    (dim,) the upper bounds, default 5 in every coordinate.\n"
            "integer_variables : sequence of int, optional\n"
            "    The indices of the variables that take integer values: they are rounded before "
            "evaluation (a value in [lb, ub] to the nearest integer in [lb, ub]) and their step "
            "size has a lower bound (the step size times sqrt(C_ii) is at least min(0.2, "
            "mueff / dim)). Each needs an integer value in [lb, ub]. Default: none.\n"
            "cs : float, optional\n"
            "    The learning rate of the step-size adaptation, in (0, 1]. Default depends on "
            "ssa (see Weights.cs); for CSA (mueff + 2) / (dim + mueff + 5) (Hansen, The CMA "
            "Evolution Strategy: A Tutorial, arXiv:1604.00772v2, Table 1, Eq. (55)).\n"
            "cc : float, optional\n"
            "    The learning rate of the evolution path pc, in (0, 1]. Default (4 + mueff / "
            "dim) / (dim + 4 + 2 mueff / dim) (see Weights.cc).\n"
            "cmu : float, optional\n"
            "    The learning rate of the rank-mu update, in [0, 1]. Default min(1 - c1, acov "
            "(1/4 + mueff + 1 / mueff - 2) / ((dim + 2)^2 + acov mueff / 2)) (see "
            "Weights.cmu).\n"
            "c1 : float, optional\n"
            "    The learning rate of the rank-one update, in [0, 1]; with cmu, c1 + cmu <= 1. "
            "Default acov / ((dim + 1.3)^2 + mueff) (see Weights.c1).\n"
            "damps : float, optional\n"
            "    The damping of the step-size update, positive. Default for CSA 1 + 2 max(0, "
            "sqrt((mueff - 1) / (dim + 1)) - 1) + cs (see Weights.damps).\n"
            "acov : float, optional\n"
            "    The factor alpha_cov in the defaults of c1 and cmu, positive, default 2 (not "
            "used by SEPARABLE, whose defaults are pycma's separable rates).\n"
            "verbose : bool, default False\n"
            "    Print a message at every restart and when a decomposition of the matrix "
            "fails.\n"
            "always_compute_eigv : bool, default False\n"
            "    Keep matrix_adaptation COVARIANCE, with its eigendecomposition, when ssa is not "
            "CSA.\n"
            "seed : int, optional\n"
            "    The seed of the optimizer's own random generator. Default None: the optimizer "
            "starts from a copy of the global generator (set_seed) when it is created.\n"
            "fast_sampling : bool, default False\n"
            "    Sample with xoshiro256++ and a ziggurat instead of mt19937 and the inverse "
            "normal CDF (the default UNIFORM + GAUSSIAN sampler only): faster, but a different "
            "random stream.\n"
            "C0 : array_like, optional\n"
            "    (dim, dim) the initial covariance matrix C, symmetric positive definite: the "
            "first generation samples N(x0, sigma0^2 C0). Default None: the identity. See the "
            "attribute C0; modcma.warm_start estimates x0, sigma0 and C0 from the solutions of "
            "a related task.")
        // The read-only properties name their getter: Python's "property 'db' of 'Settings'
        // object has no setter" then names the field (nanobind leaves the name empty)
        .def_ro("dim",
                &Settings::dim,
                nb::name("dim"),
                "The dimension of the search space (read-only).")
        .def_rw("seed",
                &Settings::seed,
                "The seed of the optimizer's own random generator, or None.\n\n"
                "None: the optimizer starts from a copy of the global generator (set_seed) "
                "when it is created. Set it before the optimizer is created.")
        .def_rw("fast_sampling",
                &Settings::fast_sampling,
                "Opt-in: sample with xoshiro256++ and a ziggurat, default False.\n\n"
                "Instead of mt19937 and the inverse normal CDF (the default UNIFORM + GAUSSIAN "
                "sampler only). Faster, but a different random stream. Set it before the "
                "optimizer is created.")
        .def_prop_rw(
            "C0",
            [](const Settings &s) { return s.C0; },
            [](Settings &s, nb::handle C0) { s.set_C0(to_matrix(C0)); },
            nb::for_setter(nb::sig("def C0(self, arg: numpy.typing.ArrayLike | None, /) -> None")),
            nb::for_setter(nb::arg("value").none()),
            "(dim, dim) array: the initial covariance matrix C, or None (default) for the "
            "identity.\n\n"
            "The first generation samples N(x0, sigma0^2 C0) (warm starting, Nomura et al. "
            "2021; see modcma.warm_start). Each matrix adaptation starts its matrix from a factor "
            "F of C0, F F^T = C0: COVARIANCE from the eigendecomposition, COVARIANCE_NO_EIGV, "
            "CHOLESKY and CMSA from the lower Cholesky factor, MATRIX and NATURAL_GRADIENT from "
            "the symmetric square root. SEPARABLE uses only the diagonal of C0; "
            "matrix_adaptation NONE rejects C0 (ValueError). Every restart starts from C0 "
            "again, as from sigma0 and x0.\n\n"
            "Setting it checks it: a (dim, dim) finite matrix, symmetric up to rounding (a "
            "relative difference ||C0 - C0^T|| <= 1e-10 ||C0||, Frobenius norm; its symmetric "
            "part (C0 + C0^T) / 2 is stored) and positive definite, otherwise ValueError. Set it "
            "before the optimizer is created; the getter returns a copy.")
        .def_ro("modules",
                &Settings::modules,
                nb::name("modules"),
                "The module configuration, after the adjustments of the constructor.\n\n"
                "The attribute is read-only. Its fields can still be changed in place, but the "
                "adjustments of the constructor are not applied again, and an optimizer that "
                "exists keeps the modules it was created with.")
        .def_prop_rw(
            "target",
            [](const Settings &s) { return s.target; },
            &Settings::set_target,
            "Stop when the best objective value is at most target; None (default): no "
            "target. NaN raises ValueError: it would never stop the run.")
        .def_prop_rw(
            "max_generations",
            [](const Settings &s) { return s.max_generations; },
            &Settings::set_max_generations,
            "Stop after this many generations, at least 1 (ValueError); None (default): no "
            "limit.")
        .def_prop_rw(
            "budget",
            [](const Settings &s) { return s.budget; },
            &Settings::set_budget,
            "The maximum number of evaluations, default 10000 * dim; at least 2 "
            "(ValueError).\n\n"
            "A generation runs only when it leaves one evaluation: the run stops when the "
            "evaluations so far plus lambda (and TPA's 2 points, reserved also in a generation "
            "that skips them, #179) plus 1 would exceed it, and every run ends with the "
            "evaluation of its center of mass (#111). The "
            "budget must hold the first generation (lambda0, and TPA's 2 points) and the "
            "final center of mass: the constructor checks it, and after a setter the "
            "optimizer does when it is created (ValueError).")
        .def_prop_rw(
            "sigma0",
            [](const Settings &s) { return s.sigma0; },
            &Settings::set_sigma0,
            "The initial step size, default 2.0; positive and finite (ValueError). Also "
            "the step size after a restart (smaller for the small-population runs of "
            "BIPOP). Setting it recomputes `center`, which depends on it for a coordinate "
            "with one infinite bound.")
        .def_prop_rw(
            "mu0",
            [](const Settings &s) { return s.mu0; },
            &Settings::set_mu0,
            "The initial number of parents, at least 1 (ValueError); default lambda0 // 2 "
            "(lambda0 // 4 with ssa SA or matrix_adaptation CMSA).\n\n"
            "Until mu0 is given, to the constructor or by setting it, it follows lambda0: setting "
            "lambda0 recomputes it. A mu0 above lambda0 raises ValueError: in the constructor, "
            "and after a setter when the optimizer is created. Parameters.mu is the current "
            "value, which a restart that changes lambda changes (IPOP, BIPOP, the cap of the "
            "first generation at the budget): to the default of the new lambda (as pycma), or, "
            "when mu0 was given, to mu0 / lambda0 of the new lambda.")
        .def_prop_rw(
            "lambda0",
            [](const Settings &s) { return s.lambda0; },
            &Settings::set_lambda0,
            "The initial number of offspring per generation, at least 1 (ValueError); default 4 "
            "+ floor(3 ln(dim)).\n\n"
            "Setting it recomputes mu0, unless mu0 was given. The setter does not apply the "
            "adjustments of the constructor; the optimizer raises ValueError when it is created "
            "with an odd lambda0 and mirrored PAIRWISE (the constructor adds one), with lambda0 "
            "= 1 set after construction or another lambda0 for settings created with lambda0 = 1 "
            "(the (1+1)-ES, for which the constructor adjusts the modules), or with a budget "
            "that does not hold the first generation. Parameters.lamb is the current value, "
            "which IPOP and BIPOP restarts change, and a restart near the end of the budget "
            "caps.")
        .def_prop_rw(
            "x0",
            [](const Settings &s) { return s.x0; },
            [](Settings &s, const std::optional<std::vector<Float>> &x0) {
                s.set_x0(to_vector(x0));
            },
            // array_like, as the constructor
            nb::for_setter(nb::sig("def x0(self, arg: numpy.typing.ArrayLike | None, /) -> None")),
            "(dim,) array: the initial mean of the search distribution, or None (default) for "
            "`center` (the midpoint of the bounds; see `center` for infinite bounds). A length "
            "other than dim, or a value that is not finite, raises ValueError.")
        .def_prop_rw(
            "lb",
            [](const Settings &s) { return s.lb; },
            [](Settings &s, const std::vector<Float> &lb) { s.set_lb(to_vector(lb)); },
            nb::for_setter(nb::sig("def lb(self, arg: numpy.typing.ArrayLike, /) -> None")),
            "(dim,) array: the lower bounds, default -5; -inf for none. lb_i == ub_i, finite, "
            "fixes the variable. Setting it updates `db`, `center`, `diameter`, `volume` and "
            "`has_bounds`; ValueError for a length other than dim, NaN or +inf. Its relation to "
            "`ub` (lb <= ub, the integer variables in the box) is checked when the optimizer is "
            "created, so lb and ub can be set in any order.")
        .def_prop_rw(
            "ub",
            [](const Settings &s) { return s.ub; },
            [](Settings &s, const std::vector<Float> &ub) { s.set_ub(to_vector(ub)); },
            nb::for_setter(nb::sig("def ub(self, arg: numpy.typing.ArrayLike, /) -> None")),
            "(dim,) array: the upper bounds, default 5; inf for none. lb_i == ub_i, finite, "
            "fixes the variable. Setting it updates `db`, `center`, `diameter`, `volume` and "
            "`has_bounds`; ValueError for a length other than dim, NaN or -inf. Its relation to "
            "`lb` (lb <= ub, the integer variables in the box) is checked when the optimizer is "
            "created, so lb and ub can be set in any order.")
        .def_prop_ro("db",
                     derived_vector(&Settings::db),
                     view,
                     nb::name("db"),
                     "(dim,) array: the widths of the box, ub - lb (read-only: derived from lb "
                     "and ub).")
        .def_prop_ro("center",
                     derived_vector(&Settings::center),
                     view,
                     nb::name("center"),
                     "(dim,) array: where the first run starts without x0, per coordinate: the "
                     "midpoint (lb + ub) / 2 for two finite bounds; 0 for two infinite bounds; "
                     "for one infinite bound, 0 if the half-line holds it, otherwise the finite "
                     "bound moved inward by sigma0 (lb + sigma0, or ub - sigma0), so the start "
                     "lies in the box (read-only: derived from lb, ub and sigma0; x0 sets the "
                     "starting point).")
        .def_ro("diameter",
                &Settings::diameter,
                nb::name("diameter"),
                "The length of the diagonal of the box, ||ub - lb||; 10 when the box is not "
                "finite (then volume is 10^dim). Read-only: derived from lb and ub.")
        .def_ro("volume",
                &Settings::volume,
                nb::name("volume"),
                "The volume of the box, prod(ub - lb); 10^dim when the box is not finite. "
                "Read-only: derived from lb and ub.")
        .def_prop_ro(
            "has_bounds",
            bool_getter(&Settings::has_bounds),
            nb::name("has_bounds"),
            "Whether the box lb..ub is finite (`diameter` and `volume` depend on it; `center` "
            "is computed per coordinate); read-only, derived from lb and ub. Bound correction "
            "does not depend on it: it corrects every finite bound.")
        .def_ro("integer_variables",
                &Settings::integer_variables,
                nb::name("integer_variables"),
                "(k,) int array: the indices of the integer variables (read-only).")
        .def_prop_rw(
            "cs",
            [](const Settings &s) { return s.cs; },
            &Settings::set_cs,
            "The learning rate cs, or None (default) for the module's default; in (0, 1] "
            "(ValueError).\n\n"
            "The value in use is Parameters.weights.cs.")
        .def_prop_rw(
            "cc",
            [](const Settings &s) { return s.cc; },
            &Settings::set_cc,
            "The learning rate cc, or None (default) for the module's default; in (0, 1] "
            "(ValueError).\n\n"
            "The value in use is Parameters.weights.cc.")
        .def_prop_rw(
            "cmu",
            [](const Settings &s) { return s.cmu; },
            &Settings::set_cmu,
            "The learning rate cmu, or None (default) for the module's default; in [0, 1] "
            "(ValueError). With c1 given, c1 + cmu must be at most 1 (ValueError when the "
            "optimizer is created).\n\n"
            "The value in use is Parameters.weights.cmu.")
        .def_prop_rw(
            "c1",
            [](const Settings &s) { return s.c1; },
            &Settings::set_c1,
            "The learning rate c1, or None (default) for the module's default; in [0, 1] "
            "(ValueError). With cmu given, c1 + cmu must be at most 1 (ValueError when the "
            "optimizer is created).\n\n"
            "The value in use is Parameters.weights.c1.")
        .def_prop_rw(
            "damps",
            [](const Settings &s) { return s.damps; },
            &Settings::set_damps,
            "The damping of the step-size update, or None (default) for the module's default; "
            "positive (ValueError).\n\n"
            "The value in use is Parameters.weights.damps.")
        .def_prop_rw(
            "acov",
            [](const Settings &s) { return s.acov; },
            &Settings::set_acov,
            "The factor alpha_cov of the defaults of c1 and cmu, or None for the default 2; "
            "positive and finite (ValueError). SEPARABLE does not use it: its defaults are "
            "pycma's separable rates.")
        .def_prop_rw("verbose",
                     bool_getter(&Settings::verbose),
                     bool_setter(&Settings::verbose),
                     "Print a message at every restart and when a decomposition of the matrix "
                     "fails.")
        .def_ro("one_plus_one",
                &Settings::one_plus_one,
                nb::name("one_plus_one"),
                "Whether the settings were created with lambda0 = 1: a (1+1)-ES (read-only; see "
                "the constructor).")
        .def("__repr__", [](Settings &s) {
            return repr("Settings", [&](std::stringstream &ss) {
                ss << " dim: " << s.dim << " modules: " << to_string(s.modules);
                ss << " target: " << to_string(s.target);
                ss << " max_generations: " << to_string(s.max_generations);
                ss << " budget: " << s.budget << " sigma0: " << s.sigma0;
                ss << " mu0: " << s.mu0 << " lambda0: " << s.lambda0;
                ss << " x0: " << to_string(s.x0);
                ss << " lb: " << s.lb.transpose() << " ub: " << s.ub.transpose();
                ss << " integer_variables: " << s.integer_variables.transpose();
                ss << " cs: " << to_string(s.cs) << " cc: " << to_string(s.cc);
                ss << " cmu: " << to_string(s.cmu) << " c1: " << to_string(s.c1);
                ss << " verbose: " << s.verbose;
                const auto dim = std::to_string(s.dim);
                ss << " C0: " << (s.C0 ? "(" + dim + ", " + dim + ") array" : "None");
            });
        },
        "The settings as text.");

    nb::class_<mapping::CoordinateMapping>(
        m,
        "CoordinateMapping",
        "Maps a sample to the point that is evaluated: the integer variables are rounded.\n\n"
        "Rounding is to the nearest integer, halfway cases away from zero. A coordinate inside "
        "the bounds [lb, ub] is rounded to the nearest integer in [ceil(lb), floor(ub)], so it "
        "stays inside; a coordinate outside them is rounded to the nearest integer (#79).")
        .def(
            "__init__",
            [](mapping::CoordinateMapping *self, std::vector<int> idx, size_t d) {
                new (self) mapping::CoordinateMapping(*to_indices(idx), d);
            },
            nb::arg("integer_variables"),
            nb::arg("d"),
            "A mapping that rounds the given variables.\n\n"
            "Parameters\n"
            "----------\n"
            "integer_variables : list of int\n"
            "    The indices of the integer variables, each in 0..d-1 (otherwise ValueError).\n"
            "d : int\n"
            "    The dimension.")
        .def(
            "transform",
            [](const mapping::CoordinateMapping &self,
               const Vector &x,
               const std::optional<Vector> &lb,
               const std::optional<Vector> &ub) {
                const auto n = x.size();
                return self.transform(
                    x,
                    lb.value_or(Vector::Constant(n, -std::numeric_limits<Float>::infinity())),
                    ub.value_or(Vector::Constant(n, std::numeric_limits<Float>::infinity())));
            },
            nb::arg("x"),
            nb::arg("lb") = nb::none(),
            nb::arg("ub") = nb::none(),
            "A copy of the point x with the integer variables rounded.\n\n"
            "Parameters\n"
            "----------\n"
            "x : numpy.ndarray\n"
            "    The point, shape (d,).\n"
            "lb, ub : numpy.ndarray, optional\n"
            "    The bounds, shape (d,); an integer variable of x inside them is rounded to the "
            "nearest integer inside them. Default None: no bound.\n\n"
            "Returns\n"
            "-------\n"
            "numpy.ndarray\n"
            "    The rounded point, shape (d,).");

    nb::class_<Parameters>(
        main,
        "Parameters",
        "The state of an optimizer: settings, module objects, populations and statistics.\n\n"
        "ModularCMAES works on a Parameters object (ModularCMAES.p). Every module choice of "
        "Settings.modules is an object here (adaptation, mutation, selection, sampler, bounds, "
        "...), which can be inspected and, for experiments, changed. Every Parameters object has "
        "its own random generator: seeded with Settings.seed, or a copy of the global generator "
        "(set_seed) at creation.\n\n"
        "Create it as Parameters(settings), which copies the Settings and checks them (every "
        "field, the checks between fields and C0; ValueError), or Parameters(d), the same as "
        "Parameters(Settings(d)).")
        .def(nb::init<size_t>(),
             nb::arg("dimension"),
             "Parameters with the default settings for this dimension (Settings(dimension)).")
        .def(nb::init<Settings>(),
             nb::arg("settings"),
             "Parameters for the given settings (copied).\n\n"
             "The settings are checked first, every field and the checks between fields "
             "(ValueError, see Settings), and C0 again.")
        .def("adapt",
             &Parameters::adapt,
             "The adaptation at the end of a generation.\n\n"
             "Updates the evolution paths, the step size (clipped to the tolerances of the "
             "MinSigma and MaxSigma restart criteria when constants.clip_sigma is set), the "
             "matrix of the matrix adaptation and the restart criteria, then increments "
             "stats.t and stats.t_run. ModularCMAES.adapt calls it.")
        .def("resize_population",
             &Parameters::resize_population,
             nb::arg("new_mu"),
             nb::arg("new_lambda"),
             "Change the population size now.\n\n"
             "Sets mu and lamb and resets the sampler and the weights. The populations keep their "
             "contents: the next generation compares with this one (elitism, MSR, PSR, "
             "sequential selection) and reserves the columns it needs. The restart strategies do "
             "not call it: they change mu and lamb, which the reset of the restart then "
             "uses. Setting mu or lamb calls it. Call it between generations.\n\n"
             "Parameters\n"
             "----------\n"
             "new_mu : int\n"
             "    The number of parents.\n"
             "new_lambda : int\n"
             "    The number of offspring per generation.\n\n"
             "Raises\n"
             "------\n"
             "ValueError\n"
             "    Unless 1 <= new_mu <= new_lambda (#212); nothing changes then.")
        .def_rw("settings",
                &Parameters::settings,
                "The Settings of this optimizer, a copy of those it was created with.\n\n"
                "Setting a field of it checks that field alone: the checks between fields and "
                "the adjustments of the constructor do not run again, and the module objects are "
                "not rebuilt.")
        .def_prop_rw(
            "mu",
            [](const Parameters &p) { return p.mu; },
            [](Parameters &p, const long long mu) {
                // Through resize_population, so that the weights follow (#212)
                if (mu < 1 || static_cast<unsigned long long>(mu) > p.lambda)
                    throw nb::value_error(("mu must be between 1 and lamb = " +
                                           std::to_string(p.lambda) + ", got " +
                                           std::to_string(mu))
                                              .c_str());
                p.resize_population(static_cast<size_t>(mu), p.lambda);
            },
            "The current number of parents: settings.mu0 at first. A restart that changes "
            "lamb (IPOP, BIPOP, the cap of the first generation at the budget) sets it to "
            "the default of the new lambda, lamb // 2 (lamb // 4 with ssa SA or "
            "matrix_adaptation CMSA), or, when settings.mu0 was given, to mu0 / lambda0 of "
            "lamb, rounded half up, at least 1.\n\n"
            "Setting it calls resize_population(mu, lamb), so the weights and the sampler "
            "follow: until the next restart the run continues as one created with this mu0. "
            "settings.mu0 is not changed, so a restart that changes lamb (IPOP, BIPOP, the cap "
            "of the first generation at the budget) sets mu to the default of the new lambda, "
            "not to this mu's ratio to lamb. A value below 1 or above lamb raises ValueError "
            "(#212); to change both, call resize_population. Set it between generations.")
        .def_prop_rw(
            "lamb",
            [](const Parameters &p) { return p.lambda; },
            [](Parameters &p, const long long lambda) {
                // Through resize_population, as mu (#212)
                if (lambda < 1 || static_cast<unsigned long long>(lambda) < p.mu)
                    throw nb::value_error(("lamb must be at least mu = " + std::to_string(p.mu) +
                                           " (and at least 1), got " + std::to_string(lambda))
                                              .c_str());
                p.resize_population(p.mu, static_cast<size_t>(lambda));
            },
            "The current number of offspring per generation (lambda): settings.lambda0 at "
            "first, changed by IPOP and BIPOP restarts, and capped at a restart near the end "
            "of the budget (the first generation of the new run takes at most the rest).\n\n"
            "Setting it calls resize_population(mu, lamb), as setting mu does. A value below 1 "
            "or below mu raises ValueError (#212). Set it between generations. It is not the "
            "same as creating the optimizer with this lambda0 when the run has restart "
            "criteria (restart_strategy other than NONE): they keep the windows they computed "
            "from the lamb the run started with until the next restart, and some criteria "
            "exist only when the optimizer was created with lambda0 > 1. A restart strategy "
            "that changes the population sets it again.")
        // shared_ptr<Adaptation> comes back as its most-derived bound type
        .def_rw("adaptation",
                &Parameters::adaptation,
                "The matrix adaptation, a matrix_adaptation.Adaptation of the type chosen by "
                "modules.matrix_adaptation.\n\n"
                "Holds the mean m, the evolution paths and the matrix of the search "
                "distribution.")
        .def_rw("criteria",
                &Parameters::criteria,
                "The restart criteria (restart.Criteria); its list items can be changed from "
                "Python.")
        .def_rw("stats", &Parameters::stats, "The statistics of the run (Stats).")
        .def_rw("weights",
                &Parameters::weights,
                "The recombination weights and learning rates in use (Weights).")
        .def_rw("pop", &Parameters::pop, "The population of the current generation.")
        .def_rw("old_pop",
                &Parameters::old_pop,
                "The population of the previous generation, sorted: the parents for elitism, and "
                "the reference of MSR, PSR and sequential selection.")
        .def_rw("sampler",
                &Parameters::sampler,
                "The sampler of the samples z (sampling.Sampler), built from modules.sampler, "
                "sample_transformation and orthogonal (and settings.fast_sampling). The mutation "
                "forms the mirrored pairs, not the sampler.")
        .def_rw("mutation",
                &Parameters::mutation,
                "The mutation (mutation.Strategy, by modules.ssa): the step size sigma and its "
                "adaptation, threshold convergence, sequential selection and sampled step "
                "sizes.")
        .def_rw("selection",
                &Parameters::selection,
                "The selection (selection.Strategy): pairwise selection and elitism.")
        .def_rw("restart_strategy",
                &Parameters::restart_strategy,
                "The restart strategy (restart.Strategy, by modules.restart_strategy): the "
                "population size and step size of the next run.")
        .def_rw("repelling",
                &Parameters::repelling,
                "The repelling restarts (repelling.Repelling, by modules.repelling_type): the "
                "archive of taboo points.")
        .def_rw("bounds",
                &Parameters::bounds,
                "The bound correction (bounds.BoundCorrection, by modules.bound_correction).")
        .def_rw("center_placement",
                &Parameters::center_placement,
                "The placement of the mean after a restart (center.Placement, by "
                "modules.center_placement).")
        .def_rw("coordinate_mapping",
                &Parameters::coordinate_mapping,
                "The rounding of the integer variables (CoordinateMapping).");

    // Pickling and copying (#91)
    def_pickle<Modules>();
    def_pickle<Solution>();
    def_pickle<Center>();
    def_pickle<Stats>();
    def_pickle<Weights>();
    def_pickle<Settings>();
    def_pickle<mapping::CoordinateMapping>();
    def_pickle<Parameters>();
}

namespace
{
//! Objective values from Python (an array, a sequence or a number) as a vector of float64
Vector to_values(nb::handle f)
{
    return nb::cast<Vector>(as_float64_array(f).attr("reshape")(-1));
}

//! Points from Python, (k, d) (or (d,) for one point), as the columns of a d x k matrix
Matrix to_points(nb::handle X)
{
    nb::object a = as_float64_array(X);
    const auto ndim = nb::cast<size_t>(a.attr("ndim"));
    if (ndim == 0 || ndim > 2)
        throw nb::value_error("tell(f, X): X must be a (k, d) array of points");
    if (ndim == 1)
        a = a.attr("reshape")(1, -1);
    return nb::cast<RowMatrix>(a).transpose();
}

//! ask() as a new (k, d) array: row i is point i
RowMatrix ask(ModularCMAES &c) { return c.ask().transpose(); }

bool tell(ModularCMAES &c, nb::handle f, nb::handle X)
{
    const Vector values = to_values(f);
    if (X.is_none())
        return c.tell(values);
    const Matrix points = to_points(X);
    return c.tell(values, points);
}

//! A gradient function from Python (or None: no gradient). It is called with a new (d,) array
//! and may return any array_like of d numbers.
GradientType to_gradient(nb::handle gradient)
{
    if (gradient.is_none())
        return {};
    if (!PyCallable_Check(gradient.ptr()))
        throw nb::type_error("gradient must be a callable (or None)");
    return [g = nb::borrow<nb::object>(gradient)](Eigen::Ref<const Vector> x) -> Vector {
        return to_values(g(nb::cast(Vector(x), nb::rv_policy::move)));
    };
}

//! One generation with a gradient function; a vectorized objective gets every batch of ask() as a
//! (k, d) array
bool step_with(ModularCMAES &c,
               nb::handle objective,
               const bool vectorized,
               const GradientType &gradient)
{
    if (!vectorized)
    {
        auto f = nb::cast<FunctionType>(objective);
        return c.step(f, gradient);
    }
    // As ModularCMAES::step: a stopped optimizer evaluates nothing (#204), and a new population
    // gets its gradient point before it is evaluated
    if (c.break_conditions())
        return false;
    do
    {
        c.ask();
        if (gradient && c.accepts_gradient())
            c.inject_gradient(gradient(c.center_of_mass()));
    } while (!c.tell(to_values(objective(nb::cast(ask(c), nb::rv_policy::move)))));
    return !c.break_conditions();
}

bool step(ModularCMAES &c, nb::handle objective, const bool vectorized, nb::handle gradient)
{
    return step_with(c, objective, vectorized, to_gradient(gradient));
}

void run(ModularCMAES &c, nb::handle objective, const bool vectorized, nb::handle gradient)
{
    const GradientType g = to_gradient(gradient);
    if (!vectorized)
    {
        auto f = nb::cast<FunctionType>(objective);
        c(f, g);
        return;
    }
    // As ModularCMAES::operator(): the break conditions are checked before every generation
    if (c.break_conditions())
        return;
    while (step_with(c, objective, true, g))
        ;
}
} // namespace

void define_cmaes(nb::module_ &m)
{
    nb::class_<ModularCMAES>(
        m,
        "ModularCMAES",
        "The modular CMA-ES.\n\n"
        "Create it as ModularCMAES(settings), which copies the Settings; ModularCMAES(d), the "
        "same as ModularCMAES(Settings(d)); or ModularCMAES(parameters), which works on the "
        "given Parameters without copying them (p is parameters). The signature of 1.x, "
        "ModularCMAES(fitness_func, d, ...), raises TypeError. Then run it in one of two "
        "ways:\n\n"
        "- with an objective function: run() (or calling the object) until a break condition "
        "holds, step() for one generation, or mutate(), select(), recombine() and adapt() for "
        "the steps of a generation;\n"
        "- ask-tell, for an objective that is evaluated outside the optimizer (in parallel, on "
        "a cluster): ask() returns the points to evaluate, tell() takes their objective "
        "values.\n\n"
        "step() and run() are loops over ask() and tell(), so both ways give the same results, "
        "bit for bit. The state, including the statistics and the best solution "
        "(p.stats.global_best), is in p.\n\n"
        "With the gradient of the objective, run(f, gradient=g) (or, with ask-tell, "
        "inject_gradient()) puts a point along the negative gradient into every population "
        "(gradient injection).\n\n"
        "pickle, copy.deepcopy and copy.copy save and restore the whole state at any point of a "
        "run, also between ask() and tell(); the loaded optimizer continues bit for bit. The "
        "objective is not saved: pass it again (#91).")
        .def(nb::init<std::shared_ptr<parameters::Parameters>>(),
             nb::arg("parameters"),
             "An optimizer that works on the given Parameters (shared, not copied: p is "
             "parameters).")
        .def(nb::init<size_t>(),
             nb::arg("dimension"),
             "An optimizer with the default settings for this dimension: the same as "
             "ModularCMAES(Settings(dimension)).")
        .def(nb::init<parameters::Settings>(),
             nb::arg("settings"),
             "An optimizer for the given Settings (copied).")
        .def(
            "__init__",
            [](ModularCMAES *, const nb::callable &, const nb::args &, const nb::kwargs &) {
                throw nb::type_error(
                    "ModularCMAES(fitness_func, d, ...) is the signature of the pure-Python "
                    "implementation, which modcma 2.0 no longer contains. Use "
                    "modcma.fmin(func, x0, sigma0, budget), or "
                    "modcma.ModularCMAES(modcma.Settings(d, ...)).run(func); see "
                    "https://modularcmaes.readthedocs.io/en/latest/migration/. The pure-Python "
                    "implementation remains in modcma 1.x: pip install \"modcma<2\".");
            },
            nb::arg("fitness_func"),
            nb::arg("args"),
            nb::arg("kwargs"),
            "The signature of modcma 1.x (the pure-Python implementation): raises TypeError.")
        .def_prop_ro("center_of_mass",
                     &ModularCMAES::center_of_mass,
                     "The center of mass, (d,) array: the mean of the search distribution as a "
                     "point of the objective (integer variables rounded; inside the bounds when a "
                     "bound correction is used), pycma's `xfavorite`. The current mean: during a "
                     "run it moves with every generation.\n\n"
                     "Every run ends with its evaluation, recorded in `p.stats.centers` (#111). "
                     "With a noisy objective the value of `p.stats.global_best` is biased low (it "
                     "was selected for being low); the mean averages over the population and, "
                     "with a large population, is often closer to the optimum.")
        .def("recombine",
             &ModularCMAES::recombine,
             "Move the mean to the weighted mean of the mu best individuals.\n\n"
             "m_old = m, then m = m_old + sum_k positive[k] (X[:, k] - m_old) over the first mu "
             "columns of the (sorted) population; with the utility weights of NES/xNES, over "
             "every individual. The third step of a generation, after select(). Raises "
             "RuntimeError while the points of a generation wait for their values (after ask(), "
             "or an interrupted mutate() or step()).")
        .def(
            "mutate",
            [](ModularCMAES &c, FunctionType objective, nb::handle gradient) {
                c.mutate(objective, to_gradient(gradient));
            },
            nb::sig("def mutate(self, objective: collections.abc.Callable[[numpy.typing.NDArray["
                    "numpy.float64]], float], *, gradient: collections.abc.Callable[[numpy.typing."
                    "NDArray[numpy.float64]], numpy.typing.ArrayLike] | None = None) -> None"),
            nb::arg("objective"),
            nb::kw_only(),
            nb::arg("gradient") = nb::none(),
            "Sample and evaluate a generation: the first step of a generation.\n\n"
            "Restarts first when a restart criterion holds (the run that ends evaluates its "
            "center of mass with objective, and repelling the points of its hill-valley tests). "
            "Then select(), recombine() and adapt() complete the "
            "generation. Every call samples a new generation, as in 1.x; only a generation that "
            "ask() started is completed instead (its points evaluated with objective). When the "
            "optimizer stops (stop_conditions()), it evaluates the final center of mass instead "
            "of a generation, and select(), recombine() and adapt() then do nothing: the 1.x "
            "loop `while not es.break_conditions(): es.mutate(f); es.select(); ...` ends as "
            "run() does. Once the optimizer has stopped (break_conditions()), mutate() evaluates "
            "nothing, and the steps after it do nothing, until the limit that stopped it is "
            "raised (see step()).\n\n"
            "Parameters\n"
            "----------\n"
            "objective : callable\n"
            "    The objective function, called with a (d,) array, returns a float.\n"
            "gradient : callable, optional\n"
            "    The gradient of the objective, called with a (d,) array, returns d numbers: "
            "gradient injection, as for run().")
        .def("select",
             &ModularCMAES::select,
             "Select the individuals of the evaluated generation: the second step.\n\n"
             "Applies elitism ((mu + lambda) selection: the parents join the offspring), sorts "
             "the population by f (with mirrored PAIRWISE, the losers of the pairs last), keeps "
             "at most lambda individuals and updates the statistics (current_avg, current_best, "
             "global_best, success_ratio); see selection.Strategy. Raises RuntimeError while the "
             "points of a generation wait for their values (after ask(), or an interrupted "
             "mutate() or step()).")
        .def("adapt",
             &ModularCMAES::adapt,
             "Adapt the search distribution: the last step of a generation.\n\n"
             "Updates the evolution paths, the step size, the matrix and the restart criteria, "
             "and increments p.stats.t (Parameters.adapt). Raises RuntimeError while the points "
             "of a generation wait for their values (after ask(), or an interrupted mutate() or "
             "step()).")
        .def("step",
             &step,
             nb::sig("def step(self, objective: collections.abc.Callable[[numpy.typing.NDArray["
                     "numpy.float64]], typing.Any], *, vectorized: bool = False, gradient: "
                     "collections.abc.Callable[[numpy.typing.NDArray[numpy.float64]], "
                     "numpy.typing.ArrayLike] | None = None) -> bool"),
             nb::arg("objective"),
             nb::kw_only(),
             nb::arg("vectorized") = false,
             nb::arg("gradient") = nb::none(),
             "Run one generation (with a restart first, when one is due).\n\n"
             "When the optimizer stops (stop_conditions()), the call evaluates the final center "
             "of mass instead, one evaluation, and returns False. Once the optimizer has stopped "
             "(break_conditions()), step() evaluates nothing and returns False; the state is kept "
             "as it was at the stop. Raising the limit that stopped it (p.settings.budget, "
             "p.settings.max_generations, or a lower p.settings.target) continues the run from "
             "that state, with step(), ask() or run(); the budget is never exceeded.\n\n"
             "Parameters\n"
             "----------\n"
             "objective : callable\n"
             "    The objective function. Called with a (d,) array, it returns a float; with "
             "vectorized=True it is called with every batch of points as a (k, d) array and "
             "returns k values.\n"
             "vectorized : bool, default False\n"
             "    Whether objective evaluates a batch of points in one call.\n"
             "gradient : callable, optional\n"
             "    The gradient of the objective (gradient injection): called once per "
             "population with its center of mass, a (d,) array, it returns d numbers. A point "
             "along the negative gradient from the mean, at the length of a typical sample, "
             "replaces one point of the population (with mirrored sampling, a mirrored pair); "
             "see inject_gradient. Also with vectorized=True, gradient gets one point.\n\n"
             "Returns\n"
             "-------\n"
             "bool\n"
             "    False when the optimizer has stopped (see break_conditions), True "
             "otherwise.")
        .def("__call__",
             &run,
             nb::sig("def __call__(self, objective: collections.abc.Callable[[numpy.typing."
                     "NDArray[numpy.float64]], typing.Any], *, vectorized: bool = False, gradient: "
                     "collections.abc.Callable[[numpy.typing.NDArray[numpy.float64]], "
                     "numpy.typing.ArrayLike] | None = None) -> None"),
             nb::arg("objective"),
             nb::kw_only(),
             nb::arg("vectorized") = false,
             nb::arg("gradient") = nb::none(),
             "Run until a break condition holds: the same as run().")
        .def("run",
             &run,
             nb::sig("def run(self, objective: collections.abc.Callable[[numpy.typing.NDArray["
                     "numpy.float64]], typing.Any], *, vectorized: bool = False, gradient: "
                     "collections.abc.Callable[[numpy.typing.NDArray[numpy.float64]], "
                     "numpy.typing.ArrayLike] | None = None) -> None"),
             nb::arg("objective"),
             nb::kw_only(),
             nb::arg("vectorized") = false,
             nb::arg("gradient") = nb::none(),
             "Run generations while no break condition holds.\n\n"
             "The break conditions are checked before every generation, the first one too: the "
             "run never exceeds the budget, and an optimizer that has stopped does not run again. "
             "Every run ends with the evaluation of its center of mass, the last one too (#111). "
             "The result is in p.stats (global_best, evaluations, centers). A vectorized "
             "objective saves a Python call per evaluation.\n\n"
             "Parameters\n"
             "----------\n"
             "objective : callable\n"
             "    The objective function. Called with a (d,) array, it returns a float; with "
             "vectorized=True it is called with every batch of points as a (k, d) array and "
             "returns k values.\n"
             "vectorized : bool, default False\n"
             "    Whether objective evaluates a batch of points in one call.\n"
             "gradient : callable, optional\n"
             "    The gradient of the objective (gradient injection): called once per "
             "population with its center of mass, a (d,) array, it returns d numbers. A point "
             "along the negative gradient from the mean, at the length of a typical sample, "
             "replaces one point of the population (with mirrored sampling, a mirrored pair); "
             "see inject_gradient. Also with vectorized=True, gradient gets one point.")
        .def("ask",
             &ask,
             "The points to evaluate next, a new (k, d) array (row i is point i).\n\n"
             "Starts a generation when none is in progress; until tell(), it returns the same "
             "points (call it again after inject_gradient()). k >= 1 is the largest batch that "
             "can be evaluated in any order:\n\n"
             "- usually lambda; with ssa=TPA lambda + 2, its two test points, except after a "
             "generation whose elitist selection kept every parent (#179). TPA_INPLACE adds no "
             "points.\n"
             "- with sequential selection, the points up to the first one after which the "
             "generation may stop (with TPA's two), then one point at a time (a pair with "
             "mirrored PAIRWISE).\n"
             "- one point, the center of mass, at the end of every run: a restart asks for it "
             "first and, with repelling restarts, then for the points of the hill-valley tests, "
             "one at a time; when the optimizer stops (stop_conditions()), the last ask() "
             "returns it, and break_conditions() holds after its tell().\n\n"
             "Once the optimizer has stopped (break_conditions()), ask() raises RuntimeError. "
             "Raising the limit that stopped it (p.settings.budget, p.settings.max_generations, "
             "or a lower p.settings.target) continues the run from the state of the stop.\n\n"
             "Returns\n"
             "-------\n"
             "numpy.ndarray\n"
             "    (k, d), in the space of the objective; a copy, so changing it does not change "
             "the optimizer (give changed points to tell(f, X)).\n\n"
             "Raises\n"
             "------\n"
             "RuntimeError\n"
             "    The optimizer has stopped (break_conditions()); the message names the stop "
             "and the limit to raise, e.g. \"the optimizer has stopped (budget); raise "
             "p.settings.budget to continue\".")
        .def("tell",
             &tell,
             nb::sig("def tell(self, f: numpy.typing.ArrayLike, X: numpy.typing.ArrayLike | None "
                     "= None) -> bool"),
             nb::arg("f"),
             nb::arg("X") = nb::none(),
             "Give the objective values of the points of ask().\n\n"
             "Completing a generation runs select(), recombine() and adapt(); then "
             "break_conditions() tells whether to stop.\n\n"
             "Parameters\n"
             "----------\n"
             "f : array_like\n"
             "    (k,) the objective values of the k points of ask(), in the same order.\n"
             "X : array_like, optional\n"
             "    (k, d), or (d,) for one point: the points that were evaluated, when they "
             "differ from the asked ones (repaired or injected solutions). A row that differs "
             "from the asked point replaces it; for an individual of the population, its y and "
             "z are derived from the row with its step size, as for elitism. Such an individual "
             "far outside the distribution enters the update clipped: z is shortened to a length "
             "of at most sqrt(d) + 2 d / (d + 2), and y and its x with it (Hansen 2011, "
             "\"Injecting external solutions into CMA-ES\"; pycma); the statistics keep the "
             "evaluated point and its value.\n\n"
             "Returns\n"
             "-------\n"
             "bool\n"
             "    True when this completed a generation (or the final center of mass, when the "
             "optimizer stops), False when ask() has more points of this generation.\n\n"
             "Raises\n"
             "------\n"
             "RuntimeError\n"
             "    No points are pending (call ask() first; once the optimizer has stopped, the "
             "message names the stop and the limit to raise, as ask()'s).\n"
             "ValueError\n"
             "    f or X does not match the points of ask().")
        .def_prop_ro("has_pending",
                     &ModularCMAES::has_pending,
                     "Whether ask() has points that wait for tell().")
        .def_prop_ro("accepts_gradient",
                     &ModularCMAES::accepts_gradient,
                     "Whether inject_gradient() can be called now: the points of ask() are the "
                     "first batch of a new population, and no gradient was injected into it.\n\n"
                     "True from the ask() that starts a population until its first tell(); False "
                     "while ask() returns a center of mass, the points of a hill-valley test, or "
                     "a later batch of a population (sequential selection).")
        .def(
            "inject_gradient",
            [](ModularCMAES &c, nb::handle g) { c.inject_gradient(to_values(g)); },
            nb::sig("def inject_gradient(self, g: numpy.typing.ArrayLike) -> None"),
            nb::arg("g"),
            "Inject the gradient at the center of mass (gradient injection, ask-tell).\n\n"
            "Between the ask() that returns a new population (accepts_gradient) and its tell(): "
            "individual 0 of the population becomes the point along the negative gradient from "
            "the mean m, at the length of a typical sample,\n\n"
            "    x = m - sigma * c * C g / sqrt(g^T C g),\n\n"
            "with c = E||N(0, I)|| (the expected length of a sample z of the sampler, "
            "Weights.expected_length_z) and sigma^2 C the covariance of the samples (Hansen 2011, "
            "Eq. 14, with c for his sqrt(d)). With sampled step sizes or integer variables the "
            "point gets the step size of the individual it replaces. With mirrored sampling the "
            "next individual becomes its mirror, m + sigma * c * C g / sqrt(g^T C g), so the "
            "pair stays a pair. With a bound correction the point is moved into the box by "
            "`bounds.BoundCorrection.correct_point` (RESAMPLE clips it), and its integer "
            "variables are rounded; it then "
            "enters the update as a point given to tell(f, X): clipped when it is far outside "
            "the distribution. A point in a taboo region of the repelling archive is not "
            "injected. The samples are drawn as without injection, so a bad gradient costs the "
            "replaced sample (and its mirror).\n\n"
            "Call ask() again for the points with the gradient point; run(f, gradient=...) and "
            "step() do the same.\n\n"
            "Parameters\n"
            "----------\n"
            "g : array_like\n"
            "    (d,) the gradient of the objective at center_of_mass. A zero gradient changes "
            "nothing.\n\n"
            "Raises\n"
            "------\n"
            "RuntimeError\n"
            "    accepts_gradient is False: the points of ask() are not a new population, or a "
            "gradient was already injected into it.\n"
            "ValueError\n"
            "    g does not have d finite entries (a gradient is then still accepted).")
        .def("break_conditions",
             &ModularCMAES::break_conditions,
             "Whether the optimizer has stopped; meaningful between generations (after tell() "
             "returned True).\n\n"
             "True when stop_conditions() hold and the final center of mass has been evaluated "
             "(the last ask() and tell(), or step()). While it holds, step() and mutate() "
             "evaluate nothing and ask() raises RuntimeError: the state stays as it was at the "
             "stop. False again when the stop conditions no longer hold, after "
             "p.settings.budget or p.settings.max_generations was raised or p.settings.target "
             "lowered: the run continues from that state. After a stop by a restart criterion "
             "with restart_strategy STOP, setting p.settings.modules.restart_strategy to "
             "RESTART continues with a restart (which records the run in p.stats.centers a "
             "second time, see Stats.centers).")
        .def("stop_conditions",
             &ModularCMAES::stop_conditions,
             "Whether the optimizer should stop: then the next ask() (or step()) evaluates the "
             "final center of mass, and break_conditions() holds after it.\n\n"
             "True when one of these holds: p.stats.t reached settings.max_generations; the "
             "best objective value is at most settings.target; the next generation (lambda "
             "points, and with ssa=TPA its 2 test points, also when the generation skips them) "
             "would leave no evaluation of settings.budget for the final center of mass; a "
             "restart is due, but its center, the smallest first generation of the new run (2 "
             "points, and TPA's 2) and that run's center of mass would exceed settings.budget; "
             "or restart_strategy is STOP and a restart criterion holds.")
        .def_ro("p",
                &ModularCMAES::p,
                "The Parameters: the state of the optimizer (settings, modules, population, "
                "statistics).");

    // Pickling and copying (#91)
    def_pickle<ModularCMAES>();
}

void define_es(nb::module_ &main)
{
    auto m = main.def_submodule(
        "es",
        "Two simple evolution strategies, as baselines.\n\n"
        "OnePlusOneES is a (1+1)-ES with a success rule, MuCommaLambdaES a (mu, lambda)-ES with "
        "self-adapted coordinate-wise step sizes. Of the Modules they use only the sampler "
        "(sampler, sample_transformation, orthogonal, mirrored) and bound_correction, with the "
        "fixed box [-5, 5]^d. With mirrored (MIRRORED or PAIRWISE, which select no pairs here) "
        "every second sample is the negation of the one before (sampling.Mirrored), as before "
        "#162 (#202): the samples are drawn one at a time, so a pair can span two generations, "
        "and in the (1+1)-ES the two samples of a pair are added to the parents of two steps. "
        "With orthogonal the blocks hold the first sample of each pair. They draw from the "
        "global random generator (set_seed).");
    using namespace es;
    nb::class_<OnePlusOneES>(
        m,
        "OnePlusOneES",
        "A (1+1)-ES with a success rule for the step size.\n\n"
        "Every step samples x1 = x + sigma z, evaluates it and keeps it when it is better than "
        "x (with a bound correction, only when it lies in the box [-5, 5]^d, #168). sigma is "
        "multiplied by exp(0.8)^decay after a success and by exp(-0.2)^decay otherwise, with "
        "decay = 1 / sqrt(d + 1).")
        .def(nb::init<size_t, Vector, Float, Float, size_t, Float, parameters::Modules>(),
             nb::arg("d"),
             nb::arg("x0"),
             nb::arg("f0"),
             nb::arg("sigma0") = 1.0,
             nb::arg("budget") = 10'000,
             nb::arg("target") = 1e-8,
             nb::arg("modules") = parameters::Modules(),
             "A (1+1)-ES that starts from x0.\n\n"
             "Parameters\n"
             "----------\n"
             "d : int\n"
             "    The dimension.\n"
             "x0 : numpy.ndarray\n"
             "    (d,) the starting point.\n"
             "f0 : float\n"
             "    The objective value of x0 (not evaluated by the ES; it counts as the first "
             "evaluation, t = 1).\n"
             "sigma0 : float, default 1.0\n"
             "    The initial step size.\n"
             "budget : int, default 10000\n"
             "    The maximum number of evaluations, including x0.\n"
             "target : float, default 1e-8\n"
             "    Stop when f is at most target.\n"
             "modules : Modules, default Modules()\n"
             "    The sampler and the bound correction (RESAMPLE resamples up to 5 d times).")
        .def(
            "__call__",
            [](OnePlusOneES &es, FunctionType objective) { es(objective); },
            "Run steps until t reaches budget or f is at most target.\n\n"
            "The argument is the objective function, called with a (d,) array.")
        .def(
            "step",
            [](OnePlusOneES &es, FunctionType objective) { es.step(objective); },
            "One step: sample, evaluate, select and adapt sigma (one evaluation).\n\n"
            "The argument is the objective function, called with a (d,) array.")
        .def("sample",
             &OnePlusOneES::sample,
             "A candidate x + sigma z, bound corrected; not evaluated.")
        .def_rw("d", &OnePlusOneES::d, "The dimension.")
        .def_rw("sigma", &OnePlusOneES::sigma, "The step size.")
        .def_rw("decay",
                &OnePlusOneES::decay,
                "The exponent of the step-size update, 1 / sqrt(d + 1).")
        .def_rw("x",
                &OnePlusOneES::x,
                "(d,) array: the current (best) point. With a bound correction a point outside "
                "the box [-5, 5]^d (RESAMPLE gives up after 5 d tries) does not replace it (#168).")
        .def_rw("f", &OnePlusOneES::f, "The objective value of x.")
        .def_rw("t", &OnePlusOneES::t, "The number of evaluations, including x0.")
        .def_rw("budget", &OnePlusOneES::budget, "The maximum number of evaluations.")
        .def_rw("target", &OnePlusOneES::target, "Stop when f is at most target.")
        .def_rw("sampler",
                &OnePlusOneES::sampler,
                "The sampler of z (sampling.Sampler), built from the modules.")
        .def_rw("rejection_sampling",
                &OnePlusOneES::rejection_sampling,
                "Whether points outside the bounds are resampled (bound_correction RESAMPLE).")
        .def_rw("corrector",
                &OnePlusOneES::corrector,
                "The bound correction (bounds.BoundCorrection), by modules.bound_correction.");

    nb::class_<MuCommaLambdaES>(
        m,
        "MuCommaLambdaES",
        "A (mu, lambda)-ES with self-adapted coordinate-wise step sizes.\n\n"
        "lambda = 5 d offspring and mu = lambda // 4 parents. Offspring i gets the step sizes "
        "S_i = sigma * exp(tau_i N(0, I)) * exp(tau N(0, 1)) (elementwise) and the point "
        "m + S_i * z. The new m and sigma are the means of the mu best points and of their step "
        "sizes.")
        .def(nb::init<size_t, Vector, Float, size_t, Float, parameters::Modules>(),
             nb::arg("d"),
             nb::arg("x0"),
             nb::arg("sigma0") = 1.0,
             nb::arg("budget") = 10'000,
             nb::arg("target") = 1e-8,
             nb::arg("modules") = parameters::Modules(),
             "A (mu, lambda)-ES with its mean at x0.\n\n"
             "Parameters\n"
             "----------\n"
             "d : int\n"
             "    The dimension.\n"
             "x0 : numpy.ndarray\n"
             "    (d,) the initial mean (not evaluated).\n"
             "sigma0 : float, default 1.0\n"
             "    The initial step size of every coordinate.\n"
             "budget : int, default 10000\n"
             "    The maximum number of evaluations: a generation runs only when its lambda "
             "evaluations fit.\n"
             "target : float, default 1e-8\n"
             "    Stop when f_min is at most target.\n"
             "modules : Modules, default Modules()\n"
             "    The sampler and the bound correction (RESAMPLE resamples up to 5 d times).")
        .def(
            "__call__",
            [](MuCommaLambdaES &es, FunctionType objective) { es(objective); },
            "Run generations while the next one fits the budget (e + lambda <= budget) and f_min "
            "is above target.\n\n"
            "The argument is the objective function, called with a (d,) array.")
        .def(
            "step",
            [](MuCommaLambdaES &es, FunctionType objective) { es.step(objective); },
            "One generation: lambda evaluations, selection and recombination.\n\n"
            "The argument is the objective function, called with a (d,) array.")
        .def("sample",
             &MuCommaLambdaES::sample,
             "A point m + si * z for the (d,) step sizes si (the argument), bound corrected; not "
             "evaluated.")
        .def_rw("d", &MuCommaLambdaES::d, "The dimension.")
        .def_rw("lamb", &MuCommaLambdaES::lambda, "The number of offspring, 5 d.")
        .def_rw("mu", &MuCommaLambdaES::mu, "The number of parents, lambda // 4.")
        .def_rw("sigma", &MuCommaLambdaES::sigma, "(d,) array: the step sizes of the mean.")
        .def_rw("m", &MuCommaLambdaES::m, "(d,) array: the mean.")
        .def_rw("X",
                &MuCommaLambdaES::X,
                "(d, lambda) array: the offspring of the last generation, sorted by f (not set "
                "before the first generation).")
        .def_rw("S",
                &MuCommaLambdaES::S,
                "(d, lambda) array: the step sizes of the offspring, in the order of X (not set "
                "before the first generation).")
        .def_rw("f",
                &MuCommaLambdaES::f,
                "(lambda,) array: the objective values of the offspring, sorted.")
        .def_rw("tau",
                &MuCommaLambdaES::tau,
                "The learning rate of the common step-size factor, 1 / sqrt(d).")
        .def_rw("tau_i",
                &MuCommaLambdaES::tau_i,
                "The learning rate of the coordinate-wise step-size factors, 1 / d^0.25.")
        .def_rw("mu_inv", &MuCommaLambdaES::mu_inv, "1 / mu: the recombination weight.")
        .def_rw("f_min", &MuCommaLambdaES::f_min, "The best objective value found (+inf at first).")
        .def_rw("x_min",
                &MuCommaLambdaES::x_min,
                "(d,) array: the best point found (NaN before the first generation). With a bound "
                "correction only a point in the box [-5, 5]^d (#168).")
        .def_rw("t", &MuCommaLambdaES::t, "The number of generations.")
        .def_rw("e", &MuCommaLambdaES::e, "The number of evaluations.")
        .def_rw("budget", &MuCommaLambdaES::budget, "The maximum number of evaluations.")
        .def_rw("target", &MuCommaLambdaES::target, "Stop when f_min is at most target.")
        .def_rw("sampler",
                &MuCommaLambdaES::sampler,
                "The sampler of z (sampling.Sampler), built from the modules.")
        .def_rw("sigma_sampler",
                &MuCommaLambdaES::sigma_sampler,
                "The standard normal sampler of the coordinate-wise step-size factors.")
        .def_rw("rejection_sampling",
                &MuCommaLambdaES::rejection_sampling,
                "Whether points outside the bounds are resampled (bound_correction RESAMPLE).")
        .def_rw("corrector",
                &MuCommaLambdaES::corrector,
                "The bound correction (bounds.BoundCorrection), by modules.bound_correction.");
}
} // namespace modcma_python
