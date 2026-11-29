#include "mutation.hpp"

#include "bounds.hpp"
#include "matrix_adaptation.hpp"
#include "parameters.hpp"

namespace mutation
{
Float ThresholdConvergence::threshold(const Float expected_length,
                                      const size_t budget,
                                      const size_t evaluations) const
{
    // evaluations can exceed the budget when the budget is lowered during a run (since #204 a run
    // stops at its budget otherwise): the remaining share is then 0 (size_t would wrap around)
    const Float remaining =
        evaluations < budget
            ? static_cast<Float>(budget - evaluations) / static_cast<Float>(budget)
            : Float(0.0);
    return init_threshold * expected_length * std::pow(remaining, decay_factor);
}

void ThresholdConvergence::apply(Eigen::Ref<Vector> z, Eigen::Ref<Vector> y, const Float t) const
{
    // A length of z: relative to the search distribution (sigma and C), so it does not depend on
    // the box. Piad-Morffis et al. (2015) and the framework paper put the threshold on x - m, as a
    // fraction of the box diameter; with those defaults a run cannot converge before the budget
    // is nearly used up (BBOB: 8 of 350 runs reached 1e-8, 255 with the threshold on z; #78)
    const Float length = z.norm();
    if (length > 0 && length < t)
    {
        const Float factor = (t + (t - length)) / length;
        z *= factor;
        y *= factor;
    }
}

/**
 * The least number of evaluated individuals after which sequential selection can stop a
 * population: floor(mu * seq_cutoff_factor), at least 1. The framework paper (de Nobel et al.,
 * main.tex:297) ends a generation "as soon at least mu solutions have been evaluated and an
 * improvement over the previous generation has been observed". Brockhoff et al. (2010, Mirrored
 * Sampling and Sequential Selection for Evolution Strategies, PPSN XI, Sec. 2 and Fig. 1) conclude
 * the iteration of the (1, lambda)-ES "immediately if one offspring is better than its parent",
 * which can be the first one; they keep mu = 1 with sequential selection. It was one more,
 * i >= mu (0-based), from 1.x on (#197).
 */
static size_t least_evaluated(const size_t mu, const Float seq_cutoff_factor)
{
    return std::max<size_t>(1, static_cast<size_t>(static_cast<Float>(mu) * seq_cutoff_factor));
}

bool SequentialSelection::break_conditions(const size_t i,
                                           const Float f,
                                           Float fopt,
                                           const parameters::Mirror &m,
                                           const size_t mu)
{
    // With pairwise mirroring only stop after a complete pair (i odd: individuals 0..i are pairs):
    // the count is rounded up to even, mu or mu + 1. The factor was at least 2 with PAIRWISE, so a
    // population had at least 2 mu + 2 individuals, and with the default mu = lambda / 2 none
    // stopped early (#197)
    return (f < fopt) and (i + 1 >= least_evaluated(mu, seq_cutoff_factor)) and
           (m != parameters::Mirror::PAIRWISE or i % 2 == 1);
}

size_t SequentialSelection::first_stop(const size_t i,
                                       const parameters::Mirror &m,
                                       const size_t mu) const
{
    const size_t first = std::max(i, least_evaluated(mu, seq_cutoff_factor) - 1);
    return (m == parameters::Mirror::PAIRWISE && first % 2 == 0) ? first + 1 : first;
}

void SigmaSampler::apply_integer_bounds(parameters::Parameters &p)
{
    apply_integer_bounds(p, p.pop.S, 0, static_cast<Eigen::Index>(p.pop.n));
}

void SigmaSampler::apply_integer_bounds(const parameters::Parameters &p,
                                        Eigen::Ref<Matrix> S,
                                        const Eigen::Index begin,
                                        const Eigen::Index n)
{
    // .array() is a view; binding the Vector to const Array & made a temporary copy
    const auto Cdiag = p.adaptation->coordinate_wise_variances.array();
    for (const auto &iidx : p.settings.integer_variables)
    {
        const Float Cii = std::max(Cdiag[iidx], Float(1e-16));
        const Float lb_sigma = p.weights.int_lb_sigma / std::sqrt(Cii);

        for (Eigen::Index i = begin; i < begin + n; i++)
            S(iidx, i) = std::max(S(iidx, i), lb_sigma);
    }
}

void SigmaSampler::sample(const Float sigma, parameters::Parameters &p)
{
    // One step size per individual, the same in every coordinate (#71, F1; it was drawn per
    // coordinate, so m + S o y was not along y and SA's signal was averaged over d draws)
    Vector n(1);
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(p.pop.n); i++)
    {
        sampler.sample(n);
        p.pop.S.col(i).setConstant(sigma * std::exp(p.weights.beta * n(0)));
    }
    apply_integer_bounds(p);
}

void NoSigmaSampler::sample(const Float sigma, parameters::Parameters &p)
{
    p.pop.S.setConstant(sigma);
    apply_integer_bounds(p);
}

void Strategy::begin_population(const size_t n_offspring, parameters::Parameters &p)
{
    p.pop.reserve(n_offspring);
    p.pop.n = n_offspring;
    p.pop.n_ranked = std::numeric_limits<size_t>::max();
    p.pop.n_pool = 0;
    // A new generation: a new block of orthogonal samples, no pair sampled ahead (#75, #76)
    p.sampler->begin_generation();
    partner_sampled = false;
    ss->sample(sigma, p);
    generation_threshold =
        tc->threshold(p.sampler->expected_length(), p.settings.budget, p.stats.evaluations);
    p.bounds->n_out_of_bounds = 0;
    p.repelling->prepare_sampling(p);
    on_population_begin(p);
}

Eigen::Index Strategy::sample_batch_from(const Eigen::Index i, parameters::Parameters &p)
{
    const auto n = static_cast<Eigen::Index>(p.pop.n);
    const auto stop = first_stop(static_cast<size_t>(i), p);
    const Eigen::Index last =
        stop >= static_cast<size_t>(n) ? n - 1 : static_cast<Eigen::Index>(stop);
    const Eigen::Index k = last - i + 1;
    sample_batch(i, k, p);
    return k;
}

void Strategy::tell_batch(const Eigen::Index i,
                          Eigen::Ref<const Vector> f,
                          Eigen::Ref<const Matrix> X,
                          const bool given,
                          parameters::Parameters &p)
{
    for (Eigen::Index j = 0; j < f.size(); ++j)
    {
        // tell(f, X): a point that differs from the asked one replaces it
        if (given && X.col(j) != p.pop.X_transformed.col(i + j))
            p.inject(i + j, X.col(j));
        if (evaluated(i + j, f(j), p))
        {
            end_population(p);
            return;
        }
    }
}

void Strategy::sample_batch(const Eigen::Index begin,
                            const Eigen::Index k,
                            parameters::Parameters &p)
{
    // Mirrored sampling (Brockhoff et al. 2010): individuals 2i and 2i + 1 of a generation are a
    // pair, z and -z; an odd last individual is unpaired. A pair is sampled, and rejected (bound
    // correction RESAMPLE, repelling), as one (#75, F10). The partner of the last individual of
    // a batch (sequential selection) is sampled with it, and queued with the next batch.
    const bool mirrored = p.settings.modules.mirrored != parameters::Mirror::NONE;
    const auto n = static_cast<Eigen::Index>(p.pop.n);
    const Eigen::Index first = partner_sampled ? begin + 1 : begin;
    Eigen::Index end = begin + k;
    partner_sampled = mirrored && end % 2 == 1 && end < n;
    if (partner_sampled)
        ++end;
    if (first >= end)
        return;

    // Every step writes into the columns of the population: no allocation per sample
    for (Eigen::Index i = first; i < end; ++i)
    {
        p.pop.t(i) = p.stats.t;
        if (sample_special(i, p))
            continue;
        if (mirrored && i % 2 == 1)
            p.pop.Z.col(i) = -p.pop.Z.col(i - 1);
        else
            p.sampler->sample(p.pop.Z.col(i));
    }
    p.adaptation->compute_y_batch(p.pop.Z.middleCols(first, end - first),
                                  p.pop.Y.middleCols(first, end - first));

    for (Eigen::Index i = first; i < end;)
    {
        const Eigen::Index size = (mirrored && i + 1 < n) || special_pair(i) ? 2 : 1;
        for (Eigen::Index j = i; j < i + size; ++j)
        {
            tc->apply(p.pop.Z.col(j), p.pop.Y.col(j), generation_threshold);
            finish_sample(j, p);
        }
        size_t n_rejections = 0;
        while (rejected(i, size, n_rejections, p))
        {
            if (!sample_special(i, p))
                p.sampler->sample(p.pop.Z.col(i));
            if (size == 2 && !sample_special(i + 1, p))
                p.pop.Z.col(i + 1) = -p.pop.Z.col(i);
            for (Eigen::Index j = i; j < i + size; ++j)
            {
                p.adaptation->compute_y_into(p.pop.Z.col(j), p.pop.Y.col(j));
                tc->apply(p.pop.Z.col(j), p.pop.Y.col(j), generation_threshold);
                finish_sample(j, p);
            }
        }
        for (Eigen::Index j = i; j < i + size; ++j)
            p.coordinate_mapping->transform_into(
                p.pop.X.col(j), p.pop.X_transformed.col(j), p.settings.lb, p.settings.ub);
        i += size;
    }
}

void Strategy::finish_sample(const Eigen::Index i, parameters::Parameters &p)
{
    p.pop.X.col(i).array() =
        p.pop.Y.col(i).array() * p.pop.S.col(i).array() + p.adaptation->m.array();
    p.bounds->correct(i, p);
}

bool Strategy::rejected(const Eigen::Index i,
                        const Eigen::Index size,
                        size_t &n_rejections,
                        parameters::Parameters &p)
{
    const auto out_of_bounds = [&p, i, size]() {
        for (Eigen::Index j = i; j < i + size; ++j)
            if (bounds::any_out_of_bounds(p.pop.X.col(j), p.settings.lb, p.settings.ub))
                return true;
        return false;
    };
    if (p.settings.modules.bound_correction == parameters::CorrectionMethod::RESAMPLE &&
        n_rejections++ < 5 * p.settings.dim && out_of_bounds())
        return true;
    for (Eigen::Index j = i; j < i + size; ++j)
        if (p.repelling->is_rejected(p.pop.X.col(j), p))
            return true;
    return false;
}

size_t Strategy::first_stop(const size_t i, const parameters::Parameters &p) const
{
    // Not within a pair of the step-size adaptation (TPA_INPLACE's test points, individuals 0 and
    // 1): with mu = 1 sequential selection could stop after individual 0 (#197)
    const size_t stop = sq->first_stop(i, p.settings.modules.mirrored, p.mu);
    return stop < p.pop.n && special_pair(static_cast<Eigen::Index>(stop)) ? stop + 1 : stop;
}

bool Strategy::evaluated(const Eigen::Index i, const Float f, parameters::Parameters &p)
{
    p.pop.f(i) = f;
    // Sequential selection stops at the first point better than the best of the previous
    // generation (old_pop is sorted); in the first generation of a run there is none (-inf)
    const Float reference = p.old_pop.n_finite() != 0 ? p.old_pop.f(0)
                                                        : -std::numeric_limits<Float>::infinity();
    // Never between the two points of a pair of the step-size adaptation (TPA_INPLACE's test
    // points): its update needs both (first_stop)
    if (!special_pair(i) &&
        sq->break_conditions(i, p.pop.f(i), reference, p.settings.modules.mirrored, p.mu))
    {
        // Sequential selection: the population is individuals 0..i. The columns after i keep
        // their (stale) contents but are no longer part of it; the weights of the updates are
        // renormalised for n < lambda (Weights::for_population).
        p.pop.n = static_cast<size_t>(i) + 1;
        return true;
    }
    return static_cast<size_t>(i) + 1 >= p.pop.n;
}

void Strategy::end_population(parameters::Parameters &p)
{
    p.repelling->adapt_radii_after_sampling(p);
    on_population_complete(p);
}

void CSA::adapt(const parameters::Weights &w,
                std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                Population &pop,
                const Population &old_pop,
                const parameters::Stats &stats)

{
    Float l = (w.cs / w.damps) * ((adaptation->ps.norm() / w.expected_length_z) - 1);
    // Clamping as seen in pycma
    l = std::min(Float{1.0}, std::max(l, Float{-1.0}));
    sigma *= std::exp(l);
}

//! The largest a in [0, 1] for which m + a step and m - a step both lie in [lb, ub]: 0 when m is
//! outside the box; an infinite bound does not limit it
static Float
symmetric_fraction(const Vector &m, const Vector &step, const Vector &lb, const Vector &ub)
{
    Float a = 1.0;
    for (Eigen::Index j = 0; j < m.size(); ++j)
    {
        const Float length = std::abs(step(j));
        if (length > 0)
            a = std::min(a, std::max(Float(0.0), std::min(ub(j) - m(j), m(j) - lb(j))) / length);
    }
    return a;
}

/**
 * With elitism: whether the (mu + lambda) selection of the previous generation kept every parent,
 * so that none of the mu points it selected is an offspring (#179). Read in the next generation,
 * before its selection, from that selection (old_pop, sorted) and the generation in which each of
 * its points was sampled (Population::t): the offspring of the previous generation were sampled in
 * generation stats.t - 1, the parents before it. False without elitism and in the first generation
 * of a run.
 *
 * Such a generation counts as a failure for both forms of TPA: TPA takes r = -a_tpa + b_tpa (its
 * decrease, Hansen 2008, Eq. (10)), TPA_INPLACE z = -1, the largest decrease each makes in one
 * generation. The selection preferred the parents,
 * whose mean is the current one, to the step of every offspring, and the mean did not move (up to
 * rounding). A test along the mean shift then has nothing to test: TPA's two points both lay at m
 * up to the last bits, and their comparison by rounding made sigma grow until it diverged (to
 * 1e205..1e307; TPA with elitism solved none of 20 ellipsoids at d = 5, 10 or 20); TPA_INPLACE's
 * pair lay along the rounding noise of m. So TPA does not evaluate its two points in the next
 * generation, and TPA_INPLACE samples ordinary offspring instead of its pair. The test of the
 * mean shift of generation t is made in generation t + 1, and so is the failure.
 *
 * No TPA source covers this. Hansen (2008, arXiv:0805.0231, Eqs. (1), (2)) and Hansen, Atamna &
 * Auger (2014, Algorithm 3, "The (mu/mu, lambda)-ES with TPA") define TPA for comma selection,
 * where the mean always moves; pycma's CMA_elitist prepends only the best solution so far
 * (evolution_strategy.py:3035-3047), so its mean moves too. The rule follows the success rules of
 * elitist ESs instead, Rechenberg's (1973) 1/5th rule and the success rule of the (1+1)-CMA-ES
 * (Igel, Suttorp & Hansen 2006), where a generation in which no offspring replaces the parent is a
 * failure, and failures make sigma shrink.
 */
static bool kept_every_parent(const parameters::Parameters &p)
{
    if (!p.settings.modules.elitist || p.stats.t_run == 0)
        return false;
    const auto k = static_cast<Eigen::Index>(std::min(p.mu, p.old_pop.n));
    const auto previous = static_cast<Float>(p.stats.t - 1);
    for (Eigen::Index i = 0; i < k; ++i)
        if (!(p.old_pop.t(i) < previous))
            return false;
    return k > 0;
}

size_t TPA::n_extra_points_due(const parameters::Parameters &p) const
{
    return kept_every_parent(p) ? 0 : n_extra_points();
}

void TPA::on_population_begin(parameters::Parameters &p)
{
    // The points are not evaluated (n_extra_points_due), and r is a failure (#179): the decrease of
    // Hansen (2008, Eq. (10)), with b_tpa (#205)
    if (kept_every_parent(p))
        rank_tpa = -a_tpa + b_tpa;
}

void TPA::extra_points(Eigen::Ref<Matrix> out, const parameters::Parameters &p) const
{
    // With a bound correction the two points stay in the box (#98: they were only rounded, so TPA
    // evaluated points outside the box and could report one as the best). Both move toward m by
    // the same factor until both are in the box: the test steps stay symmetric about m, as Hansen
    // (2008, Sec. 2.2) chooses them. pycma passes them through its boundary handler like every
    // solution of ask() (evolution_strategy.py, ask: gp.pheno with
    // into_bounds=boundary_handler.repair), which moves each point on its own; so did the method
    // of the samples here, and TPA then compared two points at different distances from m (BBOB,
    // box +-4: TOROIDAL, UNIFORM_RESAMPLE, COTN and RESAMPLE lost 5 to 16 of 350 runs; with the
    // shrink they solve as many as with the points outside the box). The method (correct_point)
    // only moves the points when m itself is outside. Then the integer variables are rounded.
    // The test steps are half the last mean step, alpha sigma <y> with alpha = 0.5 and the step
    // size that sampled the generation (Hansen, CMA-ES with Two-Point Step-Size Adaptation,
    // arXiv:0805.0231, 2008, Eqs. (8), (9), (13); Sec. 2.2: a step of the full length "extends the
    // step further" and biases sigma low). They were sigma_new dm, about one mean step (#167)
    const Vector &lb = p.settings.lb, &ub = p.settings.ub;
    const Float sigma = p.mutation->sigma;
    Vector step = (0.5 * sigma_old) * p.adaptation->dm;
    if (p.settings.modules.bound_correction != parameters::CorrectionMethod::NONE)
        step *= symmetric_fraction(p.adaptation->m, step, lb, ub);
    for (const Eigen::Index k : {Eigen::Index{0}, Eigen::Index{1}})
    {
        const Vector x = k == 0 ? Vector(p.adaptation->m + step) : Vector(p.adaptation->m - step);
        out.col(k) =
            p.coordinate_mapping->transform(p.bounds->correct_point(x, sigma, p.settings), lb, ub);
    }
}

void TPA::tell_extra_points(Eigen::Ref<const Vector> f,
                            Eigen::Ref<const Matrix> X,
                            parameters::Parameters &p)
{
    const Float f_pos = f(0), f_neg = f(1);
    p.stats.update_best(X.col(0), f_pos, p.settings.in_domain(X.col(0)));
    p.stats.update_best(X.col(1), f_neg, p.settings.in_domain(X.col(1)));
    // A tie (as after a restart, when dm = 0 and both points are the mean) is no signal: 0, as the
    // sign of the rank difference in pycma's TPA; it counted as a success (sigma grew by 16 %).
    // NaN is worse than every number (utils::better, #208): with <, a NaN point made a tie.
    // b_tpa goes to the decrease: alpha_act = -alpha' + beta when f- is better than f+, alpha'
    // otherwise (Hansen 2008, arXiv:0805.0231, Eq. (10); beta = 0 by default, Eq. (13)). It was
    // added to the increase (#205)
    this->rank_tpa = utils::better(f_neg, f_pos)
                         ? -a_tpa + b_tpa
                         : (utils::better(f_pos, f_neg) ? a_tpa : Float(0.0));
}

void TPA::adapt(const parameters::Weights &w,
                std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                Population &pop,
                const Population &old_pop,
                const parameters::Stats &stats)
{
    sigma_old = sigma;
    s = ((1.0 - w.cs) * s) + (w.cs * this->rank_tpa);
    sigma *= std::exp(s);
}

void TPAInPlace::on_population_begin(parameters::Parameters &p)
{
    // The test points: in every generation of a run but the first (no mean shift yet), when the
    // population has two individuals (lambda can be 1 when a restart caps it at the budget). Not
    // after a generation whose elitist selection kept every parent: the mean did not move, and the
    // generation samples ordinary offspring (#179, kept_every_parent)
    test_points = p.stats.t_run > 0 && p.pop.n >= 2 && !kept_every_parent(p);
    if (!test_points)
        return;
    // The direction of the last mean shift in z: y = A z then lies along dm, x - m along m - m_old
    // (as pycma's injected direction, whose Mahalanobis length it rescales,
    // evolution_strategy.py:2251-2254, 2322-2333). A zero shift gives z = 0: both points are the
    // mean, a tie (pycma warns and does the same)
    direction.resize(p.adaptation->dm.size());
    p.adaptation->invert_y_into(p.adaptation->dm, direction);
    const Float length = direction.norm();
    if (length > 0 && std::isfinite(length))
        direction /= length;
    else
        direction.setZero();
}

bool TPAInPlace::sample_special(const Eigen::Index i, parameters::Parameters &p)
{
    if (!test_points || i > 1)
        return false;
    if (i == 1)
    {
        // The mirror of the first, with its step size (sampled step sizes differ per individual)
        p.pop.Z.col(1) = -p.pop.Z.col(0);
        p.pop.S.col(1) = p.pop.S.col(0);
        return true;
    }
    // ||N(0, I)|| times the direction (Hansen et al. 2014, Eq. (6)): an ordinary sample of the
    // sampler gives the length, so the test point is as long as a sample
    p.sampler->sample(p.pop.Z.col(0));
    p.pop.Z.col(0) = p.pop.Z.col(0).norm() * direction;
    return true;
}

void TPAInPlace::on_population_complete(parameters::Parameters &p)
{
    // The normalised rank difference of individuals 0 and 1 among the n offspring, before elitism
    // adds the parents: (#{f < f_1} - #{f < f_0}) / (n - 1), in [-1, 1] (pycma,
    // sigma_adaptation.py:829-830; Hansen et al. 2014, Algorithm 3, line 16, with lambda = n).
    // pycma also updates in the first generation of a run, from two ordinary samples
    const auto n = static_cast<Eigen::Index>(p.pop.n);
    pending = n >= 2;
    if (!pending)
        return;
    // After a generation whose elitist selection kept every parent: a failure, z = -1 (#179)
    if (kept_every_parent(p))
    {
        rank_difference = -1.0;
        return;
    }
    // NaN is worse than every number, as in the sort (utils::better, #208): with <, a NaN test
    // point counted as the best
    Float better_than_1 = 0.0, better_than_0 = 0.0;
    for (Eigen::Index i = 0; i < n; ++i)
    {
        better_than_1 += utils::better(p.pop.f(i), p.pop.f(1)) ? 1.0 : 0.0;
        better_than_0 += utils::better(p.pop.f(i), p.pop.f(0)) ? 1.0 : 0.0;
    }
    rank_difference = (better_than_1 - better_than_0) / static_cast<Float>(n - 1);
}

void TPAInPlace::adapt(const parameters::Weights &w,
                       std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                       Population &pop,
                       const Population &old_pop,
                       const parameters::Stats &stats)
{
    if (!pending)
        return;
    pending = false;
    // s <- (1 - c) s + c sign(z) |z|^0.5 with c = 0.3, sigma <- sigma exp(s / damp) (pycma 4.6.0,
    // CMAAdaptSigmaTPA.update2, sigma_adaptation.py:789-847: z_exponent 0.5, tpa_dampdown_fac and
    // TPA_dampfac 1; Hansen et al. 2014 use z itself and d_sigma = sqrt(d))
    const Float z = rank_difference;
    const Float sign = z > 0 ? 1.0 : (z < 0 ? -1.0 : 0.0);
    s = (1.0 - w.cs) * s + w.cs * sign * std::sqrt(std::abs(z));
    sigma *= std::exp(s / w.damps);
}

void MSR::adapt(const parameters::Weights &w,
                std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                Population &pop,
                const Population &old_pop,
                const parameters::Stats &stats)
{
    const auto n = std::min(pop.n_finite(), old_pop.n_finite());
    if (n != 0)
    {
        // Ait ElHara, Auger & Hansen (2013): K, the number of offspring better than the j-th best
        // of the previous generation, with j = 0.3 lambda. As pycma
        // (CMAAdaptSigmaMedianImprovement), j is a fractional 0-based index into the sorted values
        // of the previous generation, and K is interpolated between its two neighbours.
        // The individuals of this generation: fewer than lambda after a sequential selection stop.
        // With pairwise selection the ranked ones, the winners of the mirrored pairs: Auger et al.
        // (2011, Alg. 1) adapt sigma from the ranked offspring only (#75, F9)
        const size_t n_cur = pop.ranked(), n_old = old_pop.ranked();
        const Float lambda = static_cast<Float>(n_cur);
        const auto f = pop.f.head(static_cast<Eigen::Index>(n_cur)).array();
        const Float j = quantile * static_cast<Float>(n_old);
        const auto j0 = std::min<Eigen::Index>(static_cast<Eigen::Index>(j),
                                               static_cast<Eigen::Index>(n_old) - 1);
        const auto j1 = std::min<Eigen::Index>(static_cast<Eigen::Index>(std::ceil(j)),
                                               static_cast<Eigen::Index>(n_old) - 1);
        const Float frac = j - std::floor(j);
        Float k;
        if (std::isnan(old_pop.f(j1)))
        {
            // NaN is worse than every number, as in the sort (utils::better, #208). With a number
            // as reference, < and <= already count a NaN offspring as not better. A NaN reference
            // (old_pop is sorted, NaN last; j0 <= j1) has every number below it and every value
            // at most as good, where < counted none. A branch of its own, so that the expression
            // of the common case stays as it was: gcc with FMA (x86-64-v3) contracts it by the
            // shape of the code, and rewriting it changed the last bits of two golden runs
            const Float below_j0 = std::isnan(old_pop.f(j0))
                                       ? static_cast<Float>((f == f).count())
                                       : (f < old_pop.f(j0)).cast<Float>().sum();
            k = (1.0 - frac) * below_j0 + frac * lambda;
        }
        else
            k = (1.0 - frac) * (f < old_pop.f(j0)).cast<Float>().sum() +
                frac * (f <= old_pop.f(j1)).cast<Float>().sum();
        // z >= 0 iff the median offspring is better than the j-th best of the previous generation.
        // Centered at lambda / 2 as pycma; Loshchilov (2014) restates the paper with (lambda + 1) / 2,
        // which on BBOB (d = 20) solved Rosenbrock and the bent cigar in 15 of 25 runs, pycma's in
        // 22 and 25 (#83)
        const auto z = (2.0 / lambda) * (k - (lambda / 2.0));
        s = ((1.0 - w.cs) * s) + (w.cs * z);
        sigma *= std::exp(s / w.damps);
    }
}

void PSR::adapt(const parameters::Weights &w,
                std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                Population &pop,
                const Population &old_pop,
                const parameters::Stats &stats)
{
    // With pairwise selection only the ranked individuals, the winners of the mirrored pairs, as
    // MSR (#75, F9)
    const auto n = std::min({pop.n_finite(), old_pop.n_finite(), pop.ranked(), old_pop.ranked()});
    if (n != 0)
    {
        combined.conservativeResize(n + n);
        combined.head(n) = pop.f.head(n);
        combined.tail(n) = old_pop.f.head(n);

        // The ranks of the union of both populations (Loshchilov 2014, Alg. 6, line 15). The
        // paper does not say how equal values are ranked: they get the mean of their ranks
        // (mid-ranks, as in rank tests), so a tie counts for neither population. With elitism
        // the parents are in both. The order of the previous generation's ranking decided (idx
        // was reset only when its size changed, #120); index order, the current population first,
        // would count each tied parent as a success (BBOB, PSR with elitism: 7 to 24 % more
        // evaluations than mid-ranks on f1, f2 and f10)
        idx.resize(2 * n);
        ranks.resize(2 * n);
        std::iota(idx.begin(), idx.end(), 0);
        utils::sort_index_inplace(combined, idx);
        for (size_t first = 0; first < 2 * n;)
        {
            size_t last = first;
            while (last + 1 < 2 * n && combined(idx[last + 1]) == combined(idx[first]))
                ++last;
            const Float mid = 0.5 * static_cast<Float>(first + last);
            for (size_t k = first; k <= last; ++k)
                ranks[idx[k]] = mid;
            first = last + 1;
        }

        Float delta_r = 0.0;
        for (size_t i = 0; i < n; i++)
            delta_r += ranks[n + i] - ranks[i];

        const auto z = delta_r / std::pow(n, 2) - success_ratio;
        s = (1.0 - w.cs) * s + (w.cs * z);
        sigma *= std::exp(s / w.damps);
    }
}

void XNES::on_population_complete(parameters::Parameters &p)
{
    // With elitism the selected points include parents, whose z are recomputed against the mean
    // they recombined: ||z||^2 / d is 0.3 to 0.6 instead of 1, and every parent among the mu best
    // pulled sigma down by a term that grows with d. sigma settled 3 to 14 times too small, and the
    // matrix learned the wrong shape (the ellipsoid at d = 10, 20: 0 of 20 runs solved, with
    // COVARIANCE and NATURAL_GRADIENT). xNES's gradient is an estimate from the samples of the
    // current distribution, "{(z_i, x_i)} sorted with respect to f(x_i)" (Glasmachers et al. 2010,
    // Algorithm 1), and xNES SA "is based solely on the immediate offspring" (Krause, Glasmachers
    // & Igel 2017, Sec. 4.2): so the statistic is taken from the offspring alone, ranked among
    // themselves (the losers of pairwise selection last), with the same weights (#172). Without
    // elitism the offspring are the selected points: adapt() reads the population.
    if (!p.settings.modules.elitist)
        return;
    const auto n = static_cast<Eigen::Index>(p.pop.n);
    const size_t n_ranked = p.selection->pairwise->rank(p.pop.f.head(n), p.pop.n, order);
    const Float d = p.adaptation->dd;
    const auto squared_norm = [&](const Eigen::Index i) {
        return p.pop.Z.col(static_cast<Eigen::Index>(order[static_cast<size_t>(i)])).squaredNorm();
    };
    if (std::dynamic_pointer_cast<matrix_adaptation::NaturalGradientAdaptation>(p.adaptation))
    {
        // sigma_g = trace(G) / d with G = sum_i w_i (z_i z_i^T - I), with the weights of the
        // natural gradient (NaturalGradientAdaptation::compute_gradients)
        if (p.settings.modules.active)
            p.weights.for_population_into(p.pop.n, weights, n_ranked);
        else
            weights = p.weights.positive;
        const Eigen::Index k = std::min<Eigen::Index>(weights.size(), n);
        Float sum = 0.0;
        for (Eigen::Index i = 0; i < k; ++i)
            sum += weights(i) * squared_norm(i);
        offspring_statistic = (sum - weights.head(k).sum() * d) / d;
        return;
    }
    const Eigen::Index k = std::min<Eigen::Index>(p.weights.positive.size(), n);
    Float sum = 0.0;
    for (Eigen::Index i = 0; i < k; ++i)
        sum += p.weights.positive(i) * (squared_norm(i) - d);
    offspring_statistic = sum;
}

void XNES::adapt(const parameters::Weights &w,
                 std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                 Population &pop,
                 const Population &old_pop,
                 const parameters::Stats &stats)
{
    const auto natural_gradient =
        std::dynamic_pointer_cast<matrix_adaptation::NaturalGradientAdaptation>(adaptation);
    if (offspring_statistic)
    {
        // With elitism: the statistic of the offspring (on_population_complete, #172)
        const Float statistic = *offspring_statistic;
        offspring_statistic.reset();
        sigma *= natural_gradient ? std::exp(w.cs / 2.0 * statistic)
                                  : std::exp((w.cs / std::sqrt(adaptation->dd)) * statistic);
        return;
    }
    if (natural_gradient)
    {
        sigma *= std::exp(w.cs / 2.0 * natural_gradient->sigma_g);
        return;
    }

    // xNES SA (Krause, Glasmachers & Igel 2017, Sec. 4.2): sigma *= exp(cs / sqrt(d) sum_i w_i
    // (||z_i||^2 - d)) with the convex weights of CMA-ES (their Sec. 2: w_i >= 0, sum 1, nonzero
    // for the mu best), `positive`. The weights clipped at 0 were used: the same, except with
    // UTILITY, whose positive utilities sum to less than 1 (#72)
    const auto k = std::min<Eigen::Index>(w.positive.size(), static_cast<Eigen::Index>(pop.n));
    const Float z =
        ((pop.Z.leftCols(k)).colwise().squaredNorm().array() - adaptation->dd).matrix() *
        w.positive.head(k);
    sigma *= std::exp((w.cs / std::sqrt(adaptation->dd)) * z);
}

void MXNES::adapt(const parameters::Weights &w,
                  std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                  Population &pop,
                  const Population &old_pop,
                  const parameters::Stats &stats)
{
    const Float delta = (w.mueff_mean * adaptation->dz.squaredNorm() - adaptation->dd);

    sigma *= std::exp((w.cs / adaptation->dd) * delta);
}

void LPXNES::adapt(const parameters::Weights &w,
                   std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
                   Population &pop,
                   const Population &old_pop,
                   const parameters::Stats &stats)
{
    // prior-xNES SA (Krause et al. 2017, Sec. 4.4): sigma = sigma^(1 - cs) exp(cs sum_i w_i ln
    // sigma_i), here sigma *= exp(cs sum_i w_i ln(sigma_i / sigma)), with the convex weights of
    // the mu best (`positive`, as XNES); the step sizes of an individual are averaged in log
    const auto k = std::min<Eigen::Index>(w.positive.size(), static_cast<Eigen::Index>(pop.n));
    const auto logS = (pop.S.leftCols(k).array() / sigma).log();
    const Vector per_sample = logS.colwise().mean().transpose();
    const Float rel_log = per_sample.dot(w.positive.head(k));
    sigma *= std::exp(w.cs * rel_log);
}

void SR::adapt(const parameters::Weights &w,
               std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
               Population &pop,
               const Population &old_pop,
               const parameters::Stats &stats)
{
    sigma *= std::exp((1 / w.damps) *
                      ((stats.success_ratio - tgt_success_ratio) / (1.0 - tgt_success_ratio)));
}

void SA::on_population_complete(parameters::Parameters &p)
{
    mean_sigma = std::exp(p.pop.S.leftCols(p.pop.n).array().log().mean());
}

void SA::adapt(const parameters::Weights &w,
               std::shared_ptr<matrix_adaptation::Adaptation> adaptation,
               Population &pop,
               const Population &old_pop,
               const parameters::Stats &stats)
{
    const Eigen::Index mu = w.positive.size();

    if (mu <= 0 || mu > static_cast<Eigen::Index>(pop.n))
    {
        throw std::invalid_argument("SA::adapt: mu must be in [1, pop.n]");
    }

    if (pop.S.rows() == 0)
    {
        throw std::invalid_argument("SA::adapt: population sigma matrix has no dimensions");
    }

    const auto selected_sigma = pop.S.leftCols(mu);

    // One geometric-mean log-sigma per selected offspring.
    const Vector log_sigma_per_offspring =
        selected_sigma.array().log().colwise().mean().transpose();

    const Float weighted_log_sigma = w.positive.dot(log_sigma_per_offspring);

    const Float selected_mean_sigma = std::exp(weighted_log_sigma);

    if (!std::isfinite(selected_mean_sigma) || !std::isfinite(mean_sigma) || mean_sigma <= 0.0)
    {
        throw std::runtime_error("SA::adapt produced an invalid sigma update");
    }

    // Preserve the original intent of a normalized relative update.
    sigma *= selected_mean_sigma / mean_sigma;
}

std::shared_ptr<Strategy> get(const parameters::Modules &m,
                              const Float d,
                              const Float sigma,
                              const std::shared_ptr<rng::Generator> &generator)
{
    using namespace parameters;

    auto tc = m.threshold_convergence ? std::make_shared<ThresholdConvergence>()
                                      : std::make_shared<NoThresholdConvergence>();

    auto sq = m.sequential_selection ? std::make_shared<SequentialSelection>(m.mirrored)
                                     : std::make_shared<NoSequentialSelection>(m.mirrored);

    auto ss =
        (m.sample_sigma or m.ssa == StepSizeAdaptation::LPXNES or m.ssa == StepSizeAdaptation::SA)
            ? std::make_shared<SigmaSampler>(d, generator)
            : std::make_shared<NoSigmaSampler>(d, generator);

    switch (m.ssa)
    {
    case StepSizeAdaptation::TPA:
        return std::make_shared<TPA>(tc, sq, ss, sigma);
    case StepSizeAdaptation::MSR:
        return std::make_shared<MSR>(tc, sq, ss, sigma);
    case StepSizeAdaptation::XNES:
        return std::make_shared<XNES>(tc, sq, ss, sigma);
    case StepSizeAdaptation::MXNES:
        return std::make_shared<MXNES>(tc, sq, ss, sigma);
    case StepSizeAdaptation::LPXNES:
        return std::make_shared<LPXNES>(tc, sq, ss, sigma);
    case StepSizeAdaptation::PSR:
        return std::make_shared<PSR>(tc, sq, ss, sigma);
    case StepSizeAdaptation::SR:
        return std::make_shared<SR>(tc, sq, ss, sigma);
    case StepSizeAdaptation::SA:
        return std::make_shared<SA>(tc, sq, ss, sigma);
    case StepSizeAdaptation::TPA_INPLACE:
        return std::make_shared<TPAInPlace>(tc, sq, ss, sigma);
    default:
    case StepSizeAdaptation::CSA:
        return std::make_shared<CSA>(tc, sq, ss, sigma);
    }
}
} // namespace mutation
