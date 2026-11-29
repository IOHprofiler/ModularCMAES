#pragma once

#include "bounds.hpp"
#include "sampling.hpp"
#include "settings.hpp"
#include "stats.hpp"

namespace es
{
/**
 * The sampler of the baselines: sampling::get, and with Modules::mirrored (MIRRORED or PAIRWISE)
 * every second sample the negation of the one before (sampling::Mirrored), as before #162 (#202).
 * sampling::get no longer mirrors: ModularCMAES forms its pairs per generation
 * (mutation::Strategy, #75). The baselines draw one sample at a time, so a pair can span two
 * generations (two steps of the (1+1)-ES, around their own parents), and they select no pairs.
 * With orthogonal sampling the blocks hold the first sample of each pair
 * (Orthogonal::get_n_samples).
 */
inline std::shared_ptr<sampling::Sampler> get_sampler(const size_t d,
                                                      const parameters::Modules &modules,
                                                      const size_t lambda)
{
    auto sampler = sampling::get(d, modules, lambda);
    if (modules.mirrored != parameters::Mirror::NONE)
        sampler = std::make_shared<sampling::Mirrored>(sampler);
    return sampler;
}

struct OnePlusOneES
{
    OnePlusOneES(const size_t d,
                 const Vector &x0,
                 const Float f0,
                 const Float sigma0,
                 const size_t budget,
                 const Float target,
                 const parameters::Modules &modules) :
        d(d),
        sigma(sigma0),
        decay(1.0 / std::sqrt(static_cast<Float>(d) + 1)),
        x(x0),
        f(f0),
        t(1),
        budget(budget),
        target(target),
        rejection_sampling(modules.bound_correction == parameters::CorrectionMethod::RESAMPLE),
        sampler(get_sampler(d, modules, 1)),
        corrector(bounds::get(modules.bound_correction, d)),
        settings{d}
    {
        settings.modules = modules;
        settings.x0 = x0;
        settings.budget = budget;
        settings.target = target;
        settings.lb = Vector::Ones(d) * -5.0;
        settings.ub = Vector::Ones(d) * 5.0;
    }

    Vector sample();
    void step(FunctionType &objective);
    void operator()(FunctionType &objective);

    size_t d;
    Float sigma;
    Float decay;
    Vector x;
    Float f;
    size_t t;
    size_t budget;
    Float target;
    bool rejection_sampling;

    std::shared_ptr<sampling::Sampler> sampler;
    std::shared_ptr<bounds::BoundCorrection> corrector;
    parameters::Settings settings;
};

struct MuCommaLambdaES
{

    MuCommaLambdaES(const size_t d,
                    const Vector &x0,
                    const Float sigma0,
                    const size_t budget,
                    const Float target,
                    const parameters::Modules &modules) :
        d(d),
        lambda(d * 5),
        mu(std::floor(lambda / 4)),
        tau(1.0 / std::sqrt(static_cast<Float>(d))),
        tau_i(1.0 / pow(static_cast<Float>(d), .25)),
        mu_inv(1.0 / mu),
        m(x0),
        sigma(sigma0 * Vector::Ones(d)),
        f(Vector::Constant(lambda, std::numeric_limits<Float>::infinity())),
        // Zero until the first step: no uninitialized memory (as the buffers of #183)
        X(Matrix::Zero(d, lambda)),
        S(Matrix::Zero(d, lambda)),
        f_min(std::numeric_limits<Float>::infinity()),
        x_min(Vector::Constant(d, std::numeric_limits<Float>::signaling_NaN())),
        t(0),
        e(0),
        budget(budget),
        target(target),
        sampler(get_sampler(d, modules, lambda)),
        sigma_sampler(std::make_shared<sampling::Gaussian>(d)),
        global_sigma_sampler(std::make_shared<sampling::Gaussian>(1)),
        rejection_sampling(modules.bound_correction == parameters::CorrectionMethod::RESAMPLE),
        corrector(bounds::get(modules.bound_correction, d)),
        settings(d)
    {

        settings.modules = modules;
        settings.x0 = x0;
        settings.budget = budget;
        settings.target = target;
        settings.lb = Vector::Ones(d) * -5.0;
        settings.ub = Vector::Ones(d) * 5.0;
    }

    Vector sample(const Vector si);
    void step(FunctionType &objective);
    void operator()(FunctionType &objective);

    size_t d;
    size_t lambda;
    size_t mu;
    Float tau;
    Float tau_i;
    Float mu_inv;

    Vector m;
    Vector sigma;
    Vector f;
    Matrix X;
    Matrix S;

    Float f_min;
    Vector x_min;
    size_t t;
    size_t e;
    size_t budget;
    Float target;

    std::shared_ptr<sampling::Sampler> sampler;
    std::shared_ptr<sampling::Sampler> sigma_sampler;
    //! The common factor of the step sizes of an individual (one per instance)
    std::shared_ptr<sampling::Sampler> global_sigma_sampler;

    bool rejection_sampling;
    std::shared_ptr<bounds::BoundCorrection> corrector;
    parameters::Settings settings;
};
} // namespace es