# Random numbers

Every optimizer draws all its random numbers from one generator of its own, an `std::mt19937`, and
turns its raw output into uniform and normal numbers, integers and permutations with the library's
own code. Two optimizers with the same seed therefore draw the same numbers, on every platform. This
page explains where the generators come from, which objects draw from them, and what is and is not
reproducible. What a user can rely on is on the page
[Reproducibility and threads](../guide/reproducibility.md).

## How it works

### The generators

`include/common.hpp`, namespace `rng`; `src/common.cpp`:

* **The global generator** `rng::GENERATOR`, seeded from `std::random_device` at start-up, and by
  `rng::set_seed(s)` (`modcma.set_seed`).
* **The generator of an optimizer**, `Parameters::generator`, a `std::shared_ptr<rng::Generator>`.
  The constructor of `Parameters` seeds it with `Settings.seed`, or, without a seed, takes
  `rng::fork()`: a copy of the global generator, after which the global generator moves on to
  another state. So after `set_seed(s)` the first optimizer draws what the global generator would
  have drawn, and a second one draws other numbers. `set_seed` and `fork` hold a mutex: optimizers
  can be created in several threads.
* **Objects created on their own** (a sampler in Python, the ES baselines of `modcma.es`) take
  `rng::global()`, a non-owning pointer to the global generator.

The generator of an optimizer is shared, not copied, by the objects that draw from it:

| object | draws |
|---|---|
| the base sampler (`sampling::Uniform`, `Gaussian`) | every coordinate of every sample |
| `sampling::Sobol`, `sampling::Halton` | the shuffle of the Sobol cache and the scrambling permutations of Halton, at construction |
| `sampling::FastGaussian` (`fast_sampling`) | two numbers at construction, which seed its own xoshiro256++ |
| `mutation::SigmaSampler` | one step size per individual (`sample_sigma`, LPXNES, SA) |
| `bounds::COTN`, `bounds::UniformResample` | the repaired coordinates: of samples, of TPA's points, and of the gradient point (`correct_point`, called by `inject_gradient()` between `ask()` and `tell()`) |
| the center placements (`center_placement.cpp`) | the center of a new run, through `p.generator` |
| `restart::BIPOP` | the population of a small run and its step size, through `p.generator` |

A restart creates a new step-size adaptation (`finish_restart` calls `mutation::get` with
`p.generator`), so its sampler of step sizes keeps drawing from the same generator. Saving a state
saves the generator once and keeps it shared (see [Saving and resuming runs](serialization.md)).

### The same numbers with every standard library

The C++ standard fixes the output of `std::mt19937`, but not the algorithms of
`std::uniform_real_distribution`, `std::uniform_int_distribution`, `std::normal_distribution` or
`std::shuffle`: libstdc++, libc++ and MSVC give different numbers. modcma uses none of them
(#116, #164):

| need | function |
|---|---|
| a uniform number in (0, 1), the two extreme outputs rejected | `rng::uniform` |
| a normal number (Box–Muller) | `rng::normal` (COTN); the samplers use the inverse normal CDF `ppf` (`src/ndtr_ndtri.cpp`), or Box–Muller with `constants::use_box_muller` |
| an integer in [0, n) | `rng::below` (the rejection of OpenBSD's `arc4random_uniform`), `rng::random_integer` |
| a permutation | `rng::shuffle` (Fisher–Yates with `below`) |

The default sample is therefore: d uniform numbers from mt19937, each mapped by `ppf`
(`GaussianTransformer`). `fast_sampling` replaces this with xoshiro256++ and a ziggurat
(`rng::Xoshiro256pp`, `rng::ziggurat_normal`): faster, and a different stream.

### What is reproducible

* **The same seed, the same toolchain**: the same run, bit for bit, with every driver, after a
  resumed state, in any thread. The golden fixtures check this ([The test tiers](testing.md)).
* **The same seed, another toolchain**: the same random numbers from the generator, but the
  floating-point results differ in the last bits (FMA contraction, libm, LAPACK and BLAS), and the
  runs then diverge. Hence one golden fixture per toolchain. The user guide's page on
  [reproducibility](../guide/reproducibility.md#how-far-identical-results-go) quantifies this and
  explains why a repeated eigenvalue of C makes it grow fast.
* **Not in a state**: the global generator. An object that draws from it draws, after loading, from
  the global generator of the loading process.

## How to change it

### A module that draws random numbers

1. Take the generator from the factory, as `bounds::get` and `mutation::get` do (a parameter
   `const std::shared_ptr<rng::Generator> &generator = rng::global()`), and pass `p.generator` in
   the constructor of `Parameters`, and in `finish_restart` when the module is created again there.
   Or draw from `*p.generator` in a method that gets `Parameters &p`, as the center placements do.
2. Turn the raw output into numbers with `rng::uniform`, `rng::below`, `rng::shuffle` or a sampler,
   never with a distribution of the standard library.
3. Draw when the module computes its points, in its step of `ModularCMAES::advance()`, not when
   the values arrive, and never in code that only one driver runs
   ([The generation and ask–tell](generation.md#asktell-and-run-bit-for-bit)).
4. Save the state of the draws: a shared generator with `a.generator(...)`, a distribution with
   state (`rng::normal` keeps the second number of a pair) with its `io()`.

A module that draws changes the random stream of every configuration that uses it, so it changes
results: the statistical tier and new fixtures ([The test tiers](testing.md)). A new module that is
off by default must not draw when it is off.

## When it breaks

### The same seed gives different runs

* **Same machine, same build**: something draws from the global generator instead of
  `p.generator` (an object created with the default `rng::global()`), or the optimizers were created
  without a seed after different calls to `set_seed`. `tests/test_c_rng.py` checks that interleaved
  optimizers do not share numbers and that a seed is independent of the global generator.
* **Different drivers**: a draw in code that only one driver runs; see
  [The generation and ask–tell](generation.md#a-golden-run-differs-in-one-driver-only).
* **Another platform from the first generation on**: a draw through a distribution of the standard
  library (search for `std::uniform_`, `std::normal_distribution`, `std::shuffle`). Later divergence
  is expected: see the user guide's page on reproducibility.
* **After loading a state**: an object that draws from the global generator, or a member of a
  sampler that is not saved.
