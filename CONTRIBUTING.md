# Contributing

Contributions are welcome: bug reports and questions as
[issues](https://github.com/IOHprofiler/ModularCMAES/issues), changes as pull requests.

## Development setup

A C++17 compiler and CMake ≥ 3.18 are needed.

```bash
git clone https://github.com/IOHprofiler/ModularCMAES.git
cd ModularCMAES
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .                 # builds the extension into build/{wheel_tag}
python -m unittest discover -s tests -t .  # the Python tests
```

After a change to the C++ code, run `python -m pip install --no-build-isolation -e .` again: it
recompiles only what changed. It needs the build requirements in the environment, which the first
install does not leave there: install the packages of `build-system.requires` in `pyproject.toml`
(scikit-build-core and the pinned nanobind) once, as CI does.

The C++ library, its unit tests and the benchmark harness build with CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
(cd build && ctest --output-on-failure)
./build/modcma_bench --dims 2,10,100
```

## Layout

| path | contents |
|---|---|
| `include/`, `src/` | the C++ library |
| `bindings/` | the Python bindings (nanobind), with the docstrings of the whole API |
| `modcma/` | the Python package; `modcma/c_maes/cmaescpp/*.pyi` are the generated type stubs |
| `tests/` | Python tests (`test_c_*.py`), C++ tests (`tests/cpp`), golden trajectories, the statistical comparison |
| `docs/`, `zensical.toml` | the documentation site ([Zensical](https://zensical.org)) |
| `examples/` | the examples of the documentation, run by the tests |
| `bench/`, `scripts/performance/` | benchmarks ([the benchmarks](https://modularcmaes.readthedocs.io/en/latest/performance/)) |
| `scripts/` | experiment scripts of the papers ([reproducing the paper](https://modularcmaes.readthedocs.io/en/latest/reproducibility/)) |

How the code works, how to change it and what to do when a check fails is in the
[pages for maintainers](https://modularcmaes.readthedocs.io/en/latest/maintainers/), starting with
an overview of the layers, the objects and one generation.

## What a change needs

* **Tests.** `python -m unittest discover -s tests -t .` and `ctest` pass.
* **Results.** `tests/golden.py` keeps the trajectories of 271 configurations per toolchain
  (`tests/data/golden/`). A change that is not meant to change results must leave them bit-exact
  (`python -m tests.golden check --drivers all`). A change that does change results (a bug fix, a
  new default) needs a reason in the pull request and a statistical comparison on BBOB
  (`tests/statistical.py`, which needs `pip install ioh`); the three fixtures are then regenerated.
  How to run both, and how to regenerate each fixture:
  [the test tiers](https://modularcmaes.readthedocs.io/en/latest/maintainers/testing/).
* **The saved state.** A run that is pickled and loaded continues bit for bit (#91). A new member of
  a class that changes during a run gets a line in the class's `io()` in `src/serialization.cpp` (or
  is named there as not saved, with the reason); a class that is saved by its base class's `io()`
  first needs an `io()` of its own. A new class of a module gets a type tag there and `def_pickle`
  in the bindings. A change of what is written increases `serialization::format_version`. Check with
  `python -m tests.golden check --drivers resume` and `tests/test_c_state_format.py`. The details:
  [saving and resuming runs](https://modularcmaes.readthedocs.io/en/latest/maintainers/serialization/).
* **Docstrings.** Every name bound in `bindings/*.cpp` has a docstring (numpy style). After a
  change of the bindings, regenerate the stubs with `python tools/gen_stubs.py` and commit them;
  `tests/test_c_stubs.py` checks that nothing is undocumented
  ([the bindings](https://modularcmaes.readthedocs.io/en/latest/maintainers/bindings/)).
* **Documentation.** Every Python block in `docs/` and `README.md` is run by `tests/test_c_docs.py`
  (skip one with `<!-- no-test -->` on the line before it); the examples in `examples/` too. Build
  the site with `pip install -r docs/requirements.txt && zensical serve`. The option tables of
  the guide are generated from the stubs: `python tools/gen_docs.py` after `tools/gen_stubs.py`.
* **Performance.** Changes in the hot path report before/after timings of `modcma_bench` (min of at
  least 5 repetitions).
* **Style.** C++: `.clang-format` (100 columns). Python: PEP 8, 100 columns.
* **Changelog.** User-visible changes get a line in
  [`CHANGELOG.md`](https://github.com/IOHprofiler/ModularCMAES/blob/master/CHANGELOG.md).

## Rules that hold for every change

* **The golden fixtures are never regenerated to make a test pass.**
  * A change that changes results regenerates them from its branch, after the statistical
    comparison, with the maintainer's approval.
  * Any other regeneration (a fixture for a new or changed toolchain) is made from master, without
    any change, on that toolchain.
  * The pull request gives the reason.
* **A methodological choice is the maintainer's**: a new default (a constant, a default option),
  which paper to follow, a change of what a module does. Raise it as an issue with the `decision`
  label and a recommendation.
* **Ask-tell gives the same results as `run()`**, bit for bit, for every module. A new module that
  needs evaluations of its own does them as a phase of the generation, as TPA does.
* **A new module is off by default**, and leaves the results of every existing configuration
  unchanged.
* **Signatures take mu before lambda**, in C++ and in Python.
* **The user-facing Python API stays source-compatible** (`Settings`, `ModularCMAES`, `fmin`, the
  options of `Modules`, the top-level names). A name that is renamed or removed keeps a deprecated
  alias, or raises an error that says what to use instead. The internals (the methods and helpers
  of the module objects) may change without deprecation; `tests/api_dump.py` records each change
  with the reason "internal" (`tests/test_c_api_dump.py` fails on a change it does not list). Every
  change gets a line in the changelog.

## A module that evaluates the objective

No module calls the objective, and no module queues points itself. `ModularCMAES::advance()`
(`src/c_maes.cpp`) runs the steps of a generation and is the only place that queues points;
`answer()` counts every evaluation and passes the values to the module, by the source of each
request (`dispatch()`). A module that evaluates needs a source, a call at its step in `advance()`,
and its points in the budget checks (`Parameters::reserved_points()`, or `restart_fits()` before
each point). Every random draw happens in code that every way of running the optimizer runs, in the
same order (the steps of `advance()`, `inject_gradient()`, the constructors), never in code that
only one of them runs: that keeps ask–tell identical to `run()`. The steps, the sources, the budget
and how to add such a module are on the page
[the generation and ask–tell](https://modularcmaes.readthedocs.io/en/latest/maintainers/generation/).

## Planned work

Planned work is tracked in the [issues](https://github.com/IOHprofiler/ModularCMAES/issues), by
label:

| Label | What | Detail of the issue |
|---|---|---|
| [`bug`](https://github.com/IOHprofiler/ModularCMAES/labels/bug) | Known bugs | Each issue is one pull request. |
| [`module`](https://github.com/IOHprofiler/ModularCMAES/labels/module) | Planned modules | The algorithm, the API, an implementation plan, the interactions with the other modules, and the validation. |
| [`framework`](https://github.com/IOHprofiler/ModularCMAES/labels/framework) | Framework features | |
| [`decision`](https://github.com/IOHprofiler/ModularCMAES/labels/decision) | Design questions for the maintainer | |

The record of the 2.0 overhaul (the work packages, the reviews, the decisions) is
[`dev/overhaul-2.0.md`](https://github.com/IOHprofiler/ModularCMAES/blob/master/dev/overhaul-2.0.md);
[where the history is](https://modularcmaes.readthedocs.io/en/latest/maintainers/history/) explains
its codes and how to get from a comment in the code to the discussion behind it.
