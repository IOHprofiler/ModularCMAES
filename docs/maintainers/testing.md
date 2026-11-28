# The test tiers

modcma has four kinds of checks. The **golden fixtures** pin the results bit for bit: a change that
is not meant to change results must leave them identical. A change that does change results is
judged by the **statistical tier**, a comparison on BBOB. The **unit tests**, in Python and in C++,
check behaviour; the **documentation tests** run every code block of the docs. This page explains
each, how to run it, and how to read its output. The rules for when each is needed are in
[Contributing](../contributing.md).

## How it works

### The golden fixtures

`tests/golden.py` runs a fixed list of configurations with a fixed seed (42) and stores their
trajectories in `tests/data/golden/<platform>.json`. Every 10 generations a run stores a checkpoint:
the generation, the evaluations, σ, the best f of the generation, the number of finished runs, and a
SHA-256 over the full state of every generation since the previous checkpoint (`pop.X`, `pop.f`, the
mean, σ, the evaluations), cut to 16 hex digits. A crash is part of the pinned behaviour: the
fixture then stores the error message.

The list of runs (`make_runs()`, 271 runs):

| group | runs |
|---|---|
| `default` | the default configuration on four functions in dimensions 2, 5 and 10 |
| `one` | every option of every module on its own, on the ellipsoid and Rastrigin |
| `pair` | a pairwise covering set of all module options (`pairwise_configs`): every two options of two modules appear together in some run; on Rastrigin |
| `special` | the (1+1)-ES, integer variables, a large λ, tight bounds, restarts, repelling, sampling special cases |
| `constants` | the process-wide `constants` (`use_box_muller`, `cache_samples`, `clip_sigma`) |

The options come from `get_all_module_options()`, and `pairwise_configs` is a greedy cover computed
from them. **Adding an option to an enum of `Modules` therefore changes the covering set**, and so
the `pair` runs, even when no existing configuration changes its results. That is why a new enum
value is appended last (the existing values keep their numbers) and why the fixtures are
regenerated for it.

**Five drivers** run a generation in different ways, and all must give the trajectory of the
fixture: `step`, `asktell`, `asktell_points` (`tell(f, X)` with the asked points), `vectorized` and
`steps` (the 1.x API). **Three resume drivers** (`pickle`, `pickle_asktell`, `pickle_steps`) pickle
and load the optimizer at many points of each run; see
[Saving and resuming runs](serialization.md).

**A fixture is valid for one toolchain only.** Trajectories are compared bitwise, and the last bits
depend on the compiler, its version, the C library (libm) and the CPU (FMA contraction, SIMD
reductions); see [Random numbers](random-numbers.md). The file name is
`golden.platform_name()`: OS, CPU, compiler with its version, C library. Three fixtures are
committed: darwin (Apple clang on macOS), linux gcc 13 (Ubuntu 24.04) and linux gcc 15 (the CI
runner). On any other toolchain the check prints `SKIP: no golden fixture for platform ...`. In CI
only the Linux runner matches a fixture, so the darwin and gcc 13 fixtures are checked locally
([CI and the release](ci-release.md#unittest)).

### The statistical tier

`tests/statistical.py` runs a grid of BBOB functions (through `ioh`), module configurations,
dimensions and seeds with one build, and writes the results as JSON. `compare` takes the results of
two builds and tests, per cell (configuration, function, dimension), whether the distributions of
the evaluations used and of the final precision differ (two-sided Mann–Whitney U). The criterion,
fixed before any comparison: no cell differs after a Bonferroni correction, and at most 10 % of the
tests have a raw p below 0.05. The configurations, functions and the criterion are in the script's
docstring and its constants.

### The unit tests

* **Python**: `tests/test_c_*.py`, run with `python -m unittest discover -s tests -t .`. Some that
  are good to know:

    | file | checks |
    |---|---|
    | `test_c_golden.py` | the golden check with every driver, in a fresh interpreter |
    | `test_c_pickle.py`, `test_c_state_format.py` | saving and loading; the states of format 1 |
    | `test_c_ask_tell.py` | what `ask()` returns, errors, exceptions in a module |
    | `test_c_robustness.py`, `test_c_fixes.py`, `test_c_regressions.py` | invalid settings, the budget, the bugs fixed in 2.0 |
    | `test_c_stubs.py`, `test_c_api_dump.py` | every bound name has a docstring; the API against 1.x (see [The bindings](bindings.md)) |
    | `test_c_docs.py` | the code of the documentation (below) |
    | `test_c_rng.py` | seeds and generators |

* **C++**: `tests/cpp/test_main.cpp`, for what cannot be reached from Python. It has no test
  framework: each test is a function, called from `main()`, and the macro `CHECK` reports and counts
  failures. It builds as the CMake target `modcma_tests`, run by `ctest`.

### The documentation tests

`tests/test_c_docs.py` executes every `python` block of every page in `docs/` and of `README.md`,
the blocks of one page in order, in one namespace. A block right after the comment
`<!-- no-test -->` is skipped, and so is a block that includes a file (`--8<--`). The scripts in
`examples/` are run as programs, with `MODCMA_EXAMPLE_QUICK=1`. The site itself is built with
`zensical build --strict`, which fails on a broken link or a missing page.

## How to change it

### Check that results did not change

```text
python -m tests.golden check --drivers all      # every driver against this platform's fixture
python -m tests.golden check --drivers resume   # the resume drivers (not run by the unit tests)
```

On an Apple M-series laptop the first takes under a minute, the second about five minutes. `--only <text>`
checks the runs whose id contains the text.

Without a fixture for your toolchain, write one from the commit before the change and compare
against it: `python -m tests.golden write --fixture /tmp/before.json` on that commit, then
`python -m tests.golden check --fixture /tmp/before.json --drivers all` on the branch.

### A change that changes results

The order is fixed: a reason, the statistical comparison, then the three fixtures. A fixture is
never regenerated to make a test pass.

1. **The statistical comparison** between master and the branch, each in its own environment:

    ```text
    git worktree add ../master origin/master
    uv venv ../master-venv
    uv pip install --python ../master-venv/bin/python ../master ioh   # not editable
    ../master-venv/bin/python -I tests/statistical.py run --output old.json
    .venv/bin/python -I tests/statistical.py run --output new.json
    .venv/bin/python -I tests/statistical.py compare old.json new.json
    ```

    `-I` keeps the checkout off `sys.path`, so each interpreter imports its own installed modcma.
    `--configs` and `--dims` run a subset, for a first look. The output of `compare` lists the
    number of tests and the Bonferroni threshold, the share of raw p-values below 0.05, the
    smallest p-values with the median of each build (marked `DIFFERS` below the threshold), the
    geometric mean of the ratio of median evaluations over the solved cells, and finally
    `criterion: met` or `criterion: FAILED`. The PR reports this output.

2. **The three fixtures**, each from the branch:
    * **darwin**: `python -m tests.golden write` on macOS.
    * **linux gcc 13**: in `docker run --platform linux/amd64 ubuntu:24.04`. Install the package
      from a tarball of `git ls-files`, copy `tests/` to a separate directory, and run
      `python -m tests.golden write --fixture ...` there. The container has no git: set
      `generated_from_commit` by hand, or set `MODCMA_GOLDEN_COMMIT` before writing.
    * **linux gcc 15**: the CI artifact `golden-fixture-ubuntu-latest` of the PR's Unittest
      workflow (the job with Python 3.12 writes it); see [CI and the release](ci-release.md).

    Each fixture is committed on its own, with the reason and the runs that changed in the commit
    message.

### Add a golden run

Add it to `make_runs()` (a module option needs nothing: `one` and `pair` follow the options). The
list of runs is stored in each fixture, so a new run needs the three fixtures regenerated. A run
that exercises a new module should be cheap (dimension 5, a small budget) and reach the code it is
meant to pin: a restart, a hill-valley test, a second batch.

### Add a unit test

A Python test goes into the `test_c_*.py` file of its area. A test that reaches the code only from
C++ goes into `tests/cpp/test_main.cpp`: a `static void test_...()` function with `CHECK`s, called
from `main()`. A test in the documentation is an executed code block: keep it short and fast.

## When it breaks

### The golden check fails

The output has one line per mismatch, then a summary:

```text
MISMATCH pair/017/rastrigin/d5 [asktell]: first differs at generation <= 30: expected {...}, got {...}
270/271 runs (asktell) match the darwin-arm64-appleclang21.0.0-macos27 fixture (generated from 6bed45c)
```

1. **Which drivers fail?** All of them: the change altered the results (or the fixture is from
   another commit: check `generated_from_commit`). One driver only: see
   [The generation and ask–tell](generation.md#a-golden-run-differs-in-one-driver-only). A resume
   driver only: see [Saving and resuming runs](serialization.md#a-resumed-run-differs).
2. **Which runs fail?** The run ids name what they test. Only `pair` runs after a new enum value:
   the covering set changed, as expected. Only runs with one module: that module.
3. **Which generation?** The checkpoint is the first of 10 generations that differ.
   `--only <id>` reruns one run. To find the exact generation, compare the trajectory of the run
   on the commit before and on the branch, generation by generation (`execute()` in
   `tests/golden.py` builds the run from its entry in the fixture).
4. **An error instead of a trajectory**: `error: expected None, got 'ValueError: ...'` means the
   run now raises; the message says where.

### The statistical tier fails

`criterion: FAILED` names the cells below the Bonferroni threshold. Look at the direction of the
medians (better or worse) and at whether the cells share a module. A change that improves some cells
and worsens none may still be what was intended: the PR then says so, with the numbers, and the
maintainer decides.

### A documentation test fails

The subtest names the page and the line of the block (`page=docs/..., line=...`). A block that
cannot run (it needs a file, a package that is not a dependency) gets `<!-- no-test -->` on the
line before it. A page that does not build fails `zensical build --strict` with the missing link or
file.
