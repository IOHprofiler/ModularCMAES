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
from them. **Each fixture stores its list of runs**, with each configuration by the names of its
options, and `check` runs that stored list. A new option of a `Modules` enum therefore changes no
stored run: the old fixture must still pass in full, and it is checked before the fixtures are
regenerated. `write` computes the list again, so the regenerated fixture has new `one/` runs and a
new `pair/` set (most `pair/` ids then name another configuration). A new value is appended last so
that the existing values keep their numbers, which the saved state stores (`io(Modules)`).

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

`tests/statistical_1x.py` runs the same grid on modcma 1.2.0, whose API `statistical.py` cannot use,
for the configurations whose options exist in 1.2.0, and writes the same JSON; `summary` gives the
totals of both builds (runs that reached the target, the cells that differ, the evaluations on the
cells both solve) and `table` the runs that reached the target per cell. Its docstring has the
commands and the configurations it leaves out. It compares 2.0 with the last release (#93); the
criterion above is not meant for it, since 2.0 changes results on purpose.

### The unit tests

* **Python**: `tests/test_c_*.py`, run with `python -m unittest discover -s tests -t .`. Some that
  are good to know:

    | file | checks |
    |---|---|
    | `test_c_golden.py` | the golden check with every driver, in a fresh interpreter |
    | `test_c_pickle.py`, `test_c_state_format.py` | saving and loading (with `TestResumeGoldenSubset`, a subset of the resume check without a fixture); the states of format 1 |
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
python -m tests.golden check --drivers resume   # the resume drivers (the unit tests run a subset)
```

On an Apple M-series laptop the first takes under a minute, the second about five minutes. Without
a fixture for the toolchain, both print `SKIP` and exit 0. `--only <text>`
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
    uv pip install --python .venv/bin/python ioh                      # the branch's venv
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
    * **linux gcc 13**: in a container of Ubuntu 24.04, from the checkout of the branch:

        ```bash
        out=$(mktemp -d)   # outside the checkout
        git ls-files -z | tar --null -czf "$out/src.tgz" -T -
        docker run --rm --platform linux/amd64 -v "$out:/out" \
          -e MODCMA_GOLDEN_COMMIT="$(git rev-parse --short HEAD)" ubuntu:24.04 bash -c '
          set -e
          export DEBIAN_FRONTEND=noninteractive
          apt-get update -qq && apt-get install -y -qq python3 python3-venv python3-dev g++
          mkdir /src /work && tar -xzf /out/src.tgz -C /src
          python3 -m venv /venv && /venv/bin/pip install -q /src
          cp -r /src/tests /work/tests && cd /work
          name=$(/venv/bin/python -c "from tests import golden; print(golden.platform_name())")
          /venv/bin/python -m tests.golden write --fixture "/out/$name.json"'
        cp "$out/linux-x86_64-gcc13.3.0-glibc2.39.json" tests/data/golden/
        rm -rf "$out"
        ```

        The package is installed from the tracked files only (no build directory, no editable
        install), and `tests/` runs from a directory without `modcma/`, so that the installed
        package is imported. The container has no git: `MODCMA_GOLDEN_COMMIT` sets
        `generated_from_commit`. The fixture leaves the container through the mounted directory.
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
2. **Which runs fail?** The run ids name what they test: runs with one module point to that
   module. A failing `pair` run is a real change too, also after a new enum value: `check` runs the
   configurations stored in the fixture.
3. **Which generation?** The first difference is in the 10 generations up to the checkpoint named.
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
