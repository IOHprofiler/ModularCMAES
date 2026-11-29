# CI and the release

Two GitHub workflows check and build modcma, both in `.github/workflows/`: `Unittest`
(`python-package.yml`) tests every pull request and every push to master; `Wheels`
(`python-publish.yml`) builds the wheels and, for a release, uploads them to PyPI. The
documentation is built by Read the Docs. This page explains what each runs, how to read a failure,
and the steps of the 2.0.0 release.

## How it works

### Unittest

Triggers: a pull request, a push to master, or a run by hand
(`gh workflow run python-package.yml --ref <branch>`). A new push to a pull request cancels the run
it supersedes; every run on master runs to the end (its own concurrency group).

| job | runs on | what it runs |
|---|---|---|
| `build` | the matrix below | the package (`pip install --no-build-isolation -e .`; on Windows MSVC with Ninja), then `coverage run -m unittest discover`; `ioh` when a wheel exists (else the BBOB example is skipped); on Python 3.12, `python -m tests.golden write` into the artifact `golden-fixture-<os>`, and on Linux the upload of the coverage report; on the free-threaded 3.14t, a check that importing modcma keeps the GIL disabled |
| `cpp` | `ubuntu-latest` | the CMake build, `ctest`, a short run of `modcma_bench`, the C++ examples (`examples/cpp/`), and the same with LAPACK linked (`-DMODCMA_LAPACK=ON`) |
| `docs` | `ubuntu-latest` | `python tools/gen_docs.py --check` (the option tables are up to date) and `zensical build --strict` |
| `types` | `ubuntu-latest` | `pyright modcma tests/typing_usage.py` (the stubs work for a type checker) |

So Windows runs only `build`, and some checks run only on Linux: the bit-exact golden check (the
only runner with a fixture, below), the C++ tests and examples, the benchmark, the LAPACK build,
the docs build and `gen_docs.py --check`, pyright, and, on pull requests, the free-threaded build.

The matrix of `build` depends on the branch; the comment above it explains why:

| | operating systems | Python |
|---|---|---|
| master | Linux, macOS, Windows | 3.10 to 3.14, and 3.14t on Linux and macOS |
| pull request | Linux, Windows, and one macOS job (3.12) | 3.10, 3.12, 3.14, and 3.14t on Linux |

The macOS job on pull requests comes from the `include:` entry of the matrix; its commit (aa3b1fe)
added it to measure the compile cache on macOS. The comment above the matrix and `CLAUDE.md`
describe the pull requests without it ("macOS is checked locally"). Whether the job stays is open,
for the maintainer to decide; until then, check macOS locally.

**The compile cache** is sccache, stored in the GitHub Actions cache: the jobs set
`CMAKE_C_COMPILER_LAUNCHER` and `CMAKE_CXX_COMPILER_LAUNCHER` to `sccache`, so a job compiles only
what changed since a cached build.

**The golden fixtures in CI.** `tests/test_c_golden.py` skips when no fixture matches the runner's
toolchain exactly. Of the runners, only Linux (`linux-x86_64-gcc15.2.0-glibc2.43`) has a committed
fixture: the macOS runner reports another macOS version than the committed darwin fixture, and
Windows has none. So in CI the bit-exact check runs on the Linux jobs only, and if the Linux image
changes its compiler or C library, the check skips there too and CI stays green. The artifact
`golden-fixture-ubuntu-latest` of a pull request is the linux gcc 15 fixture of its head commit
(the jobs check out the head commit, not the merge commit).

### Wheels

`cibuildwheel` (configured in `[tool.cibuildwheel]` of `pyproject.toml`) builds wheels for Linux
(x86-64, ARM), Windows (x86-64, ARM) and macOS (Intel, ARM): one abi3 wheel per platform for
Python 3.12 and later, wheels for 3.10 and 3.11, and for the free-threaded 3.14t. It runs the
Python tests (`test_c_*.py`) against each wheel. A separate job builds the sdist. On a published
GitHub release, the job `upload_pypi` uploads them with trusted publishing (OIDC, the environment
`pypi`, `id-token: write`): no token is stored.

Triggers: a pull request or a push to master that changes what the wheels contain or test
(`bindings/`, `include/`, `src/`, `CMakeLists.txt`, `pyproject.toml`, `external/` (the vendored
Eigen), `modcma/`, `tests/test_c_*.py`, `tools/` or the workflow), a published release, and a run
by hand. A new wheel test is covered: #130 added `tests/test_c_variant_count.py`, which needed
`tools/` and broke the wheel tests on every platform. `tools/` itself is only a precaution: the
wheel tests copy `tests/` alone, so they never read it. A pull request
builds on Linux and Windows only (macOS runners queue for a long time; check macOS locally);
master, a release and a run by hand build on all six platforms. A new push to a pull request
cancels the run it supersedes. The pull request and push triggers were paused during the 2.0
development (#154) and enabled again for the release.

### The documentation site

Read the Docs builds the site from `.readthedocs.yml`: `pip install -r docs/requirements.txt`, then
`zensical build --strict`. It does not build the extension (the API reference is read from the
stubs) and does not run `gen_docs.py --check`; the `docs` job of Unittest does. `latest` follows
master; `stable` is the last release tag.

### The version

The version is static: `version` in `pyproject.toml`; `modcma.__version__` reads it from the
installed package. `CITATION.cff` repeats it. A git tag does not set the version.

## How to change it

### Run a workflow by hand

```text
gh workflow run python-package.yml --ref <branch>
gh workflow run python-publish.yml --ref <branch>     # builds the wheels; uploads nothing
gh run list -w Wheels -b <branch> -L 1
gh run download <run-id> -p 'cibw-*'                  # the wheels
gh run download <run-id> -n golden-fixture-ubuntu-latest -D <dir>   # a Unittest run's fixture
```

A downloaded fixture is named `golden-<platform>.json`; it is committed as
`tests/data/golden/<platform>.json`.

### Change the matrix

Edit the `fromJSON(...)` expressions of `os`, `python-version` and `include` in
`python-package.yml`; each has one list for master and one for other branches. Keep a 3.12 job per
operating system: it writes the golden fixture.

### The release (#93)

The checklist is issue #93. Its steps, in order:

1. Every issue with Release 2.0.0 on the board is closed, and the `decision` items are decided.
2. The three golden fixtures are regenerated after the last change of results.
3. The statistical tier against 1.2.0; `docs/performance.md` measured again.
4. `CHANGELOG.md` gets the date; the citation points to the journal version if there is one
   (`CITATION.cff`, `docs/citing.md`, `README.md`, the docstrings), else to the arXiv version.
5. The triggers of `python-publish.yml` are enabled again, and a run on master passes on every
   platform, macOS included: the run of the push that enables them, or a run by hand.
6. A GitHub release, which builds the wheels and uploads them to PyPI.
7. Read the Docs: `stable` points to 2.0.0. Then the announcement.

## When it breaks

### A job fails

* **`build`**: open the job's log at the step "Test with coverage". A failure on one operating
  system only is often a toolchain difference: Windows uses MSVC (built with Ninja), macOS Apple
  clang. Check macOS locally (see the matrix above).
* **`cpp`**: a C++ test prints `file:line: CHECK failed: ...`; the LAPACK half runs the same tests
  with LAPACK linked, so a failure only there is in the LAPACK path.
* **`docs`**: `gen_docs.py --check` fails when the option tables of the guide are stale: run
  `python tools/gen_stubs.py` and `python tools/gen_docs.py` and commit. `zensical build --strict`
  names the broken link or page.
* **`types`**: a stub that pyright cannot read, or a type error in `tests/typing_usage.py`.
* **Codacy** fails on most pull requests; it is not a required check.

### GitHub's API returns 503

GitHub's GraphQL API sometimes returns 503; `gh pr create` and `gh project` use it. Use the REST API
with `gh api` and retry, e.g.
`gh api repos/IOHprofiler/ModularCMAES/pulls -f title=... -f head=... -f base=master`. The project
board's fields are also readable with REST: `gh api orgs/IOHprofiler/projectsV2/10/fields`.

### The wheels fail

The wheel tests run from a copy of `tests/` without the rest of the repository, so a test that
needs a file outside `tests/` (`tools/`, `docs/`) must skip when the file is not there. The
paths of the triggers leave out the other files of `tests/` (`golden.py`, `api_dump.py`, the
fixtures): for a pull request that changes only those, run the workflow by hand on the branch.
