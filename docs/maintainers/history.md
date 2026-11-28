# Where the history is

Most choices in the code have a written reason, outside the code. A comment cites it by an issue
number (`#71`) or by a section code of the 2.0 overhaul (`F1`, `B10`, `T2.8`). This page explains
where each kind of reference leads, and how to get from a line of code to the discussion behind it.

## How it works

### The sources

| source | what it holds | cited as |
|---|---|---|
| the issues and their pull requests | the problem, the evidence, the sources (papers, pycma), the fix; the PR says what changed and whether results changed | `#71` |
| `dev/overhaul-2.0.md` | the record of the 2.0 overhaul (formerly `TASKS.md`): the bugs found, the decisions, the work packages, the findings of the reviews. Frozen: not updated any more | `B10`, `D2`, `T2.8`, `F1`, `WP3` |
| `CHANGELOG.md` | what changed for users, per release, with the issue numbers | |
| the `## Paper` sections of pull requests | where the code and the framework paper differ: what the paper says (file and line of its LaTeX source) and what the code does | |
| the branch `legacy-python` | the pure-Python implementation of 1.x, unmaintained | |
| the tag `v1.2.0` and the GitHub releases | the 1.x versions | |

### The codes of `dev/overhaul-2.0.md`

| code | meaning | example |
|---|---|---|
| `B1`–`B23` | a bug found during the overhaul | `B6`: center placement used `std::rand` |
| `D1`–`D10` | a decision of the maintainer | `D2`: a change of the summation order is validated statistically |
| `WP0`–`WP8` | the work packages of the overhaul (done) | `WP3`: ask–tell |
| `T<wp>.<n>` | a task of a work package | `T0.1`: the golden fixtures; `T2.8`: one matrix product per batch |
| `F1`–`F30` | a finding of the second review (WP23), mapped to an issue; F2 and F30 were fixed in 2.0.0 without one | `F1`: sampled step sizes per coordinate (#71) |
| `WP9`–`WP22` | planned work, moved to issues | |

The file has a table that maps the F-numbers to issues. Read an F-number together with the issue
next to it in the comment, because a later review round of an issue numbered its own findings.

!!! warning "F30 has two meanings"
    In `dev/overhaul-2.0.md`, F30 is the budget check of a restart (fixed in 2.0.0:
    `Parameters::fit_lambda_to_budget`, `restart_fits`). In the comment "(#76, F30; ...)" in
    `src/sampling.cpp` (and "(#76, F30)" in `src/functions.cpp`), F30 is a finding of the third
    review round of #76: the signs of a QR decomposition that were not corrected, which biased the
    orthogonal samples.

In the code (`include/`, `src/`, `bindings/`), issue numbers are by far the most common references;
the codes that appear are mostly F-numbers, a few B-, D- and T-codes, and no WP-code. The T- and
WP-codes appear mostly in the docstrings of `tests/`.

## How to change it

### Cite the reason of a change

* A comment says why, with the issue number: `// ... (#179)`. A formula cites its source (the paper,
  equation, or pycma's file and function).
* The pull request says `Closes #N`, starts with a TL;DR, and has a `## Paper` section when the code
  and the framework paper differ.
* A user-visible change gets a line in `CHANGELOG.md`, with the issue number.
* New work is an issue on the project board, never a new section in `dev/overhaul-2.0.md`.

## When it breaks

### From a comment to its reason

A worked example: `src/mutation.cpp`, `SigmaSampler::sample`, has the comment
"One step size per individual, the same in every coordinate (#71, F1; ...)".

1. **The issue**: `gh api repos/IOHprofiler/ModularCMAES/issues/71` gives "Sampled step sizes are
   per coordinate, not per individual (F1, F14)": the problem, the evidence, the sources.
2. **The pull request that closed it**: `gh api repos/IOHprofiler/ModularCMAES/issues/71/timeline`
   shows the closing PR (#163); or start from the line: `git blame` gives the commit,
   `gh api repos/IOHprofiler/ModularCMAES/commits/<sha>/pulls` its PR. `git log --grep='#71'`
   lists the commits, including the regenerated fixtures.
3. **The PR body**: the change, its sources, the statistical comparison, and the `## Paper`
   section (here: the paper's `main.tex` gives one step size per candidate).
4. **The record**: `grep -n "F1 " dev/overhaul-2.0.md` finds the row of F1 and the table that maps
   it to #71.

For a T- or WP-code, `grep -n "T0.1" dev/overhaul-2.0.md` finds its heading. Pull requests before
the rename (#61 to #69) cite `TASKS.md`: it is the same file
(`git log --follow dev/overhaul-2.0.md`). `git log --grep` finds issue numbers in commit messages,
but rarely F-numbers: search for the issue instead.
