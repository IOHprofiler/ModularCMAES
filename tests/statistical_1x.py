"""The BBOB grid of statistical.py on modcma 1.2.0, for the comparison of 2.0 with 1.2.0 (#93).

statistical.py runs only on the 2.0 API: modcma 1.2.0 has no `build_info`, no `set_seed` at the top
of `c_maes` (it is `c_maes.utils.set_seed`), no vectorized `run`, and no
`restart_strategy.max_iter`. This adapter runs the same grid on 1.2.0 (FUNCTIONS, DIMS, SEEDS,
BUDGET_PER_DIM, TARGET, the box, read from statistical.py) and writes the JSON of statistical.py;
`summary` and `table` compare it with the JSON of a 2.0 run.

The configurations are those of `statistical.CONFIGS` whose options exist in 1.2.0, by name:

* `repelling_type: COVERAGE` is 1.2.0's `repelling_restart: True` (docs/migration.md);
* left out are the options 1.2.0 does not have (`weights: UTILITY`, `ssa: TPA_INPLACE`,
  `repelling_type: ADAPTIVE`), and `max_iter`: 1.2.0 sets ExceededMaxIter's limit again at every
  restart, so a limit set from outside holds only for the first run.

Some 1.2.0 cells do not repeat (every cell of `psr`, `pairwise_psr`, `psr_elitist` and `tpa_cotn`):
1.2.0's PSR reads past the end of an array, and its normal sampler keeps a state shared between
optimizers, so a run depends on what ran before in the same worker process.

Each build runs in its own venv, with the same Python, numpy and ioh (pip install ioh):

    python -I tests/statistical_1x.py configs > configs.txt     # in the venv of modcma==1.2.0
    python -I tests/statistical_1x.py run --output v1.json
    python -I tests/statistical.py run --configs "$(cat configs.txt)" --output v2.json   # 2.0
    python -I tests/statistical_1x.py summary v1.json v2.json   # the totals
    python -I tests/statistical_1x.py table v1.json v2.json     # solved runs per cell, Markdown

`summary` and `table` compare the runs that reached the target per cell (Fisher's exact test), and
the evaluations only on the cells that both builds solve in every run. `statistical.py compare`
can read both files, but its Mann-Whitney tests do not fit here: 2.0 ends every run with an
evaluation of its center of mass (#111), so a run that uses the whole budget takes one evaluation
more than in 1.2.0, and every cell that no run solves differs in its evaluations.

`-I` keeps the checkout off sys.path, so statistical.py is loaded from its path next to this file.
"""

import argparse
import importlib.util
import json
import multiprocessing
import os
import platform

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "statistical", os.path.join(os.path.dirname(os.path.abspath(__file__)), "statistical.py")
)
statistical = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(statistical)

#: 2.0 option values with another name in 1.2.0
RENAMED = {("repelling_type", "COVERAGE"): ("repelling_restart", True)}


def options_1x(config):
    """The module options of a configuration in 1.2.0, and its Settings arguments and box; None
    when an option does not exist in 1.2.0."""
    from modcma import c_maes

    known = c_maes.get_all_module_options()
    modules, extra, box = {}, {}, 5.0
    for name, value in statistical.CONFIGS[config].items():
        if name == "box":
            box = value
        elif name in statistical.SETTINGS:
            extra[name] = value
        else:
            name, value = RENAMED.get((name, value), (name, value))
            if value not in known.get(name, ()):
                return None
            modules[name] = value
    return modules, extra, box


def configs():
    return [config for config in statistical.CONFIGS if options_1x(config) is not None]


def run_one(task):
    """statistical.run_one with the API of 1.2.0."""
    config, fid, dim, seed = task
    import ioh

    from modcma import c_maes

    problem = ioh.get_problem(fid, 1, dim, ioh.ProblemClass.BBOB)
    options, extra, box = options_1x(config)
    modules = c_maes.Modules()
    for name, value in options.items():
        c_maes.set_module(modules, name, value)
    c_maes.utils.set_seed(seed)
    settings = c_maes.Settings(
        dim,
        modules,
        budget=statistical.BUDGET_PER_DIM * dim,
        lb=np.full(dim, -box),
        ub=np.full(dim, box),
        verbose=False,
        **extra,
    )
    settings.target = problem.optimum.y + statistical.TARGET
    cma = c_maes.ModularCMAES(settings)
    cma.run(problem)
    precision = max(float(cma.p.stats.global_best.y - problem.optimum.y), statistical.TARGET)
    return config, fid, dim, seed, int(cma.p.stats.evaluations), precision


def run(output, processes, subset, dims):
    from importlib.metadata import version

    names = [c for c in configs() if not subset or c in subset]
    tasks = [(c, f, d, s) for c in names for f in statistical.FUNCTIONS for d in dims
             for s in statistical.SEEDS]
    with multiprocessing.Pool(processes) as pool:
        results = pool.map(run_one, tasks, chunksize=4)
    build = {p: version(p) for p in ("modcma", "numpy", "ioh")}
    build["python"] = platform.python_version()
    data = {"build": build, "runs": {}}
    for config, fid, dim, seed, evaluations, precision in results:
        cell = f"{config}/f{fid}/d{dim}"
        data["runs"].setdefault(cell, []).append([seed, evaluations, precision])
    with open(output, "w") as f:
        json.dump(data, f)
    print(f"wrote {len(results)} runs to {output}")


def load(old_path, new_path):
    """The runs of both builds, and the cells they share."""
    with open(old_path) as f:
        old = json.load(f)["runs"]
    with open(new_path) as f:
        new = json.load(f)["runs"]
    return old, new, [c for c in old if c in new]


def solved(runs):
    return sum(precision <= statistical.TARGET for _, _, precision in runs)


def differs(a, n_a, b, n_b, alpha):
    """Whether the solved counts of a cell differ: Fisher's exact test, two-sided, p < alpha."""
    from scipy.stats import fisher_exact

    return a != b and fisher_exact([[a, n_a - a], [b, n_b - b]]).pvalue < alpha


def table(old_path, new_path, subset=(), alpha=0.01):
    """A Markdown table: a row per configuration, a column per function and dimension, in each cell
    the runs that reached the target, old -> new; in bold where Fisher's exact test gives
    p < alpha."""
    old, new, cells = load(old_path, new_path)
    names = [c for c in statistical.CONFIGS if any(cell.startswith(c + "/") for cell in cells)
             and (not subset or c in subset)]
    columns = [(f, d) for f in statistical.FUNCTIONS for d in statistical.DIMS
               if any(cell.endswith(f"/f{f}/d{d}") for cell in cells)]
    print("| configuration | " + " | ".join(f"f{f} d{d}" for f, d in columns) + " |")
    print("|---|" + "---|" * len(columns))
    for name in names:
        row = []
        for f, d in columns:
            cell = f"{name}/f{f}/d{d}"
            if cell not in cells:
                row.append("")
                continue
            a, b = solved(old[cell]), solved(new[cell])
            text = f"{a} → {b}"
            row.append(f"**{text}**" if differs(a, len(old[cell]), b, len(new[cell]), alpha)
                       else text)
        print(f"| `{name}` | " + " | ".join(row) + " |")


def summary(old_path, new_path, alpha=0.01):
    """The totals behind the table, and the evaluations on the cells that both builds solve in
    every run (the median of each cell, new / old)."""
    old, new, cells = load(old_path, new_path)
    n_runs = sum(len(old[c]) for c in cells)
    print(f"{len(cells)} cells, {n_runs} runs per build; reached the target: "
          f"{sum(solved(old[c]) for c in cells)} old, {sum(solved(new[c]) for c in cells)} new")
    better = sum(differs(solved(old[c]), len(old[c]), solved(new[c]), len(new[c]), alpha)
                 and solved(new[c]) > solved(old[c]) for c in cells)
    worse = sum(differs(solved(old[c]), len(old[c]), solved(new[c]), len(new[c]), alpha)
                and solved(new[c]) < solved(old[c]) for c in cells)
    print(f"cells with Fisher's exact p < {alpha}: {better} more solved, {worse} fewer")
    per_config = {}
    for c in cells:
        name = c.split("/")[0]
        o, n = per_config.get(name, (0, 0))
        per_config[name] = (o + solved(old[c]), n + solved(new[c]))
    changes = sorted((n - o, name, o, n) for name, (o, n) in per_config.items())
    print(f"configurations: {sum(d > 5 for d, *_ in changes)} solve more than 5 runs more, "
          f"{sum(d < -5 for d, *_ in changes)} more than 5 fewer, of {len(changes)}")
    for d, name, o, n in changes:
        if abs(d) > 5:
            print(f"  {name:34s} {o:4d} → {n:4d} ({d:+d})")
    ratios = [np.median([e for _, e, _ in new[c]]) / np.median([e for _, e, _ in old[c]])
              for c in cells
              if solved(old[c]) == len(old[c]) and solved(new[c]) == len(new[c])]
    if ratios:
        geometric = np.exp(np.mean(np.log(ratios)))
        print(f"cells solved in every run by both: {len(ratios)}; median evaluations new / old: "
              f"median {np.median(ratios):.3f}, geometric mean {geometric:.3f}"
              f"; within 10 %: {sum(0.9 <= r <= 1.1 for r in ratios)}, fewer: "
              f"{sum(r < 0.9 for r in ratios)}, more: {sum(r > 1.1 for r in ratios)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("configs", help="the configurations that exist in 1.2.0, comma-separated")
    r = sub.add_parser("run")
    r.add_argument("--output", required=True)
    r.add_argument("--processes", type=int, default=multiprocessing.cpu_count())
    r.add_argument("--configs", default="", help="comma-separated subset of the configurations")
    r.add_argument("--dims", default=",".join(map(str, statistical.DIMS)))
    for name in ("table", "summary"):
        t = sub.add_parser(name)
        t.add_argument("old")
        t.add_argument("new")
        t.add_argument("--alpha", type=float, default=0.01, help="of Fisher's exact test per cell")
        if name == "table":
            t.add_argument("--configs", default="", help="comma-separated subset of the rows")
    args = parser.parse_args()
    if args.command == "configs":
        print(",".join(configs()))
    elif args.command == "run":
        run(args.output, args.processes, [c for c in args.configs.split(",") if c],
            tuple(int(d) for d in args.dims.split(",")))
    elif args.command == "table":
        table(args.old, args.new, [c for c in args.configs.split(",") if c], args.alpha)
    else:
        summary(args.old, args.new, args.alpha)


if __name__ == "__main__":
    main()
