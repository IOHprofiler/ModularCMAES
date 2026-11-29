"""The BBOB grid of statistical.py on modcma 1.2.0, for the comparison of 2.0 with 1.2.0 (#93).

statistical.py runs only on the 2.0 API: modcma 1.2.0 has no `build_info`, no `set_seed` at the top
of `c_maes` (it is `c_maes.utils.set_seed`), no vectorized `run`, and no
`restart_strategy.max_iter`. This adapter runs the same grid on 1.2.0 (FUNCTIONS, DIMS, SEEDS,
BUDGET_PER_DIM, TARGET, the box, read from statistical.py) and writes the same JSON, so
`statistical.py compare` reads its output.

The configurations are those of `statistical.CONFIGS` whose options exist in 1.2.0, by name:

* `repelling_type: COVERAGE` is 1.2.0's `repelling_restart: True` (docs/migration.md);
* left out are the options 1.2.0 does not have (`weights: UTILITY`, `ssa: TPA_INPLACE`,
  `repelling_type: ADAPTIVE`), and `max_iter`: 1.2.0 sets ExceededMaxIter's limit again at every
  restart, so a limit set from outside holds only for the first run.

Each build runs in its own venv, with the same Python, numpy and ioh (pip install ioh):

    python -I tests/statistical_1x.py configs > configs.txt     # in the venv of modcma==1.2.0
    python -I tests/statistical_1x.py run --output v1.json
    python -I tests/statistical.py run --configs "$(cat configs.txt)" --output v2.json   # 2.0
    python -I tests/statistical.py compare v1.json v2.json
    python -I tests/statistical_1x.py table v1.json v2.json     # solved runs per cell, Markdown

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


def table(old_path, new_path):
    """A Markdown table: a row per configuration, a column per function and dimension, in each cell
    the runs that reached the target, old -> new."""
    with open(old_path) as f:
        old = json.load(f)["runs"]
    with open(new_path) as f:
        new = json.load(f)["runs"]
    cells = [c for c in old if c in new]
    names = [c for c in statistical.CONFIGS if any(cell.startswith(c + "/") for cell in cells)]
    columns = [(f, d) for f in statistical.FUNCTIONS for d in statistical.DIMS
               if any(cell.endswith(f"/f{f}/d{d}") for cell in cells)]

    def solved(runs):
        return sum(precision <= statistical.TARGET for _, _, precision in runs)

    n = {len(runs) for cell in cells for runs in (old[cell], new[cell])}
    print(f"Runs that reached the target, of {'/'.join(map(str, sorted(n)))}: old → new\n")
    print("| configuration | " + " | ".join(f"f{f} d{d}" for f, d in columns) + " |")
    print("|---|" + "---|" * len(columns))
    for name in names:
        row = []
        for f, d in columns:
            cell = f"{name}/f{f}/d{d}"
            row.append(f"{solved(old[cell])} → {solved(new[cell])}" if cell in cells else "")
        print(f"| {name} | " + " | ".join(row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("configs", help="the configurations that exist in 1.2.0, comma-separated")
    r = sub.add_parser("run")
    r.add_argument("--output", required=True)
    r.add_argument("--processes", type=int, default=multiprocessing.cpu_count())
    r.add_argument("--configs", default="", help="comma-separated subset of the configurations")
    r.add_argument("--dims", default=",".join(map(str, statistical.DIMS)))
    t = sub.add_parser("table")
    t.add_argument("old")
    t.add_argument("new")
    args = parser.parse_args()
    if args.command == "configs":
        print(",".join(configs()))
    elif args.command == "run":
        run(args.output, args.processes, [c for c in args.configs.split(",") if c],
            tuple(int(d) for d in args.dims.split(",")))
    else:
        table(args.old, args.new)


if __name__ == "__main__":
    main()
