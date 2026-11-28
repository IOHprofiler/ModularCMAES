# The bindings

The Python extension `modcma.c_maes.cmaescpp` is written with
[nanobind](https://nanobind.readthedocs.io) in `bindings/`. It converts between Python and C++
objects, documents every name, and adds what only Python needs: pickle, subclasses written in
Python, the deprecated names of 1.x. The type stubs and the option tables of the guide are generated
from it, and two tests guard the API. This page explains the structure, the patterns in use, the
generated files, and how to change and debug them.

## How it works

### The structure

`NB_MODULE(cmaescpp, m)` in `bindings/module.cpp` calls one `define_*` function per area, in an
order that matters:

| file | defines |
|---|---|
| `module.cpp` | `constants`, `options` (the enums), `set_seed`, `build_info`, `compute_ert`, `_internal` (test hooks, not API) |
| `sampling.cpp` | the submodule `sampling` |
| `algorithm.cpp` | `mutation`, `matrix_adaptation`, `center`, `repelling`, `bounds`, `selection` |
| `restart.cpp` | `restart`: the criteria and the strategies (two functions share the submodule, through `submodule()` in `common.hpp`) |
| `parameters.cpp` | `Population`, `parameters` (`Settings`, `Modules`, `Weights`, `Stats`, ...), `Parameters`, `ModularCMAES`, `es` |
| `common.hpp` | what every file uses: casters, helpers, `def_pickle` |

The order matters for two reasons. A base class must be bound before a class that derives from it
(`nb::class_<Derived, Base>`); today every base is bound in the same function as its subclasses. And
a default value of an argument is converted to Python when the definition runs: `es.OnePlusOneES`
takes `modules = parameters::Modules()`, so `define_es` comes after `define_parameters`. The build
is `nanobind_add_module(cmaescpp NOMINSIZE STABLE_ABI FREE_THREADED ...)` in `CMakeLists.txt`, with
nanobind pinned (its version shapes the stubs too); scikit-build-core builds it for `pip install`.

### The patterns

| pattern | where | why |
|---|---|---|
| `type_caster<FunctionType>` | `common.hpp` | a Python objective gets a new array for every call; the generic caster would pass a view of a column of the population, which later samples overwrite |
| `to_bool`, `bool_getter`, `bool_setter` | `common.hpp` | accept `numpy.bool_` as well as `bool` (ConfigSpace returns numpy bools); nanobind's own caster accepts only `True` and `False` |
| `to_vector` with `std::optional<std::vector<Float>>` | `Settings` | any sequence of numbers; an argument typed as an Eigen vector accepts only arrays |
| `NB_MAKE_OPAQUE(restart::vCriteria)` and `bind_vector` | `common.hpp`, `restart.cpp` | `p.criteria.items.append(...)` changes the C++ list, not a copy |
| `def_pickle<C, Saved>()` | `common.hpp` | `__getstate__` and `__setstate__` from `serialization::save` and `load`; `Saved` is the base class for a module, so the state records its type; a Python subclass keeps its `__dict__` |
| `NB_TRAMPOLINE`, `NB_OVERRIDE_PURE`, `NB_OVERRIDE` | `PyCriterion` in `restart.cpp` | a restart criterion written in Python: C++ calls its `update` and `on_reset` |
| `PySampler` | `sampling.cpp` | a sampler that calls a Python function per coordinate; a C++ class, not a trampoline, and it cannot be pickled |
| `rv_policy::reference_internal` | the arrays of `Population`, `Settings.db`, `center` | views into the C++ object, kept alive by it; the derived vectors of `Settings` are read-only views |
| the `Settings` setters as properties | `parameters.cpp` | `def_prop_rw("budget", getter, &Settings::set_budget)`: Python assignments run the C++ checks (#136, #193) |
| `def_prop_rw_static` | `constants` | process-wide switches as class attributes, checked when set |
| `warn_deprecated(message)` | `common.hpp` | a `DeprecationWarning` at the caller's line (stack level 1: a C++ function has no frame of its own) |

Errors map by nanobind's defaults: `std::invalid_argument` (and `serialization::Error`) become
`ValueError`, `std::out_of_range` `IndexError`, other `std::exception`s, `std::logic_error`
included, `RuntimeError`. Code that wants another type throws `nb::type_error` or
`nb::value_error`.

No binding releases the GIL, and none locks the object. On regular CPython every call holds the
GIL; on the free-threaded build (`FREE_THREADED`, Python 3.14t) the module keeps the GIL disabled,
so one optimizer must not be shared between threads.

### Deprecated and removed names

The user-facing API stays source-compatible with 1.x. A renamed name keeps an alias that warns; a
removed name raises an error that says what to use instead. The aliases in the bindings use
`warn_deprecated` in four forms: a property (`selection.Strategy.elitsm`, and
`Modules.repelling_restart`, which maps to `repelling_type`, #195), a module `__getattr__`
(`selection.Elitsm`), a forwarding function (`repelling.euclidian`), and an extra `__init__`
overload with an old keyword (`SequentialSelection(seq_cuttoff_factor=...)`). In Python,
`modcma/c_maes/utils.py` forwards the old helpers with a warning, `set_module` (and so
`settings_from_dict`, `fmin`) accepts `repelling_restart` with a warning at the first frame outside
the package (`_warn_deprecated`), and `modcma/__init__.py` raises
for the names of the removed pure-Python implementation (`_REMOVED`). `tests/test_c_deprecated.py`
checks each warning and that it points at the caller.

### The generated files

| file | generated by | from | checked by |
|---|---|---|---|
| `modcma/c_maes/cmaescpp/*.pyi` | `python tools/gen_stubs.py` (`nanobind.stubgen`; `_internal` separately) | the installed extension | `tests/test_c_stubs.py` (docstrings), the CI job `types` (pyright) |
| the option tables of the guide, between `<!-- options: EnumName -->` and `<!-- /options -->` | `python tools/gen_docs.py` | `options.pyi` | `gen_docs.py --check`: `tests/test_c_stubs.py` and the CI job `docs` |

The API reference of the site is read from the stubs, so a docstring reaches the site only after
`gen_stubs.py`. `gen_stubs.py` needs nanobind in the environment
(`uv pip install --python .venv/bin/python nanobind==<the pinned version>`).

**The docstring rule**: every bound name has a numpy-style docstring, each overload of `__init__`
and each enum value too. `tests/test_c_stubs.py` parses the committed stubs and lists every public
class, function and attribute without one.

**The API comparison**: `tests/api_dump.py` records every name, argument and default of the
extension; the reference `tests/data/api/pybind11.json` is the API of the release 1.2.0 (the
dump of its wheel from PyPI, #195; before #195 it was the pybind11 API of commit 41f7544, 46
commits after the release). `python -m tests.api_dump compare` reports what the extension
lacks: a missing name, a property that became read-only, an overload that no current overload
accepts, missing enum members. Additions are allowed. An accepted difference goes into the dict
`ACCEPTED` in `tests/api_dump.py`, keyed by the exact message, with the reason: `"internal: ..."`
for the internals, which may change without deprecation, or what replaced the name.
`tests/test_c_api_dump.py` runs the comparison, and also fails on an `ACCEPTED` entry that no longer
occurs.

## How to change it

### Bind a member of an existing class

1. `.def_rw("name", &Class::name, "docstring")` for a plain member; `def_prop_rw` with a setter
   that keeps the object consistent for a member that others depend on (`Parameters.mu` and
   `lamb` call `resize_population`, #212); `def_prop_rw` with `bool_getter`/`bool_setter` for a
   bool; `def_ro` (with `nb::name("name")`, so that errors name
   the field) for one that must not be assigned.
2. Rebuild (`uv pip install --python .venv/bin/python -e .`), run `python tools/gen_stubs.py`, and
   commit the stubs with the change.
3. A member that changes during a run is also saved ([Saving and resuming runs](serialization.md)).
4. A test, and a line in the changelog.

### Bind a new class of a module

As `TPAInPlace` was: in `define_mutation`, `nb::class_<TPAInPlace, Strategy>(m, "TPAInPlace", doc)`
with its members and the shared constructor (`strategy_init`), and
`def_pickle<TPAInPlace, Strategy>()`. Without `def_pickle` the object appears in Python as its base
class, and pickling it on its own raises `TypeError` ("its C++ type has no Python class"). The class
also needs an entry in the serialization's registry. `test_every_module_option`
(`tests/test_c_pickle.py`) catches a missing piece for a new option.

### Rename a user-facing name

Bind the new name, and keep the old one as an alias in one of the four forms above, with
`warn_deprecated("old is deprecated; use new")`. Add a test to `tests/test_c_deprecated.py`, an
`ACCEPTED` entry if `api_dump compare` reports the old name, a row in the table of
`docs/migration.md`, a line in the changelog, and regenerate the stubs. An internal name (a method
of a module object) may change without an alias: its `ACCEPTED` reason is `"internal: ..."`.

### Add an option to an enum of `Modules`

1. Append the value last in `include/modules.hpp`, with its name in `include/to_string.hpp`.
2. Its `case` in the factory of its family. The factories have a `default:` that falls through to
   the default option (`mutation::get` to CSA, `matrix_adaptation::get` to COVARIANCE), so a missing
   `case` silently gives the default.
3. Its defaults: a new step-size adaptation needs its `case` in `get_default_cs` and
   `get_default_damps` (`src/weights.cpp`), whose `default:` gives other rules' values, and the
   docstrings of `Weights.cs` and `Weights.damps` in `bindings/parameters.cpp`, which list the
   value per rule.
4. `.value("NAME", Enum::NAME, "docstring")` in `define_options` (`bindings/module.cpp`), and the
   binding of its class, if any (above).
5. The new last value in `io(parameters::Modules &)` in `src/serialization.cpp`.
6. `gen_stubs.py`, then `gen_docs.py` (the option table of its guide page).
7. `get_all_module_options` picks the option up. The conditions of `get_configspace` in
   `modcma/c_maes/__init__.py` (`_INACTIVE_FOR` maps each hyperparameter, such as `damps`, to the
   options under which it is unused; the tables next to it) change when the new option leaves a
   hyperparameter unused, or uses one; `tests/test_c_tuning.py` mirrors them.
8. `tools/count_variants.py` and the counts of variants in `docs/guide/modules.md`
   (`tests/test_c_variant_count.py` checks that they agree).
9. The user docs: the guide page of its family, the deep dive, the compatibility page, the
   changelog; and the golden fixtures, regenerated with the new runs ([The test tiers](testing.md)).

## When it breaks

### `test_every_public_name_has_a_docstring` fails

The subtest names the stub file, and the assertion lists the names (`['Foo.bar', ...] != []`). Add
the docstrings in `bindings/*.cpp`, never in the `.pyi`, and regenerate the stubs.

### `test_the_reference_api_is_kept` fails

It lists the differences from 1.x (`missing: cmaescpp.parameters.Settings.budget`). Restore the
name, add a deprecated alias, or, for an internal name or an accepted break, an `ACCEPTED` entry
with the reason. `test_every_accepted_difference_occurs` fails on an entry that is no longer needed:
remove it. Never run `python -m tests.api_dump write` without `--output`: it overwrites the
reference.

### `TypeError: incompatible function arguments`

nanobind found no overload for the Python types. The usual causes: a list where an Eigen argument
needs a numpy array, `0`/`1` or `numpy.bool_` for a plain `bool` (only the `to_bool` setters accept
`numpy.bool_`), a keyword-only argument given by position, `None` for a required value. A setter's
message starts with `(): incompatible ...`, without the name of the property.

### The stubs are stale

No test compares the committed stubs with the extension: after a change of the bindings, run
`tools/gen_stubs.py` and look at `git diff modcma/c_maes/cmaescpp`. The CI job `docs` fails on stale
option tables (`out of date: docs/...`).

### A Python object outlives what it should

`NB_MODULE` turns off nanobind's leak warnings (`nb::set_leak_warnings(false)`): Python objects
owned from C++ (a restart criterion written in Python, a captured Python function) live until the
end of the process. To look for a real leak, remove that line locally and rebuild.
