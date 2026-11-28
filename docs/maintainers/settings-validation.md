# Settings validation

`parameters::Settings` (`include/settings.hpp`, header-only) checks every value it is given, and
adjusts combinations of modules that do not fit together. The principle is to reject only what is
invalid or would crash, with a message that names the fields and their values, and to allow every
other combination as an experiment, also one that works badly; the
[compatibility](../guide/compatibility.md) page documents those. This page explains where each
check runs, what is adjusted, and how to add a setting or a check. The user's view is on the page
[Settings](../guide/settings.md).

## How it works

### Three places, two kinds of check

There are checks of **one field** (a length, NaN, a sign, a range) and checks **between fields**
(the box, μ against λ, the budget against the first generation). They run in three places:

| where | checks | when |
|---|---|---|
| the constructor of `Settings` | each field (`require_fields`), then the adjustments, then between fields (`require_consistent`) | creating `Settings` |
| the setters `set_*` | their own field only (`require_lambda0`, `require_lb`, ...), then they recompute what is derived from it | changing a field later; the Python properties call them |
| `Settings::require_valid` | each field and between fields | when an optimizer is created: `Parameters` calls it before it builds anything (`valid()` in `src/parameters.cpp`) |

The setters check only their own field so that fields can be set in any order, through states that
are inconsistent for a moment (a new `lb` before the new `ub`). The checks between fields wait for
`require_valid`, when the settings are used. Every check throws `std::invalid_argument` with a
message that starts with `Settings:`, a `ValueError` in Python.

A few checks live where the information is: `Settings::set_C0` checks C0 (and the constructor of
`Parameters` checks it again, since C++ code can assign the field directly);
`mapping::CoordinateMapping` reports an index of an integer variable that is out of range;
`Parameters::resize_population` rejects μ < 1 or μ > λ (the Python setters of `Parameters.mu`
and `lamb` call it, #212); `require_consistent` also rejects `sampler=SOBOL` above d = 1111, the
table of the Sobol sequence (#199).

### What is adjusted

Only the constructor adjusts, in this order:

1. With λ = 1, PAIRWISE becomes NONE (before the next rule, which would make λ even).
2. PAIRWISE with an odd λ: λ increases by one.
3. μ, when it was not given, is the default of the final λ and the modules (`default_mu0`).
4. NATURAL_GRADIENT with `active` and the DEFAULT weights uses the utilities (`weights` UTILITY);
   UTILITY turns `active` on;
   NONE and CMSA turn it off.
5. λ = 1 makes the (1+1)-ES (`one_plus_one`): elitism, equal weights, the success rule, no active
   update, no sequential selection, and RESTART instead of IPOP or BIPOP.
6. COVARIANCE without CSA becomes COVARIANCE_NO_EIGV, unless `always_compute_eigv`.

The reason for each is in the comment above it, with its issue. The list for users is on the
[compatibility](../guide/compatibility.md#combinations-that-are-adjusted) page. Changing
`settings.modules` in place, or `lambda0` with its setter, does not run the adjustments again.
`require_consistent` then rejects only the combinations of λ: λ = 1 against `one_plus_one`, and an
odd λ with PAIRWISE. The other combinations that the constructor would have adjusted (`active`
with NONE or CMSA, COVARIANCE without CSA, ...) are not checked: the optimizer is built with the
modules as they are.

### What is derived

Some fields are derived and recomputed by the setters: `update_bounds()` computes `db`, `diameter`,
`volume`, `has_bounds` and `center` from `lb`, `ub` and `sigma0`; `mu0` follows `lambda0` until it
is given (`mu0_given`); `mu_for(lambda)` gives μ of a population that a restart changed. Assigning a
field directly in C++ skips the setter and the recomputation, but not `require_valid`.

### The Python side

The bindings (`bindings/parameters.cpp`) map the keyword arguments of `Settings(...)` to the C++
constructor and bind each field as a property whose setter is the C++ `set_*`. `modules` is a
read-only property, whose fields can still be changed in place. `settings_from_dict` and
`settings_from_config` (`modcma/c_maes/__init__.py`) split their keywords into module options
(`set_module`) and arguments of the constructor; they add no checks. `get_configspace` has
conditions of its own, which keep a sampled configuration from setting options that have no effect
(the tables `_INACTIVE_FOR` and the like); they do not reject anything that `Settings` accepts.

## How to change it

### Add a setting

1. The field, its default in the constructor's initializer list, and the argument of the
   constructor (append it: Python passes them by keyword, C++ by position).
2. A static `require_<field>` for the checks of the field alone, called from `require_fields`, and a
   setter `set_<field>` that calls it and recomputes what is derived from the field.
3. A check between fields, if any, in `require_consistent`, with a message that names both fields
   and their values.
4. The binding in `bindings/parameters.cpp` (the constructor argument and a property with the
   setter, each with a docstring), then the stubs ([The bindings](bindings.md)).
5. The serialization: a line in `io(parameters::Settings &)`
   ([Saving and resuming runs](serialization.md)).
6. The user docs: the page [Settings](../guide/settings.md), the changelog.

### Add a check

Ask first whether the value is invalid or would crash, or only works badly. Only the first is
rejected; a combination that works badly is allowed, and documented on the compatibility page with
the measurement. A rejected value that a user could reasonably give is a decision for the
maintainer. Put the check where it can be made: a field alone in its `require_<field>`, between
fields in `require_consistent`. Add a test that the message names the fields
(`tests/test_c_robustness.py` has the tests of invalid settings).

### Add an adjustment

An adjustment changes what the user asked for, so it is rare: a combination that cannot run as
asked, and has one obvious meaning. It goes into the constructor, in the order above, with a comment
that gives the reason and the issue, and a row on the compatibility page. A setter that could
create the combination later needs a check in `require_consistent` that rejects it.

## When it breaks

### A setting is rejected

The message names the check: a field alone comes from its `require_<field>` (also when raised by a
setter); a message with two fields (`mu0 = ... exceeds lambda0 = ...`,
`budget ... is smaller than the first generation ...`) comes from `require_consistent`, at
construction or when an optimizer is
created. A combination that worked when the `Settings` were created and fails when the optimizer is
created was changed in between: a setter, or `modules` changed in place.

### A module is not the one that was asked for

The constructor adjusted it: compare the argument with `settings.modules` after construction, and
see the adjustments above.

### The budget check of the first generation

`require_consistent` counts the points of the first generation itself: λ, TPA's two points, and the
final center of mass. It does not call `Parameters::reserved_points()` (there are no modules yet),
so a new module with extra points per generation must be added there too
([The generation and ask–tell](generation.md#the-budget)).
