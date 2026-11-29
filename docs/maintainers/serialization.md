# Saving and resuming runs

A run can be saved at any point, between `ask()` and `tell()` too, and the loaded optimizer
continues with the same numbers as the run that was not interrupted (#91). Python's `pickle` and
`copy` use the same bytes as the C++ functions `serialization::save` and `serialization::load`.
This page explains the code behind that: `include/serialization.hpp` (the interface) and
`src/serialization.cpp` (everything else). What is saved, seen from the user, is on the page
[Saving and resuming a run](../guide/checkpointing.md).

## How it works

### One function per class

Every class with state has one function, `io(a, x)`, that lists its members in the order they are
written. All of them are static members of the struct `serialization::Access`, which the classes
with private members name as a friend (`friend struct serialization::Access;`). The argument `a` is
a `Writer` when saving and a `Reader` when loading. Both have the same methods, so one line both
writes a member and reads it back:

```cpp
template <typename A> static void io(A &a, mutation::TPA &s)
{
    io(a, static_cast<mutation::Strategy &>(s)); // the members of the base class first
    for (Float *f : {&s.a_tpa, &s.b_tpa, &s.rank_tpa, &s.sigma_old})
        a.f64(*f);
}
```

With a `Writer`, `a.f64(x)` appends the 8 bytes of `x`; with a `Reader`, it reads 8 bytes into
`x`. Saving and loading cannot disagree about the order of the members, because there is only one
list.

The methods of `Writer` and `Reader`:

| method | bytes |
|---|---|
| `u64`, `i64` | 64-bit integers, little-endian; `i64` for signed ones (`int`, `Eigen::Index`). The 8- and 32-bit methods have no form that reads into a member: they serve the header, the flags and the generators |
| `f64` | a double with all its bits |
| `flag` | a bool as one byte, 0 or 1 |
| `size` | a `size_t` as 8 bytes; the largest `size_t` (the sentinel "no limit") as the largest 64-bit value, so that a state moves between 32- and 64-bit platforms |
| `str` | a size, then the characters |
| `vec`, `mat`, `floats`, `ints` | the length (a matrix: rows, then columns), then the elements; a matrix in column order. `vec(v, n, name)` and `mat(m, rows, cols, name)` also check the shape when loading |
| `enumeration(e, last, name)` | one byte; the `Reader` rejects a value above `last` |
| `opt(value, f)` | a flag, then the value through `f` |
| `list(values, f)` | the length, then each element through `f` |
| `generator(g)` | a random generator: see below |
| `check(condition, what)` | nothing when saving; when loading, a failed condition raises `Error` |

`Access` has three helpers for members that are pointers:

* **`poly(a, x, what)`** for a module, a `std::shared_ptr` to a polymorphic base class. It writes a
  *tag*, the name of the object's own type (`"CSA"`, `"CovarianceAdaptation"`), then the object;
  an empty tag is a null pointer. When loading, it reads the tag and creates an object of that
  type. `what` names the member in error messages.
* **`required(a, x, what)`**: `poly` for a sampler that wraps another sampler, which cannot be null.
* **`nullable(a, x)`** for a pointer to an object that is not a module (`Parameters::selection`,
  `Parameters::coordinate_mapping`): a flag, then the object.

### The layout of a state

A state is a header, the object, and a checksum:

| bytes | contents |
|---|---|
| 8 | the magic number `MODCMAST` |
| 4 | `serialization::format_version` |
| 8 + n | the kind of object, a string: `"ModularCMAES"`, `"Settings"`, `"mutation.Strategy"`, ... (`detail::Kind`) |
| ... | the object |
| 4 | the CRC-32 of everything before it (the CRC of `zlib.crc32`) |

The object of a `ModularCMAES` is laid out as its `io()` functions call each other:

```text
ModularCMAES
├── Parameters
│   ├── generator                 the 624 words of the Mersenne Twister (see below)
│   ├── successful_adaptation, lambda, mu
│   ├── settings                  Settings, with its Modules
│   ├── stats                     Stats, with the best solutions and the record of each run
│   ├── sampler                   tag, object; a wrapper holds the sampler it wraps (tag, object)
│   ├── weights, pop, old_pop
│   ├── criteria                  a list of restart criteria, each a tag and an object
│   ├── adaptation                tag, dimension, object
│   ├── mutation                  tag, object, with its parts tc, sq and ss (tag, object each)
│   ├── selection                 flag, then pairwise and elitsm (tag, object each)
│   ├── restart_strategy, bounds, repelling, center_placement     tag, object each
│   ├── coordinate_mapping        flag, object
│   └── restart_sigma
└── the generation in progress: next, batch, n_pending, requests, next_individual, ended,
    steps_skipped, end_reasons, gradient_open
```

The `io()` functions are in this order in `src/serialization.cpp`, grouped by module, with the
registries of the module types at the end of `Access`, and `save()` and `load()` after it.

### Where saving and loading differ

Nearly all the code serves both directions. It differs in six places, and when a state does not
load, or does not save to the same bytes after loading, these are the places to look first:

1. **The methods of `Writer` and `Reader`** themselves.
2. **`header()` and `create()`.** Saving writes `header(w, x)`, then `io(w, x)`
   (`Access::save_object`). Loading creates the object with `create<T>(r)`, then reads its members
   into it with `io(r, *x)` (`Access::load_object`). Most classes are created with placeholder
   arguments, which `io()` then overwrites (`create()` lists them: a dimension of 1, empty
   vectors, `Parameters` without modules). Three classes cannot be created without part of their
   state, so `header()` writes that part before the members: the matrix adaptations (their
   dimension, which sizes their buffers), `sampling::Sobol` (the dimension and the size of its
   cache: the points of the cache are not saved but computed again) and `sampling::Orthogonal`
   (the dimension, the sampler it wraps, the number of samples per generation).
3. **`poly()` and `nullable()`**, which create the object when loading. Saving looks up the tag in
   the registry of the base class by the object's C++ type (`write_poly`); loading looks up the
   type by the tag (`read_poly`).
4. **The blocks `if constexpr (A::loading)`** in `io()`: the checks of a state that hold between
   members (the shapes of the matrices of a population, the requests of `ask()`), and state that is
   built again instead of read (the two halves of `restart::SplitMedian`).
5. **The random generators.** The `Writer` remembers each generator it has written, by address;
   a generator is written once (kind 3, its state), and later references to it by number (kind 2).
   The `Reader` keeps the generators it has read in a list. So objects that share a generator, as
   the modules of one optimizer do, share one after loading. The global generator
   (`rng::GENERATOR`) is written as kind 1, without its state: an object that drew from it draws
   from the global generator of the loading process. The state of an `std::mt19937` is written as
   the 624 words of the C++ standard's representation, which `generator_state` recovers from the
   generator's output; `set_generator_state` sets them with a seed sequence. A state written with
   libstdc++ therefore loads with libc++ and MSVC's library.
6. **`save()` and `load()`**, at the end of the file: the header (the magic number, the version,
   the kind of object), the checksum, and the check that no bytes are left after the object.

### Classes that use their base class's `io()`

The registry of a base class (`Access::registry`) has one entry per type:
`entry<CSA, Strategy>("CSA")`. The entry's write function calls `io(a, static_cast<CSA &>(x))`,
and C++ overload resolution picks the `io()` of the most derived base class that has one. These
classes have no `io()` of their own:

| `io()` of | also saves |
|---|---|
| `mutation::Strategy` | `CSA`, `MXNES`, `LPXNES`, `SR` |
| `restart::Criterion` | `MinSigma`, `UnableToAdapt`, `ConditionC`, `NoEffectAxis`, `NoEffectCoord`, `TooMuchRepelling` |
| `restart::Strategy` | the base class (restart strategies NONE, RESTART, STOP) |
| `bounds::BoundCorrection` | `NoCorrection`, `Resample`, `Mirror`, `Saturate`, `Toroidal` |
| `repelling::Repelling` | the base class, `NoRepelling`, `CoverageRepelling` |
| `matrix_adaptation::CovarianceAdaptation` | `CovarianceNoEigvAdaptation` |
| `sampling::Random<D>` | `Gaussian`, `Uniform` |
| `sampling::SampleTransformer` | the transformers but `GaussianTransformer` |
| `ThresholdConvergence`, `SequentialSelection`, `SigmaSampler` | their `No...` variants |
| `selection::Pairwise`, `selection::Elitsm`, `center::Placement` (empty) | `NoPairwise`, `NoElitsm`, every center placement |

**A member added to one of the classes in the right column is not saved**, and nothing fails to
compile. It is saved once the class gets an `io()` of its own that calls its base class's first.
Every step-size adaptation derives from `mutation::Strategy` directly, so its `io()` calls
`Strategy`'s.

### What is not saved

A member that is not written is named in a comment "Not saved" above the `io()` of its class, with
the reason:

* buffers that are written before they are read (`scratch_vector`, the workspaces of the
  decompositions, the buffers of the Woodbury update, `ModularCMAES::values`);
* values that are computed again: the points of the Sobol cache (from a `sobol::State` of their
  own, #200), the halves of a running median;
* outside the objects: the objective, the namespace `constants` and the static tolerances of the
  restart criteria (a run continues with the values of the process that loads it), and the state of
  the global generator.

A `Population` is saved with all the columns of its matrices, also those past `pop.n`: they hold
the points that elitism dropped (`n_pool`), and a state is then the same for the same run.

### Format versions

`format_version` is 1. The `Reader` knows the version of the state it reads (`Reader::version`),
and `load()` rejects a state of a newer version. The record of format 1 is
`tests/data/states/format1.xz`: 218 states written with the code of master 52079ed, before the
serialization was rewritten as one `io()` per class (#192). `tests/test_c_state_format.py` loads
each and checks that it saves to the same bytes. The file is never regenerated.

What changes the format, and what does not:

* **A change to what an existing `io()` writes** (a member added, removed, reordered, or written
  with another method) changes the bytes of every state that holds the class. That is a new format
  version.
* **A new type with a new tag** does not: no older state holds the tag. The tag of the base
  `repelling::Repelling` was added this way (#192); the comment at its registry entry says so.
* **A new value appended to an enum of `Modules`** does not either, once `io(Modules)` names it as
  the last value: older states hold only the values below it.

## How to change it

### Add a member to a class

1. **Find the class's `io()`** in `src/serialization.cpp`. If the class has none, it is saved by its
   base class's: see the table above, and give it one:

    ```cpp
    template <typename A> static void io(A &a, mutation::CSA &s)
    {
        io(a, static_cast<mutation::Strategy &>(s));
        a.f64(s.new_member);
    }
    ```

2. **Write the member with the method of its type**: `a.f64`, `a.size`, `a.flag`, `a.vec`, ...;
   `poly(a, x.member, "name")` for a module; `a.generator(x.member)` for a generator. A member
   whose value must hold a condition gets an `a.check(...)` after it.
3. **Or name it in the "Not saved" comment**, with the reason, when it is a buffer written before
   it is read, or a value computed again from saved members.
4. **A private member** needs `friend struct serialization::Access;` in its class.
5. **A member that the constructor needs** (a size that allocates) goes into `header()` and
   `create()`, as the dimension of the matrix adaptations does.
6. **The format.** Steps 1 and 2 change the bytes of the class: increase `format_version`, and make
   the `Reader` read the states of the older versions. No `io()` reads an older version yet; the
   first new version sets the pattern. A sketch, for a member that version 2 adds:

    ```cpp
    if constexpr (A::loading)
    {
        if (a.version >= 2) // a state of version 1 keeps the value of create()
            a.f64(s.new_member);
    }
    else
        a.f64(s.new_member); // a Writer always writes the newest version
    ```

    Three tests hard-code the version and need an edit by hand:
    `test_a_loaded_state_saves_to_the_same_bytes` in `tests/test_c_state_format.py` (it asserts
    version 1 and compares the bytes; after a new version it checks only that format-1 states load,
    as its docstring says), and `TestStateErrors.test_format` and `test_newer_format` in
    `tests/test_c_pickle.py` (the version written, and a state of version 2 that must count as
    newer). The user guide's page on saving and resuming says which versions load.
7. **Run the checks** (below): `tests/test_c_pickle.py`, `tests/test_c_state_format.py`, and
   `python -m tests.golden check --drivers resume`.

### Add a class of a module

1. **An entry in the registry of its base class**, at the end of `Access`:
   `entry<NewClass, Base>("NewClass")`. The tag is part of the format: a tag is never renamed or
   reused, since older states hold it.
2. **`create()`**: if the constructor takes arguments, a branch with placeholder arguments (or, when
   it needs part of the state, a part in `header()` and `create()`).
3. **`io()`**, if the class has members of its own; it calls its base class's `io()` first.
4. **The bindings**: `def_pickle<NewClass, Base>()` next to the class's binding (as
   `def_pickle<TPAInPlace, Strategy>()` in `bindings/algorithm.cpp`), so that the object can be
   pickled on its own.

Without step 1, saving an optimizer that holds the new class raises `std::invalid_argument`
("cannot save a ... of type ...: it is not a type of the library"), a `TypeError` in Python.
`test_every_module_option` in `tests/test_c_pickle.py` pickles every option of every module, so it
fails until the entry exists.

### Add an option to an enum of `Modules`

`io(parameters::Modules)` passes each enum's last value to `a.enumeration`. Change it to the new
last value; otherwise a state with the new value fails to load ("... has the unknown value ...").
The format version stays.

## When it breaks

### A state does not load

Every error is a `serialization::Error`, a `ValueError` in Python, with a message that starts with
`modcma state:`. Errors found in the object (`Reader::fail`) also say where reading stopped:

```text
modcma state: corrupted: the cutoff factor of sequential selection is not finite or below 1;
at byte 6226 of the state, in ModularCMAES > step-size adaptation 'CSA' > sequential selection
'NoSequentialSelection'
```

(One line in the real message. It came from a state whose cutoff factor was set to 0.5 by hand,
with the checksum recomputed.)

* **The problem**: here a failed `a.check()` in the `io()` of `mutation::SequentialSelection`.
* **The byte**: where reading stopped, counted from the start of the state, the magic number
  included. In Python, `state.find(b"NoSequentialSelection")` locates a tag in the bytes.
* **The path**: the kind of the state, then each module being read when reading stopped, by the
  name that `poly()` gives it and its tag. Objects that are not modules (Settings, a population,
  the weights) add nothing to the path.

Both say where reading stopped, which is not always where the cause is. A failed `a.check()` names
its cause. A read that went out of step (the `Reader` reads a member that the `Writer` did not write
there) goes on reading other bytes as the following members, and fails later, at a length or a flag
that makes no sense, possibly after the module has been left: the path then ends at
`ModularCMAES`. Look at the module whose tag comes last before the byte,
`state.rfind(b"CSA", 0, byte)` for each candidate tag, and at its `io()`.

| message | meaning | look at |
|---|---|---|
| `corrupted or truncated: the checksum does not match` | the bytes changed after saving; nothing was read | how the state was stored or sent |
| `not a modcma state`, `the state holds a Settings, not a ModularCMAES` | the wrong bytes, or the wrong class to load them | the caller |
| `written by a newer modcma, in format version 2` | a newer format | update modcma |
| `unknown step-size adaptation type 'X' (written by a newer modcma?)` | a tag that the registry does not have | the registry: a renamed or removed entry |
| `truncated: the data ends in the middle of the object` | the `Reader` reads more than the `Writer` wrote | the six places where saving and loading differ |
| `corrupted: 8 bytes after the object` | the `Reader` reads less than the `Writer` wrote | the same |
| `corrupted: a length of N exceeds the data`, `a matrix of R x C exceeds the data`, `a boolean is N`, `X has the unknown value N` | the `Reader` read bytes that are not what it expects: almost always a read out of step | the module whose tag comes last before the byte; the six places |
| `corrupted: ...` (another text) | a failed `a.check()` | the `io()` with that text |

A state written by the same build should always load. If it does not, saving and loading disagree,
almost always in one of the six places above: a member written in one direction only, a branch on
`A::loading` that reads something else, or a `create()` that sizes an object differently from what
`io()` reads.

### A resumed run differs

The resume check runs every golden configuration with a pickle round trip at many points and
compares the trajectories with the golden fixture:

```text
python -m tests.golden check --drivers resume
python -m tests.golden check --drivers pickle_asktell --only special/repelling_coverage
```

Without a fixture for your toolchain it prints `SKIP` and exits 0. The unit tests run a subset:
`TestResumeGoldenSubset` in `tests/test_c_pickle.py` takes the 97 `pair/` runs of the golden fixture
and 13 special and constants runs, with budgets of at most 2000, lets the three resume drivers take
turns, and compares with the same runs uninterrupted, on every platform and without a fixture. The
full check runs only by hand: run it after a change to a class with state. Its three drivers locate
the missing state:

| what fails | the round trip | the missing member lives |
|---|---|---|
| all three drivers | (each of the below) | in state that every generation uses: a module's member, a counter |
| only `pickle` | before every generation | between generations |
| only `pickle_asktell` | between every `ask()` and `tell()`: also between the batches of sequential selection, while TPA's points wait for their values, and between the hill-valley points of a restart | within a generation: the generation in progress, the archive update of repelling, a module's state during sampling |
| only `pickle_steps` | between the steps of the 1.x API (after `mutate()`, `select()` and `recombine()`) | between the end of the population and the update |

A mismatch names the run, the driver and the checkpoint (every 10 generations) in whose generations
the first difference lies. A difference that appears long after the round trip points to a counter
or a periodic event that the loaded run gets wrong: the lazy eigendecomposition
(`stats.last_update`), the exact recomputation of `M_inv` (`inverse_recompute_interval`), a restart
criterion's history, a restart.

To find the generation, resume once, at the point where the driver does, and compare with the run
that was not interrupted:

```python
import pickle
import warnings

import numpy as np

import modcma


def sphere(x):
    return float(np.sum(x**2))


def trajectory(make, n, resume=None):
    """The mean and the step size after each of n generations, run by ask-tell. resume=(g, k): a
    pickle round trip between the k-th ask() and its tell() in generation g (counted from 0)"""
    es, out = make(), []
    for t in range(n):
        k = 0
        while True:
            X = es.ask()
            if resume == (t, k):
                es = pickle.loads(pickle.dumps(es))
            k += 1
            if es.tell([sphere(x) for x in X]):
                break
        out.append((es.p.adaptation.m.copy(), es.p.mutation.sigma))
    return out


def first_difference(make, resume, n=30):
    """The first generation (from 1) whose mean or step size differs after the round trip, or None"""
    reference, resumed = trajectory(make, n), trajectory(make, n, resume)
    for t, ((m1, s1), (m2, s2)) in enumerate(zip(reference, resumed), start=1):
        if s1 != s2 or not np.array_equal(m1, m2):
            return t
    return None


def make():
    settings = modcma.settings_from_dict(5, budget=3000, seed=1, ssa="TPA", sequential_selection=True)
    return modcma.ModularCMAES(settings)


# A round trip after the first, second and third ask() of generation 10, each before its tell()
# (a k past the last ask() of that generation makes no round trip)
print([first_difference(make, (10, k)) for k in range(3)])  # [None, None, None]
```

Then compare the attributes of every part of the optimizer right after loading. A member that is
not saved keeps the value that `create()` gave it:

```python
def differences(a, b):
    """The public attributes (numbers and arrays) in which two objects differ"""
    found = []
    for name in dir(a):
        if name.startswith("_"):
            continue
        try:
            with warnings.catch_warnings():  # dir() lists the deprecated aliases too
                warnings.simplefilter("ignore", DeprecationWarning)
                x, y = getattr(a, name), getattr(b, name)
        except Exception:
            continue
        if isinstance(x, (bool, int, float, np.ndarray)):
            if not np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True):
                found.append(name)
    return found


def compare(es, loaded):
    """differences() for every module and value of the optimizer's parameters"""
    parts = ["sampler", "adaptation", "mutation", "selection", "restart_strategy", "bounds",
             "repelling", "center_placement", "weights", "stats", "pop", "old_pop", "settings"]
    for part in parts:
        found = differences(getattr(es.p, part), getattr(loaded.p, part))
        if found:
            print(part, found)
    for a, b in zip(es.p.criteria.items, loaded.p.criteria.items):
        if differences(a, b):
            print("criterion", a.name, differences(a, b))


es = make()
for _ in range(10):  # ten generations
    while not es.tell([sphere(x) for x in es.ask()]):
        pass
es.ask()  # between ask() and tell(), as the driver pickle_asktell
compare(es, pickle.loads(pickle.dumps(es)))  # prints nothing: nothing is lost
```

With a member lost on loading (simulated by overwriting `es.p.adaptation.pc` and
`es.p.mutation.sigma_old` after `pickle.loads`), `compare` prints `adaptation ['pc']` and
`mutation ['sigma_old']`, and `first_difference` gives 12 for the round trips at the first and
second `ask()` of generation 10. A member that is not bound to Python does not show in `compare`:
compare it in C++ (a debugger, or a temporary print), starting with the members added most recently
(`git log -p include/`) and the classes that use their base class's `io()`.

### A state of format 1 no longer loads

`tests/test_c_state_format.py` fails when a state of `format1.xz` does not load, or does not save to
the same bytes. If the change to an `io()` was meant, it needs a new format version (see "Add a
member to a class"). If it was not, the bytes of a class changed by accident: a member moved, or
written with another method. The same bytes are a matter of the method, not of the C++ type:
`AdaptiveRepelling::last_restart_evaluations` became a `size_t` in #192 and is written with
`a.size`, which writes the same 8 bytes as `a.i64` did for the counts it can hold.
`python -m tests.test_c_state_format write <path>` writes the states of the current code to
another file, to compare with the record (`read(<path>)` in the same module). Always give the path:
without one, `write` overwrites the record, `tests/data/states/format1.xz`.
