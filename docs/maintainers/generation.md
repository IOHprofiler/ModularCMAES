# The generation and ask–tell

A generation of modcma is a fixed sequence of steps in `ModularCMAES::advance()`
(`include/c_maes.hpp`, `src/c_maes.cpp`). The steps queue the points whose objective values they
need, and wait until `tell()` gives them. Every way of running the optimizer (`run()`, `step()`,
ask–tell, the 1.x steps) goes through this one sequence, and that is why they all give the same
results. This page explains the sequence, the points it queues, the budget, and how to add a module
that needs objective values. What `ask()` returns, seen from the user, is on the page
[Ask–tell](../getting-started/ask-tell.md).

## How it works

### The steps

`advance()` is a loop over a `switch` on the member `next`, of the enum `ModularCMAES::Step`. A step
does its work and sets `next`. When it has queued points, the loop ends and `advance()` returns;
the step in `next` runs once all the queued points have their values. The diagram of the steps is on
the [overview page](index.md#one-generation-end-to-end).

| step | what happens | what it calls |
|---|---|---|
| **BEGIN** | Checks the stop conditions; when one holds, the run ends and its center of mass is queued (next END), or, when it has ended already (the optimizer has stopped), throws `std::runtime_error` (#204). Otherwise the last population becomes `old_pop`; when a restart criterion is met, the run ends and its center of mass is queued (next RESTART). Otherwise next SAMPLE. | `stop_flags`, `Parameters::begin_generation`, `restart::Strategy::update`, `Parameters::end_run` |
| **END** | The center of mass has its value: the optimizer has stopped (`ended`). | |
| **RESTART** | Queues the hill-valley points of the repelling archive, one at a time; then starts the new run. | `Repelling::has_query`, `query_point`; `Parameters::finish_restart` |
| **SAMPLE** | Starts the population, samples and queues its first batch, then TPA's points. | `mutation::Strategy::begin_population`, `sample_batch_from`, `n_extra_points_due`, `extra_points` |
| **POPULATION** | Queues the next batch, until every individual has its value. | `mutation::Strategy::sample_batch_from` |
| **SELECT** | Elitism, pairwise selection, the sort; the best solutions into `stats`. | `selection::Strategy::select` |
| **UPDATE** | The mean, the paths, the step size, the matrix, the restart criteria; `stats.t` increases. | `Parameters::recombine`, `Parameters::adapt` |

The details:

* **BEGIN.** The stop conditions (`stop_flags()`) are the target, `max_generations`, a restart
  criterion with `restart_strategy` STOP, and the budget (below); the run ends only once
  (`ended`). Once it has ended, BEGIN throws `std::runtime_error` with `stopped_message()` (which
  stop, which limit to raise): `ask()` raises it, and `step()` and `mutate()` check
  `break_conditions()` first and evaluate nothing (#204). When the stop no longer holds (the
  budget, `max_generations` or `target` of `p->settings` was changed), BEGIN clears `ended` and
  the run continues from the state of the stop. The swap of `pop` and `old_pop` is a swap of the
  buffers, no copy. At a restart the restart strategy gives the step size of the new run (IPOP and
  BIPOP also set λ and μ), and `Parameters::begin_restart` ends the run.
* **END.** `dispatch` passed the value to `Parameters::tell_center_of_mass`, which records the run
  in `stats.centers`; `break_conditions()` now holds, and `advance()` returns `true`.
* **RESTART.** The center's value started the update of the repelling archive
  (`tell_center_of_mass` calls `Repelling::begin_update`, which calls `on_restart`). Each
  hill-valley point depends on the value of the one before (`Repelling::answer`, which calls
  `on_shared_basin` and, after the last test, `on_update_end`). Then `next` becomes SAMPLE and
  `finish_restart` runs: `fit_lambda_to_budget`, `Sampler::reset`, `Weights::init`, new `pop` and
  `old_pop`, a new `mutation` (`mutation::get`), `Adaptation::restart` and `start_from` (C0), the
  center placement, and `Criteria::reset` (each criterion's `on_reset`).
* **SAMPLE.** `begin_population` sets `pop.n` = λ, starts a new block of orthogonal samples
  (`Sampler::begin_generation`), samples the step sizes of the individuals (`pop.S`), computes the
  threshold of threshold convergence, calls `Repelling::prepare_sampling` and then the hook
  `on_population_begin`. The first batch is queued by `queue_population_batch`, TPA's points by
  `queue_extra_points`. A gradient can now be injected (`gradient_open`).
* **POPULATION.** Only sequential selection has more than one batch.
* **SELECT.** Elitism appends the parents; the pool is sorted (with pairwise selection, the winners
  of the mirrored pairs first) and cut to λ; the success of the generation goes into `stats`.
* **UPDATE.** `next` becomes BEGIN first. `Parameters::adapt` calls
  `Adaptation::adapt_evolution_paths`, `mutation::Strategy::adapt`, `Adaptation::adapt_matrix` and
  `Criteria::update`. `advance()` returns `true`: the generation is complete.

How the batch is sampled (`mutation::Strategy::sample_batch`) and where the data of a generation
lives is on the [overview page](index.md#one-generation-end-to-end).

### Queued points and their sources

`queue(k, source, index)` reserves `k` columns of `ModularCMAES::batch` and appends a `Request`:
the source, the first column, the number of points, and a payload for the module (for a batch of
the population, its first individual). The step writes the points into the returned columns.
`ask()` returns the first `n_pending` columns of `batch`; the `requests` say which columns belong to
which source. `batch` grows rarely: it has room for λ points plus `Parameters::reserved_points()`.

`tell(f)` calls `answer(f)`, then `advance()`. `answer()` checks the number of values, then goes
through the requests in the order they were queued. For each, it adds the number of points to
`stats.evaluations` (the only place where evaluations are counted, before the module gets the
values) and calls `dispatch()`, a `switch` over the source:

| `Source` | queued by | the values go to |
|---|---|---|
| `POPULATION` | SAMPLE, POPULATION | `mutation::Strategy::tell_batch`: each value into `pop.f`; sequential selection may end the population (`pop.n` shrinks); after the last individual, `end_population` calls `Repelling::adapt_radii_after_sampling` and the hook `on_population_complete` |
| `EXTRA_POINTS` | SAMPLE | `mutation::Strategy::tell_extra_points` (TPA compares its two values) |
| `CENTER_OF_MASS` | BEGIN | `Parameters::tell_center_of_mass` |
| `HILL_VALLEY` | RESTART | `repelling::Repelling::answer` |

`dispatch()` calls the module that is in place *now*: a module replaced between `ask()` and
`tell()` (from Python) receives the values. After `answer()`, nothing is pending, also when a module
throws (the guard `Clear` in `answer()`).

One generation with TPA, in ask–tell:

```mermaid
sequenceDiagram
    participant C as caller
    participant ES as ModularCMAES
    participant M as p->mutation (TPA)
    C->>ES: ask()
    Note over ES: advance(): BEGIN, SAMPLE
    ES->>M: begin_population, sample_batch_from
    ES->>M: extra_points
    ES-->>C: λ + 2 points
    C->>ES: tell(f)
    Note over ES: answer(): evaluations += λ + 2
    ES->>M: tell_batch (λ values)
    ES->>M: tell_extra_points (2 values)
    Note over ES: advance(): POPULATION, SELECT, UPDATE
    ES-->>C: true: the generation is complete
```

### The points besides the population

* **TPA's two points** (`mutation::TPA`): `n_extra_points()` is 2, `extra_points()` computes them,
  `tell_extra_points()` gets their values. They are queued with the first batch, since they do not
  depend on the population's values. `n_extra_points_due()` is 0 after a generation whose elitist
  selection kept every parent (#179): the mean did not move, so there is nothing to test.
  `TPA_INPLACE` takes its test points from the population (`sample_special`) and queues nothing of
  its own.
* **The batches of sequential selection**: a batch ends at the first individual after which the
  population can stop (`mutation::Strategy::first_stop`), so the population comes in several
  batches. The earliest stop is after ⌊µ · `seq_cutoff_factor`⌋ evaluated individuals
  (`least_evaluated` in `src/mutation.cpp`), with `PAIRWISE` rounded up to an even count (#197).
  Mirrored pairs stay together: the partner of the last individual of a batch is sampled with it
  and queued with the next batch (`partner_sampled`). A pair of the step-size adaptation
  (`special_pair`: `TPA_INPLACE`'s test points, individuals 0 and 1) is never split:
  `Strategy::first_stop` moves a batch end that falls between them after the second, and
  `Strategy::evaluated` does not stop there. When the population stops is decided in
  `Strategy::evaluated` (`SequentialSelection::break_conditions`); the rule is on the page
  [Selection and recombination](../guide/selection.md).
* **The center of mass** ends every run (#111): queued at BEGIN, when the optimizer stops and when
  a restart is due.
* **The hill-valley points** of repelling: queued at RESTART, one at a time.

### The budget

A run does not exceed its budget: once `break_conditions()` holds, `ask()` raises, and `step()`,
`mutate()` and `run()` evaluate nothing (#204). Only a budget lowered during a run can be
exceeded: by the rest of the running generation and the center of mass that ends the run (d = 4,
λ = 8, the budget lowered to the evaluations + 3 between `ask()` and `tell()`: 24 evaluations, and
25 with the center). The checks
reserve, besides λ, two kinds of points: the points that a generation evaluates besides its
population, at most (`Parameters::reserved_points()`, which is `mutation->n_extra_points()`: TPA's
two), and one evaluation for the center of mass that ends the run. TPA's points are reserved in
every generation, also in one that does not evaluate them (#179): the reservation is an upper bound.

| check | where | it holds when |
|---|---|---|
| the budget flag of `stop_flags()`, no restart due | BEGIN | the next generation does not fit: evaluations + λ + reserved points + 1 > budget |
| the budget flag, a restart due | BEGIN | the restart does not fit: `!restart_fits()` |
| `Parameters::restart_fits()` | `stop_flags`, and before each hill-valley point (`Repelling::next_query`) | one more evaluation (the center, or a hill-valley point), the smallest first generation after a restart (`Parameters::min_lambda_after_restart`) with its reserved points, and the new run's center of mass fit |
| `Parameters::fit_lambda_to_budget()` | `finish_restart` | caps λ of the new run at what is left, less the reserved points and the center of mass; μ follows from `Settings::mu_for` |

A module with a fixed number of extra points per generation adds them to `reserved_points()`. A
module with a variable number (the hill-valley tests) checks `restart_fits()` before each point and
stops asking when it does not hold.

### Ask–tell and `run()`, bit for bit

Every way of running the optimizer goes through `advance()` and `answer()`:

* `step()` calls `ask()`, evaluates the queued points (`evaluate()`) and calls `tell()`, until
  `tell()` returns `true`. `run()` (`operator()`) calls `step()` until a break condition holds.
* `mutate()` of the 1.x API calls `advance(true)`, which stops before SELECT, and `answer()`. Then
  `select()`, `recombine()` and `adapt()` call the same functions as SELECT and UPDATE
  (`selection::Strategy::select`, `Parameters::recombine`, `Parameters::adapt`).
* From Python, `run()` and `step()` call the C++ ones. A vectorized objective uses `step_with` in
  `bindings/parameters.cpp`, which repeats `ModularCMAES::step` with `ask()` and `tell()`, so that
  the objective gets each batch as one array.

So the ways of running differ only in who calls the objective. What keeps the results identical:

* **Every random draw happens in code that every driver runs, in the same order**:
  * the steps of `advance()`: the samples at SAMPLE and POPULATION (with the bound correction of
    TPA's points), the restart strategy at BEGIN (BIPOP), the center placement at RESTART;
  * `inject_gradient()`, between `ask()` and `tell()`: it draws when COTN or UNIFORM_RESAMPLE moves
    the gradient point into the box (`BoundCorrection::correct_point`). `step()` and `mutate()` call
    it through `offer_gradient` at the moment an ask–tell caller does, before the first batch is
    evaluated;
  * the constructors, once: the Sobol and Halton samplers and `FastGaussian` draw when they are
    created.

  `answer()` and the modules it calls draw nothing. The order of the draws therefore depends only on
  the steps, not on who evaluates. What breaks this is code that only one driver runs.
* **Evaluations are counted in one place**, `answer()`, before a module gets the values: every
  budget check sees the same count.
* **`tell(f, X)` replaces only the points that differ** from the asked ones, by an exact comparison
  in `Strategy::tell_batch`. Passing back the asked points changes nothing.

### The 1.x steps, gradient injection and errors

* **The 1.x steps.** `mutate()` always completes a generation up to selection (a new one, or the one
  that `ask()` started), then sets `next` to BEGIN: the rest of the generation is the caller's.
  `select()`, `recombine()` and `adapt()` refuse to run while points wait for their values
  (`require_no_generation`, a `std::logic_error`). When `mutate()` evaluated the final center of
  mass instead of a generation, `steps_skipped` makes the three do nothing, so that the 1.x loop
  ends as `run()` does.
* **Gradient injection** (#90). SAMPLE sets `gradient_open`; the first `tell()` closes it.
  `inject_gradient(g)` replaces individual 0 (and its mirrored partner) by the point along −g
  (`Parameters::inject_gradient`) and overwrites those columns of the first request in `batch`.
  `step()` and `mutate()` do this with a gradient function (`offer_gradient`), before the batch is
  evaluated.
* **A module that throws** (a restart criterion written in Python). UPDATE and RESTART set `next`
  before they call code that can throw, so the next `ask()` starts a new generation instead of
  repeating the update. `answer()` leaves nothing pending.

## How to change it

### Add a module that evaluates the objective

No module calls the objective, and no module queues points itself. A module that needs objective
values takes three changes, two of them in `ModularCMAES`:

1. **A source**: a value of `ModularCMAES::Source`, appended last, and its `case` in `dispatch()`,
   which passes the values `f`, the points `X`, and whether `tell(f, X)` gave them to the module
   through `p`. In `src/serialization.cpp`, `io(ModularCMAES &)` names the last value of `Source`
   in `a.enumeration(q.source, ...)`: change it to the new value, or a state saved with a pending
   request of the new source does not load.
2. **A call at its step** in `advance()`: the step asks the module for its points and queues them
   (`queue(k, source)` returns the columns to write; `queue(X, source)` copies points). A module
   whose next point depends on the value of the previous one answers "do I need another point, and
   which?", as repelling's `has_query()` and `query_point()` do; its step then runs again until the
   module is done, as RESTART does. A module that needs the objective at a new moment of the
   generation adds a value to `Step`, also appended last (and named in `io(ModularCMAES &)` when it
   is the new last value), with its `case` in `advance()`.
3. **The budget**: a fixed number of points per generation, the same in every generation of a
   configuration, goes into `Parameters::reserved_points()`, and into the check of the first
   generation in `Settings::require_consistent`, which counts TPA's points itself (it runs before
   the modules exist). A module with a variable number of points checks
   `Parameters::restart_fits()`, or a check of its own, before each point.

The module draws its random numbers when it computes its points, in its step of `advance()`, never
when the values arrive or in code that only one driver runs. It keeps the
state it needs between queuing and receiving the values in members that are saved (see
[Saving and resuming runs](serialization.md)): a run can be pickled between `ask()` and `tell()`.

### Add a hook to a module

A hook needs no change to `advance()`: add a virtual function to the module's base class and call it
where the generation already calls into that family. The step-size adaptation has
`on_population_begin` (from `begin_population`) and `on_population_complete` (from
`end_population`); repelling has `prepare_sampling`, `adapt_radii_after_sampling`, `on_restart`,
`on_shared_basin` and `on_update_end`; restart criteria have `update` (from `Parameters::adapt`) and
`on_reset` (at the start of each run).

### Change what a step does

Put the change into the function that the step calls (`Parameters::adapt`,
`selection::Strategy::select`, ...), not into the `case` in `advance()`. The 1.x steps call those
functions directly: code written into the `case` of SELECT or UPDATE runs in ask–tell and `run()`,
but not after `mutate()`, and the golden driver `steps` then fails.

## When it breaks

### A golden run differs in one driver only

`python -m tests.golden check --drivers all` runs every golden configuration with five drivers
against the same fixture. A mismatch names the run and the driver
(`MISMATCH pair/017/rastrigin/d5 [asktell]: first differs at generation <= 30: ...`). Rerun one run
with `--only pair/017` and `--drivers asktell`. The driver that differs points to the code that only
it runs:

| driver | what it runs | when only this driver differs, look at |
|---|---|---|
| `step` | `step()`: the C++ loop over `ask()`, `evaluate()`, `tell()` | `ModularCMAES::step`, `evaluate`, `offer_gradient` |
| `asktell` | `ask()` and `tell(f)` from Python | the `tell` wrapper in `bindings/parameters.cpp` (its branch without `X`) and the driver loop (`run_generation` in `tests/golden.py`); `to_values` too, unless `vectorized` passes, which uses it as well |
| `asktell_points` | `tell(f, X)` with the asked points | the comparison in `Strategy::tell_batch`, the conversion of `X` (`to_points`): a point that changed in its last bit is injected |
| `vectorized` | `step(f, vectorized=True)` | `step_with` in `bindings/parameters.cpp`, which repeats `ModularCMAES::step` |
| `steps` | `mutate()`, `select()`, `recombine()`, `adapt()` | code in a `case` of `advance()` instead of in the functions the 1.x steps call; `steps_skipped` |

When every driver differs, the change altered the results: see [The test tiers](testing.md).

### Errors from `ask()` and `tell()`

| message | cause |
|---|---|
| `tell() without pending points: call ask() first` | `tell()` twice, or before `ask()` |
| `tell() expects n objective values (the points of ask()), got m` | the caller assumed λ points; `ask()` can return other numbers (above) |
| `select() while the points of a generation wait for their values ...` | a 1.x step between `ask()` and `tell()` |
| `inject_gradient() while the points of ask() are not a new population ...` | after the first `tell()` of the population, or twice |

### More evaluations than the budget

Two causes:

* **The budget was lowered during a run**: the rest of the running generation and the final
  center of mass are still evaluated. (Since #204, `ask()` raises and `step()` evaluates nothing
  once `break_conditions()` holds.)
* **A module's points that the budget checks do not reserve**: a fixed number that is not in
  `reserved_points()` (and the check of the first generation in `Settings::require_consistent`), or
  a variable number without a check of `restart_fits()`.

The tests
`test_run_never_exceeds_the_budget` (`tests/test_c_robustness.py`) and the budget tests of
`tests/test_c_fixes.py` (TPA, restarts, repelling) check this.
