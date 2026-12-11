# 0024. `PErecoilFit`'s optional pieces become named `Term` objects, with readable field names

Status: Accepted
Date: 2026-12-10

## Context

A readability survey of `python/erecoil_fit.py` flagged two related problems that had
accumulated as `0016`/`0018`/`0019`/`0020` each added one more optional composable piece to
`PErecoilFit`:

- `PErecoilFit.__init__` took 25 keyword parameters across 5 independently-validated,
  all-or-nothing groups (turn-on, turn-off, delta line, 7-param bump, 3-param gauss line) --
  `family=`/`x_on=`/`w_on=`/`x0_off=`/`w0_off=`/`e_line=`/`w_line=`/`bump_amplitude=`/.../
  `gauss_sigma=`, plus a separate `family=` string that had to independently agree with
  whether `x_on=`/`w_on=` were given at all. Nothing enforced that agreement except four
  hand-written "given together or not at all" checks, one per optional group.
- The internal dispatch functions (`_density`/`_density_turnon`/`_raw_density`/
  `_raw_integral`, 17-19 positional parameters each) were called positionally at several
  sites (`PErecoilFit.__call__`, `_raw_integral`'s own internal `quad` call,
  `check_fit_against_events`'s two calls) that had to stay in lockstep by argument *order*,
  not name. This was the structural fragility behind issue #70 (a dropped `e_line`/`w_line`
  contribution in `sample()`, fixed earlier with a regression test) -- the underlying
  pattern remained, and a sixth term type would have repeated the hazard.

## Decision

Each optional piece becomes its own small class, validated once at construction instead of
by a scattered "given together" check at every call site that builds one:

- `TurnOn(threshold, width)` -- was `x_on`/`w_on`.
- `TurnOff(cutoff, width)` -- was `x0_off`/`w0_off`.
- `DeltaLine(energy, weight)` -- was `e_line`/`w_line`.
- `Bump(amplitude, onset, offset, edge_width, decay_1, decay_2, decay_mix)` -- was the seven
  `bump_*` keywords; owns its own `.density(x)` (moved verbatim from the old
  `_density_bump`).
- `GaussLine(amplitude, mu, sigma)` -- was the three `gauss_*` keywords; owns its own
  `.density(x)` (moved verbatim from the old `_density_gauss_line`).

`PErecoilFit.__init__`'s signature collapses to `(amplitudes, decay_lengths, floor, *,
erecoil_max, terms=(), valid_min=0.0, valid_max=None, detector="", band="",
calibration_source="", source="", chi2_dof=None, is_closed_form=False)`. `a`/`b`/`C` are
renamed to `amplitudes`/`decay_lengths`/`floor` in the same pass, at the user's explicit
request, for the same reason: a single letter forced a reader back to the docstring every
time, where `amplitudes` does not.

`family` is **removed** as a separate constructor keyword. It becomes a derived
`@property`: `"turnon_times_sum_of_exponentials_plus_const"` if a `TurnOn` term is present,
else `"sum_of_exponentials_plus_const"`. The old design required `family=` and `x_on=`/
`w_on=` to be passed consistently by the caller; a `TurnOn` term's presence already carries
that information, so there is nothing left for a separate keyword to get out of sync with.

Evaluation collapses to one additive loop instead of a positional dispatch function:
`_base_density(x, amplitudes, decay_lengths, floor, x_on=None, w_on=None, x0_off=None,
w0_off=None)` handles the base shape (turn-off gates the floor alone, turn-on then
multiplies the whole result) by scalars, not `Term` objects -- deliberately, since this is
called from hot `curve_fit` loops (thousands of calls per fit) where constructing a `Term`
object per call would be wasted work. `PErecoilFit.__call__` (and the equivalent spot in
`_raw_integral`) then does `raw + sum(t.density(x) for t in self._extra_terms)`, where
`self._extra_terms = [t for t in (self.bump, self.gauss_line) if t is not None]`. A future
sixth additive term needs one new `Term` subclass with its own `.density(x)`, one line
extracting it in `__init__`, and one entry in `_extra_terms`'s construction -- zero changes
to `__call__`, `_raw_integral`, or `check_fit_against_events`, because there is no longer a
positional argument list for a new term to fall out of step with.

The four scattered "given together or not at all" checks are gone; each `Term`'s own
`__init__` requires every one of its fields positionally, so Python's own argument
enforcement is the only validation needed (confirmed during implementation: nothing ended up
needing a separate `_require_all_or_none` helper, so none was added).

This is a clean breaking change to the public constructor, consistent with how every other
interface change in this codebase has been handled (e.g. `0018`'s `e_line`/`w_line`
pairing) -- no backward-compatible alias.

**Both on-disk JSON schemas, and the Fortran ABI, are unaffected.** This is a
Python-attribute-facing rename only:

- `python/erecoil_fits/*.json` (the `0021` registry format, keyed by `sha256`):
  `perecoil_identity()` still emits the exact same old key names (`"a"`, `"b"`, `"C"`,
  `"x_on"`, `"w_on"`, `"x0_off"`, `"w0_off"`, `"e_line"`, `"w_line"`, `"bump_amplitude"`,
  etc.), now read from the renamed attributes; `from_identity()` still reads those same old
  keys, and builds `Term` objects from them instead of setting flat attributes directly.
  Verified by round-tripping all 42 registry files through `from_identity()` ->
  `perecoil_identity()` and confirming every one's `sha256` still matches its own file.
- `table_building/specs/perecoil_fit_ER_test.json` (the raw-spec format):
  `python/cli/normgrid.py`'s `_perecoil_from_fit_json` still reads the same old spec keys
  (`spec["a"]`, `spec["x0_off"]`, `spec["bump_amplitude"]`, ...), assembling them into
  `terms=[...]` before constructing `PErecoilFit`.
- `fortran_params`: recomputed from the renamed attributes, producing the identical tuple
  order and values as before -- confirmed bit-for-bit identical (via `git stash`/`git stash
  pop` to diff old vs. new code's output directly) for `CF252_BIEXPONENTIAL_ER` and a loaded
  bump+turnoff fit from the registry.

`0016`/`0018`/`0019`/`0020` stay `Accepted`, unedited: the decisions they record (the family
split, the delta's exact-collapse, the bump/gauss formulas, `valid_min`/`valid_max`) remain
true and unchanged. Only the Python argument-passing mechanism changes, which does not
warrant marking any of them `Superseded`.

## Consequences

Every `PErecoilFit(...)` construction site across the codebase (`erecoil_fit.py`'s own
fitting functions and closed-form constants, `python/cli/normgrid.py`,
`test/python/test_erecoil_fit.py`, `test/python/test_erecoil_table_fortran.py`,
`test/python/test_normgrid.py`, `docs/python-events.md`) moves to the new
`terms=[TurnOff(...), DeltaLine(...), ...]` shape and the renamed `amplitudes`/
`decay_lengths`/`floor` positional arguments -- a one-time, repo-wide but mechanical update,
not a design change at any of those call sites. A caller composing a new kind of fit now
writes `PErecoilFit(a, b, C, erecoil_max=..., terms=[TurnOff(x0, w0), Bump(...)])` instead of
threading eleven same-shaped keyword arguments through by hand, and gets each term's own
validation for free at the point of construction rather than discovering a mismatched pair
only once the fit is evaluated.
