# 0021. A named PErecoilFit registry, loaded the same way for integration and sampling

Status: Accepted
Date: 2026-12-08

## Context

`adr/0019`/`adr/0020`'s own real 14-detector refits (Cf-252 ER's bump+step-floor family,
Ba-133 ER's bump+line family) each produced a `perecoil_identity()`-shaped JSON per
detector -- the fitted, already-normalized coefficients, with a `sha256` recorded alongside
them. Picking a specific detector's fit by name, for either the integration path
(`PErecoil_fit_register`/Fortran) or the sampling path
(`erecoil_table.PErecoilTable.sample()`/`event_generator.py`), had no single interface:

- `--perecoil-fit-json` (`normgrid.py`) loads a *raw, not-yet-normalized* JSON straight into
  `PErecoilFit`'s own normalizing constructor -- the right shape for a brand-new fit's own
  `popt`, wrong for a `perecoil_identity()` dict (see below).
- `normgrid._erecoil_handle_for` already handles an *already-normalized* `perecoil` dict
  (a table spec's own embedded identity) correctly -- but only returns a bare Fortran handle
  (an int), with its sha256-check-then-use-directly logic inlined where no other caller can
  reach it, and nothing that returns a real Python object.
- Nothing connects either integration path to `erecoil_table.PErecoilTable`, the sampling
  class `event_generator.py` actually consumes (`p_erecoil_NR`/`p_erecoil_ER` need a
  `.sample(n, rng)` method `PErecoilFit` doesn't have) -- picking "the same detector's fit"
  for both meant hand-wiring two independently-specified objects from the same numbers.

**Why `PErecoilFit.__init__` can't just take a `perecoil_identity()` dict directly**: the
constructor's whole contract is "integrate whatever raw `a`/`b`/`C`/... you hand it over
`[0, erecoil_max]`, divide by that integral, store the result" -- it always re-normalizes.
A `perecoil_identity()` dict's own `a`/`b`/`C`/... are the *output* of that process, already
normalized to integrate to 1 (to within quadrature tolerance). Feeding them back through the
normal constructor would integrate them a second time, divide by a second integral
extremely close to but not exactly 1.0, and silently perturb every coefficient by that
amount -- invalidating the recorded `sha256`, which exists specifically to catch exactly
this kind of drift, for no benefit at all.

## Decision

1. **One self-describing JSON file per detector/band/source**, named
   `python/erecoil_fits/<detector>_<band>_<short source tag>.json` -- the exact same
   `<detector>_<band>_<short source tag>` convention `erecoil_tables/*.h5` already uses
   (`erecoil_table.py`'s own documented filename convention), so the two sibling registries
   (fits here, tables there) read the same way. Each file is a `perecoil_identity()` dict
   plus two harmless extra top-level keys neither `perecoil_identity()` itself nor its
   `sha256` ever included (`"band"`, `"chi2_dof"`) -- added only when writing a registry
   entry, never inside `perecoil_identity()` itself, so normgrid's own HDF5 provenance
   contract (adr/0002, adr/0012) is untouched. A human opening one of these files directly
   sees everything that matters -- detector, band, calibration source, valid region, every
   coefficient -- with no separate index to decode first.

2. **`PErecoilFit.from_identity(identity)`** (`python/erecoil_fit.py`): a classmethod that
   reconstructs a real `PErecoilFit` directly from an already-normalized identity dict,
   bypassing `__init__`'s normalizing constructor entirely (`cls.__new__(cls)`, fields set
   directly) -- the same sha256-check-then-use-directly logic
   `normgrid._erecoil_handle_for` already has inline, generalized into something reusable
   that returns a real object instead of a bare handle. Raises `ValueError` if the
   identity's own fields don't hash to its own recorded `sha256` (corrupted/hand-edited
   file) or if `identity["kind"] != "fit"`. `erecoil_max` itself is never reconstructed --
   nothing reads `self.erecoil_max` again after `__init__` returns in the normal
   construction path either, so `valid_max` stands in for it here, harmlessly.

3. **`load_fit(name_or_path)`** (`python/erecoil_fit.py`): resolves a bare registry name
   against `python/erecoil_fits/<name>.json`, or an explicit path to any file in the same
   shape, loads it, and returns `PErecoilFit.from_identity(...)`. One name, one file, one
   `PErecoilFit` -- usable immediately for integration
   (`fit.fortran_params` -> `PErecoil_fit_register`) with no change to that path at all.

4. **`PErecoilTable.from_fit(fit, n_grid=2000)`** (`python/erecoil_table.py`): builds a
   sampling-ready `PErecoilTable` by evaluating any `PErecoilFit`-like object (duck-typed --
   `__call__`, `valid_min`, `valid_max`, `detector`, `band`, `calibration_source`, `source`;
   no import-time dependency on `erecoil_fit` added to this module) on a fine grid over its
   own `[valid_min, valid_max]` -- the exact trusted region the fit's own `__call__` already
   enforces via `OutOfBoxError`. `event_generator.py`'s `p_erecoil_NR`/`p_erecoil_ER` can now
   be built from the identical loaded/registered fit the integration path uses, instead of
   a second, independently-specified source for "the same" detector/band.

All 28 real fits from `adr/0019`/`adr/0020`'s own refits (14 Cf-252 ER, 14 Ba-133 ER) are
registered this way now: `python/erecoil_fits/{402,405,413,415,422,424,425,426,432,434,435,
436,444,445}_ER_{Cf,Ba}.json`.

## Consequences

- **No recompilation was ever required for any of this** (`PErecoil_fit_register` takes
  plain floats via `ctypes` at runtime) -- the registry's own value is purely in making
  "pick a detector's fit by name" a single, human-readable, one-line operation for both
  paths, not in removing a recompilation step that never existed.
- `--perecoil-fit-json`/`_perecoil_from_fit_json` (`normgrid.py`) are unchanged -- they still
  serve a genuinely different shape (raw, not-yet-normalized coefficients for a brand-new
  fit someone is registering for the first time), and `_erecoil_handle_for`'s own inline
  logic is likewise unchanged (it never needed a Python object, only a handle).
- New tests in `test_erecoil_fit.py`: `load_fit` by name and by path agree (same `sha256`),
  an unknown name raises `FileNotFoundError`, `from_identity` rejects a wrong `kind` and a
  tampered/corrupted identity, and `PErecoilTable.from_fit`'s resulting table's own
  `erecoil_range` and samples both respect the source fit's `[valid_min, valid_max]`. All
  five existing regression suites (`test_erecoil_fit.py`, `test_erecoil_table_fortran.py`,
  `test_normgrid.py`, `test_erecoil_table.py`, `test_erecoil_table_integration.py`) pass
  unchanged in `Dockerfile_gfortran`.
- `Ba_ER_Bump_and_Line_Fitting_amy.ipynb` and `Cf_ER_Bump_Fitting_amy.ipynb`'s own local
  `ValidRegionError`/`evaluate_checked` shims (each notebook's own stand-in, documented at
  the time as temporary, for the real `PErecoilFit`/`OutOfBoxError` this family hadn't been
  ported into yet) are now retired in both notebooks -- each notebook's own demonstration
  cell loads the real registered fit via `load_fit` and calls it directly instead.
