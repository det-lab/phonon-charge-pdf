# 0011. The recoil spectrum is always explicit

Status: Accepted
Date: 2026-11-09

## Context

Every density and every simulated event depends on a true-recoil-energy
spectrum, `PErecoil_NR`/`PErecoil_ER`. Today the two halves of the library ask
for it differently, so they can disagree without anything noticing.

- **Simulation** (`generate_events`): six required floats
  (`mix_frac_*`, `scale_fast_*`, `scale_slow_*`), plus an optional
  `p_erecoil_NR/ER` override. With a table or fit you must still pass six
  numbers that are then ignored. With floats you can pass any values,
  including ones the likelihood can't represent.
- **Likelihood** (`Ppq_compiled`, `Ppq_densities`): the Fortran's hardcoded
  biexponential (`PNa/PNb/PNd`, `PGa/PGb/PGd` in `src/Ppq_fort_s.f90`, fitted to
  **Cf-252**), unless a `PErecoil_table_*` is given. Nobody chooses the closed
  form; it's what you get by saying nothing.

Two ways this goes wrong silently:

1. **Simulated data from a different PDF than the one being fit.** Building
   `MCMC_demo/simulate.py` meant finding the Fortran's constants and passing
   them to `generate_events` by hand (from `Ppq_py._PNa` etc., private names
   that only happen to match the Fortran). Any other values simulate a different
   PDF, and a fit then "fails" for a reason unrelated to what's being tested.
2. **The wrong spectrum by default.** A Ba-133 likelihood built without a
   `PErecoil_table_ER` evaluates the ER band with Cf-252's gamma spectrum. The
   joint Cf + Ba fit is exactly this case.

Choosing a spectrum is a physics decision about the source. The library
shouldn't make it implicitly on either side.

**Overtaken in part before being implemented.** Between this record being
proposed and acted on, `adr/0012` and `adr/0016`-`0021` (all `Accepted`)
independently did most of the likelihood side's share of this: `Ppq_compiled`
and `Ppq_densities` both already require `PErecoil_fit_NR=`/`PErecoil_fit_ER=`
(no default; omitting one is `TypeError` today), and `adr/0012` found a real,
measured reason a plain tabulated spectrum can't be the thing those two take:
a table reintroduces a parameter-dependent Gauss-Legendre precision floor for
the compiled quadrature's region integral that a smooth analytic fit doesn't
have. So `Ppq_compiled`/`Ppq_densities` only ever accept an
`erecoil_fit.PErecoilFit` -- never a plain `erecoil_table.PErecoilTable`, and
not a new, separately-typed closed-form object either.
`erecoil_fit.CF252_BIEXPONENTIAL_NR`/`_ER` already exist as ordinary
`PErecoilFit` instances built from the same Fortran constants, exported by
name for exactly this: pass them explicitly rather than getting the closed
form by saying nothing.

What was genuinely still open, and is what this record now actually decides:
`generate_events` (simulation) and `Ppq_py.py`'s four pure-Python reference
functions (`pq_given_Erecoil_NR/ER`, `Ppq_inspect_NR/ER`) still took the six
floats / a silently-defaulting `p_erecoil=None`, and the Cf-252 biexponential
constants were hardcoded in three independent places (`Ppq_py.py`,
`erecoil_fit.py`, `event_generator.py`), not one.

## Decision

1. **Required, everywhere, no default -- but not the same keyword name on
   both sides, on purpose.** `generate_events` and `Ppq_py.py`'s four pure
   functions take a new, required, no-default `PErecoil_NR=`/`PErecoil_ER=`
   (`PErecoil=` for the single-band `Ppq_py.py` functions). `Ppq_compiled`/
   `Ppq_densities` keep their existing, already-required
   `PErecoil_fit_NR=`/`PErecoil_fit_ER=` unchanged. Omitting either spelling
   is a `TypeError`. A band a caller doesn't use is declared explicitly with
   `None` (e.g. `PErecoil_ER=None` for a pure-NR `fraction_ER=0.0`
   simulation); any use of that band then raises, naming it.

   The two names differ because what they accept genuinely differs, per the
   Context section above: `PErecoil_fit_NR/ER` can only ever be a
   `PErecoilFit` (the precision-floor rule), while the bare `PErecoil_NR/ER`
   can be either a `PErecoilFit` or an `erecoil_table.PErecoilTable` --
   anything with a matching `sample(n, rng)` (and, for `Ppq_py.py`, an
   `erecoil_range` and `__call__`). A single shared name on both sides would
   have implied they accept the same things; they don't, and the qualified
   name (`_fit_`) marks the narrower side.
2. **The common Cf-252 case is one object, usable everywhere.**
   `erecoil_fit.CF252_BIEXPONENTIAL_NR`/`_ER` (a `PErecoilFit`, already
   existing) now also works as `generate_events`' `PErecoil_NR`/`PErecoil_ER`
   directly, via a new `PErecoilFit.sample(n, rng)` (delegates to
   `erecoil_table.PErecoilTable.from_fit(self).sample(n, rng)` -- no new
   sampling math). The same object can be passed to `generate_events` and to
   `Ppq_compiled`'s `PErecoil_fit_*`:

   ```python
   from erecoil_fit import CF252_BIEXPONENTIAL_NR as nr, CF252_BIEXPONENTIAL_ER as er
   events = pdf.generate_events(..., PErecoil_NR=nr, PErecoil_ER=er)
   fit_pdf = pdf.Ppq_compiled(..., PErecoil_fit_NR=nr, PErecoil_fit_ER=er)
   ```

   The underlying constants (`_PNa/_PNb/_PNd`, `_PGa/_PGb/_PGd`) now live in
   exactly one place, `Ppq_py.py`; `erecoil_fit.py` imports them rather than
   keeping its own copy, and `event_generator.py`'s separate hardcoded copy
   (used only as a default, below) is deleted outright.
3. **Remove the other spellings.** `generate_events` loses the six
   biexponential floats, `p_erecoil_NR/ER`, and the now-dead
   `_sample_biexponential` helper. `Ppq_py.py`'s four functions lose their
   `p_erecoil=None` default and silent fallback to the module's own closed
   form. A spectrum that isn't one of `erecoil_fit.py`'s curated families
   (e.g. for a simulation study) is built as a `PErecoilTable` -- a new
   `PErecoilTable.from_function(pdf, erecoil_grid)` helper wraps an arbitrary
   callable for exactly this -- so it's usable anywhere the bare
   `PErecoil_NR/ER` is, just never as a `PErecoil_fit_*` (same rule as any
   other table).
4. **Simulated events carry their spectrum's identity.** `generate_events`
   records each band's `perecoil_identity()` in the returned DataFrame's
   `attrs` (`"perecoil_identity_NR"`/`"perecoil_identity_ER"`, `None` for a
   band not used), the same shape on either kind of `PErecoil_*` -- a new
   `PErecoilTable.perecoil_identity()` (`{"kind": "table", ...,
   "sha256": <hash of the table's own knot values>}`) now exists alongside
   `PErecoilFit`'s, so a fit to simulated data can check it against its
   likelihood's spectrum, the same check `adr/0002` makes against
   normalization tables.

## Consequences

- No silent spectrum choice remains on the simulation / pure-Python side;
  the likelihood side already had none (per the "overtaken" note above).
  Simulation and likelihood agree whenever they're given the same
  `PErecoilFit`, and a joint Cf + Ba fit has to state each dataset's ER
  spectrum, which is the point.
- Breaking API change, scoped to `generate_events` and `Ppq_py.py`'s four
  functions: every call site (docs, tests, `nrFanoII_paper2022`'s
  `MCMC_demo/simulate.py`) replaces the six floats / `p_erecoil_*` with
  `PErecoil_NR=`/`PErecoil_ER=`. `Ppq_compiled`/`Ppq_densities` call sites are
  unaffected -- they already required `PErecoil_fit_NR=`/`_ER=`.
- More verbose for the common Cf case, same trade this record always made:
  the common case is two named constants (`CF252_BIEXPONENTIAL_NR/_ER`), and
  the uncommon case (anything else) can't be reached by forgetting.
- Two names for "the recoil spectrum" instead of one. Accepted deliberately:
  see decision #1. A reader has to learn that `PErecoil_fit_*` is the
  narrower of the two, but the alternative -- one name that silently accepts
  a narrower set of types on one side than the other -- is worse.
- `erecoil_table.PErecoilTable` still can never be passed to
  `Ppq_compiled`/`Ppq_densities` directly (adr/0012); it can be converted to
  a `PErecoilFit`-shaped curated family by fitting it
  (`erecoil_fit.fit_sum_of_exponentials` etc.), never by casting.
- Verification: omitting `PErecoil_NR`/`PErecoil_ER` (or `PErecoil` on
  `Ppq_py.py`'s functions) raises `TypeError`; `None` plus use of that band
  raises naming it; `PErecoilFit.sample()` matches
  `PErecoilTable.from_fit(fit).sample()` statistically;
  `PErecoilTable.perecoil_identity()` round-trips through its own sha256;
  the existing chi-square simulator tests (NR, ER, and the table-backed
  variant) still pass with the new required kwargs.
