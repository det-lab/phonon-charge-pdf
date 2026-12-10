# 0022. sigp/sigq's reference energy is 10.37 keV, not 10

Status: Accepted
Date: 2026-12-10

## Context

`p10`/`q10` are named for the energy their sigma is defined at: `sigp(Ep=p10's reference
energy) = p10` (likewise `q10`). Both `sigp` (`src/Ppq_fort_s.f90`) and its pure-Python
mirror (`python/Ppq_py.py`) spell that reference energy as the literal `10.0d0`/`10`:

```fortran
e2e = (Ep / (10.0d0 * (1.0d0 + (V / eps / 1000.0d0))))**2   ! sigp
e2e = (Eq / 10.0d0)**2                                       ! sigq
```

duplicated a third time in each language's own per-event density path, as a precomputed
coefficient (Fortran's `sp1`/`sq1` inside `PpqCondN`; Python's identical mirror inside
`pq_N_integral`) rather than a call to `sigp`/`sigq` themselves -- `(10.0*(1+...))**2` and
`100.0`/`10` respectively, the same formula algebraically inlined for speed. The "10" is a
round-number stand-in for the actual calibration line this resolution model is built around:
Ba-133's line, whose true energy is 10.37 keV, not 10. Found while investigating the
resolution-function refactor discussed in the Dec 4/8 2026 NR Fano meetings (sigp/sigq's
`Ep`/`Eq` arguments, FER sensitivity, the 10 keV/10.37 keV line) -- the meetings discuss
adding a delta-function ER term *at* 10.37 keV (`e_line`/`w_line`, adr/0018, already shipped)
without having noticed the resolution formula itself still approximates that same line's
energy as a round 10.

## Decision

1. Introduce one named constant for this reference energy, replacing all seven literal
   occurrences (three in `Ppq_fort_s.f90`: `sigp`, `sigq`, and `PpqCondN`'s `sp1`/`sq1`; four
   in `Ppq_py.py`: `sigp`, `sigq`, and `pq_N_integral`'s `sp1`/`sq1`), set to `10.37`:
   - Fortran: `calib_line_keV` (module-level `parameter`, alongside this submodule's other
     named constants).
   - Python: `CALIB_LINE_KEV`, exported from `Ppq_py.__all__`.
   The two must stay numerically identical by inspection (there is no shared source to
   generate both from); a test comparing `sigp`/`sigq` across the Fortran/Python boundary
   already exists (`test_PpqFort.py`) and would catch a future drift in those two functions
   specifically -- it does not exercise `pq_N_integral`/`PpqCondN` directly. The `sp1`/`sq1`
   duplicate in each language was missed on a first pass (editing only `sigp`/`sigq`) and
   caught by `test_erecoil_table_fortran.py`'s bump/gauss-line cross-checks (adr/0019/0020),
   which compare the compiled density -- which does go through `PpqCondN` -- against
   `Ppq_py.Ppq_inspect_NR/ER`'s independent scan+`scipy.integrate.quad` reference at each
   term's own predicted peak, exactly where a resolution-width mismatch is most visible.
2. **`p10`/`q10` keep their names.** They are now a precise 10.37 keV, not the round number
   their name abbreviates -- but renaming them (and `dp`/`dq`, `PARAM_NAMES`, every HDF5
   table attribute, every doc and test referencing `p10`/`q10`) is a much larger, separately
   decidable change across two repos' public API, out of scope here. This record exists so
   that question has an answer when it comes up, not to answer it.
3. **No migration path for existing fits or tables.** This changes `sigp`/`sigq`'s computed
   value at every `Ep`/`Eq` except exactly at the (scaled) reference energy -- not a
   cosmetic rename. Every previously fit `p10`/`q10` value, and every normalization table
   built with the old constant, used a resolution model that was quietly ~3.6% off at the
   calibration line itself, growing or shrinking elsewhere depending on how `sigp`/`sigq`
   extrapolate. Both need rebuilding against the corrected formula; neither can be converted
   in place.

## Consequences

- This is a numerical, not cosmetic, change to the compiled library -- needs a major version
  bump, and belongs in the same release as the already-deferred normalization-table rebuild
  (no release has shipped past `v2.1.0`; `develop` already carries adr/0011-0021, 0014, and
  the issue #59 `WindowMismatchError` work unreleased).
- `docs/normalization-tables.md`'s `sigp² = p0² + (p10² - p0²)(Ep/c)²` formula now states
  `c` = 10.37 keV explicitly, naming `CALIB_LINE_KEV`/`calib_line_keV`.
- Anyone with an existing fit result or normalization table built before this lands needs to
  re-fit/rebuild against the corrected constant to stay physically accurate; nothing in the
  code detects or warns about a table/fit built under the old constant (unlike adr/0002's
  `perecoil` mismatch check -- this isn't a different PErecoil spectrum, it's a different
  `sigp`/`sigq`, which isn't currently recorded anywhere a table or fit result could compare
  against).
