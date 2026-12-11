# The resolution model

**What this is**: the detector-resolution functions `sigp`/`sigq` convert a true phonon/
ionization energy into the width of the Gaussian smearing kernel the rest of this project's
math is built on -- every density `Ppq_NR`/`Ppq_ER` computes is, underneath, a true-recoil
spectrum convolved with these two widths. If you're fitting `p0`/`p10`/`q0`/`q10` (see
[Fitting](fitting.md)), this page is what those four numbers mean physically.

## The formula

```
sigp² = p0² + (p10² - p0²) * (Ep / (c * (1 + V/(1000*eps))))²
sigq² = q0² + (q10² - q0²) * (Eq / c)²
```

- **`p0`/`q0`** -- the resolution floor: what `sigp`/`sigq` approach as energy goes to zero
  (electronics/baseline noise, not energy-dependent).
- **`p10`/`q10`** -- the resolution *at the calibration line* (`c`, below) -- i.e.
  `sigp(Ep=c) = p10` when `V=0`, and `sigq(Eq=c) = q10` always. Everywhere else, `sigp`/
  `sigq` interpolate between the `p0`/`q0` floor and this value as a quadratic in energy.
- **`c`** -- the reference/calibration energy both formulas are anchored to:
  `calib_line_keV` in `src/Ppq_fort_s.f90`, `CALIB_LINE_KEV` in `python/Ppq_py.py`. **10.37
  keV**, the true energy of the Ba-133 calibration line these detectors are calibrated
  against -- not a free parameter (see [adr/0022](decision-records.md), and "Why 10.37, not
  10" below).
- **`V`/`eps`** (`sigp` only) -- the detector bias voltage (V) and electron-hole pair
  creation energy (eps), converting the ionization energy's own contribution to the total
  phonon-energy signal (the Neganov-Luke effect) into the same energy scale `Ep` is
  measured in, so `sigp`'s argument and its reference energy `c` are directly comparable.

## Where this lives in code

`sigp`/`sigq` are implemented identically (by design, not accident) in two places, which
must be kept in sync by hand -- there's no single source they're both generated from:

- `src/Ppq_fort_s.f90`'s `sigp`/`sigq` procedures, and `python/Ppq_py.py`'s `sigp`/`sigq`
  functions -- the two *public*, callable forms (see the
  [API reference](api/index.md#phonon_charge_pdf.Ppq_py.sigp)). `test/python/test_PpqFort.py`
  cross-checks these two against each other directly.
- A second, *inlined* copy of the same two formulas, as precomputed `sp1`/`sq1`
  coefficients, inside each language's own per-event density path (Fortran's `PpqCondN`,
  Python's `pq_N_integral`) -- the hot inner loop evaluates `sigp`/`sigq` at every N-quadrature
  node, so this copy exists purely for speed (skipping the function-call and sqrt overhead
  thousands of times per density evaluation), not because the formula is actually different.
  **This copy is easy to miss when changing the formula** -- adr/0022 did, on its first pass,
  and the mismatch wasn't caught by `test_PpqFort.py` (which never calls `pq_N_integral`/
  `PpqCondN`) but by `test/python/test_erecoil_table_fortran.py`'s bump/gauss-line
  cross-checks, which do exercise the real density path. If you touch `sigp`/`sigq`'s
  formula again, grep for `sp1`/`sq1` (or `sp0`/`sq0`) in both languages, not just the two
  named functions.

## Why 10.37, not 10

`p10`/`q10` are named for the energy their sigma is defined at -- originally a round "10"
(keV), a shorthand for the detectors' own Ba-133 calibration line. That line's real energy
is 10.37 keV, not 10: a ~3.6% difference in the reference energy itself, and a correspondingly
energy-dependent difference in every `sigp`/`sigq` value away from that line (see
[adr/0022](decision-records.md) for the full before/after).

This was fixed in place -- `calib_line_keV`/`CALIB_LINE_KEV` is a fixed constant, not a
keyword argument on `sigp`/`sigq` or anything else. The energy isn't a modeling choice a
caller should be able to vary; it's a physical property of the calibration source, the same
for every detector and every fit.

`p10`/`q10` keep their names despite the "10" no longer being literally true -- renaming them
(and `dp`/`dq`, `PARAM_NAMES`, every HDF5 table attribute, every doc and test referencing
`p10`/`q10`, in this repo and in `nrFanoII_paper2022`) is a separate, larger, not-yet-decided
question; adr/0022 explicitly punts on it.

**Consequences for existing work**: this is a numerical change, not a cosmetic one. Any
`p10`/`q10` value fit before this landed, and any precomputed normalization table (see
[Computing new normalization tables](normalization-tables.md)) built before this landed, used
a resolution model that was quietly off by the amount above. Neither can be reinterpreted in
place -- both need re-fitting/rebuilding against the corrected formula to stay physically
accurate.
