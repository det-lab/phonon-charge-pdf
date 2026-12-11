# 0023. A flat TOML file for the scalar simulate/fit parameters

Status: Accepted
Date: 2026-12-10

## Context

`generate_events` (`python/event_generator.py`), `Ppq_compiled` (via `docs/fitting.md`'s
`PARAM_NAMES`/`dict(zip(PARAM_NAMES, theta))` convention), and `cli/normgrid.py`'s
`DEFAULT_FIXED` all take the *same* ten scalar physics parameters (`k, Z, F0_NR, F0_ER, eps,
V, p0, p10, q0, q10`) plus an ROI (`ep_range`/`eq_range`) -- confirmed, naming is already
consistent across all three. But there was no single file format for them: each call site
either hardcodes the numbers directly in Python, or (`normgrid.py`'s `save_spec`/`load_spec`)
serializes them nested inside a larger table-building spec (`fixed`/`box`/`perecoil`/
`n_nodes`) alongside knobs that describe how to build a table, not the physics itself. A
colleague given a value for `p10` has no single file to open, edit, or hand to someone else
that captures a complete, loadable parameter set.

A recent, independent precedent exists for exactly this problem: `nrFanoII_paper2022`
(Lekhraj Pandey) has `python/detector_params.txt`, a flat `key = value` text file loaded by
`Simulating_detector_version_6_binomial.load_parameters(param_file)` into a module-global
dict -- `param_file` is required with no default ("ERROR: param_file is required! No default
parameters available."), matching this project's own no-silent-defaults preference
(adr/0011's spirit). That design is the right
shape -- one file, one flat read, every parameter named -- but its own format is a
hand-rolled parser with no comments-as-documentation support and no schema check beyond "did
every expected key show up."

## Decision

A flat **TOML** file (not the hand-rolled `key = value` text format, not JSON) holding
exactly `params.REQUIRED_KEYS`: `k, Z, F0_NR, F0_ER, eps, V, p0, p10, q0, q10, ep_range,
eq_range`. TOML over JSON specifically because this file is meant to be hand-edited and
shared between colleagues (this ADR's own motivating request), and JSON has no comment
syntax -- a parameter file worth sharing is worth annotating per line with units/provenance,
the way `nrFanoII_paper2022`'s own `detector_params.txt` already does with `#` section
headers. TOML over the existing hand-rolled parser because `tomllib` (stdlib, Python >= 3.11)
reads it with no custom parsing code to maintain, per this project's existing preference for
reaching for a library over writing one.

`python/params.py`: `load_params(path)` / `save_params(params, path)`. `load_params` raises
`ValueError` naming every missing key if the file is incomplete -- this is meant to be a
complete parameter set, not a partial override merged onto some other default, so a typo'd
or truncated file fails loudly at the one place that knows the full required set, not as a
`TypeError` several calls downstream in `generate_events`/`Ppq_compiled`. `save_params`
enforces the identical completeness contract on the way out. Reading uses stdlib `tomllib`
with a `tomli` fallback for this project's `requires-python >= 3.9` floor (`tomllib` is
3.11+); writing always needs `tomli_w` (no stdlib equivalent at any version) -- declared as
a new `params` extra in `pyproject.toml`, and added to `Dockerfile_gfortran`/
`environment.yaml`'s pip installs (both already on Python 3.12, so only the write-only
`tomli_w` is actually needed in either image).

**Deliberately excluded**, both left as separate, already-working mechanisms rather than
folded in:

- **The PErecoil band choice** (`PErecoil_NR=`/`PErecoil_ER=`/`PErecoil_fit_NR=`/
  `PErecoil_fit_ER=`). Neither a `PErecoilFit` nor a `PErecoilTable` is a TOML scalar, and
  `erecoil_fit.load_fit(name)` (by registry name, adr/0021) / `CF252_BIEXPONENTIAL_NR`/`_ER`
  (the closed form) already give a one-line, explicit way to pick one. A params file and a
  PErecoil choice are meant to be used side by side, not merged into one schema.
- **`normgrid.py`'s own `save_spec`/`load_spec`**. That nested spec (`fixed`/`box`/
  `perecoil`/`n_nodes`) describes how to build a *table* -- box geometry, quadrature
  tolerances, node counts -- which has no scalar-physics-parameter shape to flatten into.
  `normgrid`'s `fixed=` argument can still be built *from* a loaded params file
  (`{name: params[name] for name in ("Z", "eps")}`, e.g.) without `normgrid.py` itself
  changing at all -- the params file becomes the one upstream source either path reads from,
  without requiring a single unified on-disk format for both.

## Consequences

One more file format in the repo (TOML, alongside the existing registry JSON and
`normgrid.py`'s nested JSON spec) -- justified by being the one actually suited to
hand-editing with inline documentation, which neither of the other two is used for. Nothing
existing changes: `generate_events`/`Ppq_compiled`/`normgrid.py` keep taking plain kwargs/
dicts exactly as before; a params file is purely an optional, convenient *source* for those
kwargs, not a new required argument anywhere. `python/params/example_ba133_calib_line.toml`
is the first such file, used by `docs/python-events.md`/`docs/fitting.md`'s worked example
(simulating and fitting Ba-133 calibration-like data near the 10.37 keV line, adr/0022) --
not a registered detector's real parameters, and labeled as such.
