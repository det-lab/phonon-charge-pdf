# Parameter files

`generate_events`, `Ppq_compiled`, and [normalization tables](normalization-tables.md)'s
`normgrid.py` (its `fixed=` argument) all take the same ten scalar physics parameters by the
same names — `k, Z, F0_NR, F0_ER, eps, V, p0, p10, q0, q10` — plus the analysis region
`ep_range`/`eq_range`. `python/params.py`'s `load_params`/`save_params` read and write them
as one flat, hand-editable TOML file, so you (and a colleague) have one file to open,
annotate, and share instead of each call site retyping the same numbers — see
[adr/0023](decision-records.md).

```toml
# python/params/example_ba133_calib_line.toml
k     = 0.18
Z     = 32.0
F0_NR = 0.122
F0_ER = 0.2
eps   = 3.0e-3
V     = 3.0
p0    = 0.06421907
p10   = 0.48998486
q0    = 0.23718488
q10   = 0.27093151
ep_range = [2.5, 350.0]
eq_range = [0.75, 200.0]
```

```python
from phonon_charge_pdf import params
p = params.load_params("python/params/example_ba133_calib_line.toml")
# p["ep_range"] == (2.5, 350.0) -- a tuple, not TOML's native list
```

`load_params` requires every one of `params.REQUIRED_KEYS` to be present — a file missing
even one raises `ValueError` naming exactly which, rather than a `TypeError` several calls
later inside `generate_events`/`Ppq_compiled`. `save_params(params_dict, path)` enforces the
same completeness on the way out, so a file this function writes is always one `load_params`
can read back. Reading only needs the standard library (Python ≥ 3.11) or `tomli` below it;
writing needs `tomli_w` either way — `pip install phonon-charge-pdf[params]` pulls in
whichever your Python version needs.

## What's deliberately *not* in this file

- **Which `PErecoil_NR`/`PErecoil_ER` (or `PErecoil_fit_NR`/`PErecoil_fit_ER`) to use.**
  Neither a `PErecoilFit` nor a `PErecoilTable` is a TOML scalar. Pick one explicitly instead
  — `erecoil_fit.load_fit("<name>")` for a registered detector fit, or
  `CF252_BIEXPONENTIAL_NR`/`_ER` for the closed form — and pass it alongside the loaded
  params:

  ```python
  import phonon_charge_pdf as pdf
  from phonon_charge_pdf.erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

  events = pdf.generate_events(
      target_size=20_000, fraction_ER=0.6, seed=8,
      PErecoil_NR=CF252_BIEXPONENTIAL_NR, PErecoil_ER=CF252_BIEXPONENTIAL_ER,
      **p,
  )
  ```

- **`normgrid.py`'s own table-building spec** (`fixed`/`box`/`perecoil`/`n_nodes`, saved via
  `save_spec`/`load_spec`) — that describes how to build a table (box geometry, quadrature
  tolerance, node counts), not the physics itself, so it stays its own nested JSON. Its
  `fixed=` argument can still be built *from* a loaded params file without `normgrid.py`
  itself changing at all:

  ```python
  fixed = {name: p[name] for name in ("Z", "eps")}
  spec = make_grid_spec(band="NR", n_nodes={...}, fixed=fixed)
  ```

See [Generating simulated events](python-events.md#worked-example-a-ba-133-calibration-line)
and [Fitting](fitting.md#worked-example-fitting-the-ba-133-calibration-line-simulation) for
both of these used together in a complete worked example.
