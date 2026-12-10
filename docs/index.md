# phonon-charge-pdf

This code is useful for dark matter searches where detector output is Ep (total phonon
energy) and Eq (total charge energy). The point of the code is to provide the probability
of an (Ep, Eq) pair given a set of detector parameters for both electron recoils (`Ppq_ER`)
and nuclear recoils (`Ppq_NR`).

## Quickstart

```bash
pip install phonon-charge-pdf
```

```python
import phonon_charge_pdf as pdf
from phonon_charge_pdf.erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

events = pdf.generate_events(
    target_size=1000, fraction_ER=0.6, seed=1,
    ep_range=(2.5, 350.0), eq_range=(0.75, 200.0),
    k=0.18, Z=32.0, F0_NR=0.122, F0_ER=0.2, eps=3.0e-3, V=3.0,
    p0=0.06421907, p10=0.48998486, q0=0.23718488, q10=0.27093151,
    PErecoil_NR=CF252_BIEXPONENTIAL_NR, PErecoil_ER=CF252_BIEXPONENTIAL_ER,
)
Ep, Eq = events["EP"].to_numpy(), events["EQ"].to_numpy()
```

This works with **no Fortran build** — pure Python. For a fit/MCMC you need the compiled
library and `Ppq_compiled`; see [Two ways to use this](two-ways.md).

Published on PyPI as `phonon-charge-pdf`; `import phonon_charge_pdf` (hyphen becomes
underscore, the usual PyPI convention).

## Citing

Citation metadata for the code is in `CITATION.cff` (GitHub's "Cite this repository"
button); each release is archived on Zenodo. The precomputed normalization tables are a
separate dataset, [doi:10.5281/zenodo.23048215](https://doi.org/10.5281/zenodo.23048215)
(all versions; one version per added fit window), which `python/cli/normtables.py` fetches
by name.

## Where to go next

| I want to... | See |
|---|---|
| Generate simulated (Ep, Eq) events, no Fortran build needed | [Generating simulated events](python-events.md) |
| Understand what `p0`/`p10`/`q0`/`q10` mean, or how `sigp`/`sigq` are defined | [The resolution model](resolution-model.md) |
| Use the resolution/yield functions directly (`sigp`, `sigq`, `Y`, `Nbar_NR`/`Nbar_ER`, ...) | [Python API reference](api/index.md) |
| Keep `k`/`Z`/`F0_NR`/`F0_ER`/`eps`/`V`/`p0`/`p10`/`q0`/`q10`/ranges in one shareable file | [Parameter files](parameter-files.md) |
| Get normalized PDF values or a likelihood for a fit/MCMC | [Fitting](fitting.md) |
| Run a fit/MCMC fast, without recomputing the normalization integral every step | [Precomputed normalization tables](normalization-tables.md) |
| Build this project from source, or build/run its containers | [Building from source](building-from-source.md) |
| Check that the physics is actually correct | [Verification and validation](testing.md) |
