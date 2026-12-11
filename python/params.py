"""Load/save a flat TOML file of the scalar simulate/fit parameters shared
by `generate_events`, `Ppq_compiled`, and `cli/normgrid.py`'s `fixed=` --
adr/0023. One file, one dict, the same keys every one of those three call
sites already takes (`k, Z, F0_NR, F0_ER, eps, V, p0, p10, q0, q10`) plus
the ROI `ep_range`/`eq_range` -- so `generate_events(**load_params(path), ...)`
and `normgrid`'s `fixed={name: p[name] for name in (...)}` both read from the
one file instead of each call site hand-typing (and risking silently
drifting from) the same numbers.

Deliberately does NOT cover the PErecoil band choice: `erecoil_fit.load_fit`
(by registry name) and `erecoil_fit.CF252_BIEXPONENTIAL_NR`/`_ER` (the
closed form) already do that, and neither a `PErecoilFit` nor a
`PErecoilTable` is a TOML scalar -- see `docs/parameter-files.md` for how
a params file and a PErecoil choice are meant to be used side by side.
Also deliberately does NOT cover normgrid's own `box`/`perecoil`/`n_nodes`
table-building knobs (`cli/normgrid.py`'s `save_spec`/`load_spec`): those
describe how to build a table, not the physics itself, and stay their own
(nested) JSON.
"""
from __future__ import annotations

try:
    import tomllib  # stdlib, Python >= 3.11
except ModuleNotFoundError:
    import tomli as tomllib  # same read API; `pip install phonon-charge-pdf[params]` on 3.9/3.10

REQUIRED_KEYS = ("k", "Z", "F0_NR", "F0_ER", "eps", "V",
                 "p0", "p10", "q0", "q10", "ep_range", "eq_range")


def load_params(path):
    """Read a flat TOML parameter file into a plain dict.

    Keyed exactly as `generate_events`/`Ppq_compiled` expect -- this is
    meant to be a complete physics parameter set, not a partial override,
    so a typo'd or truncated file fails loudly here rather than as a
    missing-keyword TypeError several calls downstream.

    Parameters
    ----------
    path : str or os.PathLike
        Path to a TOML file containing every key in `REQUIRED_KEYS`.

    Returns
    -------
    dict
        `k, Z, F0_NR, F0_ER, eps, V, p0, p10, q0, q10` as floats,
        `ep_range`/`eq_range` as 2-tuples.

    Raises
    ------
    ValueError
        If any key in `REQUIRED_KEYS` is missing from the file.
    """
    with open(path, "rb") as f:
        params = tomllib.load(f)
    missing = [key for key in REQUIRED_KEYS if key not in params]
    if missing:
        raise ValueError(f"{path}: missing required parameter(s) {missing}")
    params["ep_range"] = tuple(params["ep_range"])
    params["eq_range"] = tuple(params["eq_range"])
    return params


def save_params(params, path):
    """Write `params` as flat TOML.

    Lazily imports `tomli_w` (write-only; no stdlib equivalent exists even
    on Python >= 3.11) so importing this module, or calling `load_params`,
    never requires it.

    Parameters
    ----------
    params : dict
        Must already have every `REQUIRED_KEYS` entry -- the same
        completeness contract as `load_params`, enforced here too so a
        file this function writes is always one `load_params` can read
        back.
    path : str or os.PathLike
        Path to write the TOML file to.

    Raises
    ------
    ValueError
        If any key in `REQUIRED_KEYS` is missing from `params`.
    """
    missing = [key for key in REQUIRED_KEYS if key not in params]
    if missing:
        raise ValueError(f"refusing to save an incomplete parameter set, missing {missing}")
    import tomli_w
    to_write = dict(params)
    to_write["ep_range"] = list(to_write["ep_range"])
    to_write["eq_range"] = list(to_write["eq_range"])
    with open(path, "wb") as f:
        tomli_w.dump(to_write, f)
