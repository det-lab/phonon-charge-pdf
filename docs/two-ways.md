# Two ways to use this

Everything in this library falls into one of two buckets, and they have different
dependencies — but the same single `import phonon_charge_pdf as pdf` gets you both; the
buckets differ in which pieces need the compiled Fortran library, not in how you import
them.

## 1. Pure Python — no Fortran, no container needed

`pip install phonon-charge-pdf` is enough. This covers:

- **Generating simulated events** — [`generate_events`](python-events.md), built on `event_generator.py`.
- **Resolution/yield functions** — `sigp`, `sigq`, `Y`, `Nbar_NR`/`Nbar_ER`, and `PErecoil_NR`/`PErecoil_ER`, all in `Ppq_py.py`
  (the pure-Python reference implementation) and listed in the [API reference](api/index.md).

Use the pure-Python library to generate or describe simulated data, or to get those
values directly. It works in any environment the package installs into — no container,
no compiler.

## 2. The Fortran-backed PDF — needs the compiled library

**If you want normalized PDF values or a likelihood** — a fit, an MCMC, anything beyond
generating or describing simulated events — you need `Ppq_compiled` (see
[Fitting](fitting.md)), and it always needs the compiled Fortran library (`Ppq_NR`/`Ppq_ER`).
Note the keyword there is `PErecoil_fit_NR`/`PErecoil_fit_ER`, not the bare `PErecoil_NR`/
`PErecoil_ER` above — not a typo: `Ppq_compiled` only ever accepts a `PErecoilFit` (adr/0012
found a plain table reintroduces a precision floor for the compiled quadrature path),
while `generate_events` accepts either a `PErecoilFit` or a `PErecoilTable` (see
[Generating events from a table instead of a fit](python-events.md#generating-events-from-a-table-instead-of-a-fit)
for why, and a worked example).
Three ways to get it, easiest first:

| Option | Command |
|---|---|
| Pip install (bundles the compiled library) | `pip install phonon-charge-pdf` |
| Published container — HPC/library use | `docker pull ghcr.io/det-lab/phonon-charge-pdf-llvm:v2.1.1` |
| Published container — Jupyter notebooks | `docker pull ghcr.io/det-lab/phonon-charge-pdf-jupyter:v2.1.1` |

Most users don't need to [build from source](building-from-source.md) at all — reach for
that only for local development, a compiler this project doesn't publish, or to reproduce
an exact uncommitted state.

## Which do I actually need?

```text
Do you need normalized PDF values or a likelihood (a fit, an MCMC)?
├── No  → pure Python is enough: generate_events / sigp, Y, Nbar_NR, Nbar_ER, ...
└── Yes → you need Ppq_compiled, so you need the compiled library:
          ├── pip install phonon-charge-pdf   (simplest)
          ├── a published container           (HPC / Jupyter)
          └── build from source                (only if you have a specific reason)
```
