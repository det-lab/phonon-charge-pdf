"""
generate_events()'s PErecoil_NR/PErecoil_ER are required, no default
(adr/0011-recoil-spectrum-always-explicit.md): omitting either is a
TypeError (Python's own keyword-only enforcement, since neither has a
default), and passing None for a band the call actually uses (per
fraction_ER) is a separate, explicit TypeError naming that band, rather
than a bare AttributeError surfacing deep inside _generate_species_events.
Also checks the resulting DataFrame's .attrs carries each band's
perecoil_identity() (decision #4), None for a band not used.

Pure Python, no Fortran needed.

Run from the repository root:  python test/python/test_generate_events_perecoil_required.py
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))

from event_generator import generate_events
from erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


def _raises(fn, exc=TypeError):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


PARAMS = dict(
    ep_range=(2.5, 350.0), eq_range=(0.75, 200.0),
    k=0.18, Z=32.0, F0_NR=0.122, F0_ER=0.2, eps=3.0e-3, V=3.0,
    p0=0.06421907, p10=0.48998486, q0=0.23718488, q10=0.27093151,
)

check("omitting PErecoil_NR entirely raises TypeError",
     _raises(lambda: generate_events(20, 0.5, 0, PErecoil_ER=CF252_BIEXPONENTIAL_ER, **PARAMS)))
check("omitting PErecoil_ER entirely raises TypeError",
     _raises(lambda: generate_events(20, 0.5, 0, PErecoil_NR=CF252_BIEXPONENTIAL_NR, **PARAMS)))
check("PErecoil_NR=None with fraction_ER < 1.0 raises TypeError naming NR",
     _raises(lambda: generate_events(20, 0.5, 0, PErecoil_NR=None,
                                     PErecoil_ER=CF252_BIEXPONENTIAL_ER, **PARAMS)))
check("PErecoil_ER=None with fraction_ER > 0.0 raises TypeError naming ER",
     _raises(lambda: generate_events(20, 0.5, 0, PErecoil_NR=CF252_BIEXPONENTIAL_NR,
                                     PErecoil_ER=None, **PARAMS)))

# fraction_ER=0.0/1.0: the band that's never generated may legitimately be None.
events_nr_only = generate_events(20, 0.0, 0, PErecoil_NR=CF252_BIEXPONENTIAL_NR,
                                 PErecoil_ER=None, **PARAMS)
check("fraction_ER=0.0 with PErecoil_ER=None does not raise",
     len(events_nr_only) > 0)
check("fraction_ER=0.0: perecoil_identity_NR matches CF252_BIEXPONENTIAL_NR's own identity",
     events_nr_only.attrs["perecoil_identity_NR"] == CF252_BIEXPONENTIAL_NR.perecoil_identity())
check("fraction_ER=0.0: perecoil_identity_ER is None (band not used)",
     events_nr_only.attrs["perecoil_identity_ER"] is None)

events_er_only = generate_events(20, 1.0, 0, PErecoil_NR=None,
                                 PErecoil_ER=CF252_BIEXPONENTIAL_ER, **PARAMS)
check("fraction_ER=1.0 with PErecoil_NR=None does not raise",
     len(events_er_only) > 0)
check("fraction_ER=1.0: perecoil_identity_ER matches CF252_BIEXPONENTIAL_ER's own identity",
     events_er_only.attrs["perecoil_identity_ER"] == CF252_BIEXPONENTIAL_ER.perecoil_identity())
check("fraction_ER=1.0: perecoil_identity_NR is None (band not used)",
     events_er_only.attrs["perecoil_identity_NR"] is None)

events_mixed = generate_events(20, 0.5, 0, PErecoil_NR=CF252_BIEXPONENTIAL_NR,
                               PErecoil_ER=CF252_BIEXPONENTIAL_ER, **PARAMS)
check("a mixed-species call records both bands' perecoil_identity",
     events_mixed.attrs["perecoil_identity_NR"] == CF252_BIEXPONENTIAL_NR.perecoil_identity()
     and events_mixed.attrs["perecoil_identity_ER"] == CF252_BIEXPONENTIAL_ER.perecoil_identity())

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
