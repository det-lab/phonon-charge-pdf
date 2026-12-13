"""
Regression test for integrate_inspect with multimodal integrands.

integrate_inspect scans the integrand on a grid, groups the non-zero
samples into peaks, pads each group's range, and integrates each range
with adaptive quadrature.  When two padded ranges overlap they must be
*merged* -- integrating both would double-count the overlap, and
discarding one (as an older version did) silently drops the mass of an
entire peak.

Each case integrates a sum of unit-normalized Gaussians, so the exact
answer is the number of peaks.  The narrow-sigma cases produce exact
zeros between the peaks (the exponential underflows), which is what
splits the scan into multiple groups.

Run from the repository root:
  python test/python/test_integrate_inspect_multimodal.py
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
from Ppq_py import integrate_inspect


def make_gaussian_sum(centers, sigma):
    """Sum of unit-normalized Gaussians; underflows to exact 0 far away."""
    norm = 1.0 / (sigma * np.sqrt(2.0 * np.pi))

    def g(er, ep, eq):
        total = 0.0
        for c in centers:
            total += norm * np.exp(-0.5 * ((er - c) / sigma) ** 2)
        return total

    return g


# (name, centers, sigma, erecoil_step) -- Ep = Eq = 5 puts the scan range at
# [~0, 10]; the scan step is erecoil_step.
CASES = [
    # two sharp peaks whose padded ranges overlap: the historical
    # pop-the-first-range bug returned ~1 here instead of 2
    ("overlapping windows", [5.0, 5.5], 0.002, 0.1),
    # two peaks with well-separated windows (must remain two ranges)
    ("well separated",      [3.0, 7.0], 0.002, 0.1),
    # three sharp peaks, adjacent pairs overlapping: exercises overlap
    # handling beyond the first pair
    ("three peaks",         [4.0, 4.5, 5.0], 0.002, 0.1),
    # single broad peak (the common case; scan sees one group)
    ("single peak",         [5.0], 0.3, 0.1),
]

failures = 0
for name, centers, sigma, erecoil_step in CASES:
    g = make_gaussian_sum(centers, sigma)
    result = integrate_inspect(g, 5.0, 5.0, centers[0], erecoil_step)
    integral, peaks = result["value"], result["peaks"]
    expected = float(len(centers))
    ok = abs(integral - expected) < 1e-6
    status = "PASS" if ok else "FAIL"
    print(f"{status}  {name:20s}: integral = {integral:.9f}  (expect {expected:.0f}, "
          f"{len(peaks)} range(s))")
    failures += 0 if ok else 1

# A slowly-decaying two-sided exponential peak, centered well away from
# both edges of erecoil_bounds: unlike the Gaussian cases above, this never
# underflows to exact 0.0 before erecoil_bounds' own edge (exp(-30) is
# ~9e-14, nowhere near float64's ~1e-308 underflow), but is utterly
# negligible (<1e-12 relative) well before it. Comparing against exact 0
# would make the scan keep widening right up to erecoil_bounds[1] and raise
# OutOfBoxError ("needs to extend past...") even though no real mass sits
# out there -- this is the regression this case guards against.
def exp_tail(er, ep, eq):
    return np.exp(-abs(er - 20.0))

try:
    result = integrate_inspect(exp_tail, 20.0, 20.0, 20.0, 0.1, erecoil_bounds=(0.0, 50.0))
    integral, peaks = result["value"], result["peaks"]
    expected = 2.0  # integral_-inf^inf exp(-|x|) dx = 2; the x<0 tail excluded by minx=0 is exp(-20), negligible
    ok = abs(integral - expected) < 1e-6 and peaks[0]["maxx"] < 50.0
    detail = "" if ok else f"integral={integral}, peaks={peaks}"
except Exception as e:
    ok = False
    detail = f"raised {type(e).__name__}: {e}"
status = "PASS" if ok else "FAIL"
print(f"{status}  {'slow exponential tail':20s}: {'ok' if ok else detail}")
failures += 0 if ok else 1

if failures:
    print(f"\n{failures} case(s) FAILED")
    sys.exit(1)
print("\nAll cases pass.")
