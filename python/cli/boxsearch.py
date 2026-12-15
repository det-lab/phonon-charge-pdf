"""
Find, per PErecoil fit, how far down an MCMC's Ep/Eq fit region can go
before the resolution-smeared ER/NR likelihood needs a recoil energy the
fit's own [valid_min, valid_max] (adr/0016) has no data for.

Why this exists: `Ppq_compiled`'s region check (Ppq_fort_s.f90) only
validates a mode's own location, not the +/-8 sigma integration window built
around it (see python/Ppq_py.py's integrate_inspect, and the window's own
trapezoid sum in src/Ppq_fort_s.f90) -- a window that pokes past valid_min or
valid_max at even one node turns the whole region integral quietly NaN
there.  So the *true* floor on Ep/Eq isn't the fit's valid_min itself, it's
wherever the resolution-smeared window first clears it -- and because the
smeared peak location is not guaranteed monotonic in Eq at fixed Ep (seen
directly for 413_ER_Cf: safe at Eq 1.5-4 and 9.84, unsafe at Eq 5-9, all at
the same Ep), a simple bisection search can walk straight past an isolated
unsafe pocket.  This instead densely samples the whole (Ep, Eq) plane near
threshold and takes ep_min/eq_min from the bounding box of every unsafe
point found -- correct regardless of how jagged the true boundary is.

Pipeline (mirrors normgrid.py's make-spec/chunks/run/merge):

  make-spec   write a search spec: for each fit, a uniform (Ep, Eq) grid
              from --grid-min up to max(--grid-max, --grid-span * valid_min)
              (small valid_min fits need less headroom; a few keV of margin
              rarely costs anything on the --grid-max floor, so it's cheap
              insurance for the rest)
  chunks      split it into (start, stop) ranges, one per batch job
  run         worker: check a range of (fit, Ep, Eq) points against every
              corner of the band's resolution box (normgrid.default_box),
              crash-tolerant and resumable -- a point whose peak lands
              outside the fit's valid region calls normgrid.fatal()
              (adr/0017, os._exit, uncatchable by design), so the crash
              itself *is* the verdict, recorded as unsafe directly (no
              ambiguity the way a GLConvergenceError has in normgrid.py).
              On Linux, each point's check runs in an os.fork()'d child
              (cheap: no re-import), so a crash costs only reaping that
              child; elsewhere (no fork, e.g. macOS) it falls back to
              relaunching a `_worker` subprocess per crash -- correct
              either way, just slower wherever nearly every point crashes
              (a fit's non-monotonic unsafe pocket; see adr/0026)
  merge       combine result files into {fit_name: {ep_min, eq_min, ...}},
              refusing to finish a fit whose unsafe region still touches
              the grid's own far corner (--grid-max was too small for it)

Usage:  python python/cli/boxsearch.py --help
Cluster: table_building/slurm/boxsearch.sbatch + submit_boxsearch.sh
"""

import argparse
import bisect
import glob
import itertools
import json
import math
import os
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import normgrid as ng
from erecoil_fit import load_fit, list_fits
from Ppq_py import Ppq_inspect_ER, Ppq_inspect_NR

DEFAULT_GRID_MIN = 0.5
DEFAULT_GRID_MAX = 40.0
DEFAULT_GRID_STEP = 1.0
# Ppq_inspect_ER/NR's own docstrings: peaks as narrow as ~0.06 keV can fall
# entirely between coarser grid nodes and be missed (confirmed directly this
# session: 0.5 keV produced a spuriously "stuck" peak location for
# 413_ER_Cf). 0.02 reproduced every spot-check done by hand.
DEFAULT_ERECOIL_STEP = 0.02
DEFAULT_EPS = ng.DEFAULT_FIXED["eps"]
DEFAULT_Z = ng.DEFAULT_FIXED["Z"]


def fit_names_for_band(band):
    """Every registry fit (erecoil_fit.list_fits) for this band, e.g. ER ->
    ["402_ER_Ba", "402_ER_Cf", ...] -- the <detector>_<band>_<source> naming
    convention means the band is always the middle underscore-token."""
    return [n for n in list_fits() if n.split("_")[1] == band]


def _grid(lo, hi, step):
    n = int(math.floor((hi - lo) / step + 1e-9)) + 1
    return [round(lo + i * step, 6) for i in range(n)]


def make_search_spec(band, fit_names, *, grid_min=DEFAULT_GRID_MIN, grid_max=DEFAULT_GRID_MAX,
                     grid_step=DEFAULT_GRID_STEP, grid_span=4.0, erecoil_step=DEFAULT_ERECOIL_STEP,
                     box=None, corners="full"):
    if band not in ng.BAND_AXES:
        raise ValueError(f"band must be 'NR' or 'ER', got {band!r}")
    if corners not in ("full", "reduced"):
        raise ValueError(f"corners must be 'full' or 'reduced', got {corners!r}")
    box = box or ng.default_box(band)
    fits = []
    for name in fit_names:
        fit = load_fit(name)
        hi = max(grid_max, grid_span * fit.valid_min)
        grid = _grid(grid_min, hi, grid_step)
        fits.append({"name": name, "valid_min": fit.valid_min, "valid_max": fit.valid_max,
                    "grid_lo": grid_min, "grid_hi": grid[-1], "grid_step": grid_step, "n": len(grid)})
    return {"kind": "boxsearch", "band": band, "box": {a: list(box[a]) for a in ng.BAND_AXES[band]},
            "corners": corners, "erecoil_step": erecoil_step, "fits": fits}


def save_spec(spec, path):
    with open(path, "w") as f:
        json.dump(spec, f, indent=2)


def load_spec(path):
    with open(path) as f:
        return json.load(f)


def _offsets(spec):
    """Cumulative point count before each fit, for bisecting a flat index
    to (fit_index, local_index)."""
    offsets = [0]
    for fit in spec["fits"]:
        offsets.append(offsets[-1] + fit["n"] ** 2)
    return offsets


def n_points(spec):
    return _offsets(spec)[-1]


def coords_at(spec, i):
    """Flat index -> (fit_name, Ep, Eq)."""
    offsets = _offsets(spec)
    fi = bisect.bisect_right(offsets, i) - 1
    fit = spec["fits"][fi]
    local = i - offsets[fi]
    grid = _grid(fit["grid_lo"], fit["grid_hi"], fit["grid_step"])
    row, col = divmod(local, len(grid))
    return fit["name"], grid[row], grid[col]


def corners_for(spec):
    """List of physical-parameter kwarg dicts (one per box corner) to check
    every (Ep, Eq) point against. 'full': every independent combination of
    axis extremes (2**len(BAND_AXES[band]); the brute-force, always-correct
    choice). 'reduced': p0/dp and q0/dq each collapsed to just their
    tight-tight and loose-loose combinations (dropping the two mixed
    corners per pair) -- cuts the corner count by 4x, spot-checked against
    'full' for several ER fits this session (only the tight-tight/
    loose-loose corners ever bound), but validated for ER only: pass
    corners='full' for NR, or for an ER fit you have not already checked
    against 'full'."""
    band, box = spec["band"], spec["box"]
    axis_values = {a: list(box[a]) for a in ng.BAND_AXES[band]}
    if spec["corners"] == "full":
        keys = list(axis_values)
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(axis_values[k] for k in keys))]
    else:
        if band != "ER":
            raise ValueError("corners='reduced' is only validated for band='ER'")
        p_res = [(box["p0"][0], box["p0"][0] + box["dp"][0]), (box["p0"][1], box["p0"][1] + box["dp"][1])]
        q_res = [(box["q0"][0], box["q0"][0] + box["dq"][0]), (box["q0"][1], box["q0"][1] + box["dq"][1])]
        combos = [{"F0": F0, "V": V, "p0": p0, "p10": p10, "q0": q0, "q10": q10}
                 for F0, V, (p0, p10), (q0, q10) in itertools.product(box["F0"], box["V"], p_res, q_res)]
        return combos
    # 'full' combos carry dp/dq rather than p10/q10; convert each to a copy.
    out = []
    for c in combos:
        c = dict(c)
        dp, dq = c.pop("dp", 0.0), c.pop("dq", 0.0)
        c["p10"] = c["p0"] + dp
        c["q10"] = c["q0"] + dq
        out.append(c)
    return out


def is_safe(band, fit, ep, eq, erecoil_step, corners):
    """True if every corner's located peak sits inside the fit's valid
    region; never returns False from inside this process -- an unsafe
    corner calls normgrid.fatal() (os._exit), which is the point: see
    run_range's crash-recovery loop, the only place a 'this point is
    unsafe' verdict actually gets recorded."""
    for c in corners:
        if band == "NR":
            Ppq_inspect_NR(ep, eq, Z=DEFAULT_Z, eps=DEFAULT_EPS, erecoil_step=erecoil_step,
                          PErecoil=fit, **c)  # c already carries 'k' (a BAND_AXES["NR"] axis)
        else:
            Ppq_inspect_ER(ep, eq, eps=DEFAULT_EPS, erecoil_step=erecoil_step, PErecoil=fit, **c)
    return True


# ---------------------------------------------------------------------------
# Worker / crash-tolerant run (mirrors normgrid.py's _worker/run_range)
# ---------------------------------------------------------------------------

def read_results(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and not line.startswith("#"):
                    out[int(parts[0])] = bool(int(parts[1]))
    return out


def _append(path, i, safe):
    with open(path, "a") as f:
        f.write(f"{i} {1 if safe else 0}\n")


def _worker(spec_path, out, todo_path, progress_path):
    spec = load_spec(spec_path)
    corners = corners_for(spec)
    todo = [int(x) for x in open(todo_path).read().split()]
    fit_cache = {}
    for i in todo:
        with open(progress_path, "w") as f:
            f.write(str(i))
        name, ep, eq = coords_at(spec, i)
        if name not in fit_cache:
            fit_cache.clear()  # one fit's points are contiguous in the flat
            fit_cache[name] = load_fit(name)  # index order; no need to keep more than one
        safe = is_safe(spec["band"], fit_cache[name], ep, eq, spec["erecoil_step"], corners)
        _append(out, i, safe)


# A point whose check is unsafe calls normgrid.fatal() (os._exit,
# adr/0017) -- uncatchable by design, so whatever process ran it dies
# immediately. On Linux, os.fork() isolates each point's check in a
# child that costs almost nothing to spin up (copy-on-write, no
# re-import), so a crash only costs reaping that child -- not
# relaunching a whole Python process, previously the dominant cost in a
# fit's non-monotonic unsafe pockets, where nearly every point crashes
# (see adr/0026). macOS is deliberately excluded: numpy/scipy builds
# linked against Accelerate can use Grand Central Dispatch internally,
# and forking a process that has ever touched GCD is a known hang/crash
# hazard -- the same reason CPython's multiprocessing switched macOS's
# default start method from "fork" to "spawn" in 3.8. Alderaan, where
# this tool actually needs to scale, is Linux, so nothing is lost in
# practice; macOS (local dev/testing) just takes the slower, always-safe
# fallback below.
_CAN_FORK = hasattr(os, "fork") and sys.platform.startswith("linux")


def _fork_check(spec, fit, ep, eq, corners):
    """Run is_safe for one point in a freshly forked child; return
    whether it survived. The child never returns normally -- os._exit
    (not sys.exit) skips Python's interpreter shutdown, so a duplicated,
    not-yet-flushed stdio buffer inherited from the parent at fork time
    is never flushed a second time."""
    pid = os.fork()
    if pid == 0:
        try:
            is_safe(spec["band"], fit, ep, eq, spec["erecoil_step"], corners)
        except Exception:
            traceback.print_exc()  # an unexpected (non-fatal()) failure -- keep it visible, then treat as unsafe
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def run_range(spec_path, start, stop, out, quiet=False):
    """Evaluate points [start, stop) into `out`, skipping any already done.
    A point whose check calls normgrid.fatal() (os._exit -- an unsafe
    corner, adr/0017) kills whatever process ran it; unlike normgrid.py's
    own run_range (which has a GLConvergenceError's nan/--retry-failed
    case to carry over), a crash here is never ambiguous, so it's
    recorded as unsafe directly, no retry. See _CAN_FORK's docstring for
    which of the two crash-isolation mechanisms below actually runs."""
    spec = load_spec(spec_path)
    stop = min(stop, n_points(spec))
    t0 = time.time()

    if _CAN_FORK:
        corners = corners_for(spec)
        fit_cache = {}
        done = read_results(out)
        for i in range(start, stop):
            if i in done:
                continue
            name, ep, eq = coords_at(spec, i)
            if name not in fit_cache:
                fit_cache.clear()  # one fit's points are contiguous in the
                fit_cache[name] = load_fit(name)  # flat index order
            safe = _fork_check(spec, fit_cache[name], ep, eq, corners)
            _append(out, i, safe)
            if not safe and not quiet:
                print(f"point {i} ({name} Ep={ep} Eq={eq}) unsafe; recorded, continuing", flush=True)
    else:
        progress, todo_path = out + ".progress", out + ".todo"
        attempted = set()
        while True:
            done = read_results(out)
            todo = [i for i in range(start, stop) if i not in attempted and i not in done]
            if not todo:
                break
            with open(todo_path, "w") as f:
                f.write(" ".join(map(str, todo)))
            cmd = [sys.executable, os.path.abspath(__file__), "_worker", "--spec", spec_path,
                   "--out", out, "--todo", todo_path, "--progress", progress]
            rc = subprocess.run(cmd).returncode
            if rc == 0:
                break
            bad = int(open(progress).read())
            attempted.add(bad)
            _append(out, bad, False)
            if not quiet:
                name, ep, eq = coords_at(spec, bad)
                print(f"point {bad} ({name} Ep={ep} Eq={eq}) unsafe (worker exit {rc}); recorded, continuing",
                     flush=True)
        for p in (progress, todo_path):
            if os.path.exists(p):
                os.remove(p)

    done = read_results(out)
    n_done = sum(1 for i in range(start, stop) if i in done)
    if not quiet:
        print(f"[{start}, {stop}): {n_done}/{stop - start} done in {time.time() - t0:.0f} s -> {out}")
    return n_done == stop - start


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def gather_results(spec, paths):
    results = {}
    for path in paths:
        results.update(read_results(path))
    return results


def merge(spec, results, *, margin=0.0):
    """{fit_name: {ep_min, eq_min, valid_min, valid_max, grid_hi, n_points,
    n_unsafe, hit_grid_edge}}.

    Taking the max Ep and max Eq independently over every unsafe point in
    the grid is too conservative in a self-defeating way: a point like
    (Ep=34.5, Eq=0.5) is unsafe purely because Eq=0.5 is low (Eq alone can
    be unsafe regardless of Ep -- Y=1 for ER ties Eq almost directly to
    Erecoil), so once eq_min is raised past 0.5 that point falls outside
    the declared box and should no longer inflate ep_min. So this is not
    a single max over all unsafe points; it is, in order:

      1. eq_min: a column (one Eq value, every Ep up to grid_hi) is
         "stuck" if even Ep=grid_hi is unsafe there -- i.e. nothing in the
         tested Ep range rescues that Eq. eq_min is one grid step above
         the highest stuck column. (Eq is the tighter constraint here,
         confirmed empirically this session, hence resolving it first.)
      2. ep_min: given that eq_min, the highest Ep needed to clear every
         surviving column (Eq >= eq_min) -- no longer polluted by columns
         eq_min has already excluded.

    hit_grid_edge: eq_min itself reached the grid's top (every column was
    stuck), or the resulting ep_min did (some surviving column needs Ep
    right at the tested edge) -- either way the search window was too
    small for this fit; rerun it with a larger --grid-max/--grid-span."""
    offsets = _offsets(spec)
    missing = [i for i in range(offsets[-1]) if i not in results]
    if missing:
        raise ValueError(f"{len(missing)} point(s) missing from results, e.g. index {missing[0]} "
                         f"({coords_at(spec, missing[0])}); re-run those chunks before merging")
    out = {}
    for fi, fit in enumerate(spec["fits"]):
        grid = _grid(fit["grid_lo"], fit["grid_hi"], fit["grid_step"])
        n = len(grid)
        base = offsets[fi]
        safe = lambda row, col: results[base + row * n + col]  # row=Ep index, col=Eq index

        stuck_cols = [col for col in range(n) if not safe(n - 1, col)]
        eq_min_idx = min((max(stuck_cols) + 1) if stuck_cols else 0, n - 1)
        hit_grid_edge = bool(stuck_cols) and max(stuck_cols) == n - 1

        max_row_idx = 0
        for col in range(eq_min_idx, n):
            unsafe_rows = [row for row in range(n) if not safe(row, col)]
            if unsafe_rows:
                max_row_idx = max(max_row_idx, max(unsafe_rows) + 1)
        ep_min_idx = min(max_row_idx, n - 1)
        hit_grid_edge = hit_grid_edge or ep_min_idx == n - 1

        n_unsafe = sum(1 for i in range(base, offsets[fi + 1]) if not results[i])
        out[fit["name"]] = {
            "ep_min": round(grid[ep_min_idx] + margin, 6), "eq_min": round(grid[eq_min_idx] + margin, 6),
            "valid_min": fit["valid_min"], "valid_max": fit["valid_max"],
            "grid_hi": grid[-1], "n_points": n ** 2, "n_unsafe": n_unsafe,
            "hit_grid_edge": hit_grid_edge,
        }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make-spec", help="write a search spec")
    p.add_argument("--band", required=True, choices=["NR", "ER"])
    p.add_argument("--fits", nargs="+", default=None,
                   help="registry fit names (erecoil_fit.list_fits) to search; default: every "
                        "fit of this band")
    p.add_argument("--grid-min", type=float, default=DEFAULT_GRID_MIN)
    p.add_argument("--grid-max", type=float, default=DEFAULT_GRID_MAX,
                   help="floor on the search window's upper edge in both Ep and Eq")
    p.add_argument("--grid-span", type=float, default=4.0,
                   help="also search up to this many multiples of the fit's own valid_min, "
                        "if that exceeds --grid-max")
    p.add_argument("--grid-step", type=float, default=DEFAULT_GRID_STEP)
    p.add_argument("--erecoil-step", type=float, default=DEFAULT_ERECOIL_STEP)
    p.add_argument("--box", nargs="+", default=None, metavar="AXIS=LO:HI",
                   help="replace axes of the band's default box, as normgrid.py make-spec's --box")
    p.add_argument("--corners", choices=["full", "reduced"], default="full",
                   help="'reduced' is only validated for band=ER (see corners_for's docstring)")
    p.add_argument("--out", required=True)

    p = sub.add_parser("chunks", help="print 'start stop' ranges of --size points")
    p.add_argument("spec"); p.add_argument("--size", type=int, default=500)

    p = sub.add_parser("run", help="check points [start, stop) (worker)")
    p.add_argument("--spec", required=True); p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=10**12); p.add_argument("--out", required=True)

    p = sub.add_parser("_worker"); p.add_argument("--spec"); p.add_argument("--out")
    p.add_argument("--todo"); p.add_argument("--progress")

    p = sub.add_parser("merge", help="combine result files into {fit: {ep_min, eq_min, ...}}")
    p.add_argument("--spec", required=True)
    p.add_argument("--results", nargs="+", required=True, help="result files or globs")
    p.add_argument("--out", required=True)
    p.add_argument("--margin", type=float, default=0.0,
                   help="padding added on top of the measured ep_min/eq_min")

    a = ap.parse_args(argv)
    expand = lambda pats: sorted({f for pat in pats for f in (glob.glob(pat) or [pat])})

    if a.cmd == "make-spec":
        fits = a.fits or fit_names_for_band(a.band)
        box = ng.parse_box(a.box, a.band) if a.box else None
        spec = make_search_spec(a.band, fits, grid_min=a.grid_min, grid_max=a.grid_max,
                                grid_span=a.grid_span, grid_step=a.grid_step,
                                erecoil_step=a.erecoil_step, box=box, corners=a.corners)
        save_spec(spec, a.out)
        print(f"{a.out}: {len(fits)} fits, {n_points(spec)} points")
    elif a.cmd == "chunks":
        n = n_points(load_spec(a.spec))
        for s in range(0, n, a.size):
            print(s, min(s + a.size, n))
    elif a.cmd == "run":
        ok = run_range(a.spec, a.start, a.stop, a.out)
        sys.exit(0 if ok else 2)
    elif a.cmd == "_worker":
        _worker(a.spec, a.out, a.todo, a.progress)
    elif a.cmd == "merge":
        spec = load_spec(a.spec)
        results = gather_results(spec, expand(a.results))
        out = merge(spec, results, margin=a.margin)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)
        n_edge = sum(1 for v in out.values() if v["hit_grid_edge"])
        print(f"{a.out}: {len(out)} fits" + (f" -- {n_edge} hit the grid edge, see hit_grid_edge" if n_edge else ""))


if __name__ == "__main__":
    main()
