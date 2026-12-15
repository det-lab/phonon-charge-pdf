# 0026. boxsearch.py isolates crashes with os.fork() on Linux, not a subprocess relaunch

Status: Accepted
Date: 2026-12-14

## Context

`adr/0025-boxsearch-per-fit-ep-eq-floor.md` set up `boxsearch.py`'s crash-tolerant `run_range`:
a point whose check is unsafe calls `normgrid.fatal()` (`os._exit`, adr/0017 -- uncatchable by
design), which kills whatever process ran it. Its first (and, until now, only) isolation
mechanism was the one `normgrid.py`'s own `run_range` already used for a different crash
(`GLConvergenceError`): a `_worker` batch runs as its own `subprocess.Popen`/`run` child; if it
dies, the orchestrating loop relaunches a fresh `python3 boxsearch.py _worker ...` subprocess
for whatever points are still outstanding.

Run for real on Alderaan (28 ER fits, 44800 points, this session), this worked but ran much
slower than expected near a fit's own floor -- confirmed directly: aggregate throughput held
up fine through most of the search, then collapsed to roughly 1/15th of its earlier rate for
the last handful of chunks, which turned out to be exactly the ones straddling a fit's
non-monotonic unsafe pocket (adr/0025's own 413_ER_Cf finding: safe, unsafe, safe again as Eq
increases at fixed Ep). The reason: in a pocket like that, nearly every point in a chunk is
unsafe, so nearly every point costs a full subprocess relaunch -- a fresh Python interpreter
start plus re-importing numpy/scipy/`erecoil_fit`/`Ppq_py` from scratch, on the order of a few
hundred milliseconds to over a second, dwarfing the few milliseconds the actual
`Ppq_inspect_ER` check takes. The search still finished (needed four job resubmissions against
its 1-hour time limit instead of one, each pass finishing whatever its predecessor didn't reach
before being killed -- itself only tractable because `run_range` already skips points already
in the result file), but the slow pockets were clearly paying for something that had nothing to
do with the actual physics check.

The fix doesn't need to touch the grid at all -- lowering resolution specifically where the
boundary is complicated would risk the exact thing the whole dense-sweep approach (adr/0025)
exists to avoid: mis-bounding `ep_min`/`eq_min` by under-sampling precisely the region where the
safe/unsafe boundary is least simple. The actual cost is architectural, not a sampling
trade-off: what makes a subprocess relaunch slow is the *re-import*, not the isolation itself.
`os.fork()` gives the same isolation (a crash in the child cannot touch the parent) without
paying for it, since a forked child shares its parent's already-loaded modules via
copy-on-write -- no `python3` process start, no re-import, nothing to repeat. Reaping a forked
child (`os.waitpid`) costs on the order of microseconds to low milliseconds, not the few hundred
milliseconds to seconds a fresh interpreter start takes.

`os.fork()` is deliberately *not* used unconditionally. macOS numpy/scipy builds linked against
Apple's Accelerate framework can use Grand Central Dispatch internally, and forking a process
that has ever touched GCD is a well-known hang/crash hazard -- the exact reason CPython's own
`multiprocessing` module switched macOS's default start method from `"fork"` to `"spawn"` in
3.8. Nothing about this tool's actual target changes that calculus: Alderaan, the only place
this search needs to scale, is Linux, where fork-after-thread is the one real hazard (already
closed off by this session's own earlier fix -- `OMP_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1`/
`MKL_NUM_THREADS=1`, forced for exactly this reason, so BLAS has no live thread pool at fork
time). macOS only runs this tool locally, for development and `test/python/test_boxsearch.py`,
where the original (slower) subprocess-relaunch path is already proven correct and costs
nothing extra to keep as a fallback.

## Decision

`run_range` branches on a module-level `_CAN_FORK = hasattr(os, "fork") and
sys.platform.startswith("linux")`:

- **Linux (`_CAN_FORK`)**: `corners_for(spec)` and the per-fit `load_fit` cache are computed
  once in the long-lived calling process (the actual Slurm task), exactly as before. For each
  point, `_fork_check` forks a child that runs `is_safe` and exits 0 (survived) or crashes --
  either via `normgrid.fatal()`'s own `os._exit(1)` deep inside, or (for a genuinely unexpected,
  non-`fatal()` failure) a caught `Exception` printed via `traceback.print_exc()` before an
  explicit `os._exit(1)`, so a real bug stays visible in the job's log rather than being
  silently folded into "unsafe". The child always exits via `os._exit`, never a normal return,
  so a stdio buffer inherited un-flushed from the parent at fork time is never flushed a second
  time. The parent `os.waitpid`s synchronously and records the point based on the child's exit
  status.
- **Everywhere else (e.g. macOS)**: unchanged -- the `_worker` subprocess-relaunch-per-crash
  mechanism from adr/0025, kept verbatim as the portable fallback.

Both paths write to the same result-file format and are interchangeable from `merge`'s
perspective; nothing about `make-spec`/`chunks`/`merge` or the result-file contents changes.

## Consequences

- **This is a pure performance change, not a correctness one.** Either path gives identical
  verdicts for identical points -- `_CAN_FORK` only changes how a crash is isolated, never
  whether a point is judged safe or unsafe. `test_boxsearch.py`'s existing end-to-end run
  against a real registry fit (402_ER_Ba) exercises whichever path the platform it runs on
  actually takes, so no separate fork-specific test was added; a new assertion just confirms
  `_CAN_FORK` reflects the platform.
- **This has not yet been measured in a fit's own non-monotonic pocket on Alderaan** (where it
  matters) -- only confirmed to preserve existing behavior locally on macOS (always the
  fallback path, so unchanged). The first full Alderaan run after this change is the real test
  of the speedup; expect it to resubmit far fewer times than the four passes the original
  subprocess-only version needed for the 28-fit ER search this session.
- **Left deliberately untried**: `multiprocessing`'s own fork-based pools, or a persistent
  worker pool reused across many chunks. Plain `os.fork()` per point, called directly, is the
  smallest change that removes the actual cost (re-import) without adding a new dependency or a
  new failure mode of its own to reason about -- worth revisiting only if per-fork overhead
  itself (not re-import) ever becomes the bottleneck, which it is not here.
