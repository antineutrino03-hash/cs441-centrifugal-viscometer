"""Make a shareable copy of the inference store.

`data/rf_store_v1.npz` is the one file the inference notebooks need -- cell 1 builds
it from `data/manifest.toml` and the git-ignored run caches, and nothing after cell 1
touches `figures/` again. It is therefore the whole dataset as far as a reader is
concerned, but it is not fit to upload as it stands, for two reasons:

1. **It carries an absolute path.** `save_store` writes a provenance blob, and the
   notebook puts `str(ROOT)` in it -- which is a local path containing a username.
   This script replaces it with a marker.
2. **It is 130 MB of float64**, where every array in it is a surface height measured
   against a 2% sensor noise model. float32 keeps ~7 significant digits, which is
   four orders more than the data can support, and roughly halves the file.

Time axes are an exception and stay float64 by default: `Omega t` reaches 3.6e5 in
the slowest run, where float32 spacing is ~0.04 -- small against the march but not
obviously small against every use, and the time arrays are a negligible share of the
bytes. `--all` downcasts them too.

Usage:

    python inference/make_share_store.py                     # -> data/rf_store_v1_share.npz
    python inference/make_share_store.py --out /tmp/store.npz --all
    python inference/make_share_store.py --dtype float64     # strip the path only

The script verifies what it did: it reloads the copy it wrote and prints the worst
relative difference per field against the original, which must be at the float32
round-off level (~1e-7) and is 0 for anything left in float64.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from inference import helpers as H                                     # noqa: E402

# Kept at full precision unless --all: see the module docstring.
TIME_KEYS = ("t", "t_field")
# Provenance entries that name this machine rather than the data.
LOCAL_KEYS = ("root", "path", "cwd", "home", "user")


def strip_local(prov):
    """Provenance with machine-specific paths replaced by a marker.

    Keeps the keys, because their absence would be as confusing as a wrong value:
    a reader should see that a root was recorded and that it was removed on purpose."""
    out = dict(prov)
    for k in LOCAL_KEYS:
        if k in out:
            out[k] = "<repository root, removed for sharing>"
    return out


def downcast(store, dtype=np.float32, keep_time=True):
    """Every floating array to `dtype`, except the time axes when `keep_time`.

    Integer and boolean arrays are left alone: they are exact, and they are small."""
    n = 0
    for rec in store:
        for k, v in list(rec.items()):
            if not isinstance(v, np.ndarray) or v.dtype.kind != "f":
                continue
            if keep_time and k in TIME_KEYS:
                continue
            if v.dtype != dtype:
                rec[k] = v.astype(dtype)
                n += 1
    return n


def worst_error(a, b):
    """Max |a - b| / max(|a|) over the overlap, or nan if either is empty."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.size == 0 or a.shape != b.shape:
        return np.nan
    scale = max(float(np.nanmax(np.abs(a))), 1e-300)
    return float(np.nanmax(np.abs(a - b))/scale)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=str(ROOT/"data"/"rf_store_v1.npz"))
    ap.add_argument("--out", default=str(ROOT/"data"/"rf_store_v1_share.npz"))
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"),
                    help="float64 strips the path and rewrites, changing no number")
    ap.add_argument("--all", action="store_true",
                    help="downcast the time axes as well (see the module docstring)")
    ap.add_argument("--keep-root", action="store_true",
                    help="leave the provenance alone; do not use for a public upload")
    a = ap.parse_args(argv)

    src, out = Path(a.src), Path(a.out)
    if not src.exists():
        raise SystemExit(f"no store at {src}\n  run cell 1 of the inference notebook "
                         f"with REBUILD = True first")
    store, prov = H.load_store(src)
    n_field = sum(1 for r in store if "h_rt" in r)
    print(f"read {len(store)} runs from {src.name} "
          f"({src.stat().st_size/2**20:.0f} MiB, {n_field} with h(r, t))")

    dt = np.dtype(a.dtype)
    n = downcast(store, dt, keep_time=not a.all) if dt == np.float32 else 0
    print(f"  downcast {n} arrays to {dt.name}"
          + ("" if a.all else f", keeping {'/'.join(TIME_KEYS)} at float64"))

    new_prov = dict(prov if a.keep_root else strip_local(prov))
    new_prov.update(shared_from=src.name, shared_dtype=dt.name,
                    shared_time_dtype="float64" if (dt == np.float32 and not a.all)
                    else dt.name,
                    note="float32 is far finer than the 2% sensor noise the "
                         "notebooks apply; see DATA.md")
    if not a.keep_root:
        print("  provenance: machine-specific paths replaced by a marker")

    H.save_store(store, out, new_prov)
    sz, sz0 = out.stat().st_size/2**20, src.stat().st_size/2**20
    print(f"wrote {out}  ({sz:.0f} MiB, {100*sz/sz0:.0f}% of the original)")

    # ---- verify, rather than assume: reload and compare field by field ----
    back, back_prov = H.load_store(out)
    if len(back) != len(store):
        raise SystemExit("run count changed on the round trip -- do not upload this")
    ref, _ = H.load_store(src)
    worst = {}
    for r0, r1 in zip(ref, back):
        if r0.get("id") != r1.get("id"):
            raise SystemExit("run order changed on the round trip")
        for k, v in r0.items():
            if isinstance(v, np.ndarray) and v.dtype.kind == "f":
                e = worst_error(v, r1[k])
                if np.isfinite(e):
                    worst[k] = max(worst.get(k, 0.0), e)
    print("\nworst relative difference against the original, by field:")
    for k in sorted(worst):
        print(f"  {k:<10s}{worst[k]:10.2e}" + ("   (exact)" if worst[k] == 0 else ""))
    bad = {k: v for k, v in worst.items() if v > 1e-6}
    if bad:
        raise SystemExit(f"\nfields differ by more than float32 round-off: {bad}\n"
                         f"  something other than precision changed -- do not upload")
    leaked = [k for k in LOCAL_KEYS
              if isinstance(back_prov.get(k), str) and "/" in back_prov[k]]
    if leaked and not a.keep_root:
        raise SystemExit(f"\na path survived in the provenance: {leaked}")
    print("\nchecks passed: same runs, same order, differences at float32 round-off"
          + ("" if a.keep_root else ", no local paths"))
    print(f"\nupload {out.name} and point the form's data box at it. A reader needs "
          f"it at\n  data/rf_store_v1.npz (rename it) and REBUILD = False in cell 1. "
          f"See DATA.md.")


if __name__ == "__main__":
    main()
