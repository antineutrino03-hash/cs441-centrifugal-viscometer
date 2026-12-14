"""Loader for the stored centrifugal-viscometer runs, for the inference notebooks.

No Firedrake. Reads `data/manifest.toml` (the committed index) and the git-ignored
`figures/container_spinup_viscosity_cache/*.npz` (the data), and returns one record
per run carrying its dimensionless groups, its mesh, its Young-Laplace targets and
its time series.

This is a condensation of the loader in `examples/cv_visualise.ipynb`, kept as a
module because more than one inference notebook needs it and because the on-disk
traps it handles are invisible in the files and not worth re-deriving:

1. A `v = 1` cache entry stores *code* time; `v >= 2` stores Omega t. Everything
   returned here is Omega t.
2. Three trace layouts, from three generations of script: one run per file (`t`),
   several runs per summary file (`{i}/t`, found by Reynolds number), and the
   oldest pair keyed by model name (`Newtonian/t`).
3. **h(r, t) comes in two forms, on two different time grids.** Recording is part
   of the cache key, so a run has a profile only if it was launched asking for
   one. `--movie N` gives N frames on a *log-spaced* grid of its own (13 runs,
   all Bo = 50, Fr in {2, 3}, Newtonian), with the radii not stored at all --
   reconstructed here from the grading parameter in the key. `--prof` gives the
   surface on the *uniform trace grid*, every step, with the radii stored. The
   two must not be pooled silently, so `fields()` says which it returned.

Public API:

    defaults, runs = load_runs()      # every run whose files are present
    store           = build_store()   # the same, with the series attached
    save_store(store, path); store, prov = load_store(path)
    inventory(store)                  # print what is and is not there
"""

import json
import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np

TRACE_KEYS = ("t", "axis", "wall", "mid", "vol")      # as written in the caches
SERIES = ("t", "h_axis", "h_wall", "swirl", "vol")    # as named in a record


# ------------------------------------------------------------------ the repo
def find_root(start=None):
    """The repository root, from wherever the notebook or script was opened."""
    p = Path(start or Path.cwd()).resolve()
    for q in [p, *p.parents]:
        if (q/"data"/"manifest.toml").exists():
            return q
    raise FileNotFoundError("open this from inside the repository")


def git_hash(root=None):
    """The working-tree commit, or '' if git cannot say. Provenance only."""
    root = root or find_root()
    try:
        out = subprocess.run(["git", "-C", str(root), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:                                  # noqa: BLE001 - provenance
        return ""


# ------------------------------------------------------------- cache keys
def parse_key(txt):
    """`a=1;b='x';c=np.float64(2.0)` into a dict. Same parser as
    examples/cv_inventory.py and examples/cv_visualise.ipynb."""
    out = {}
    for field in str(txt).split(";"):
        if "=" not in field:
            out[field] = True                          # the bare `steady` marker
            continue
        k, v = field.split("=", 1)
        v = re.sub(r"np\.float64\(([^)]*)\)", r"\1", v).strip()
        if v.startswith("("):
            out[k] = v                                 # a tuple of snapshot times
        elif v.startswith(("'", '"')):
            out[k] = v.strip("'\"")
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def _npz(path):
    return np.load(path, allow_pickle=False)


def _key_of(path):
    d = _npz(path)
    return parse_key(d["_key"]) if "_key" in d.files else {}


def _n_frames(path):
    d = _npz(path)
    return len(d["movie_t"]) if "movie_t" in d.files else 0


def _n_prof(path):
    """Rows of h(r, t) on the trace grid in this file (--prof), or 0."""
    d = _npz(path)
    return len(d["prof_t"]) if "prof_t" in d.files else 0


# ---------------------------------------------------------------- the index
def _augment(rec, root):
    """One manifest row, plus what only the files can say: Omega, nu, the time
    rescaling its schema needs, and which file (if any) holds field frames."""
    paths = [root/f for f in rec["files"]]
    key = next((k for k in (_key_of(p) for p in paths) if k), {})
    v = key.get("v", 1)
    # Omega: derived from Fr in the dimensionless families (R = g = 1), explicit in
    # the v = 1 keys, where Fr was varied through g at fixed Omega instead.
    omega = float(np.sqrt(rec["Fr"])) if v >= 2 else float(key.get("omega", 1.0))
    frames = [(p, _n_frames(p)) for p in paths]
    best, n = max(frames, key=lambda it: it[1])
    # A --prof file and its --movie-less twin are the same march under two keys,
    # so a run can hold both; they are counted separately and neither hides the
    # other. The traces are identical in either, by construction.
    profs = [(p, _n_prof(p)) for p in paths]
    pbest, pn = max(profs, key=lambda it: it[1])
    return dict(rec, paths=paths, key=key, key_v=v, omega=omega,
                nu=omega/rec["Re"],                    # nu = Omega R^2/Re, R = 1
                # v = 1 files store code time; everything downstream wants Omega t.
                t_rescale=(omega if v < 2 else 1.0),
                field_path=best if n else None, n_frames=n,
                prof_path=pbest if pn else None, n_prof=pn)


def load_runs(root=None):
    """`(defaults, runs)`: the manifest's run-independent settings, and every row
    whose files are on disk. Rows whose cache is missing are dropped and listed."""
    root = Path(root) if root else find_root()
    with open(root/"data"/"manifest.toml", "rb") as fh:
        man = tomllib.load(fh)
    defaults = {k: v for k, v in man.items() if k != "run"}
    runs, missing = [], []
    for r in man["run"]:
        (runs if all((root/f).exists() for f in r["files"]) else missing).append(r)
    if missing:
        print(f"helpers: {len(missing)} manifest rows skipped, cache files missing: "
              f"{[r['id'] for r in missing]}")
    return defaults, [_augment(r, root) for r in runs]


# ------------------------------------------------------------------- traces
def _which_run(d, run):
    """Which `{i}/...` block of a multi-run summary file holds this run. The two
    summary files index their sweeps differently -- one stores `Re`, the older one
    only `nu` -- and neither says which; matched on the log of whichever is there."""
    for field, want in (("Re", run["Re"]), ("nu", run["nu"])):
        if field in d.files:
            have = np.atleast_1d(np.asarray(d[field], float))
            return int(np.argmin(np.abs(np.log10(have/want))))
    return None


def traces(run):
    """The recorded traces of one run, in Omega t: h on the axis and at the wall,
    the swirl at mid-radius (already a ratio to Omega r) and the volume."""
    for p in run["paths"]:
        d = _npz(p)
        if "t" in d.files:
            o = {q: np.asarray(d[q], float) for q in TRACE_KEYS if q in d.files}
            break
        stem = run["model"].capitalize()
        if f"{stem}/t" in d.files:
            o = {q: np.asarray(d[f"{stem}/{q}"], float) for q in TRACE_KEYS
                 if f"{stem}/{q}" in d.files}
            break
        i = _which_run(d, run)
        if i is not None:
            o = {q: np.asarray(d[f"{i}/{q}"], float) for q in TRACE_KEYS
                 if f"{i}/{q}" in d.files}
            break
    else:
        raise KeyError(f"{run['id']}: no traces in {[p.name for p in run['paths']]}")
    o["t"] = o["t"]*run["t_rescale"]                   # -> Omega t, whatever was stored
    return o


# ------------------------------------------------------------------- fields
def radial_grid(n, beta):
    """The radii the runs recorded h on. `Sampler` in
    examples/container_spinup_viscosity.py evaluates at r = R*cluster_high(beta)(s)
    for n points s in [1e-3, 1 - 1e-6]; reconstructed rather than stored, so it
    depends on the radial grading in the run's key -- which is read, not assumed."""
    s = np.linspace(1e-3, 1 - 1e-6, n)
    return s if beta == 0 else np.tanh(beta*s)/np.tanh(beta)


def fields(run):
    """The best h(r, Omega t) this run has, or None if it has traces only.

    `{'t', 'r', 'h', 'kind', 'path'}`. `kind = "prof"` is the surface on the
    uniform trace grid, every step, with the radii as stored; `kind = "movie"`
    is N frames on a log-spaced grid, with `rate` = u_theta/(Omega r), `psi` and
    `Zp` beside h and the radii reconstructed. Dense profiles win where a run
    has both, which is what a time-trace inference wants -- but read `kind`
    before pooling two runs' profiles, because the time grids differ."""
    if run.get("prof_path"):
        d = _npz(run["prof_path"])
        return {"t": np.asarray(d["prof_t"], float)*run["t_rescale"],
                "r": np.asarray(d["prof_r"], float),
                "h": np.asarray(d["prof"], float),
                "kind": "prof", "path": run["prof_path"]}
    if not run["field_path"]:
        return None
    d = _npz(run["field_path"])
    h = np.asarray(d["movie_h"], float)
    out = {"t": np.asarray(d["movie_t"], float)*run["t_rescale"],
           "r": radial_grid(h.shape[1], run["key"].get("beta", 1.5)), "h": h,
           "kind": "movie", "path": run["field_path"]}
    out.update({q: np.asarray(d[f"movie_{q}"], float) for q in ("rate", "psi", "Zp")
                if f"movie_{q}" in d.files})
    return out


def snapshots(run):
    """`{'t', 'r', 'h'}` from the four stored `snap{N}/h` profiles of the legacy
    summary files -- four frames, not a movie, but the only h(r, t) the Bo = 15
    Fr = 2 family and the single Giesekus run have.

    Two things to know. The frame time is the integer in the key (`snap10` ->
    Omega t = 10 after the schema rescaling), and a summary file holds snapshots
    for exactly *one* of its runs, named by `re_snap` or `nu_snap`; the rest get
    nothing. Returns None when this run is not that one."""
    stem = run["model"].capitalize()
    for p in run["paths"]:
        d = _npz(p)
        for pre in ("", f"{stem}/"):
            keys = [k for k in d.files if k.startswith(f"{pre}snap") and k.endswith("/h")]
            if not keys:
                continue
            for field, want in (("re_snap", run["Re"]), ("nu_snap", run["nu"])):
                if field in d.files and not np.isclose(
                        np.log10(float(d[field])), np.log10(want), atol=0.05):
                    return None               # the snapshots belong to another run
            ts = sorted(float(re.search(r"snap([\d.]+)", k).group(1)) for k in keys)
            h = np.stack([np.asarray(d[f"{pre}snap{t:g}/h"], float) for t in ts])
            return {"t": np.array(ts)*run["t_rescale"], "h": h,
                    "r": radial_grid(h.shape[1], run["key"].get("beta", 1.5)),
                    "kind": "snapshots", "path": p}
    return None


# -------------------------------------------------------------------- store
# Scalars carried into a record. Everything a feature vector, a label or a
# provenance line could want, and nothing that is a numpy array.
META = ("id", "group", "model", "Re", "Fr", "Bo", "H_over_R", "slip_over_R", "Wi",
        "alpha", "beta_s", "bottom", "floor_ratio", "ramp", "nr", "nz", "grade_beta",
        "omega_dt", "n_steps", "omega_t_end", "resolved", "target_wall", "target_axis",
        "t95_wall", "t95_axis", "t95_swirl", "vol_drift", "omega", "nu", "key_v",
        "n_frames", "n_prof", "reached_wall", "reached_axis", "reached_swirl",
        "settle_wall")


def build_store(root=None, with_fields=True):
    """One record per run: the META scalars, the four traces in Omega t, and
    h(r, Omega t) where it exists. This is the object the notebooks featurise."""
    root = Path(root) if root else find_root()
    _, runs = load_runs(root)
    store = []
    for run in runs:
        o = traces(run)
        rec = {k: run.get(k) for k in META}
        rec.update({"t": o["t"], "h_axis": o["axis"], "h_wall": o["wall"],
                    "swirl": o.get("mid"), "vol": o.get("vol")})
        # Dense profiles if the run has them, else movie frames, else the four
        # legacy snapshots; `field_kind` says which, because every-step profiles,
        # 87 log-spaced frames and 4 fixed ones are three different observables
        # and must not be pooled silently.
        f = (fields(run) or snapshots(run)) if with_fields else None
        if f is not None:
            rec.update({"r": f["r"], "t_field": f["t"], "h_rt": f["h"],
                        "field_file": f["path"].name, "field_kind": f["kind"]})
        store.append(rec)
    return store


def _arrays_of(rec):
    return {k: v for k, v in rec.items() if isinstance(v, np.ndarray)}


def save_store(store, path, provenance=None):
    """Write the store to one .npz: arrays under `{i}/{name}`, scalars as a JSON
    blob. `data/` is git-ignored, so this is a cache, not a record -- the record is
    `data/manifest.toml` plus the provenance written alongside here."""
    path = Path(path)
    flat, meta = {}, []
    for i, rec in enumerate(store):
        arrays = _arrays_of(rec)
        for k, v in arrays.items():
            flat[f"{i}/{k}"] = v
        meta.append({k: v for k, v in rec.items() if k not in arrays})
    prov = dict(provenance or {})
    prov.setdefault("git", git_hash())
    prov.setdefault("n_runs", len(store))
    flat["_meta"] = np.array(json.dumps(meta))
    flat["_provenance"] = np.array(json.dumps(prov))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **flat)
    return path


def load_store(path):
    """`(store, provenance)` as written by `save_store`."""
    d = _npz(Path(path))
    meta = json.loads(str(d["_meta"]))
    prov = json.loads(str(d["_provenance"]))
    store = []
    for i, m in enumerate(meta):
        rec = dict(m)
        pre = f"{i}/"
        rec.update({k[len(pre):]: d[k] for k in d.files if k.startswith(pre)})
        store.append(rec)
    return store, prov


# -------------------------------------------------------------- the slip probe
SLIP_PROBE = "figures/cv_slip_test.npz"


def load_slip_probe(root=None, path=SLIP_PROBE):
    """CV4's slip-length probe as six store-shaped records: the matched pair
    (one viscous, one inertial fluid at the same Fr and the same spin-up time)
    each rerun at ell_s/R = 0.01, 0.05, 0.10.

    Written by `examples/cv_matched_pair.py --slip`; the file is not in
    `data/manifest.toml`, so `build_store` does not see it. It is the only
    ell_s variation anywhere in the generated data, which makes it the held-out
    test set for "does an inference of nu survive an unknown slip length".

    Its `t` is Omega t, like everything else, and its `steady` pair is
    `[h_wall, h_axis]` -- the same Young-Laplace target for every ell_s, as the
    standing fact requires. Mesh 32x40 and Fr = 2, so it differs from the 32x48
    grid in two ways besides ell_s: the ell_s = 0.05 member is the control that
    separates those from the slip effect.
    """
    root = root or find_root()
    d = _npz(Path(root)/path)
    fr, bo = float(d["fr"]), float(d["bo"])
    nr, nz = (int(x) for x in d["mesh"])
    omega = float(np.sqrt(fr))
    out = []
    for branch, Re in (("viscous", float(d["re"][0])), ("inertial", float(d["re"][1]))):
        for sl in np.asarray(d["slips"], float):
            tag = f"{branch}/{sl:g}"
            wall, axis = (float(x) for x in d[f"{tag}/steady"])
            out.append({
                "id": f"CV4-{branch}-ells{sl:g}", "group": "CV4", "branch": branch,
                "model": "newtonian", "Re": Re, "Fr": fr, "Bo": bo, "H_over_R": 1.0,
                "slip_over_R": float(sl), "Wi": 0.0, "alpha": 0.0, "beta_s": 1.0,
                "bottom": "noslip", "floor_ratio": 1.0, "ramp": 0.0,
                "nr": nr, "nz": nz, "omega": omega, "nu": omega/Re,
                "resolved": True, "target_wall": wall, "target_axis": axis,
                "t": np.asarray(d[f"{tag}/t"], float),
                "h_axis": np.asarray(d[f"{tag}/axis"], float),
                "h_wall": np.asarray(d[f"{tag}/wall"], float),
                "swirl": np.asarray(d[f"{tag}/mid"], float),
                "vol": np.asarray(d[f"{tag}/vol"], float)})
    return out


# ------------------------------------------------------------- the time window
def clock(rec, which="lab"):
    """A record's sample times on the chosen clock. `"omega_t"` is what is
    stored; `"lab"` is t*sqrt(g/R) = Omega t/Omega, which is the clock an
    instrument runs on -- one record length for every fluid, whatever Omega."""
    t = np.asarray(rec["t"], float)
    return t if which == "omega_t" else t/rec["omega"]


def common_window(recs, which="lab", trim=1.0):
    """The widest window every record in `recs` actually spans, and how densely
    each one samples it: `(a, b, counts)` with `a` the latest first sample and
    `b` the earliest last sample.

    This is the quantity that decides whether a set of runs can be treated as
    one instrument's data at all. The marches sized themselves from the fluid,
    so `b` is set by the shortest record and `a` by the coarsest start -- and a
    window is useless if some record has only a handful of samples inside it,
    which is why the counts come back with it. `trim` shrinks the window
    symmetrically in the log, for margin against the endpoints.
    """
    ts = [clock(r, which) for r in recs]
    a = max(float(t[t > 0].min()) for t in ts)
    b = min(float(t.max()) for t in ts)
    if trim != 1.0:                      # keep the geometric centre, shrink the span
        c, half = np.sqrt(a*b), (b/a)**(0.5*trim)
        a, b = c/half, c*half
    counts = np.array([int(((t >= a) & (t <= b)).sum()) for t in ts])
    return a, b, counts


# ---------------------------------------------------------------- inventory
def inventory(store):
    """What the stored data cover, and -- the point of it -- what they do not."""
    n = len(store)
    print(f"{n} runs with their cache files present")
    print("\nby family (group, mesh, Bo):")
    fam = {}
    for r in store:
        fam.setdefault((r["group"], r["nr"], r["nz"], r["Bo"]), []).append(r)
    for (g, nr, nz, bo), rs in sorted(fam.items()):
        fr = sorted({x["Fr"] for x in rs})
        print(f"  {g}  {nr:3d}x{nz:<3d} Bo = {bo:<5g} {len(rs):4d} runs   "
              f"Fr = {', '.join(f'{f:g}' for f in fr)}   "
              f"Re = {min(x['Re'] for x in rs):.3g} .. {max(x['Re'] for x in rs):.3g}"
              f"   models = {sorted({x['model'] for x in rs})}")
    print("\nlevels of every candidate label and nuisance parameter "
          "(a parameter with one level cannot be learned, and cannot be "
          "marginalised over either):")
    for k in ("Re", "Fr", "Bo", "slip_over_R", "H_over_R", "Wi", "alpha", "beta_s",
              "ramp", "floor_ratio", "model"):
        vals = sorted({r[k] for r in store}, key=str)
        shown = ", ".join(f"{v:g}" if isinstance(v, float) else str(v)
                          for v in vals[:8])
        more = f", ... ({len(vals)} levels)" if len(vals) > 8 else f"  [{len(vals)}]"
        print(f"  {k:12s} {shown}{more}")
    withf = [r for r in store if "h_rt" in r]
    print(f"\nh(r, t) profiles: {len(withf)} of {n} runs")
    for r in sorted(withf, key=lambda r: (r["Fr"], r["Re"])):
        print(f"  {r['id']:<28s} {r['h_rt'].shape[0]:4d} frames x "
              f"{r['h_rt'].shape[1]} radii  {r['field_kind']:<9s} Omega t = "
              f"{r['t_field'][0]:.3g} .. {r['t_field'][-1]:.4g}")
    print("everything else has traces only: h(0, t), h(R, t), swirl, volume.")
    print("\ntorque: not recorded by any run (CV6 -- the wall lifting does not exist yet).")
