"""Resample a transient record onto a uniform grid in log t, with the noise
bookkeeping that goes with it.

**Why.** Changing the viscosity dilates the record, `h(t) -> h(t/s)`. A dilation
is not a translation, and a convolution is equivariant to translations only --
so on a linear time axis a 1D CNN must learn a separate filter bank per decade
of `nu`. On a uniform grid in `log t` the same dilation *is* a shift, one filter
serves every scale, and a positional readout can report a shift outside the
range it was trained on. Everything in this module exists to make that change of
variable, and to say honestly what it does to the noise.

A second reason, which is not about inductive bias at all: a uniform grid cannot
hold this problem. Resolving the fastest transient and spanning the slowest over
the 7.7 decades of `nu` in the store needs ~5e7 samples. The 60 s / 16.6 Hz
record of the notebooks spans three decades, which is why `band_of` has to split
the store into "too fast", "timeable" and "too slow".

**Bin averaging, not interpolation.** `to_log_time` averages the samples that
fall in each log bin. At late times a bin holds many uniform samples and the
average is genuinely less noisy; at early times a bin may hold one or none. The
returned `count` is what makes that visible:

    sigma_k = sigma / sqrt(max(count_k, 1))

and **bins with `count = 0` are filled by interpolation, so they are correlated
with their neighbours and must not be counted as independent** in a Fisher sum
or a chi-squared. `max_bins_without_gaps` says how many bins a given record can
carry before that happens.

No torch here, and no Firedrake: this is numpy, so the same resampling serves
the Cramer-Rao calculation and the network.

    edges = log_edges(t0=0.06, t1=60.0, n_bins=256)
    hb, count = to_log_time(t, h, edges)       # h is (nt,) or (nt, n_radii)
"""

import numpy as np

__all__ = ["log_edges", "bin_centres", "to_log_time", "resample_many",
           "sigma_scale", "max_bins_without_gaps", "suggest_grid"]


# ------------------------------------------------------------------ the grid
def log_edges(t0, t1, n_bins):
    """`n_bins + 1` geometrically spaced bin edges spanning `[t0, t1]`.

    `t0` must be positive: `t = 0` is not on a log axis, and the floor is a real
    design parameter rather than a formality -- it sets the fastest time scale
    the resampled record can resolve. One sample interval is the natural choice.
    """
    t0, t1 = float(t0), float(t1)
    if not (0 < t0 < t1):
        raise ValueError(f"need 0 < t0 < t1, got t0={t0}, t1={t1}")
    return np.geomspace(t0, t1, int(n_bins) + 1)


def bin_centres(edges):
    """The geometric centre of each bin -- the arithmetic centre *in log t*,
    which is the coordinate the network's time axis actually is."""
    edges = np.asarray(edges, float)
    return np.sqrt(edges[:-1]*edges[1:])


def max_bins_without_gaps(t0, t1, dt):
    """Largest `n_bins` for which even the narrowest (first) bin is at least one
    sample interval wide, so no bin comes back empty.

    The first bin spans `t0*(rho - 1)` with `rho = (t1/t0)**(1/n)`, so the
    condition `t0*(rho - 1) >= dt` gives `n <= log(t1/t0)/log(1 + dt/t0)`.
    Asking for more bins than this is allowed -- it just means the early bins
    are interpolated, and `count = 0` marks them.
    """
    return int(np.floor(np.log(t1/t0)/np.log1p(dt/t0)))


def suggest_grid(t, n_bins=256, t0=None, t1=None):
    """`(edges, info)` for a record sampled at `t`. Defaults: `t0` one sample
    interval, `t1` the last sample. `info` reports how many of the requested
    bins the record can fill without interpolation."""
    t = np.asarray(t, float)
    dt = float(np.median(np.diff(t)))
    t0 = float(t0) if t0 is not None else max(dt, float(t[t > 0].min()))
    t1 = float(t1) if t1 is not None else float(t[-1])
    edges = log_edges(t0, t1, n_bins)
    nmax = max_bins_without_gaps(t0, t1, dt)
    return edges, {"dt": dt, "t0": t0, "t1": t1, "n_bins": int(n_bins),
                   "max_bins_without_gaps": nmax, "decades": np.log10(t1/t0)}


# -------------------------------------------------------------- the resampling
def to_log_time(t, y, edges, fill="interp"):
    """Average `y(t)` within each log bin.

    `t` is (nt,) and increasing; `y` is (nt,) or **(nt, n_channels)** -- time
    first, which is how `h_rt` is stored. Returns `(y_binned, count)` with
    `y_binned` of shape (n_bins,) or (n_bins, n_channels) and `count` of shape
    (n_bins,), the number of input samples that landed in each bin.

    Samples outside `[edges[0], edges[-1]]` are dropped. Empty bins are filled
    according to `fill`:

    - `"interp"` (default): linear interpolation of `y` against `log t` at the
      bin centre. Smooth, and the right thing for a network input -- but those
      bins carry `count = 0` and are **not independent** of their neighbours.
    - `"nan"`: left as NaN, for a caller that would rather see the holes.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    edges = np.asarray(edges, float)
    squeeze = (y.ndim == 1)
    yv = y[:, None] if squeeze else y
    if yv.shape[0] != t.shape[0]:
        raise ValueError(f"y has {yv.shape[0]} rows, t has {t.shape[0]}")
    n_bins, n_ch = len(edges) - 1, yv.shape[1]

    idx = np.searchsorted(edges, t, side="right") - 1
    keep = (idx >= 0) & (idx < n_bins) & np.isfinite(t)
    idx, ykeep = idx[keep], yv[keep]

    count = np.bincount(idx, minlength=n_bins).astype(int)
    sums = np.zeros((n_bins, n_ch))
    np.add.at(sums, idx, ykeep)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = sums/count[:, None]
    out[count == 0] = np.nan

    if fill == "interp" and (count == 0).any():
        # Interpolate in log t, not t: the bins are uniform there, so a hole
        # between two wide bins is filled consistently with the axis the
        # network sees. Monotone t is required by np.interp and is assumed.
        c = bin_centres(edges)
        pos = t > 0
        lt, lc = np.log(t[pos]), np.log(c[count == 0])
        for j in range(n_ch):
            out[count == 0, j] = np.interp(lc, lt, yv[pos, j])
    elif fill not in ("interp", "nan"):
        raise ValueError(f"fill must be 'interp' or 'nan', got {fill!r}")

    return (out[:, 0] if squeeze else out), count


def sigma_scale(count):
    """`sigma_k/sigma` after bin averaging: `1/sqrt(count)`, floored at one
    sample. Interpolated bins (`count = 0`) come back as 1.0, which understates
    nothing but hides that they are correlated with their neighbours -- see the
    module docstring before using this in a Fisher sum."""
    return 1.0/np.sqrt(np.maximum(np.asarray(count, float), 1.0))


def resample_many(ts, ys, edges, fill="interp"):
    """`to_log_time` over a list of records: `(Y, counts)` with `Y` of shape
    (n_records, n_bins, n_channels) and `counts` (n_records, n_bins).

    One shared `edges` for every record, which is the point -- a network can
    only compare records that live on the same axis, and a per-record grid would
    smuggle each run's own stopping time into its features (the `t_end`-vs-`nu`
    channel the notebooks went to some trouble to remove)."""
    out, cnt = [], []
    for t, y in zip(ts, ys):
        yb, c = to_log_time(t, y, edges, fill=fill)
        out.append(yb if yb.ndim == 2 else yb[:, None])
        cnt.append(c)
    return np.stack(out), np.stack(cnt)
