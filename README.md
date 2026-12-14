# Learning fluid parameters from a simulated centrifugal viscometer

Inverse models that read a **transient free-surface measurement** from a simulated
centrifugal viscometer and recover the fluid parameters that produced it.

A centrifugal viscometer is a cup of fluid that starts spinning. The free surface rises
at the wall, dips on the axis, and relaxes toward a paraboloid. The *endpoint* of that
relaxation is the Young–Laplace paraboloid and carries **no** rheological information —
it is the same surface for every fluid. All of the information is in how the surface
gets there, so everything here is a time series, never a steady state.

The task: given a sampled, noisy, truncated record of the surface, estimate the kinematic
viscosity `nu` (and the Froude number `Fr`).

## What is in this repository

```
inference/
  helpers.py                  loader for the run store; no simulation dependencies
  logtime.py                  resampling onto a uniform grid in log t, with noise bookkeeping
  inference-main.ipynb        the main notebook: features, random forest, and a CNN on log-time
  newtonian-viscosity.ipynb   a smaller first pass on the Newtonian sweep
  make_share_store.py         builds the redistributable store from the full one
data/
  manifest.toml               the committed index of all 217 runs
  rf_store_v1.npz             not in git — download it (see below)
DATA.md                       the data card: every field, and the limitations
```

The forward solver that generated the data is **not** in this repository. It is a
Firedrake/PETSc axisymmetric viscoelastic free-surface code held separately; nothing here
needs it, and nothing here solves anything.

## Getting it running

```bash
git clone https://github.com/antineutrino03-hash/cs441-centrifugal-viscometer.git
cd cs441-centrifugal-viscometer
pip install -r requirements.txt
```

Then download the data store from the
[`data-v1` release](https://github.com/antineutrino03-hash/cs441-centrifugal-viscometer/releases/tag/data-v1)
and put it at `data/rf_store_v1.npz`:

```bash
curl -L -o data/rf_store_v1.npz \
  https://github.com/antineutrino03-hash/cs441-centrifugal-viscometer/releases/download/data-v1/rf_store_v1.npz
```

Open `inference/inference-main.ipynb` and run the cells in order. Cell 2 has
`REBUILD = False`, which reads the store you just downloaded; `True` would try to rebuild
it from the raw solver caches, which are not distributed.

Python ≥ 3.11. The notebooks are numpy, scikit-learn, matplotlib and PyTorch — no
Firedrake, and no GPU required.

## Reading the data directly

```python
from inference import helpers as H
store, provenance = H.load_store("data/rf_store_v1.npz")

rec = store[0]
rec["nu"]          # kinematic viscosity — the label
rec["t"]           # the clock, in units of Omega*t
rec["h_wall"]      # surface height at the wall, (nt,)
rec["h_axis"]      # surface height on the axis, (nt,)
rec.get("h_rt")    # the whole surface h(r, t), (n_frames, n_radii), where recorded
```

**217 runs**, 189 of them on one controlled grid (`Fr` × `Re`, 32×48 mesh, `Bo = 15`)
spanning 7.7 decades of viscosity. The store is float32 against a 2 % sensor-noise model.

## Read DATA.md before trusting a number

[`DATA.md`](DATA.md) is the data card, and its limitations section is the important part.
In short: **216 of the 217 runs are Newtonian**, so the viscoelastic parameters
(`eta_s`, `eta_p`, `lambda`, `alpha`) have one level each and are *not learnable* from
this store — `nu` and `Fr` are the honest labels today. Every run is an impulsive start,
the nuisance parameters have at most two levels and cannot be marginalised, and no torque
is recorded.

One methodological point that the notebooks enforce and that is easy to get wrong:
**augmentation does not create information.** Every noisy replicate of a run comes from
one simulation, so the effective sample size is the number of *runs*. Every train/test
split here is grouped by run id — never a plain shuffle.

## License

Code: MIT, see [LICENSE](LICENSE). Data: CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA).
