# Electron heat flux: Hermite–Laguerre quasilinear model

Python code for the electron version of the Hermite–Laguerre quasilinear model: an electron distribution driven by a mean temperature gradient, relaxed by Lenard–Bernstein collisions and scattered by parallel whistler waves. It is built to ask how the parallel electron heat flux depends on the parallel Knudsen number, with and without waves, and to compare with the heat flux measured by the Wind spacecraft.

Documentation with figures: https://jessecob13.github.io/electron-heat-flux-quasilinear/

## Files

| File | What it does |
|---|---|
| `electron_dispersion.py` | Dispersion relation of parallel whistler waves for a Hermite–Laguerre electron distribution, with immobile or cold mobile protons |
| `electron_ql.py` | Quasilinear evolution with a temperature-gradient drive, collisions and whistlers in both directions |
| `test_electron_dispersion.py` | Tests against the cold whistler, its first thermal correction and the anisotropy threshold |
| `test_spitzer_harm.py` | The collisional heat flux, matched to Spitzer and Härm |
| `heat_flux_stability_map.py` | Whistler stability of the collisional heat-flux-carrying distribution across Knudsen number and electron beta |
| `run_heat_flux_single.py`, `run_heat_flux_anisotropy.py` | Runs with self-generated or anisotropy-driven whistlers |
| `wind_departure_test.py` | Where the Wind electron heat flux departs from Spitzer and Härm (needs the Wind data set, not included) |

## Requirements

This code uses the proton quasilinear code ([hermite-laguerre-quasilinear](https://github.com/jessecob13/hermite-laguerre-quasilinear)) for the quasilinear operator. Clone it next to this repository as a folder called `Hermite_EMPC`:

```
parent/
  Hermite_EMPC/
  electron_heat_flux/
```

Python 3 with `numpy`, `scipy`, `matplotlib`, `tqdm` and `h5py`, and a LaTeX installation for the figure text.

## Running

```
python3 test_electron_dispersion.py
python3 test_spitzer_harm.py
```

## Author

Jesse T. Coburn, Laboratoire de Physique des Plasmas, Paris. https://jessecob13.github.io
