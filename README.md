# Minimal 3D Physical-Chemical Theory of Protocell Morphogenesis

Official Python simulation suite accompanying the manuscript:  
**"Minimal Three-Dimensional Physical-Chemical Theory of Protocell Morphogenesis: Coupling Electrodiffusion, Phase-Separated Organelles, and Active Cytokinesis"**  
*Nikita V. Proshin* (ORCID: [0009-0002-4093-5399](https://orcid.org))

---

## Overview

This repository provides self-contained numerical scripts that solve the coupled reaction--electrodiffusion, active Cahn--Hilliard phase-field, and spherical-harmonic Stokes hydrodynamics equations at physiological temperature ($T = 310.15\text{ K}$) **without adjustable fitting parameters**.

Key analytical and numerical benchmarks reproduced by this code:
* **Spinodal LLPS organelle nucleation threshold:** $c^* = 3.41\ \mu\text{M}$ at $I = 150\text{ mM}$
* **ATP-driven organelle splitting diameter:** $D_{\mathrm{split}} = 1.05\ \mu\text{m}$
* **Frank-elasticity-filtered binary cytokinesis onset ($l = 2$):** $\mathrm{Ca}_{\mathrm{crit}} = 1.71$, $D_{\mathrm{div}} = 13.67\ \mu\text{m}$, $\tau_{\mathrm{div}} = 22.58\text{ min}$
* **Experimental validation across 5 independent observables:** $R^2 = 0.9931$

---

## Repository Structure

* `make_fig1_fig2.py` — Computes exact analytical Flory--Huggins--Debye--Hückel spinodal curves $c^*(I)$, spherical-harmonic growth spectra $\mathrm{Re}\,\omega_l(R_0)$, and generates the 2D morphological phase diagram (`fig1_protocell_stability.png`, `fig2_protocell_phase_map.png`).
* `make_fig3_fig4.py` — Runs semi-implicit Fourier pseudo-spectral (**IMEX-FFT**) simulations of internal organelle phase separation and Poisson--Donnan electrostatics, coupled to 3D spherical-harmonic binary cytokinesis (`fig3_organelle_tomography.png`, `fig4_3d_cytokinesis_cycle.png`).
* `make_fig5_fig6.py` — Evaluates the osmotic membrane lysis boundary ($\Omega_{\mathrm{osm}} = 1$), ATP-driven non-potential dissipation share ($\eta_{\mathrm{nonpot}}$), and generates the parameter-free experimental parity benchmark (`fig5_thermodynamics_osmosis.png`, `fig6_experimental_validation.png`).

---

## Installation & Usage

Requires Python 3.9+ with `numpy` and `matplotlib`:

```bash
pip install numpy matplotlib
```

Run each script independently to reproduce all figures in `300 dpi`:

```bash
python make_fig1_fig2.py
python make_fig3_fig4.py
python make_fig5_fig6.py
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{Proshin2026Protocell,
  title   = {Minimal Three-Dimensional Physical-Chemical Theory of Protocell Morphogenesis: Coupling Electrodiffusion, Phase-Separated Organelles, and Active Cytokinesis},
  author  = {Proshin, Nikita V.},
  year    = {2026},
  note    = {ORCID: 0009-0002-4093-5399}
}
```
