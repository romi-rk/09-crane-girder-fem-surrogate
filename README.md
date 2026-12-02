# FEM Surrogate Models for Overhead Crane Box Girders

[![tests](https://github.com/romi-rk/09-crane-girder-fem-surrogate/actions/workflows/tests.yml/badge.svg)](https://github.com/romi-rk/09-crane-girder-fem-surrogate/actions/workflows/tests.yml)

**CalculiX shell FEM + machine learning surrogates + uncertainty aware design optimisation**

A complete, reproducible pipeline that replaces a 37 second shell FEM analysis of a crane box girder with a machine learning surrogate that answers in about 60 microseconds (several hundred thousand times faster), then uses it to find the lightest girder that still meets deflection, stress, buckling and frequency requirements. Every optimised design is checked again with FEM.

![FEM model](results/figures/model_overview.png)

## Key results

| | |
|---|---|
| FEM model | CalculiX, 8 node shell elements (S8R), static + linear buckling + modal analysis in one run |
| Verification | Shell element checked against NAFEMS LE1 and exact plate buckling and vibration solutions (all within 1.1 %); girder within 0.2 % (deflection), 1.6 % (stress) and 3 % (frequencies) of Timoshenko beam theory; mesh convergence study |
| Design space | 7 parameters (span 10 to 25 m, web height, flange width, web and flange thickness, capacity 5 to 32 t, diaphragm spacing) |
| Training data | 200 FEM runs (Latin hypercube), 50 separate FEM runs for testing |
| Surrogate accuracy on unseen designs | Deflection 0.09 %, stress 0.14 %, frequencies 0.03 %, local buckling factor 2.8 % mean error |
| Uncertainty | Cross validated 95 % intervals contain 92 to 100 % of the test results |
| Speed | About 60 µs per design (all five results) vs about 20 to 40 s per FEM analysis |
| Design optimisation | 20 m / 16 t girder: **7.60 t → 5.45 t (28 % lighter)**, all limits met in a fine mesh FEM check |
| Design chart | 35 optimal girders (5 capacities × 7 spans) in 8.8 minutes |
| Quality assurance | Written requirements, 40 automated tests run on every push (GitHub Actions), provenance records, review record |

## Why this project

The design of engineer to order products such as crane girders is dominated by repeated variant calculations: every order has a new span, capacity and set of customer limits. A full shell FEM analysis per variant is accurate but slow. Simple beam formulas are fast but cannot predict local buckling of thin webs under the trolley wheels. Surrogate models close this gap. They are trained once on FEM results and then answer instantly, which makes optimisation, design charts and quick quotations possible.

The project also asks an honest question: **where does machine learning actually add value compared with classical engineering theory?**

## Pipeline

```
girder_model.py      parametric S8R shell mesh and CalculiX input deck
run_fem.py           runs CalculiX and parses deflection, stress, buckling factor, frequencies
benchmarks.py        shell element verification: NAFEMS LE1, plate buckling, plate vibration
verify_model.py      mesh convergence + comparison with Timoshenko beam theory
generate_dataset.py  Latin hypercube design of experiments, parallel FEM runs
features.py          physics based input features (slenderness ratios, beam theory results)
train_surrogates.py  beam theory vs quadratic RSM vs neural network vs Gaussian process
optimize_design.py   uncertainty aware lightest girder search, plate stock rounding, FEM check
visualize_model.py   model and mode shape figure
```

## 1. Engineering model

* **Geometry:** closed rectangular box (two webs, top and bottom flange) modelled at the plate midsurfaces, transverse diaphragms at a regular spacing, end plates at the supports.
* **Supports:** simply supported girder (bottom edge of both end plates).
* **Load case:** trolley with four wheels running on rails above the webs, two axles 1.5 m apart at midspan. Wheel load = (capacity + trolley mass) × g × dynamic factor 1.2, each wheel load spread over an effective loaded length of 400 mm. Self weight included.
* **Analyses per design:** linear static, linear buckling (factor on the full design load), natural frequencies (first vertical and first lateral bending mode, identified automatically from the mode shapes).
* **Material:** steel, E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³.

| Fixed assumption | Value |
|---|---|
| Trolley mass | 25 % of capacity |
| Dynamic factor on hoist load | 1.2 |
| Diaphragm thickness | 8 mm |
| Element size | min(150 mm, web height / 7) |

## 2. Verification

Verification happens on two levels: first the shell element and the solver on problems with known answers, then the girder model itself.

**Element and solver verification.** The girder model relies on the S8R shell for stress, linear buckling and natural frequencies. Each is checked on a classic benchmark with an exact or reference solution, on three mesh levels:

| Benchmark | Reference | S8R result, finest mesh | Pass limit |
|---|---|---|---|
| NAFEMS LE1 elliptic membrane, σ_yy at point D | 92.7 MPa | 91.72 MPa (−1.05 %) | 2 % |
| Simply supported square plate under compression, k = 4 | 75.92 MPa | 75.26 MPa (−0.87 %) | 1.5 % |
| Simply supported square plate, first natural frequency | 49.17 Hz | 48.96 Hz (−0.43 %) | 1 % |

![Benchmarks](results/figures/benchmarks.png)

Two findings came out of this:

* **S8R converges slowly for peak stresses.** At the LE1 stress concentration, the reduced integration S8R needs 512 elements for −1 %, while the fully integrated S8 is within 0.4 % at 128 elements. The girder model is not affected, because its stress output is an element mean away from junctions, and that converges within 0.4 % (mesh study below).
* **Request several buckling factors.** With only one buckling factor requested, the CalculiX eigenvalue solver missed the lowest plate mode on fine meshes (+47 % error). The benchmarks request four. The girder model requests two; checked on six designs, requesting six instead changes the buckling factor by at most 0.38 %, well below the surrogate error (REVIEW.md, D13).

The plate results are about 0.9 % softer than thin plate theory in both buckling and frequency (frequency scales with the square root of stiffness: −0.87 % vs −0.43 %). That consistent offset is expected for a shell element expanded to 3D, and it is small compared to the other model uncertainties.

**Mesh convergence.** Deflection, stress and frequencies change by less than 0.4 % between 250 mm and 75 mm elements. The local buckling factor needs a finer mesh: at the chosen size it is 3.8 % higher than the 75 mm result. This is why the final optimised design is checked again with a 75 mm mesh. A first version with linear S4 elements did not converge for buckling at all, which led to the switch to quadratic S8R elements.

![Mesh convergence](results/figures/mesh_convergence.png)

**Beam theory check** (four different girders):

| Result | Difference FEM vs Timoshenko beam theory |
|---|---|
| Midspan deflection | −0.08 to −0.14 % |
| Bottom flange stress | −1.0 to −1.6 % |
| First vertical frequency | −2.3 to −2.8 % (beam theory neglects shear and rotary inertia) |
| First lateral frequency | −0.6 to −0.9 % |

## 3. Surrogate models

All data driven models are trained on log transformed inputs and outputs. Five approaches are compared on the same 50 unseen test designs:

* **Beam theory:** classical closed form solution, no training data needed.
* **Quadratic RSM:** classical response surface from design of experiments practice.
* **Neural network:** two hidden layers with 32 neurons.
* **Gaussian process (GP):** Matern 5/2 kernel with one length scale per input.
* **GP + physics features:** the GP also receives web and flange slenderness, wheel load per web thickness squared, bay aspect ratio and the four beam theory results, so it only has to learn the correction to classical theory.

For each output, the variant used later was chosen by 5 fold cross validation on the training data only. The test set was used for nothing but the final check.

![Model comparison](results/figures/model_comparison.png)

![Parity plots](results/figures/parity_gp.png)

**Findings**

1. **For the global response, beam theory is already very good.** It predicts deflection within 0.2 % with zero training data. Machine learning only beats it convincingly when it is given the beam theory result as an input (GP + physics features: 0.03 to 0.14 % error).
2. **The real value of machine learning is the local buckling factor.** There is no simple formula for the buckling of a closed box under concentrated wheel loads, diaphragms and bending. Here the GP reaches 2.8 % mean error (worst case 9 %), while the quadratic RSM has an 18 % worst case error.
3. **Physics features save FEM runs.** With only 15 FEM runs, the physics informed GP predicts the global response with 0.3 % error. The plain GP needs about 60 runs for the same accuracy. For buckling, all models need about 60 or more runs to get below 5 %.
4. **Uncertainty must be calibrated.** The raw GP was overconfident. Its standard deviation was scaled by a factor of 1.0 to 2.0 per output, derived from cross validation residuals. Afterwards, 92 to 100 % of the test results lie inside the 95 % interval.

![Learning curve](results/figures/learning_curve.png)

![Sensitivity](results/figures/sensitivity.png)

The sensitivity map matches engineering intuition: the frequencies depend almost only on span and section dimensions, while the buckling factor is driven by the plate thicknesses and the wheel load. This is a useful plausibility check of the surrogate.

## 4. Design optimisation

**Task:** the lightest girder for a 20 m span and 16 t capacity.

| Requirement (screening values) | Limit |
|---|---|
| Midspan deflection | ≤ L/750 |
| Max von Mises stress, bottom flange | ≤ 240 MPa (S355 / (1.10 × 1.34)) |
| Linear buckling factor | ≥ 2.0 |
| First vertical / lateral frequency | ≥ 3 Hz / ≥ 2 Hz |

**Method:**
* Differential evolution searches over web height, flange width, plate thicknesses and diaphragm spacing.
* Every constraint is evaluated on the conservative side of the surrogate's 95 % bound (mean plus 1.645 calibrated standard deviations).
* A second stage restricts the plates to stock thicknesses (6, 8, 10, 12, 15, 20, 25, 30 mm), optimises the other variables again for each combination, and rounds the dimensions to 10 mm.
* The result is checked with FEM at the standard mesh and at a 75 mm mesh.

| | Conventional first guess | Surrogate optimum |
|---|---|---|
| Web height × flange width | 1250 × 625 mm | 1340 × 470 mm |
| Web / flange plate | 8 / 20 mm | 8 / 12 mm |
| Diaphragm spacing | 2.0 m | 2.86 m |
| **Mass** | **7.60 t** | **5.45 t** |
| Deflection (FEM, 75 mm mesh) | 18.8 mm | 26.3 mm (limit 26.7) |
| Buckling factor (FEM, 75 mm mesh) | 4.36 | 2.26 (limit 2.0) |
| Surrogate prediction at the optimum | | 26.25 mm, buckling factor 2.39 |

![Utilisation](results/figures/optimum_utilisation.png)

At the optimum, the surrogate predicted the buckling factor about 6 % higher than the fine mesh FEM result. The conservative bound absorbed this difference, so the design still meets the limit. This is exactly why the uncertainty is built into the constraints and why every surrogate optimum is checked with FEM before use.

**Design chart:** 35 optimisations covering the whole design space took 8.8 minutes. Three spot checks with FEM showed utilisations of 0.965 to 0.985, all governed by deflection and all within the limit.

![Design chart](results/figures/design_chart.png)

## Limitations

This is a methods demonstration, not a certified crane design tool.

* The limits above are simplified screening values. A real crane girder proof according to EN 13001 (and EN 1993 for the steel structure) also needs load combinations, fatigue of welded details, wheel load introduction and rail details, global lateral torsional stability and the effect of the end carriages.
* The buckling analysis is linear (eigenvalue). Imperfections and plasticity, as in a GMNIA analysis, are not included.
* The midsurface model places the webs at the flange edges (no flange overhang). Rail, longitudinal stiffeners and weld details are not modelled.
* The surrogates are only valid inside the sampled design space.

## Quality assurance

**Verification vs validation.** *Verification* asks whether the model solves its equations correctly. Here that means element benchmarks with known answers (NAFEMS LE1, exact plate solutions), comparison with Timoshenko beam theory, a mesh convergence study, a regression test of a reference girder and a hand calculation. *Validation* asks whether the model matches the real crane, which needs measurements (for example strain gauges and deflection under a test load). This project is **verified, not validated**.

| Document or tool | Content |
|---|---|
| [REQUIREMENTS.md](REQUIREMENTS.md) | What the tool computes, valid inputs, acceptance criteria, and which test checks which requirement |
| [tests/](tests) | 40 automated tests: input checks, mesh and load checks, element benchmarks, regression, beam theory, provenance hashes, end to end check of the optimum |
| [GitHub Actions](.github/workflows/tests.yml) | On every push, a fresh Ubuntu machine installs CalculiX and the exact package versions (`requirements_ci.txt`) and runs all 40 tests; the badge at the top shows the result |
| Provenance records | JSON files with time, Python, package and CalculiX versions and SHA256 hashes: `data/*_provenance.json`, `results/models/provenance.json`, one per kept FEM run, and inside `results/optimisation.json` |
| [REVIEW.md](REVIEW.md) | Why each modelling decision was taken and why each result was accepted |
| [CHANGELOG.md](CHANGELOG.md) | Version history |

Invalid designs (negative or zero thickness, plates too thick for a shell model, a span too short for the trolley, and so on) are rejected with a clear message before any FEM run. Missing or implausible FEM results stop the run instead of ending up in the dataset.

## How to run

Requirements: Python 3.10 or newer, and the CalculiX solver `ccx` (tested with 2.17, 2.21 and 2.24; available from the conda forge channel as package `calculix` or from most Linux distributions).

```bash
pip install numpy scipy pandas scikit_learn matplotlib joblib pytest
export CCX=/path/to/ccx          # only needed if ccx is not on the PATH

cd src
python benchmarks.py                        # element benchmarks (about 1 min)
python verify_model.py                      # mesh study and beam theory check (about 5 min)
python generate_dataset.py train 260 1 200  # 200 FEM runs (about 80 min on 2 cores)
python generate_dataset.py test 50 2        # 50 FEM test runs (about 20 min)
python train_surrogates.py                  # all models, figures, metrics (about 8 min)
python optimize_design.py                   # optimisation, design chart, FEM checks (about 15 min)
python visualize_model.py                   # model figure

cd ..
pytest                                      # all 40 tests (about 1 to 2 min)
pytest -m "not fem"                         # only the fast tests, no CalculiX needed
```

The FEM results used for this README are included in `data/`, so `train_surrogates.py` and `optimize_design.py` can be run without CalculiX. The FEM checks inside `optimize_design.py` do need it.

## Repository structure

```
data/            train.csv (200 FEM runs), test.csv (50 FEM runs)
results/         metrics.json, verification.json, benchmarks.json, optimisation.json
results/models   trained surrogates (joblib), uncertainty calibration, provenance
results/figures  all figures shown above
src/             all source code
tests/           automated tests (pytest)
.github/         GitHub Actions workflow (runs all tests on every push)
REQUIREMENTS.md  requirements and acceptance criteria
REVIEW.md        review record of decisions
CHANGELOG.md     version history
```

## Possible next steps

* **Active learning:** add FEM runs where the GP is most uncertain near the constraint boundaries, instead of a fixed Latin hypercube.
* **Better buckling features:** patch loading resistance from EN 1993 1 5 as an input feature.
* **Nonlinear buckling:** GMNIA analysis with imperfections, and fatigue checks of the diaphragm welds.
* **Field surrogates:** graph neural networks that predict the full stress field on the mesh.
* **LLM agent:** an agent that sets up and checks these FEM runs from a plain language crane specification.

## Author

Romikumar Kukadiya, M.Eng. student in Mechatronics and Cyber Physical Systems, TH Deggendorf. Former mechanical design engineer for gantry cranes, hoists and dam gates.
