# 09 · FEM surrogate models for an overhead crane box girder (CalculiX + machine learning)

[![tests](https://github.com/romi-rk/09-crane-girder-fem-surrogate/actions/workflows/tests.yml/badge.svg)](https://github.com/romi-rk/09-crane-girder-fem-surrogate/actions/workflows/tests.yml)

Before my Master's I worked for four years as a design engineer on gantry cranes and hoists. In crane design every order brings a new span and capacity, and the girder has to be recalculated. In this project I wanted to learn whether a machine learning model trained on FEM results (a "surrogate") can do those variant calculations instantly, and where it actually helps compared with the classical beam formulas.

It is a learning project and a methods study, not a certified crane design tool.

![FEM model](results/figures/model_overview.png)

## What I built

1. A parametric shell model of a crane box girder in CalculiX (8 node S8R shell elements), with a static, a linear buckling and a modal analysis in one run.
2. Checks of the shell element and the model: NAFEMS LE1, exact plate buckling and plate vibration solutions, a mesh study and a comparison with Timoshenko beam theory.
3. 250 FEM runs over 7 design parameters (span 10 to 25 m, web height, flange width, web and flange thickness, capacity 5 to 32 t, diaphragm spacing): 200 for training, 50 kept aside for testing.
4. Five ways to predict the results, compared on the same 50 test designs: beam theory, a quadratic response surface, a small neural network, a Gaussian process (GP), and a GP that also gets physics based inputs.
5. A search for the lightest girder that still meets deflection, stress, buckling and frequency limits, with every optimised design checked again by FEM.

## Main results

| | |
|---|---|
| Surrogate error on unseen designs | deflection 0.09%, stress 0.14%, frequencies 0.03%, local buckling factor 2.8% (mean) |
| Speed | about 60 µs per design for all five results, compared with 20 to 40 s per FEM run |
| Lightest girder for 20 m span and 16 t | 7.60 t → 5.45 t (28% lighter), all limits met in a fine mesh FEM check |
| Design chart | 35 optimal girders (5 capacities × 7 spans) in 8.8 minutes |
| Uncertainty | the calibrated 95% intervals contain 92 to 100% of the test results |

## What I found most interesting

1. **For the global response, beam theory is already very good.** It predicts the deflection within 0.2% without any training data. Machine learning only beats it clearly when it gets the beam theory result as an extra input (0.03 to 0.14% error). That was a useful reality check for me.
2. **Machine learning really helps for local buckling.** There is no simple formula for buckling of a thin box under wheel loads, diaphragms and bending. Here the GP reaches 2.8% mean error (worst case 9%), the quadratic response surface 18% in the worst case.
3. **Physics inputs save FEM runs.** With only 15 FEM runs, the GP with physics inputs predicts the global response within 0.3%. The plain GP needs about 60 runs for that. For buckling all models need about 60 runs or more to get below 5%.
4. **The GP was too confident at first.** Its uncertainty bands were too narrow, so I scaled them per output (factor 1.0 to 2.0) based on cross validation. After that 92 to 100% of the test results are inside the 95% band.

![Model comparison](results/figures/model_comparison.png)

![Learning curve](results/figures/learning_curve.png)

## What went wrong along the way

* **Point loads made buckling depend on the mesh.** With the wheel loads as point loads, the buckling factor changed with every refinement because the load got more concentrated. I spread each wheel load over 400 mm instead.
* **Linear S4 shells did not converge for buckling** at all, so I switched to quadratic S8R elements.
* **CalculiX missed the lowest buckling mode** on fine meshes (+47% error) when I asked for only one buckling factor. The benchmarks now request four, the girder model two. On six designs, asking for six changed the result by at most 0.38%.
* **S8R converges slowly for peak stresses** at the NAFEMS LE1 hole. My girder stress uses an element mean away from junctions, which converges within 0.4%, so the girder results are not affected.
* **My result parser broke on CalculiX 2.17**, because that version writes the result file slightly differently. It now reads the result section headers instead.
* **Git on Windows changed line endings** in the CSV files, and the stored file hashes no longer matched. Text files are now hashed after normalising line endings.

## Verification

**Element and solver checks** (finest of three meshes):

| Benchmark | Reference | S8R result | Pass limit |
|---|---|---|---|
| NAFEMS LE1 elliptic membrane, σ_yy at point D | 92.7 MPa | 91.72 MPa (−1.05%) | 2% |
| Simply supported square plate under compression | 75.92 MPa | 75.26 MPa (−0.87%) | 1.5% |
| Simply supported square plate, first natural frequency | 49.17 Hz | 48.96 Hz (−0.43%) | 1% |

![Benchmarks](results/figures/benchmarks.png)

**Mesh study:** deflection, stress and frequencies change by less than 0.4% between 250 mm and 75 mm elements. The buckling factor needs a finer mesh: at the chosen element size it is 3.8% too high, so every final design is checked again with a 75 mm mesh.

![Mesh convergence](results/figures/mesh_convergence.png)

**Beam theory check** (four girders): deflection −0.08 to −0.14%, bottom flange stress −1.0 to −1.6%, first vertical frequency −2.3 to −2.8% (beam theory ignores shear and rotary inertia), first lateral frequency −0.6 to −0.9%.

## The model

* **Geometry:** closed box with two webs and two flanges at the plate mid surfaces, transverse diaphragms at a regular spacing, end plates at the supports.
* **Supports:** simply supported at the bottom edge of both end plates.
* **Load:** a trolley with four wheels on rails above the webs, two axles 1.5 m apart at midspan. Wheel load = (capacity + trolley mass) × g × 1.2, each spread over 400 mm. Self weight included.
* **Material:** steel, E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³. Trolley mass 25% of the capacity, diaphragms 8 mm, element size min(150 mm, web height / 7).

## Design optimisation

**Task:** the lightest girder for 20 m span and 16 t capacity, with screening limits: deflection ≤ L/750, bottom flange stress ≤ 240 MPa (S355 / (1.10 × 1.34)), buckling factor ≥ 2.0, first vertical frequency ≥ 3 Hz and lateral ≥ 2 Hz.

**Method:** differential evolution over the section dimensions, with every limit checked on the safe side of the surrogate's 95% band. Then the plates are rounded to stock thicknesses (6 to 30 mm) and the dimensions to 10 mm, and the result is checked with FEM.

| | First guess | Surrogate optimum |
|---|---|---|
| Web height × flange width | 1250 × 625 mm | 1340 × 470 mm |
| Web / flange plate | 8 / 20 mm | 8 / 12 mm |
| Diaphragm spacing | 2.0 m | 2.86 m |
| **Mass** | **7.60 t** | **5.45 t** |
| Deflection (FEM, 75 mm mesh) | 18.8 mm | 26.3 mm (limit 26.7) |
| Buckling factor (FEM, 75 mm mesh) | 4.36 | 2.26 (limit 2.0) |

At the optimum the surrogate predicted the buckling factor about 6% too high (2.39 instead of 2.26). The safety margin from the uncertainty band absorbed that, so the design still meets the limit. This is exactly why I check every optimum with FEM before trusting it.

![Utilisation](results/figures/optimum_utilisation.png)

![Design chart](results/figures/design_chart.png)

## Limitations

* The limits are simplified screening values. A real crane girder proof to EN 13001 and EN 1993 also needs load combinations, fatigue of the welds, wheel load introduction, lateral torsional stability and the end carriages.
* Only linear buckling. Imperfections and plasticity (GMNIA) are not included.
* No flange overhang, rail, longitudinal stiffeners or weld details in the model.
* The surrogates are only valid inside the sampled design space.
* The model is **verified, not validated**: it is checked against benchmarks and theory, not against measurements on a real crane.

## Quality checks

I also used this project to learn how simulation code is checked in a more professional way:

* [REQUIREMENTS.md](REQUIREMENTS.md): what the tool computes, valid inputs and acceptance criteria
* [tests/](tests): 40 automated tests, run on every push with GitHub Actions
* Provenance records (time, package and CalculiX versions, file hashes) for the data, the models and the optimisation
* [REVIEW.md](REVIEW.md): why each modelling decision was taken
* [CHANGELOG.md](CHANGELOG.md): version history

Impossible designs are rejected before any FEM run, and missing or implausible FEM results stop the run instead of ending up in the dataset.

## How to run

Requirements: Python 3.10 or newer and the CalculiX solver `ccx` (tested with 2.17, 2.21 and 2.24).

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

The FEM results are included in `data/`, so the training and the optimisation can be run without CalculiX (only the FEM checks inside `optimize_design.py` need it).

## Repository structure

```
data/            train.csv (200 FEM runs), test.csv (50 FEM runs)
results/         metrics, verification, benchmark and optimisation results
results/models   trained surrogates, uncertainty calibration, provenance
results/figures  all figures shown above
src/             source code
tests/           automated tests (pytest)
.github/         GitHub Actions workflow
REQUIREMENTS.md  requirements and acceptance criteria
REVIEW.md        record of decisions
CHANGELOG.md     version history
```

## Possible next steps

* Add FEM runs where the GP is most uncertain near the limits (active learning), instead of a fixed sample plan.
* Use the patch loading resistance from EN 1993 1 5 as an input for the buckling model.
* Nonlinear buckling with imperfections, and fatigue of the diaphragm welds.
* Predict the full stress field on the mesh with graph neural networks.

## Author

Romikumar Kukadiya, Master's student in Mechatronics and Cyber Physical Systems at TH Deggendorf. Before that, mechanical design engineer for gantry cranes, hoists and dam gates.
