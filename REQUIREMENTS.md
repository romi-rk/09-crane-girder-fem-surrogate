# Requirements

What the tool must compute, which inputs it accepts, and what counts as a pass. Every requirement has an automated test (section 7).

## 1. Purpose

For a single girder overhead crane box girder, the tool computes the midspan deflection, the bottom flange stress, the linear buckling factor and the first vertical and lateral natural frequencies:

* with a CalculiX shell FEM model (reference, slow), and
* with machine learning surrogates trained on that model (fast).

It then finds the lightest girder that meets a set of screening limits.

## 2. Inputs

| Input | Unit | Accepted by the FEM model | Training domain of the surrogate |
|---|---|---|---|
| span L | mm | > wheelbase + load length + 1000 | 10 000 to 25 000 |
| web height h | mm | ≥ 100 | L/h from 12 to 22 |
| flange width b | mm | ≥ 100 | b/h from 0.35 to 0.75 |
| web thickness t_w | mm | > 0 and ≤ min(h, b)/4 | 6 to 12 |
| flange thickness t_f | mm | > 0 and ≤ min(h, b)/4 | 10 to 30 |
| capacity | t | > 0 | 5 to 32 |
| diaphragm spacing a | mm | > 0 and ≤ L | 1000 to 3000 |

Fixed assumptions: trolley mass 25 % of capacity, dynamic factor 1.2, wheelbase 1500 mm, effective loaded length 400 mm per wheel, diaphragm thickness 8 mm, steel E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³.

**R2: invalid inputs are rejected.** A `GirderDesign` with a missing, negative, zero or non finite value, a plate thicker than min(h, b)/4 (the shell assumption no longer holds), a span too short for the trolley, a diaphragm spacing larger than the span, or a dynamic factor below 1.0 raises a `ValueError` that lists every problem. No FEM run is started.

## 3. Outputs

| Output | Unit | Definition |
|---|---|---|
| deflection_mm | mm | Largest vertical displacement of the bottom flange at midspan, static load case |
| sigma_vm_mpa | MPa | Largest element mean von Mises stress in the bottom flange, middle third of the span, elements touching a diaphragm excluded |
| buckling_factor | none | First eigenvalue of the linear buckling analysis on the full design load (wheel loads and self weight) |
| f_vert_hz | Hz | First natural frequency whose midspan mode shape is mainly vertical |
| f_lat_hz | Hz | First natural frequency whose midspan mode shape is mainly lateral |

A run whose result is missing, not finite or not positive is treated as a failure (`RuntimeError`), not as data.

## 4. Validity of the surrogates

**R6:** the surrogates are only valid inside the training domain of section 2. `features.outside_design_space()` lists every design and input outside it. The optimiser only searches inside the domain.

## 5. Acceptance criteria

| ID | Requirement | Pass criterion |
|---|---|---|
| R1 | Derived quantities | Mass and wheel load equal the hand formulas (relative error < 10⁻⁶) |
| R2 | Input rejection | See section 2 |
| R3 | Mesh | No duplicate elements, no missing or unused nodes, 8 nodes per element, one diaphragm per bay boundary; element size = min(150 mm, h/7) |
| R4 | Loads | Sum of all applied wheel loads = design wheel load (relative error < 10⁻⁶), all pointing downwards |
| R5 | Regression | Reference girder results within 0.5 % of the stored values (identical with CalculiX 2.17 and 2.24) |
| V1 | Verification against Timoshenko beam theory | Deflection within 1 %, stress within 3 %, vertical frequency within 5 %, lateral frequency within 3 % |
| V2 | Mesh convergence | Deflection, stress and frequencies change by less than 1 % between the standard mesh and a 75 mm mesh. The buckling factor is allowed to differ more (3.8 % found), so every final design is checked again with a 75 mm mesh |
| R6 | Domain check | Designs outside section 2 are reported |
| R7 | Surrogate accuracy on 50 unseen FEM runs | Mean error below 1 % for deflection, stress and frequencies and below 5 % for buckling; at least 90 % of the test results inside the calibrated 95 % interval |
| R8 | Provenance | Every kept FEM run, every dataset and every trained model set has a JSON record with time, package versions, CalculiX version and SHA256 hashes of the input and result files |
| V3 | Element and solver verification | S8R shell within 2 % of NAFEMS LE1 (σ_yy at D), within 1.5 % of the exact buckling stress and within 1 % of the exact first natural frequency of a simply supported square plate, on the finest benchmark mesh |
| R10 | Reproducibility of records | The SHA256 hashes in the provenance records match the files in the repository; text files are hashed with LF line endings so Git line ending conversion does not change them |
| R9 | End to end | The optimised design passes an independent FEM check with every utilisation ≤ 1.0, and the surrogate agrees with that FEM result within 2 % (10 % for buckling) |

## 6. Out of scope

This is a methods demonstration. It does not perform a crane girder proof according to EN 13001 or EN 1993: no load combinations, fatigue, wheel load introduction details, lateral torsional stability, imperfections or plasticity. The limits used by the optimiser are screening values. The model is **verified** (element benchmarks, beam theory and mesh refinement) but **not validated** against measurements (see README).

## 7. Traceability

| Requirement | Test |
|---|---|
| R1 | `tests/test_model.py::test_reference_mass_and_wheel_load` |
| R2 | `tests/test_model.py::test_invalid_inputs_raise`, `test_all_problems_reported_together` |
| R3 | `tests/test_model.py::test_element_size_rule`, `test_mesh_integrity` |
| R4 | `tests/test_model.py::test_wheel_loads_sum_to_design_load` |
| R5 | `tests/test_fem.py::test_reference_regression` |
| V1 | `tests/test_fem.py::test_reference_against_beam_theory`, `src/verify_model.py` |
| V2 | `src/verify_model.py` (mesh study, results/verification.json) |
| R6 | `tests/test_surrogate.py::test_reference_design_inside_domain`, `test_out_of_domain_detected` |
| R7 | `tests/test_surrogate.py::test_surrogate_reproduces_reference_fem`, `test_reported_test_accuracy_meets_requirement`, `test_uncertainty_calibration_factors` |
| R8 | `tests/test_fem.py::test_provenance_written` |
| R9 | `tests/test_fem.py::test_end_to_end_optimum_passes_fem_check` |
| V3 | `tests/test_benchmarks.py`, `src/benchmarks.py` (results/benchmarks.json) |
| R10 | `tests/test_provenance.py` |
