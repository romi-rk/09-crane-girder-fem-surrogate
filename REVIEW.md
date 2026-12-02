# Review record

Why each modelling decision was taken and why each result was accepted. Newest entries at the bottom.

| No. | Date | Decision or result | Evidence | Status |
|---|---|---|---|---|
| D1 | 30.11.2026 | Point wheel loads replaced by a uniform load over a fixed 400 mm loaded length per wheel | With point loads the buckling factor changed strongly with the mesh because the load got more concentrated on finer meshes | Accepted |
| D2 | 30.11.2026 | Linear S4 shells replaced by quadratic S8R shells | With S4 the buckling factor kept falling with every refinement and did not converge; with S8R it converges (results/verification.json) | Accepted |
| D3 | 30.11.2026 | Stress output = element mean von Mises in the bottom flange, middle third, without elements touching a diaphragm | The shell T junction at a diaphragm gives a mesh dependent local peak, which belongs to a detail check, not to the global girder stress. With this definition the stress changes by only 0.3 % between 250 and 75 mm elements | Accepted |
| D4 | 30.11.2026 | Element size min(150 mm, h/7) | Global results within 0.4 % of the 75 mm mesh, buckling factor 3.8 % too high (unsafe side). Mitigation: every final design is checked again with a 75 mm mesh (R9) | Accepted with mitigation |
| D5 | 30.11.2026 | Verification against Timoshenko beam theory for 4 girders | Deflection −0.08 to −0.14 %, stress −1.0 to −1.6 %, vertical frequency −2.3 to −2.8 %, lateral frequency −0.7 to −0.9 %. All deviations are systematic and have a physical explanation (README, section 2) | Accepted |
| D6 | 30.11.2026 | Training data: 200 Latin hypercube runs, test data: 50 separate runs | Learning curve flattens above about 100 runs for the global outputs; buckling still improves up to 200. The training run was stopped after 200 results (point 199 was interrupted, data/train_provenance.json) | Accepted |
| D7 | 30.11.2026 | Model choice per output by 5 fold cross validation on the training data only | GP + physics features for deflection, stress and both frequencies, plain GP for buckling (cross validation error 4.26 % vs 4.31 %). The test set was used once, for the final check only | Accepted |
| D8 | 30.11.2026 | GP standard deviation scaled per output (factors 1.00 to 2.02) | Raw GP intervals were too narrow. After scaling, 92 to 100 % of the test results lie inside the 95 % interval (R7) | Accepted |
| D9 | 30.11.2026 | Optimum for L = 20 m, 16 t accepted: 5.45 t instead of 7.60 t | FEM with 75 mm mesh: deflection utilisation 0.985, buckling 0.885, all others ≤ 0.50. The surrogate predicted the buckling factor 5.8 % too high (2.39 vs 2.26); the conservative 95 % bound absorbed this | Accepted |
| D10 | 30.11.2026 | Design chart accepted | Three FEM spot checks: utilisations 0.965 to 0.985, all within the limit, all governed by deflection | Accepted |
| D11 | 02.12.2026 | Result parser made independent of the CalculiX version | CalculiX 2.17 does not write the "S T E P" lines; the parser now uses the result section headers. Reference results identical with 2.17 and 2.24 | Accepted |
| D12 | 02.12.2026 | Input validation, result plausibility check, provenance records and automated tests added | 31 tests pass with CalculiX 2.17 (REQUIREMENTS.md, section 7) | Accepted |
| D13 | 02.12.2026 | Shell element verified on NAFEMS LE1 and exact plate solutions (src/benchmarks.py) | All within the limits (−1.05 %, −0.87 %, −0.43 %). Findings: (a) S8R converges slowly for peak stresses at concentrations; the girder stress output avoids concentrations, so it is not affected. (b) With only one buckling factor requested, CalculiX missed the lowest plate mode on fine meshes (+47 %); benchmarks now request four. The girder model requests two: on six designs (reference, the two lowest buckling factors in the dataset, three random) requesting six changed the result by at most 0.38 %, so the existing 250 FEM runs are kept | Accepted |
| D14 | 02.12.2026 | Provenance hashes of text files computed with LF line endings | Git on Windows converted the CSV files from CRLF to LF on commit; the content was identical but the stored hashes no longer matched. Text files are now hashed after line ending normalisation, CSV files are written with LF, and .gitattributes fixes LF in the repository. Model file hashes were unaffected | Accepted |
| D15 | 02.12.2026 | Continuous integration with GitHub Actions | All 40 tests pass in a simulated CI environment (Python 3.10, CalculiX 2.21, package versions from results/models/provenance.json) | Accepted |

## Open points

* No validation against measurements on a real crane.
* Linear buckling only; a geometrically and materially nonlinear analysis with imperfections would give lower, more realistic limit loads.
* Buckling surrogate error up to 9 % for single designs; a plate buckling input feature could reduce this.
* The girder model requests two buckling factors; a future dataset should request four, as the benchmarks do.
