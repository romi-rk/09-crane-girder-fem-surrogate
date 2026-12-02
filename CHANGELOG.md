# Changelog

## 1.1.0 (02.12.2026)

* Added REQUIREMENTS.md: inputs, outputs, valid ranges, acceptance criteria and traceability to tests.
* Added input validation: impossible designs raise a `ValueError` before any FEM run.
* Added a plausibility check: missing, non finite or non positive FEM results raise a `RuntimeError`.
* Added provenance records (JSON with time, package and CalculiX versions, SHA256 file hashes) for kept FEM runs, datasets, trained models and the optimisation.
* Added a domain check for the surrogates (`features.outside_design_space`).
* Added 31 automated tests (pytest): unit tests, invalid inputs, regression, verification against beam theory, provenance and an end to end check of the optimised design.
* Added REVIEW.md with the record of modelling decisions and accepted results.
* Fixed: result parser now works with CalculiX 2.17 (no "S T E P" lines in the .dat file).
* Fixed: removed hard coded paths, so the project runs from any folder.

## 1.0.0 (30.11.2026)

* Parametric CalculiX S8R shell model, verification, dataset of 250 FEM runs, surrogate comparison, uncertainty aware optimisation and design chart.
