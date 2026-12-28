# Changelog

All notable changes to this project will be documented in this file.

This project follows a loose interpretation of [Semantic Versioning](https://semver.org/).

---

## [1.1.2] - 2026-12-28

- Use SingOpt 0.4.0 or later for single-lens fits.
- Keep the previous host fit when masking leaves the flux fit singular.

## [1.1.1] - 2026-11-27

- Use SingleLensFitter for PSPL, FSPL, parallax and masked host fits.
- Requires Python 3.10 or newer and SingleLensFitter 0.1.3 or newer.

## [1.0.4] - 2026-11-06

### Fixed
- `ModelFit.params` and `ModelFit.sigma` report the host parameters as
  `fit.param_names` names them: FSPL and parallax give `rho` and its error,
  not the atom fit's seed `log rho` (still in `atom_fit.params`).

## [1.0.3] - 2026-11-04

### Fixed
- `plot_anomaly_window` and the `show_anomaly_window` band of `plot_result`
  are centred on the detected candidate (`t0`, `teff`); they took the
  event's signal scale and drew a window thousands of days wide.
- `width_mode="anomaly"` sizes the plot window by the candidate's `teff`
  again; it had fallen back to the event scale.

### Changed
- The quickstart notebook no longer fits parallax with a made-up sky
  position; the simulated event has none.

## [1.0.2] - 2026-11-04

### Fixed
- FSPL `log rho` is clipped at `ln 100`, the edge of VBM's ESPL table (was
  10). From the PSPL start (`rho = 1e-4`) A barely depends on `rho`, so LM's
  first trial step sent `log rho` to ~1000; VBM then read its table out of
  range and printed `Source too large!` per point, which hung Jupyter
  kernels. The C++ magnification also clamps `rho` there.

### Changed
- `example/` holds a quickstart notebook and a batch script on the `Event`
  API; the older scripts and notebooks are removed.

## [1.0.1] - 2026-11-03

### Fixed
- The LM single-lens fits set `x_scale=1`. scipy 1.16 changed the `lm`
  default to `"jac"`, which moved FSPL fits to other minima.

## [1.0.0] - 2026-11-03

### Added
- `Event`: one light curve; `fit`, `scan` and `fit_atoms` are its steps and
  keep their results (`fits`, `scans`, `atoms`). `write_json` writes one
  record per event, `Event.summary` one row per model. Every detection with
  `score >= detection_score` is listed.
- `robust_fit`: the host fitted jointly with the anomalies ("atoms", the
  scan's templates), so they do not pull it; PSPL, FSPL and parallax hosts,
  compared by a BIC (`J`).
- `measure_features`: each anomaly window described by the extrema of the
  atoms model (bump / dip parts, time, FWHM) and a caustic flag from the edge
  sharpness.
- `relock_host`: moves a host fit off a short anomaly it sits on.

### Changed
- `robust_fit` adds a start `"fixed"` (the plain host held fixed, atoms
  only) and keeps it unless a fit that moved the host wins by
  `AtomConfig.free_host_margin` (default `n_host ln n`) in `J`. A moved host plus one broad
  atom no longer replaces the plain host plus a small atom for a small
  `chi2` gain. `ModelFit.rank` is what the selection compares.
- Score every extracted anomaly cluster against an all-season,
  comparable-timescale background and expose the results through
  `AnomalyResult.scored_candidates`.
- Keep `AnomalyResult.best` as the maximum-`dchi2` quality-accepted candidate
  for backward compatibility.
- Faster: atom scans rescan only the seasons whose residual changed
  (`AtomConfig.scan_reuse_tol`), and the PSPL FFT seed search evaluates half
  of its even template. Results unchanged.
- Documentation cut to the `Event` workflow: installation, quickstart, method
  and API.

### Removed
- The FFT anomaly-grid backend (`grid_backend="fft"`, `fft_*` settings);
  the scan runs on `cpp` or `jax`. The PSPL FFT seed search stays.

### Fixed
- FSPL and parallax fits given `pspl_params` also start from the PSPL
  solution they nest (`nested_seed`). The duration seeds put `rho` above
  `u0`, and LM could stop at the limb-grazing minimum `rho ~ u0`, ending
  worse than PSPL.

---

## [0.5.3] - 2026-08-03

### Added
- Added `Finder.run_anomaly_pipeline()` as the one-call adopted-model
  workflow with a mandatory frozen final-residual measurement pass.
- Added unified ranked anomaly candidates through
  `has_anomaly_candidate`, `best_anomaly_candidate`, and
  `anomaly_candidates`.
- RGES F146 artifacts now store the unified candidate list as the canonical
  JSON/HTML reporting source, while retaining feature and template-free
  details for auditability.

### Fixed
- Candidate reporting no longer disappears when a post-physical continuation
  refit is rejected and its exclusion mask is rolled back.
- HTML display masks remain limited to points actually excluded by an accepted
  fit; frozen residual measurement windows are not treated as display masks.

## [0.5.2] - 2026-07-29

### Added
- FFT-backed PSPL initialization and an optional FFT residual-grid backend.
- Cached planet-routing probes, extraction timing diagnostics, and native C++
  cluster extraction for high-throughput planet-signal searches.
- Public Sphinx guides for the FFT backends and PSPL initialization.

### Changed
- Batched the extractor's unimodal candidate filtering to avoid repeated JAX
  device transfers; warm full-beam extraction is substantially faster on the
  Roman benchmark event.
- The effect-aware workflow reuses its initial grid seed when escalating from
  a routing probe to full beam search.
- Documentation builds now exclude internal design notes and fail cleanly with
  warnings treated as errors.

---

## [0.5.1] - 2026-07-29

### Added
- Planet-signal extraction now preserves the selected PSPL/FSPL model family
  during masked and robust refits.
- Deep closed troughs in a `bump--dip--bump` pattern are retained as dip
  features, while one-sided negative wings remain suppressed.
- Added the native C++ parallax evaluator family.  It owns ephemeris
  interpolation, North/East projection, strict observer conventions, VBM
  PSPL/ESPL magnification, profiled fluxes, and SciPy bounded TRF fitting.
- Added `Finder.run_effect_aware()` with before/after planet extraction and
  candidate provenance.  The existing `Finder.run()` behavior is unchanged.

### Changed
- FSPL fitting retries a small set of guarded initial seeds when the first
  finite-source solution is a poor local fit.
- Native GULLS mode now requires an explicit reference ephemeris and uses the
  strict observer/reference subtraction.  The former self-reference behavior
  is not used by the native fallback path.
- Refined-fit plots label the selected single-lens model family.
- Version bumped to `0.5.1` because PyPI already contains an independent
  `0.5.0` release.

### Removed
- Removed the experimental HMC/NumPyro API, optional dependency, example, and
  tests.

---

## [0.4.0] - 2026-07-28

### Added
- `PlanetSignalResult.measure_features()` for direct peak/dip counts,
  positions, threshold-crossing timescales, z-score strengths, residuals, and
  fractional deviations.

### Changed
- Candidate-quality criteria are now applied after raw cluster extraction, so
  they select the reported candidate without censoring its score background.
- Best-candidate scores now use same-season, comparable-timescale cluster
  backgrounds with median/MAD normalization and adaptive one-sided clipping.
- Replaced fixed percentile trimming controls with
  `best_score_teff_ratio`, `best_score_min_reference_clusters`,
  `best_score_upper_clip_sigma`, and `best_score_clip_maxiters`.
- Planet-signal follow-up now reports only direct extrema measurements. It no
  longer assigns a physical anomaly morphology or derives binary-lens
  parameters from a local residual shape.

### Removed
- The `planet_class` template/BIC estimator and its heuristic `s`, `q`,
  `alpha`, caustic-shape, and grid-seed outputs.
- The optional local analytic template fit previously used to adjust extrema
  timescales.

---

## [0.3.4] - 2026-07-11

### Added
- ``Finder`` now accepts magnitude and magnitude-error input through
  ``data_kind="mag"``. Magnitudes are converted to numerically stable relative
  flux internally; the default input representation remains ``"flux"``.

---

## [0.3.3] - 2026-07-11

### Added
- Planet-signal refinement and residual-morphology classification, including
  physical-model seed generation for downstream 2L1S/1L2S fitting.
- BIC-based PSPL/FSPL single-lens model selection, with an optional GULLS
  FSPL space-parallax trial when VBMicrolensing is installed.
- Candidate quality diagnostics for the grid scan, including `n_window`,
  `n_contrib`, `n_eff`, `peak_frac`, `rho1`, and `longest_run`.
- `AnomalyResult.grid_metrics_all` and per-season `SeasonSummary.grid_metrics`
  for downstream inspection of grid-level diagnostics.
- `BestCandidate.quality` for direct access to support and temporal diagnostics
  of the selected candidate.
- Summary helpers on `AnomalyResult`: `summary_dict()`, `summary_text()`,
  `print_summary()`, and `summary_table()`.

### Changed
- The C++ grid backend is now built as a required extension during installation.
  Source distributions include the backend source and fail with an actionable
  error if a C++17 compiler or OpenMP runtime is unavailable.
- The GULLS finite-difference space-parallax fitter now supports bounded and
  optionally penalized parallax components.
- Replaced the old internal `n_out` metric with richer per-candidate quality
  diagnostics.
- Updated documentation to show result summaries and candidate quality metrics.

---

## [0.1.1] - 2026-01-21

### Added
- Initial public release of **jacscanomaly**
- Residual-based anomaly scanning framework implemented in JAX
- PSPL baseline fitting with JAXOpt
- Grid-based local anomaly detection using Δχ² statistics
- Built-in visualization tools for baseline fits, residuals, and anomaly scans
- Example notebook demonstrating a full workflow

### Notes
- This release represents the first research-ready public version.
- The anomaly detection strategy is inspired by Zang et al. (2021, AJ, 162, 163).
- Example light curves are provided for demonstration purposes only
  and are drawn from Roman Galactic Exoplanet Survey simulation products.

## [0.3.0] - 2026-04-29

### Added
- Chunked grid execution mode (`grid_chunked`, `grid_chunk_auto`, `grid_chunk_size`, `grid_chunk_threshold` in `FinderConfig`) to reduce JAX compilation size and peak memory usage on large grids.
- Configurable best-candidate score trimming via `best_score_trim_percentile` in `FinderConfig`.
- Parallax fitting now accepts shifted Julian dates (JD − 2450000) as timestamps.

### Changed
- Grid scan now uses masked weights instead of big-error windowing, improving numerical robustness.
- Plot resolution improved: model curves use finer time steps and theory lines are rendered above data points.
- Anomaly window plot scaling improved.

---

## [0.2.0] - 2026-02-01

### Added
- Unified single-lens fitting framework supporting:
  - PSPL
  - FSPL
  - PSPL with annual parallax
  - FSPL with annual parallax
- New `SingleLensFitResult` with explicit parameter names and optional raw optimizer parameters.
- Configurable single-lens model selection via `FinderConfig.fitter_kind`.
- Dedicated modules for trajectory, magnification, photometry, and objective functions.
- Optional storage of raw optimizer parameters (e.g. `logrho`) for debugging and reproducibility.

### Changed
- Refactored single-lens fitting code into `singlelens_fit.py` and `singlelens_model.py`.
- Reworked `Finder` initialization logic to validate model requirements explicitly.
- Improved error messages for invalid model selections and missing configuration parameters.
- Updated plotting utilities to operate on unified single-lens fit results.

### Removed
- Removed legacy `utils.py` and deprecated PSPL-only fitting paths.
- Removed old `singlelens.py` in favor of the new unified architecture.

### Notes
- This release introduces a **breaking internal refactor**, but preserves the high-level
  `Finder` workflow.
- Users providing custom initial guesses must ensure that the dimensionality of `x0`
  matches the selected single-lens model.
