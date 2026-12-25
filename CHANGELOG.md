# CHANGELOG

## [Unreleased]

### Added
- `dashboard/`: an interactive page that replays three measured solar proton storms (July 2000, October 2003, September 2017) and live NOAA data over the orbits of Suncatcher M1 and Starcloud-1. It shows when each satellite is beyond the edge of Earth's magnetic shelter. The hours of exposure are a model estimate, probably on the high side
- A view of the HELIOS concept with observers at L1, L4 and L5. It is an idea for a mission, not a flying one
- `tools/fetch_storms.py` and `tools/build_earth_map.py`: fetch and check the storm data, build the Earth maps
- `.github/workflows/pages.yml`: tests the dashboard and publishes it to GitHub Pages

### Fixed
- The 3D view no longer turns black for moments. Rounding could make a pixel at the middle of the globe or the Sun "not a number", and the glow spread it over the whole picture. The glow now leaves such pixels out
- The globe no longer jumps when a text beside the picture takes another line, when the quality changes, or when the browser brings a lost 3D view back
- The camera catches up with Suncatcher M1 without a jerk

## [3.0.0-dev] - 2026-12-24

HELIOS is being rebuilt around a new question: when protecting a computer in orbit from a solar storm is worth the cost. This entry covers stage 0, the clean-up. There are no v3 results yet.

### Withdrawn
- The v2 Bz prediction, severity accuracy, warning time and dose results. See `legacy/v2/ERRATA.md`

### Added
- `legacy/v2/ERRATA.md`: what was wrong in v2, where it was published and how to check it
- `legacy/v2/autopsy/`: script, data and figure showing that the v2 model returns about -55 nT for nearly every fast full-halo CME
- `tests/`: tests for the v2 autopsy and for the L1 halo orbit
- `requirements-dev.txt`

### Changed
- All v2 code, data, outputs and documents moved to `legacy/v2/`. The state before the move is tagged `v2.1-archive`
- `README.md` rewritten for v3
- `requirements.txt` lists only what the orbit code needs. The v2 list is in `legacy/v2/requirements.txt`
- The whitepaper and both appendices open with an errata page
- The Colab notebook is marked as an archived demo. It stops with an error if the model is missing, instead of showing made-up predictions, and no longer reports the v2 metrics or PASS/FAIL results

### Fixed
- `run_final_validation.py` restored to the version that produced the published v2 results. It had been broken since commit `6bb4f95`

### Removed
- Pitch deck, built on the withdrawn results
- `docs/METRIC_CALCULATION_TRACE.md`, unfinished notes with contradictory numbers

## [1.1.0] - 2026-02-28

### Fixed
- Corrected all whitepaper metrics to match final_validation_results.json
- Fixed dataset_generator.py sync comment (independent pipeline documentation)
- Fixed los_z geometry bug in helios_code/utils.py
- Removed buggy mvp_results/ output (satellites identical, spread=0)
- Cleaned __pycache__ directories

### Added
- technical_documentation/ folder with architecture overview and metric provenance
- .gitignore entry for __pycache__/

### Changed
- README.md performance metrics updated to validated values
- All .md files unified to reference authoritative metrics
- Code comments updated to reflect current pipeline state

## v2.0 (February 2026)
- Fixed training/inference feature mismatch in features.py (triangulation_quality: 0.85 → computed)
- Proper train/test split: 12 train + 6 test + 1 showcase (Bastille Day excluded)
- 3-seed ensemble (42, 123, 456) with Bz-derived severity via Gaussian CDF
- Validated metrics: Bz MAE 6.3 nT, Bastille Day error 5.2 nT, severity accuracy 83.3%

## v1.0 (January 2026) - Deprecated
- Initial MVP with data leakage (all 19 events in training → artificially low 1.0 nT MAE)
- Replaced by v2.0 pipeline
