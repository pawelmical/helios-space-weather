# HELIOS v2: errata

HELIOS v2 (February 2026) claimed to predict the southward magnetic field (Bz) of a CME hours before arrival. It does not. This page lists what was wrong, where it was published and how to check it.

Reproduce the main finding: `python legacy/v2/autopsy/model_autopsy.py`

## The core problem

For full-halo CMEs faster than about 700 km/s the model returns roughly -55 nT whatever the input. That is the midpoint of the -80 to -30 nT range from which the synthetic "Extreme" labels were drawn at random. The Bastille Day 2000 result (-54.85 nT against -60 nT) is this constant, not a forecast. The limitation was noted in the v2 technical README ("regression-to-mean (~-55 nT)"), but the front page and the whitepaper presented the number as validation.

## Results that are withdrawn

| # | Claim | Where | What is true |
|---|---|---|---|
| 1 | Bz MAE 6.3 nT, Bastille Day error 5.2 nT | README, whitepaper p. 11 and 13-14, App. B.5, pitch deck | On the same 6 events a linear fit on speed and width scores 5.75 nT. Six events cannot separate any of these models. |
| 2 | 83.3% severity accuracy, "ability to discriminate among four severity categories" | README, whitepaper p. 12 | Classes were assigned by applying thresholds to the predicted Bz, and all 6 events came out Extreme; 5 of them were. A constant answer scores the same. The trained classification head was never reported: it gets 2 of 6 right. |
| 3 | 36% better than a physics-based baseline | README, whitepaper p. 11 | The baseline, `-0.1 * speed * sin(latitude)`, is given without a source and scores 9.85 nT. Simply predicting the training mean does better (8.33 nT). |
| 4 | Correct event inputs | `run_final_validation.py` | At least two events carry CME parameters that disagree with the catalogues. September 2017 was entered as 800 km/s and 240 deg; the [LASCO halo page](https://umbra.nascom.nasa.gov/lasco/observations/halo/2017/170906) lists 1429 km/s and the [CDAW catalogue](https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver1/2017_09/univ2017_09.html) 1571 km/s, both as a full halo (360 deg). March 2012 was entered as 680 km/s; the [CCMC event page](https://ccmc.gsfc.nasa.gov/assessment/topics/SEP/campaign2020/20120307.php) lists 2684 km/s (plane of sky) and 2040 km/s (3D). Correcting September 2017 alone raises the test MAE to about 10.1 nT with either speed (10.09 and 10.10), worse than predicting the training mean (8.33 nT). |
| 5 | 985 mSv dose for Bastille Day | README, whitepaper p. 14, App. B | The dose formula is our own fit and was calibrated on events that include Bastille Day, so this is not independent validation. Bz does not drive proton dose. The whitepaper also says the limit is exceeded "by 394%"; the figure is 394% of the limit. |

## Descriptions that did not match the code

| # | Claim | Where | What the code did |
|---|---|---|---|
| 6 | Synthetic events from "physics-based magnetic flux rope models" | whitepaper p. 10, App. B.2, pitch deck | Labels came from `rng.uniform()` inside each class range, independent of the inputs. A tilt-angle formula exists in `dataset_generator.py` but did not produce the published metrics. |
| 7 | Training setup: class mix 35/30/20/15, gradient clipping, min-max scaling | App. B.2 | Class mix was 20/20/25/35 (Low to Extreme), no gradient clipping, z-score scaling. |
| 8 | Test results in Table B.4 | App. B p. 6 | Values differ from `final_validation_results.json`, and the listed errors average 6.55 nT, not 6.3. |
| 9 | Three satellites (L1, L4, L5) agree unanimously | README, whitepaper p. 14, notebook | Three training seeds of one network received the same input vector. No satellite data was involved. |
| 10 | "No machine learning in the safety-critical decision path" | README | The vote was taken on severity classes derived from the neural network outputs. The deterministic GO/NO-GO voter described in the whitepaper (p. 13) was not implemented. |
| 11 | Pipeline from detection through triangulation to warning | README, technical README | `run_complete_mvp.py` never calls the detection or triangulation code. |
| 12 | 16-dimensional input | README, App. B | All 16 values are computed from 4 numbers: speed, width, latitude, longitude. |

## Misleading comparisons

| # | Claim | Where | Why it misleads |
|---|---|---|---|
| 13 | 16-50 h of warning against 15-60 min today | README, whitepaper, pitch deck | 16-50 h is the travel time of a CME. Existing models already use it: the whitepaper itself says they give 1-4 days (p. 4). The 15-60 min figure applies to measured Bz at L1, which HELIOS does not replace. |
| 14 | Hours of warning for crew radiation exposure | README, whitepaper | Energetic protons travel far faster than the CME. NOAA states they can arrive within tens of minutes. |
| 15 | Detection 3.5-10.9 h earlier than L1 | README, whitepaper p. 8 | Follows from two assumed constants, 5 and 50 solar radii, in `geometry_verification.py`. It is an assumption, not a result. |
| 16 | Triangulation cuts arrival error by up to 98-99% | `docs/` | The "true" CME was simulated with the same model that was then fitted to it. Reruns in December 2026 gave 83% and, with numpy 2.4.6 and scipy 1.17.1, 81%; the exact figure may depend on the library versions. |

## Broken or stale material

| # | Item | Status |
|---|---|---|
| 17 | `run_final_validation.py` crashed on a missing CSV after commit `6bb4f95` | Restored from `574410b` |
| 18 | Notebook listed 93% detection confidence, which was never measured | Removed |
| 19 | `docs/METRIC_CALCULATION_TRACE.md` | Removed: unfinished notes with contradictory numbers |
| 20 | Pitch deck | Removed: built on the withdrawn results |
| 21 | Whitepaper references | At least two are wrong. [8]: the DOI belongs to a different article, in npj Microgravity. [11]: published in 2021, not 2023. Treat the whole list as unverified. |

## What still holds

- **L1 halo orbit** (`helios_orbits/`, Appendix A, Table A.3): the computed orbit parameters reproduce.
- **Constellation geometry**: 83.5% longitude coverage and 1.10 million km resolution at 0.5 AU reproduce, given the assumed geometry and 0.5 deg pointing error.
