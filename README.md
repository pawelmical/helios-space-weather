# HELIOS

**When should a computer in orbit protect itself from a solar storm, and is it worth the cost?**

> **Status: being rebuilt (v3).** There are no v3 results yet. The v2 Bz prediction model has been withdrawn: see [what went wrong](legacy/v2/ERRATA.md).

**[Open the dashboard](https://pawelmical.me/helios-space-weather/)**: measured solar proton storms replayed over the orbits of two computing satellites, Suncatcher M1 and Starcloud-1.

## Why

Companies are starting to put data-centre hardware in orbit. During a solar proton event, energetic particles raise the rate of bit errors in electronics. An operator can respond by saving state more often, running work redundantly or pausing it. Each option costs computing time.

HELIOS v3 asks when that cost pays off. It will replay historical proton events and compare three strategies:

1. do nothing
2. react when an alert is issued
3. protect the hardware all the time

## Roadmap

- [x] Archive v2 and document its errors
- [ ] Event dataset from historical GOES proton measurements
- [ ] Time available between alert and peak, across all events
- [ ] Error-rate model for low Earth orbit, including geomagnetic shielding
- [ ] Comparison of the three strategies with uncertainty
- [x] Interactive 3D dashboard

## The L1, L4 and L5 concept

HELIOS is also an idea for a mission. No HELIOS satellite is flying. The dashboard has a separate view of three observers around the Sun and shows which of them could have seen the flare of each past storm.

| Place | What it is good for |
|---|---|
| L1, between the Sun and Earth | Measures protons where they pass, at almost the same time as they reach Earth |
| L4, 60° ahead of Earth | Faces the side of the Sun whose magnetic field lines lead to Earth ([arXiv:2408.04208](https://arxiv.org/abs/2408.04208)) |
| L5, 60° behind Earth | Sees active regions days before they turn to Earth, as planned for ESA's [Vigil](https://www.esa.int/Space_Safety/Vigil/Vigil_mission_overview) |

## What happened to v2

HELIOS began as an attempt to predict the magnetic field of a coronal mass ejection before it reaches Earth. An audit showed that the model had learned a constant: about -55 nT for nearly every fast, full-halo CME, however fast it was.

![Predicted Bz against CME speed](legacy/v2/autopsy/autopsy.png)

The code, the trained model and the papers are kept in [`legacy/v2`](legacy/v2/), with a full [errata](legacy/v2/ERRATA.md). To reproduce the finding:

```bash
pip install -r legacy/v2/requirements.txt
python legacy/v2/autopsy/model_autopsy.py
```

## What carries over

`helios_orbits/` computes a halo orbit around the Sun-Earth L1 point in the circular restricted three-body problem. Its results reproduce and are covered by tests.

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/test_orbits.py
```

## Repository

| Path | Contents |
|---|---|
| `dashboard/` | The interactive page, with its data and tests |
| `tools/` | Scripts that fetch and check the storm data and build the Earth maps |
| `helios_orbits/` | L1 halo orbit computation |
| `legacy/v2/` | Archived v2: code, model, papers, errata |
| `notebooks/` | Archived v2 demo |
| `tests/` | Tests for the orbit code and the v2 autopsy |

## Author

Paweł Micał · [LinkedIn](https://www.linkedin.com/in/paweł-micał-0483bb38a) · MIT License

*Research project. Not for operational use.*
