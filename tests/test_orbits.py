"""The L1 halo orbit must reproduce helios_orbits/helios_orbital_params.txt.

Repeats the 250,000 km case from main() in helios_orbital_mechanics.py without
its plots and text output, so no file in the repository is written.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ORBITS = Path(__file__).resolve().parents[1] / "helios_orbits"
sys.path.insert(0, str(ORBITS))

import helios_orbital_mechanics as hom  # noqa: E402

RELATIVE_TOLERANCE = 1e-3

EXPECTED = {
    "Az amplitude": 249_993.0,
    "Ay amplitude": 705_322.0,
    "Ax amplitude": 220_908.0,
    "Period T": 177.74,
    "SEZ margin (±5°)": 9.51,
}


@pytest.fixture(scope="module")
def orbit():
    guess = hom.richardson_halo_ic(hom.MU, hom.GAMMA_L1, hom.X_L1, 250_000.0, hom.L_STAR, m=1)
    state, period, _ = hom.find_halo_with_target_az(
        guess["state_norm"].copy(), guess["period_norm"], hom.MU,
        az_target_km=250_000.0, az_tol=200.0, max_iter=20,
    )
    solution = hom.propagate(state, (0, 2.0 * period), hom.MU, srp=False, n_eval=10000)
    ax, ay, az = ((np.max(c) - np.min(c)) / 2.0 * hom.L_STAR for c in solution.y[:3])
    return {
        "Az amplitude": az,
        "Ay amplitude": ay,
        "Ax amplitude": ax,
        "Period T": period * hom.TU_TO_DAYS,
        "SEZ margin (±5°)": hom.sez_analysis(solution, hom.MU)["min_separation"],
    }


@pytest.mark.parametrize("name", EXPECTED)
def test_orbit_parameter(orbit, name):
    assert orbit[name] == pytest.approx(EXPECTED[name], rel=RELATIVE_TOLERANCE)


@pytest.mark.parametrize("name", EXPECTED)
def test_expected_values_match_the_published_file(name):
    text = (ORBITS / "helios_orbital_params.txt").read_text(encoding="utf-8")
    match = re.search(re.escape(name) + r":\s+([\d,.]+)", text)
    assert match, f"{name} not found in helios_orbital_params.txt"
    assert float(match.group(1).replace(",", "")) == EXPECTED[name]
