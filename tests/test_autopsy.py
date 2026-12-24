"""The v2 autopsy must keep giving the numbers quoted in legacy/v2/ERRATA.md."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "legacy" / "v2" / "autopsy"))

import model_autopsy  # noqa: E402

TOLERANCE_NT = 0.1


def close(value):
    return pytest.approx(value, abs=TOLERANCE_NT)


@pytest.fixture(scope="module")
def results():
    return model_autopsy.run_autopsy()


def test_event_split():
    train, test, bastille = model_autopsy.load_historical_events_split()
    assert (len(train), len(test)) == (12, 6)
    assert bastille["name"] == "Bastille Day 2000"


def test_predictions_on_test_events(results):
    predicted = [e["predicted_bz_nT"] for e in results["test_events"]]
    assert predicted == close([-55.23, -31.63, -43.07, -35.07, -55.20, -35.23])
    assert results["test_mae_nT"] == close(6.29)


def test_bastille_day(results):
    assert results["bastille_day"]["predicted_bz_nT"] == close(-54.85)


@pytest.mark.parametrize(
    "speed, expected",
    [
        (400, -12.9), (500, -28.6), (600, -47.8), (700, -54.8), (800, -55.9),
        (1000, -55.4), (1200, -54.9), (1500, -54.6), (2000, -55.2), (3000, -55.9),
    ],
)
def test_full_halo_by_speed(results, speed, expected):
    table = {row["speed_km_s"]: row["predicted_bz_nT"] for row in results["halo_speed_table"]}
    assert table[speed] == close(expected)


def test_random_halos_collapse_to_a_constant(results):
    halos = results["random_halos"]
    assert halos["n"] == 3000
    assert halos["mean_nT"] == close(-55.67)
    assert halos["std_nT"] == close(0.39)


@pytest.mark.parametrize(
    "baseline, expected",
    [("training_mean", 8.33), ("linear_speed", 9.26), ("linear_speed_width", 5.75)],
)
def test_baselines(results, baseline, expected):
    assert results["baselines_test_mae_nT"][baseline] == close(expected)


@pytest.mark.parametrize(
    "source, speed, expected_bz, expected_mae",
    [("lasco_halo_page", 1429, -55.2, 10.09), ("cdaw_catalogue", 1571, -55.2, 10.10)],
)
def test_september_2017_with_catalogue_values(results, source, speed, expected_bz, expected_mae):
    case = results["september_2017_corrected"][source]
    assert (case["speed_km_s"], case["width_deg"]) == (speed, 360)
    assert case["predicted_bz_nT"] == close(expected_bz)
    assert case["test_mae_nT"] == close(expected_mae)


def test_published_severity_is_always_extreme(results):
    severity = results["severity"]
    assert severity["from_predicted_bz"] == ["Extreme"] * 6
    assert severity["from_predicted_bz_correct"] == 5


def test_trained_class_head_gets_two_of_six(results):
    severity = results["severity"]
    assert severity["class_head_correct"] == 2
    assert severity["class_head_correct_per_seed"] == {"42": 2, "123": 2, "456": 2}
