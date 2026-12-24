#!/usr/bin/env python3
"""Autopsy of the HELIOS v2 Bz model.

Loads the archived checkpoint and shows what the model learned: a constant of
about -55 nT for nearly every fast, full-halo CME. Nothing is trained here.

The events, the feature extraction and the network are imported from the v2
validation script, so this checks the original code and not a copy of it.

Usage (from anywhere):
    python legacy/v2/autopsy/model_autopsy.py

Writes autopsy.json and autopsy.png next to this file.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V2_ROOT = HERE.parent
MODEL_PATH = V2_ROOT / "output" / "helios_final_model_proper.pth"
JSON_PATH = HERE / "autopsy.json"
PNG_PATH = HERE / "autopsy.png"

sys.path.insert(0, str(V2_ROOT / "scripts"))
from run_final_validation import (  # noqa: E402
    SEVERITY_NAMES,
    DualHeadBzModel,
    StandardScaler,
    bz_to_severity_probs,
    extract_features,
    load_historical_events_split,
)

HALO_WIDTH_DEG = 360
HALO_LAT_DEG = 15
HALO_LON_DEG = 0
TABLE_SPEEDS = [400, 500, 600, 700, 800, 1000, 1200, 1500, 2000, 3000]
CURVE_SPEEDS = list(range(300, 3001, 25))
N_RANDOM_HALOS = 3000

# Plane-of-sky speeds listed for the 6 September 2017 CME, a full halo in both.
SEPTEMBER_2017_SPEEDS = {"lasco_halo_page": 1429, "cdaw_catalogue": 1571}


class Ensemble:
    """The three archived v2 networks, evaluated the way v2 evaluated them."""

    def __init__(self, path=MODEL_PATH):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.seeds = list(checkpoint["seeds"])
        self.scaler = StandardScaler()
        self.scaler.mean = np.array(checkpoint["scaler"]["mean"], dtype=np.float32)
        self.scaler.std = np.array(checkpoint["scaler"]["std"], dtype=np.float32)
        self.models = []
        for state in checkpoint["ensemble_states"]:
            model = DualHeadBzModel(**checkpoint["model_config"])
            model.load_state_dict(state)
            model.eval()
            self.models.append(model)

    def forward(self, events):
        """Return Bz mean, Bz log-variance and class logits, one row per seed."""
        features = np.array([extract_features(e) for e in events], dtype=np.float32)
        x = torch.from_numpy(self.scaler.transform(features))
        with torch.no_grad():
            outputs = [model(x) for model in self.models]
        return tuple(
            np.array([out[i].numpy() for out in outputs], dtype=np.float64)
            for i in range(3)
        )

    def predict_bz(self, events):
        """Ensemble mean Bz in nT."""
        return self.forward(events)[0].mean(axis=0)


def halo(speed, lat=HALO_LAT_DEG, lon=HALO_LON_DEG):
    return {"speed": speed, "width": HALO_WIDTH_DEG, "source_lat": lat, "source_lon": lon}


def mae(predicted, true):
    return float(np.mean(np.abs(np.asarray(predicted) - np.asarray(true))))


def linear_fit_mae(train, test, columns):
    """Least-squares fit on the training events only, scored on the test events."""

    def design(events):
        return np.array([[1.0] + [e[c] for c in columns] for e in events])

    coefficients, *_ = np.linalg.lstsq(design(train), true_bz(train), rcond=None)
    return mae(design(test) @ coefficients, true_bz(test))


def true_bz(events):
    return np.array([e["Bz_measured"] for e in events], dtype=float)


def severity_check(ensemble, events):
    """Compare the published severity classes with the trained class head.

    v2 published classes derived from the predicted Bz. The network also has a
    head trained to predict the class directly; its result was never reported.
    """
    bz, logvar, logits = ensemble.forward(events)
    true = np.array([e["severity_idx"] for e in events])

    sigma = np.sqrt(np.exp(logvar).mean(axis=0) + bz.var(axis=0))
    published = np.array(
        [np.argmax(bz_to_severity_probs(m, s)) for m, s in zip(bz.mean(axis=0), sigma)]
    )

    probabilities = torch.softmax(torch.from_numpy(logits), dim=2).numpy()
    head = probabilities.mean(axis=0).argmax(axis=1)
    head_per_seed = probabilities.argmax(axis=2)

    def names(indices):
        return [SEVERITY_NAMES[i] for i in indices]

    return {
        "n_events": len(events),
        "true": names(true),
        "from_predicted_bz": names(published),
        "from_predicted_bz_correct": int((published == true).sum()),
        "class_head": names(head),
        "class_head_correct": int((head == true).sum()),
        "class_head_correct_per_seed": {
            str(seed): int((row == true).sum())
            for seed, row in zip(ensemble.seeds, head_per_seed)
        },
    }


def september_2017_corrected(ensemble, test):
    index = [e["name"] for e in test].index("September 2017")
    results = {}
    for source, speed in SEPTEMBER_2017_SPEEDS.items():
        events = [dict(e) for e in test]
        events[index].update(speed=speed, width=HALO_WIDTH_DEG)
        predicted = ensemble.predict_bz(events)
        results[source] = {
            "speed_km_s": speed,
            "width_deg": HALO_WIDTH_DEG,
            "predicted_bz_nT": float(predicted[index]),
            "test_mae_nT": mae(predicted, true_bz(test)),
        }
    return results


def random_halos(ensemble):
    rng = np.random.default_rng(0)
    events = []
    for _ in range(N_RANDOM_HALOS):
        speed = rng.uniform(800, 3000)
        lat = rng.uniform(-40, 40)
        lon = rng.uniform(-60, 60)
        events.append(halo(speed, lat, lon))
    predicted = ensemble.predict_bz(events)
    return {
        "n": N_RANDOM_HALOS,
        "speed_range_km_s": [800, 3000],
        "mean_nT": float(predicted.mean()),
        "std_nT": float(predicted.std()),
    }


def run_autopsy():
    """Compute every result. Writes nothing."""
    ensemble = Ensemble()
    train, test, bastille = load_historical_events_split()
    predicted = ensemble.predict_bz(test)
    truth = true_bz(test)
    train_mean = float(true_bz(train).mean())

    return {
        "test_events": [
            {"event": e["name"], "true_bz_nT": float(t), "predicted_bz_nT": float(p)}
            for e, t, p in zip(test, truth, predicted)
        ],
        "test_mae_nT": mae(predicted, truth),
        "bastille_day": {
            "true_bz_nT": float(bastille["Bz_measured"]),
            "predicted_bz_nT": float(ensemble.predict_bz([bastille])[0]),
        },
        "halo_speed_table": [
            {"speed_km_s": s, "predicted_bz_nT": float(p)}
            for s, p in zip(TABLE_SPEEDS, ensemble.predict_bz([halo(s) for s in TABLE_SPEEDS]))
        ],
        "halo_speed_curve": {
            "width_deg": HALO_WIDTH_DEG,
            "source_lat_deg": HALO_LAT_DEG,
            "source_lon_deg": HALO_LON_DEG,
            "speed_km_s": CURVE_SPEEDS,
            "predicted_bz_nT": ensemble.predict_bz([halo(s) for s in CURVE_SPEEDS]).tolist(),
        },
        "random_halos": random_halos(ensemble),
        "baselines_test_mae_nT": {
            "training_mean": mae(np.full(len(test), train_mean), truth),
            "linear_speed": linear_fit_mae(train, test, ["speed"]),
            "linear_speed_width": linear_fit_mae(train, test, ["speed", "width"]),
        },
        "september_2017_corrected": september_2017_corrected(ensemble, test),
        "severity": severity_check(ensemble, test),
    }


def rounded(value, digits=2):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return value


def plot(results, path=PNG_PATH):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue = "#191919", "#666666", "#257de0"
    curve = results["halo_speed_curve"]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    ax.axhline(-55, color=muted, linewidth=1.2, linestyle=(0, (5, 4)), zorder=1)
    ax.plot(curve["speed_km_s"], curve["predicted_bz_nT"], color=blue, linewidth=2, zorder=2)
    ax.text(3000, -53.6, "\N{MINUS SIGN}55 nT", color=muted, ha="right", va="bottom", fontsize=10)

    ax.set_xlim(300, 3000)
    ax.set_ylim(-65, 0)
    ax.set_xlabel("CME speed (km/s)", color=muted)
    ax.set_ylabel("Predicted Bz (nT)", color=muted)
    ax.set_title(
        "Above about 700 km/s, the v2 model answers \N{MINUS SIGN}55 nT at any speed",
        color=ink, loc="left", fontsize=12.5, fontweight="bold", pad=24,
    )
    ax.text(
        0, 1.03,
        "Full-halo CME (360\N{DEGREE SIGN}), source at 15\N{DEGREE SIGN}N 0\N{DEGREE SIGN}, "
        "mean of the 3 trained seeds",
        transform=ax.transAxes, color=muted, fontsize=10,
    )
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def print_report(r):
    print("HELIOS v2 model autopsy\n")
    print("Test events (nT)              true   predicted")
    for e in r["test_events"]:
        print(f"  {e['event']:<27} {e['true_bz_nT']:>6.1f} {e['predicted_bz_nT']:>9.2f}")
    b = r["bastille_day"]
    print(f"  {'Bastille Day 2000':<27} {b['true_bz_nT']:>6.1f} {b['predicted_bz_nT']:>9.2f}")

    print("\nFull halo, lat 15, lon 0")
    for row in r["halo_speed_table"]:
        print(f"  {row['speed_km_s']:>5} km/s  {row['predicted_bz_nT']:>7.2f} nT")
    h = r["random_halos"]
    print(f"  {h['n']} random halos, 800-3000 km/s: {h['mean_nT']:.2f} +/- {h['std_nT']:.2f} nT")

    m = r["baselines_test_mae_nT"]
    print("\nTest MAE (nT)")
    print(f"  v2 model                       {r['test_mae_nT']:>6.2f}")
    print(f"  linear fit, speed and width    {m['linear_speed_width']:>6.2f}")
    print(f"  training mean                  {m['training_mean']:>6.2f}")
    print(f"  linear fit, speed              {m['linear_speed']:>6.2f}")
    for case in r["september_2017_corrected"].values():
        print(f"  v2, Sept 2017 at {case['speed_km_s']} km/s    {case['test_mae_nT']:>6.2f}")

    s = r["severity"]
    print("\nSeverity classes, correct out of", s["n_events"])
    print(f"  from predicted Bz (published)  {s['from_predicted_bz_correct']}"
          f"  (answers given: {', '.join(sorted(set(s['from_predicted_bz'])))})")
    print(f"  trained class head             {s['class_head_correct']}  (never reported)")


def main():
    results = run_autopsy()
    print_report(results)
    JSON_PATH.write_text(json.dumps(rounded(results), indent=2) + "\n", encoding="utf-8")
    plot(results)
    print(f"\nWrote {JSON_PATH.name} and {PNG_PATH.name} to {HERE}")


if __name__ == "__main__":
    main()
