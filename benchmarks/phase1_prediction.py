"""Phase 1 benchmark: how far ahead can eye position be predicted, and with what error?

Trains every predictor on the training participants, then scores it on held-out participants
at 20, 40 and 60 ms. Writes a JSON file, a Markdown table and plots.

Reproduce the published numbers (needs the dataset, see data/README.md):

    python benchmarks/phase1_prediction.py --data data/vr_head_eye --out docs/results

Smoke run without the dataset (synthetic tracks, numbers meaningless):

    python benchmarks/phase1_prediction.py --synthetic --out /tmp/phase1
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from eyeahead.data.synthetic import synthetic_tracks  # noqa: E402
from eyeahead.data.vr_head_eye import TASKS, eye_position_tracks, find_trials, load_trial  # noqa: E402
from eyeahead.metrics import evaluate, truth_at  # noqa: E402
from eyeahead.predict import ConstantVelocityKalman, LastValue, OneEuro, predict_track  # noqa: E402
from eyeahead.predict.learned import TemporalCNN  # noqa: E402

HORIZONS_MS = (20, 40, 60)
#: Participants 1-18 train, 19-25 test. A fixed split by person, so no participant's motion is
#: seen in training and then scored (see docs/decisions.md).
TEST_USERS = frozenset(range(19, 26))
#: Categorical slots 1-3 of the reference palette, with neutral grey for the no-prediction
#: baseline so it reads as the reference rather than a competitor.
COLORS = {
    "last value (no prediction)": "#8a8a8a",
    "constant-velocity Kalman": "#257de0",
    "One Euro": "#f47230",
    "temporal CNN": "#00b894",
}


def load_dataset(root: Path) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Load every trial as (task, track) pairs, split into train and test by participant."""
    split: dict[str, list[tuple[str, np.ndarray]]] = {"train": [], "test": []}
    paths = find_trials(root)
    if not paths:
        raise SystemExit(f"no User*_*.csv trial files under {root}; see data/README.md")
    for path in paths:
        trial = load_trial(path)
        part = "test" if trial.user in TEST_USERS else "train"
        split[part] += [(trial.task, tr) for tr in eye_position_tracks(trial)]
    return split


def synthetic_dataset(seed: int) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Small synthetic stand-in with the same structure, for smoke runs and tests."""
    return {
        "train": [("Synthetic", t) for t in synthetic_tracks(6, seed=seed + 1)],
        "test": [("Synthetic", t) for t in synthetic_tracks(3, seed=seed + 2)],
    }


def build_models(seed: int, quick: bool) -> list:
    """The predictors compared, in report order."""
    n_fit = 5_000 if quick else 100_000
    return [
        LastValue(),
        ConstantVelocityKalman(fit_max_samples=n_fit, seed=seed),
        OneEuro(fit_max_samples=n_fit, seed=seed),
        TemporalCNN(
            epochs=3 if quick else 60,
            max_train_samples=5_000 if quick else 300_000,
            seed=seed,
        ),
    ]


def run(data: Path | None, out: Path, seed: int, quick: bool) -> dict:
    """Fit, evaluate and report every model. Returns the results dict that is also saved."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    split = synthetic_dataset(seed) if data is None else load_dataset(data)
    train = [t for _, t in split["train"]]
    test = [t for _, t in split["test"]]
    tasks = sorted({task for task, _ in split["test"]}, key=_task_order)

    results: dict = {
        "dataset": "synthetic" if data is None else "vr_head_eye (Rubow et al. 2024)",
        "seed": seed,
        "quick": quick,
        "horizons_ms": list(HORIZONS_MS),
        "test_users": sorted(TEST_USERS) if data is not None else None,
        "n_train_tracks": len(train),
        "n_test_tracks": len(test),
        "n_train_samples": int(sum(len(t) for t in train)),
        "n_test_samples": int(sum(len(t) for t in test)),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "machine": platform.machine(),
        },
        "models": {},
    }
    models = build_models(seed, quick)
    for model in models:
        t0 = time.perf_counter()
        model.fit(train)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        overall = evaluate(model, test, HORIZONS_MS)
        eval_s = time.perf_counter() - t0
        per_task = {
            task: [
                asdict(r)
                for r in evaluate(model, [t for k, t in split["test"] if k == task], HORIZONS_MS)
            ]
            for task in tasks
        }
        results["models"][model.name] = {
            "params": _params(model),
            "fit_seconds": round(fit_s, 1),
            "eval_seconds": round(eval_s, 1),
            "overall": [asdict(r) for r in overall],
            "per_task": per_task,
        }
        print(
            f"{model.name}: " + ", ".join(f"{r.horizon_ms} ms {r.mean_mm:.2f} mm" for r in overall)
        )

    out.mkdir(parents=True, exist_ok=True)
    (out / "phase1_prediction.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "phase1_prediction.md").write_text(markdown_report(results))
    plot_errors(results, out / "phase1_error_by_horizon.png")
    plot_tasks(results, out / "phase1_error_by_task_40ms.png")
    plot_trace(models, split["test"], out / "phase1_example_trace_40ms.png")
    return results


def _task_order(task: str) -> int:
    return TASKS.index(task) if task in TASKS else len(TASKS)


def _params(model: object) -> dict:
    keys = (
        "accel_psd", "meas_var_mm2", "min_cutoff_hz", "beta", "d_cutoff_hz",
        "window_ms", "step_ms", "channels", "epochs", "lr", "max_train_samples",
    )  # fmt: skip
    params = {k: getattr(model, k) for k in keys if hasattr(model, k)}
    if hasattr(model, "history") and model.history:
        params["epochs_run"] = len(model.history)
    return params


def markdown_report(results: dict) -> str:
    """Render the results as Markdown tables."""
    lines = [
        "# Phase 1 results: eye-position prediction",
        "",
        f"Generated by `benchmarks/phase1_prediction.py` (seed {results['seed']}). "
        f"Dataset: {results['dataset']}. Test participants: {results['test_users']}. "
        f"{results['n_test_tracks']} test segments, {results['n_test_samples']:,} samples.",
        "",
        "Error is the Euclidean distance between the predicted and true cyclopean eye position, "
        "in millimetres. Lag is the time shift that best aligns the prediction with the truth "
        "(0 is ideal; no prediction lags by the full horizon). Jitter is the RMS second "
        "difference of the predicted positions, in mm per sample squared. The no-prediction row "
        "is the jitter of the raw measurements, which already include sensor noise; a predictor "
        "above it adds visible shimmer.",
        "",
        "| Horizon | Model | Mean (mm) | Median (mm) | P95 (mm) | Lag (ms) | Jitter |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for k, h in enumerate(results["horizons_ms"]):
        for name, m in results["models"].items():
            r = m["overall"][k]
            lines.append(
                f"| {h} ms | {name} | {r['mean_mm']:.2f} | {r['median_mm']:.2f} | "
                f"{r['p95_mm']:.2f} | {r['lag_ms']:.1f} | {r['jitter_mm']:.3f} |"
            )
    lines += ["", "## Mean error at 40 ms by task (mm)", ""]
    names = list(results["models"])
    tasks = list(next(iter(results["models"].values()))["per_task"])
    lines.append("| Task | " + " | ".join(names) + " |")
    lines.append("|---|" + "---:|" * len(names))
    k40 = results["horizons_ms"].index(40)
    for task in tasks:
        vals = [results["models"][n]["per_task"][task][k40]["mean_mm"] for n in names]
        lines.append(f"| {task} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    lines += ["", "## Tuned parameters", ""]
    for name, m in results["models"].items():
        lines.append(f"- **{name}**: `{json.dumps(m['params'])}` (fit {m['fit_seconds']} s)")
    return "\n".join(lines) + "\n"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors="#444444")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_errors(results: dict, path: Path) -> None:
    """Grouped bars: mean error per model at each horizon, with the P95 as a thin whisker."""
    names = list(results["models"])
    horizons = results["horizons_ms"]
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for j, name in enumerate(names):
        overall = results["models"][name]["overall"]
        x = np.arange(len(horizons)) + (j - (len(names) - 1) / 2) * width
        means = [r["mean_mm"] for r in overall]
        p95 = [r["p95_mm"] for r in overall]
        ax.bar(x, means, width * 0.92, color=COLORS.get(name), label=name)
        ax.vlines(x, means, p95, color="#555555", linewidth=1)
        for xi, m in zip(x, means, strict=True):
            ax.text(xi, m / 2, f"{m:.1f}", ha="center", va="center", fontsize=7, color="white")
    ax.set_xticks(np.arange(len(horizons)), [f"{h} ms ahead" for h in horizons])
    ax.set_ylabel("eye-position error (mm)")
    ax.set_title("Mean error (bar) and 95th percentile (line), held-out participants", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_tasks(results: dict, path: Path) -> None:
    """Mean error at 40 ms for each model, split by task."""
    names = list(results["models"])
    tasks = list(next(iter(results["models"].values()))["per_task"])
    k40 = results["horizons_ms"].index(40)
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for j, name in enumerate(names):
        vals = [results["models"][name]["per_task"][t][k40]["mean_mm"] for t in tasks]
        x = np.arange(len(tasks)) + (j - (len(names) - 1) / 2) * width
        ax.bar(x, vals, width * 0.92, color=COLORS.get(name), label=name)
    ax.set_xticks(np.arange(len(tasks)), [_split_camel(t) for t in tasks], fontsize=8)
    ax.set_ylabel("mean eye-position error at 40 ms (mm)")
    ax.set_title("Search tasks (fast head turns) are much harder than pursuit", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _split_camel(s: str) -> str:
    words, cur = [], ""
    for ch in s:
        if ch.isupper() and cur:
            words.append(cur)
            cur = ch
        else:
            cur += ch
    words.append(cur)
    return "\n".join([" ".join(words[:2]), " ".join(words[2:])]).strip()


def plot_trace(models: list, test: list[tuple[str, np.ndarray]], path: Path) -> None:
    """Two seconds of horizontal eye position: truth vs each model's 40 ms prediction."""
    preferred = [t for task, t in test if task == "RapidVisualSearch"] or [t for _, t in test]
    track = max(preferred[:5], key=len)
    t = track[:, 0]
    # The 2 s window with the most horizontal motion, so the differences are visible.
    starts = np.arange(len(t))[t <= t[-1] - 2000]
    starts = starts[t[starts] >= t[0] + 300]
    if len(starts) == 0:
        starts = np.array([0])
    spans = [np.ptp(track[(t >= t[s]) & (t < t[s] + 2000), 1]) for s in starts[::25]]
    s0 = starts[::25][int(np.argmax(spans))]
    win = (t >= t[s0]) & (t < t[s0] + 2000)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    t_win = (t[win] - t[s0] + 40) / 1000
    truth = truth_at(track, t[win] + 40)
    ax.plot(t_win, truth[:, 0], color="#191919", linewidth=2.2, label="true position")
    for model in models:
        pred = predict_track(model, track, [40])[win, 0]
        ax.plot(t_win, pred[:, 0], color=COLORS.get(model.name), linewidth=1.3, label=model.name)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("horizontal eye position (mm)")
    ax.set_title("Predicting 40 ms ahead on a held-out test track", loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="folder holding the VR dataset's CSV files")
    source.add_argument("--synthetic", action="store_true", help="smoke run on synthetic tracks")
    parser.add_argument("--out", type=Path, default=Path("docs/results"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="tiny training budget")
    args = parser.parse_args()
    run(None if args.synthetic else args.data, args.out, args.seed, args.quick)


if __name__ == "__main__":
    main()
