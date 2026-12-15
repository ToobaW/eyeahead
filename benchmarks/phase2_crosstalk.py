"""Phase 2 benchmark: how often would a viewer see crosstalk, with and without prediction?

Fits the Phase 1 predictors exactly as the Phase 1 benchmark does (same split, same seed), turns
each prediction error on the held-out participants into per-frame crosstalk with the
viewing-zone model, and reports the share of frames that are visibly ghosted.

The display parameters are not a specific product's: the report sweeps the lateral tolerance and
marks the default example display. See docs/decisions.md.

    python benchmarks/phase2_crosstalk.py --data data/vr_head_eye --out docs/results
    python benchmarks/phase2_crosstalk.py --synthetic --quick --out /tmp/phase2   # smoke run
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_prediction as phase1  # noqa: E402

from eyeahead.crosstalk import ViewingZoneDisplay, crosstalk_from_errors  # noqa: E402
from eyeahead.metrics import error_vectors  # noqa: E402

LATENCIES_MS = phase1.HORIZONS_MS
#: The example display used for the headline table. Illustrative, not a measured product.
EXAMPLE_DISPLAY = ViewingZoneDisplay(
    sweet_spot_halfwidth_mm=1.0,
    transition_mm=2.0,
    depth_tolerance_mm=100.0,
    floor=0.01,
    visible_threshold=0.05,
)
#: Sweet-spot half-widths swept for the tolerance curve.
SWEEP_MM = np.round(np.arange(0.0, 10.01, 0.25), 2)


def run(data: Path | None, out: Path, seed: int, quick: bool) -> dict:
    """Fit the predictors, simulate crosstalk, and write JSON, Markdown and plots."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    split = phase1.synthetic_dataset(seed) if data is None else phase1.load_dataset(data)
    train = [t for _, t in split["train"]]
    test = [t for _, t in split["test"]]
    frame_ms = float(np.median(np.concatenate([np.diff(t[:, 0]) for t in test])))

    results: dict = {
        "dataset": "synthetic" if data is None else "vr_head_eye (Rubow et al. 2024)",
        "seed": seed,
        "quick": quick,
        "latencies_ms": list(LATENCIES_MS),
        "example_display": asdict(EXAMPLE_DISPLAY),
        "example_lateral_tolerance_mm": EXAMPLE_DISPLAY.lateral_tolerance_mm(),
        "sweep_sweet_spot_halfwidth_mm": SWEEP_MM.tolist(),
        "median_frame_ms": frame_ms,
        "models": {},
    }
    for model in phase1.build_models(seed, quick):
        model.fit(train)
        errs = error_vectors(model, test, LATENCIES_MS)
        entry: dict = {"example": [], "sweep_visible_fraction": []}
        for k, latency in enumerate(LATENCIES_MS):
            # Error as the display sees it: where the eye is minus where the view was aimed.
            actual_minus_aimed = -errs[k]
            sim = crosstalk_from_errors(EXAMPLE_DISPLAY, actual_minus_aimed)
            ghosted = sim["crosstalk"] > EXAMPLE_DISPLAY.visible_threshold
            entry["example"].append(
                {
                    "latency_ms": latency,
                    "n_frames": int(len(ghosted)),
                    "visible_fraction": sim["visible_fraction"],
                    "mean_crosstalk": sim["mean_crosstalk"],
                    "p99_crosstalk": float(np.percentile(sim["crosstalk"], 99)),
                    "ghost_runs_per_minute": _runs_per_minute(ghosted, frame_ms),
                }
            )
            entry["sweep_visible_fraction"].append(
                [
                    crosstalk_from_errors(
                        replace(EXAMPLE_DISPLAY, sweet_spot_halfwidth_mm=float(s)),
                        actual_minus_aimed,
                    )["visible_fraction"]
                    for s in SWEEP_MM
                ]
            )
        results["models"][model.name] = entry
        print(
            f"{model.name}: "
            + ", ".join(
                f"{e['latency_ms']} ms {100 * e['visible_fraction']:.2f}%" for e in entry["example"]
            )
        )

    out.mkdir(parents=True, exist_ok=True)
    (out / "phase2_crosstalk.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "phase2_crosstalk.md").write_text(markdown_report(results))
    plot_tolerance(results, out / "phase2_visible_vs_tolerance_40ms.png")
    plot_zone_model(out / "phase2_viewing_zone_model.png")
    return results


def _runs_per_minute(ghosted: np.ndarray, frame_ms: float) -> float:
    """Number of separate ghosting episodes per minute, one frame per fresh tracker sample.

    Short isolated flickers and one long ghosted stretch can have the same visible fraction but
    look very different, so the episode count is reported too. Frames from different tracks are
    concatenated, which can merge at most one episode per track boundary.
    """
    if ghosted.size == 0:
        return 0.0
    starts = int(ghosted[0]) + int(np.sum(ghosted[1:] & ~ghosted[:-1]))
    minutes = ghosted.size * frame_ms / 60000
    return starts / minutes


def markdown_report(results: dict) -> str:
    """Render the results as Markdown."""
    d = results["example_display"]
    lines = [
        "# Phase 2 results: crosstalk on an eye-tracked 3D display",
        "",
        f"Generated by `benchmarks/phase2_crosstalk.py` (seed {results['seed']}). "
        f"Dataset: {results['dataset']}, Phase 1 split and predictors. "
        "The predictor's horizon is set equal to the system latency.",
        "",
        "Example display (illustrative, not a measured product): sweet spot "
        f"±{d['sweet_spot_halfwidth_mm']} mm, transition {d['transition_mm']} mm, depth "
        f"tolerance {d['depth_tolerance_mm']} mm, optical floor {100 * d['floor']:.0f}%, "
        f"visible above {100 * d['visible_threshold']:.0f}% crosstalk. That makes crosstalk "
        f"visible beyond about {results['example_lateral_tolerance_mm']:.2f} mm of lateral "
        "error.",
        "",
        "| Latency | Model | Visibly ghosted frames | Ghost episodes / min | Mean crosstalk "
        "| P99 crosstalk |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for k, latency in enumerate(results["latencies_ms"]):
        for name, m in results["models"].items():
            e = m["example"][k]
            lines.append(
                f"| {latency} ms | {name} | {100 * e['visible_fraction']:.2f}% | "
                f"{e['ghost_runs_per_minute']:.1f} | {100 * e['mean_crosstalk']:.2f}% | "
                f"{100 * e['p99_crosstalk']:.1f}% |"
            )
    lines += [
        "",
        "## Lateral tolerance needed for under 1% ghosted frames",
        "",
        "Smallest swept sweet-spot half-width (transition and threshold as above) at which "
        "fewer than 1% of frames are visibly ghosted.",
        "",
        "| Model | " + " | ".join(f"{h} ms" for h in results["latencies_ms"]) + " |",
        "|---|" + "---:|" * len(results["latencies_ms"]),
    ]
    sweep = np.array(results["sweep_sweet_spot_halfwidth_mm"])
    for name, m in results["models"].items():
        cells = []
        for k in range(len(results["latencies_ms"])):
            ok = np.flatnonzero(np.array(m["sweep_visible_fraction"][k]) < 0.01)
            cells.append(f"±{sweep[ok[0]]:.2f} mm" if len(ok) else f"> ±{sweep[-1]:.0f} mm")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_tolerance(results: dict, path: Path) -> None:
    """Share of ghosted frames at 40 ms latency as the display's sweet spot widens."""
    k = results["latencies_ms"].index(40)
    sweep = np.array(results["sweep_sweet_spot_halfwidth_mm"])
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for name, m in results["models"].items():
        y = 100 * np.array(m["sweep_visible_fraction"][k])
        ax.plot(sweep, y, color=phase1.COLORS.get(name), linewidth=2, label=name)
    ax.axvline(results["example_display"]["sweet_spot_halfwidth_mm"], color="#999999", lw=1, ls=":")
    ax.text(
        results["example_display"]["sweet_spot_halfwidth_mm"] + 0.05,
        ax.get_ylim()[1] * 0.92,
        "example display",
        fontsize=8,
        color="#666666",
    )
    ax.set_yscale("log")
    ax.set_xlabel("display sweet-spot half-width (mm)")
    ax.set_ylabel("visibly ghosted frames (%, log scale)")
    ax.set_title("40 ms system latency: how forgiving must the display be?", loc="left")
    ax.legend(frameon=False, fontsize=8)
    phase1._style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_zone_model(path: Path) -> None:
    """Diagram of the crosstalk profile the simulator uses, with its parameters labelled."""
    d = EXAMPLE_DISPLAY
    x = np.linspace(-8, 8, 801)
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    for dz, color, label in (
        (0.0, "#257de0", "depth error 0 mm"),
        (50.0, "#f47230", "depth error 50 mm"),
    ):
        ax.plot(x, 100 * d.crosstalk(x, np.full_like(x, dz)), color=color, lw=2, label=label)
    s, t = d.sweet_spot_halfwidth_mm, d.transition_mm
    ax.axhline(100 * d.visible_threshold, color="#ec4647", lw=1, ls="--")
    ax.text(-7.9, 100 * d.visible_threshold + 2, "visible threshold", fontsize=8, color="#ec4647")
    ax.axvspan(-s, s, color="#257de0", alpha=0.08)
    ax.text(0, 60, "sweet spot", ha="center", fontsize=8, color="#257de0")
    ax.annotate(
        "", xy=(s + t, 50), xytext=(s, 50), arrowprops={"arrowstyle": "<->", "color": "#444"}
    )
    ax.text(s + t / 2, 53, "transition", ha="center", fontsize=8, color="#444444")
    ax.set_xlabel("lateral error: actual eye minus where the view was aimed (mm)")
    ax.set_ylabel("crosstalk seen (%)")
    ax.set_title("Viewing-zone model used by the simulator (example display)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.45))
    phase1._style(ax)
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
