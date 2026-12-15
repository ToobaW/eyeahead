import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")


def _load():
    path = Path(__file__).parents[1] / "benchmarks" / "phase1_prediction.py"
    spec = importlib.util.spec_from_file_location("phase1_prediction", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase1_benchmark_smoke(tmp_path: Path) -> None:
    bench = _load()
    results = bench.run(None, tmp_path, seed=0, quick=True)
    assert set(results["models"]) == {
        "last value (no prediction)",
        "constant-velocity Kalman",
        "One Euro",
        "temporal CNN",
    }
    saved = json.loads((tmp_path / "phase1_prediction.json").read_text())
    assert saved["horizons_ms"] == [20, 40, 60]
    for name in (
        "phase1_prediction.md",
        "phase1_error_by_horizon.png",
        "phase1_error_by_task_40ms.png",
        "phase1_example_trace_40ms.png",
    ):
        assert (tmp_path / name).stat().st_size > 0
