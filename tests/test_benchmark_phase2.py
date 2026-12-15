import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")


def test_phase2_benchmark_smoke(tmp_path: Path) -> None:
    bench_dir = Path(__file__).parents[1] / "benchmarks"
    sys.path.insert(0, str(bench_dir))
    spec = importlib.util.spec_from_file_location(
        "phase2_crosstalk", bench_dir / "phase2_crosstalk.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = module.run(None, tmp_path, seed=0, quick=True)
    no_pred = results["models"]["last value (no prediction)"]["example"]
    assert len(no_pred) == 3 and 0 <= no_pred[0]["visible_fraction"] <= 1
    for name in (
        "phase2_crosstalk.md",
        "phase2_visible_vs_tolerance_40ms.png",
        "phase2_viewing_zone_model.png",
    ):
        assert (tmp_path / name).stat().st_size > 0
