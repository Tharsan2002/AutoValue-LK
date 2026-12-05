"""Report local single-request timing and memory with fitted artifacts."""
import json
import statistics
import time
from pathlib import Path

import psutil

from ml.predict import Predictor
from ml.preprocessing import FEATURES


def main():
    directory = Path("artifacts")
    started = time.perf_counter()
    predictor = Predictor(directory)
    startup = time.perf_counter() - started
    specs = predictor.support.iloc[0][FEATURES].to_dict()
    times = {}
    for explain in (False, True):
        predictor.predict(specs, explain)
        measurements = []
        for _ in range(30):
            started = time.perf_counter()
            predictor.predict(specs, explain)
            measurements.append(1000 * (time.perf_counter() - started))
        times["with_shap_ms" if explain else "prediction_ms"] = {
            "median": statistics.median(measurements),
            "p95": statistics.quantiles(measurements, n=20, method="inclusive")[-1],
        }
    report = dict(startup_seconds=startup, rss_mib=psutil.Process().memory_info().rss / 2**20,
                  artifact_mib=sum(path.stat().st_size for path in directory.iterdir() if path.is_file()) / 2**20,
                  runs_per_configuration=30, **times)
    (Path("results") / "local_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
