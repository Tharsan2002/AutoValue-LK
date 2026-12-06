"""Validate and unpack the trusted bundle used by the Docker release build."""

import argparse
import hashlib
import hmac
import json
import shutil
from pathlib import Path
from zipfile import ZipFile


MAX_BYTES = 100 * 1024 * 1024
COMMON_FILES = frozenset({
    "experiment.json", "support.csv", "holdout.csv", "global_shap.json",
    "quantile_0.1.cbm", "quantile_0.9.cbm", "sri_lanka_vehicle_prices_cleaned.csv",
})


def required_files(metadata):
    point = "point.cbm" if metadata["selected"] == "catboost" else "point.joblib"
    return COMMON_FILES | {point}


def unpack(bundle: Path, digest: str, destination: Path):
    with bundle.open("rb") as source:
        if bundle.stat().st_size > MAX_BYTES:
            raise ValueError("Artifact bundle exceeds the size limit")
        actual = hashlib.file_digest(source, "sha256").hexdigest()
        if not hmac.compare_digest(actual, digest.strip().lower()):
            raise ValueError("Artifact bundle SHA-256 does not match")
        source.seek(0)
        with ZipFile(source) as archive:
            entries = archive.infolist()
            names = {entry.filename for entry in entries}
            if (len(names) != len(entries) or "experiment.json" not in names
                    or any(entry.file_size == 0 for entry in entries)
                    or sum(entry.file_size for entry in entries) > MAX_BYTES):
                raise ValueError("Artifact bundle has invalid entries or exceeds the unpacked size limit")
            expected = required_files(json.loads(archive.read("experiment.json")))
            if names != expected:
                raise ValueError(f"Unexpected bundle contents. Missing: {sorted(expected - names)}. "
                                 f"Extra: {sorted(names - expected)}.")
            destination.mkdir()
            try:
                for name in sorted(expected):
                    with archive.open(name) as member, (destination / name).open("wb") as target:
                        shutil.copyfileobj(member, target)
            except Exception:
                shutil.rmtree(destination)
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    unpack(arguments.bundle, arguments.sha256, arguments.destination)
