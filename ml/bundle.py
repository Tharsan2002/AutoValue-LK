"""Package local production artifacts for a trusted Render deployment."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ml.preprocessing import CLEANED


def main():
    directory = Path("artifacts")
    metadata = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    point = "point.cbm" if metadata["selected"] == "catboost" else "point.joblib"
    names = ["experiment.json", "support.csv", "holdout.csv", "global_shap.json", point,
             "quantile_0.1.cbm", "quantile_0.9.cbm"]
    files = [*(directory / name for name in names), CLEANED]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = directory / "autovalue-render.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, arcname=path.name)
    print(f"{output} ({output.stat().st_size:,} bytes)")
    print("SHA-256:", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
