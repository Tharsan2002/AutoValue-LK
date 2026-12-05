"""Provision a trusted, checksum-pinned artifact ZIP and launch the API."""
import hashlib
import hmac
import io
import os
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import uvicorn

FILES = {
    "experiment.json", "support.csv", "holdout.csv", "global_shap.json",
    "point.cbm", "point.joblib", "quantile_0.1.cbm", "quantile_0.9.cbm",
    "sri_lanka_vehicle_prices_cleaned.csv",
}
MAX_BYTES = 100 * 1024 * 1024


def provision(url, digest):
    if not url.startswith("https://"):
        raise ValueError("The artifact bundle URL must use HTTPS")
    with urlopen(url, timeout=30) as response:
        content = response.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES or not hmac.compare_digest(hashlib.sha256(content).hexdigest(), digest.lower()):
        raise ValueError("Artifact bundle size or checksum validation failed")
    directory = Path("artifacts").resolve()
    directory.mkdir(exist_ok=True)
    with ZipFile(io.BytesIO(content)) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_BYTES:
            raise ValueError("Unpacked artifact bundle exceeds size limit")
        for filename in FILES.intersection(archive.namelist()):
            with archive.open(filename) as source, (directory / filename).open("wb") as target:
                shutil.copyfileobj(source, target)
    os.environ["AUTOVALUE_ARTIFACTS"] = str(directory)
    os.environ["AUTOVALUE_CLEANED"] = str(directory / "sri_lanka_vehicle_prices_cleaned.csv")


if __name__ == "__main__":
    if url := os.getenv("AUTOVALUE_BUNDLE_URL"):
        provision(url, os.environ["AUTOVALUE_BUNDLE_SHA256"])
    uvicorn.run("backend.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
