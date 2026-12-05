import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset"
COLUMNS = {
    "Brand": "brand", "Model": "model", "YOM": "manufacturing_year",
    "Engine (cc)": "engine_capacity", "Gear": "transmission", "Fuel Type": "fuel_type",
    "Millage(KM)": "mileage", "Town": "town", "Date": "listing_date",
    "Leasing": "leasing", "Condition": "condition", "AIR CONDITION": "air_condition",
    "POWER STEERING": "power_steering", "POWER MIRROR": "power_mirror",
    "POWER WINDOW": "power_window", "Price": "price",
}
CAT = ["brand", "model", "fuel_type", "transmission"]
NUM = ["manufacturing_year", "mileage", "engine_capacity"]
FEATURES = CAT + NUM
CLEANED = Path("data/processed/sri_lanka_vehicle_prices_cleaned.csv")


def normalize(value):
    return " ".join(str(value).split()).upper()


def clean(path, price_multiplier=None):
    if price_multiplier is not None and (not np.isfinite(price_multiplier) or price_multiplier <= 0):
        raise ValueError("Verified price multiplier must be finite and positive")
    raw = pd.read_csv(path)
    data = raw[list(COLUMNS)].rename(columns=COLUMNS)
    for name in set(data) - set(NUM) - {"listing_date", "price"}:
        data[name] = data[name].astype("string").map(normalize, na_action="ignore").replace("", pd.NA)
    for name in NUM + ["price"]:
        values = data[name].astype("string").str.replace(r"(?i)^(LKR|RS\.?|රු)\s*", "", regex=True)
        data[name] = pd.to_numeric(values.str.replace(",", "", regex=False), errors="coerce").astype(float)
    data["listing_date"] = pd.to_datetime(data["listing_date"], format="%Y-%m-%d", errors="coerce")
    complete = data.dropna(subset=FEATURES + ["price", "listing_date"])
    finite = np.isfinite(complete[NUM + ["price"]]).all(axis=1)
    valid = complete.loc[
        finite & complete.price.gt(0) & complete.mileage.ge(0)
        & complete.engine_capacity.ge(0) & complete.manufacturing_year.mod(1).eq(0)
        & complete.manufacturing_year.ge(1886)
        & complete.manufacturing_year.le(complete.listing_date.dt.year)
    ]
    cleaned = valid.drop_duplicates().sort_values("listing_date", kind="stable").reset_index(drop=True)
    cleaned["manufacturing_year"] = cleaned.manufacturing_year.astype(int)
    cleaned["price"] *= price_multiplier if price_multiplier is not None else 1
    audit = {
        "source": SOURCE, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "original_records": len(raw), "original_columns": raw.columns.tolist(),
        "raw_types": raw.dtypes.astype(str).to_dict(),
        "raw_missing": raw.isna().sum().to_dict(),
        "removed_missing_or_unparseable": len(data) - len(complete),
        "removed_invalid": len(complete) - len(valid),
        "removed_duplicates": len(valid) - len(cleaned),
        "cleaned_records": len(cleaned), "feature_count": len(FEATURES),
        "period": [cleaned.listing_date.min().date().isoformat(), cleaned.listing_date.max().date().isoformat()],
        "price_multiplier": price_multiplier,
        "unit": "LKR" if price_multiplier is not None else "source_price_units",
        "redistribution": "unverified",
    }
    return cleaned, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("car_price_dataset.csv"))
    parser.add_argument("--price-multiplier", type=float, help="Supply only after verifying source price scale")
    args = parser.parse_args()
    frame, audit = clean(args.input, args.price_multiplier)
    CLEANED.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CLEANED, index=False)
    CLEANED.with_name("audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
