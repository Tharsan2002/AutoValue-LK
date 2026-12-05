import pandas as pd

from ml.preprocessing import FEATURES, normalize


def feature_frame(frame, engineered=False):
    values = frame[FEATURES].copy()
    if engineered:
        # A fixed year preserves parity when inference has no historical listing date.
        age = (2025 - values.manufacturing_year).clip(lower=1)
        values["mileage_per_year"] = values.mileage / age
    return values


def vehicle_frame(specifications, engineered=False):
    frame = pd.DataFrame([specifications])
    for key in ("brand", "model", "fuel_type", "transmission"):
        frame[key] = frame[key].map(normalize)
    return feature_frame(frame, engineered)


def purge_overlap(train, later):
    # Include town and the quoted price to reduce false merges from binned mileage.
    # This key is for partitioning only and is never used as a predictor.
    key = FEATURES + ["town", "price"]
    duplicate = pd.MultiIndex.from_frame(later[key]).isin(pd.MultiIndex.from_frame(train[key]))
    return later.loc[~duplicate]


def chronological_split(frame, test_fraction=0.2):
    cutoff = frame.listing_date.iloc[int(len(frame) * (1 - test_fraction))]
    train = frame.loc[frame.listing_date.lt(cutoff)]
    later = frame.loc[frame.listing_date.ge(cutoff)]
    test = purge_overlap(train, later)
    return train, test, cutoff, len(later) - len(test)
