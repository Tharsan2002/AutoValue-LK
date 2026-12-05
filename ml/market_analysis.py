def summarize(frame):
    def group(fields):
        return (frame.groupby(fields, dropna=True).price.agg(n="size", median="median")
                .reset_index().sort_values("n", ascending=False).to_dict("records"))

    import numpy as np
    n = len(frame)
    counts, edges = np.histogram(frame.price, bins=20)
    mileage = frame.assign(mileage_band=(frame.mileage // 50000 * 50000).astype(int))
    return dict(total=n, brands=frame.brand.nunique(), models=len(frame[["brand", "model"]].drop_duplicates()),
                median=float(frame.price.median()) if n else None, minimum=float(frame.price.min()) if n else None,
                maximum=float(frame.price.max()) if n else None, by_brand=group("brand"),
                by_model=group(["brand", "model"]), by_year=group("manufacturing_year"),
                by_mileage=mileage.groupby("mileage_band").price.agg(n="size", median="median").reset_index().to_dict("records"),
                by_fuel=group("fuel_type"), by_transmission=group("transmission"), by_condition=group("condition"),
                histogram=[dict(lower=a, upper=b, n=int(c)) for a,b,c in zip(edges[:-1], edges[1:], counts)] if n else [])
