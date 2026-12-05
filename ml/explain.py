import numpy as np

from ml.preprocessing import CAT


def shap_values(model, name, frame):
    if name == "catboost":
        from catboost import Pool
        matrix = model.get_feature_importance(Pool(frame, cat_features=CAT), type="ShapValues", thread_count=2)
        return matrix[:, :-1], matrix[:, -1]
    encoder, estimator = model.steps[0][1], model.steps[-1][1]
    encoded = encoder.transform(frame)
    if name == "xgboost":
        from xgboost import DMatrix
        matrix = estimator.get_booster().predict(DMatrix(encoded, nthread=2), pred_contribs=True)
        attributed, baseline = matrix[:, :-1], matrix[:, -1]
    else:
        import shap
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        if name == "linear":
            background = shap.maskers.Independent(estimator.training_mean_[None, :])
            explainer = shap.LinearExplainer(estimator, background)
        else:
            explainer = shap.TreeExplainer(estimator)
        attributed = explainer.shap_values(encoded)
        baseline = np.full(len(frame), float(np.asarray(explainer.expected_value).item()))
    categorical_widths = encoder.named_transformers_["categories"]._n_features_outs
    widths = [*categorical_widths, *([1] * (len(frame.columns) - len(CAT)))]
    offsets = np.cumsum([0, *widths])
    values = np.column_stack([attributed[:, a:b].sum(axis=1) for a, b in zip(offsets[:-1], offsets[1:])])
    return values, baseline


def local_explanation(model, name, frame, price, unit):
    values, baseline = shap_values(model, name, frame)
    contributions = []
    for feature, value, effect in zip(frame.columns, frame.iloc[0].tolist(), values[0].tolist()):
        direction = "higher" if effect > 0 else "lower" if effect < 0 else "neutral"
        contributions.append(dict(feature=feature, display_name=feature.replace("_", " ").title(),
                                  value=value, contribution=effect, direction=direction,
                                  absolute_contribution=abs(effect)))
    return dict(baseline_value=float(baseline[0]), predicted_value=price, output_scale=unit,
                additive=bool(np.isclose(baseline[0] + values[0].sum(), price, rtol=1e-4, atol=1e-4)),
                contributions=sorted(contributions, key=lambda item: -item["absolute_contribution"]))
