def predict_emotion(features: dict) -> str:
    # A toy, rule-based baseline just for pipeline testing.
    # We'll replace this with a trained model in later steps.
    rmse = features.get("rmse", 0.0)
    centroid = features.get("centroid", 0.0)

    if rmse > 0.08 and centroid > 2000:
        return "angry"
    if centroid > 1800:
        return "happy"
    if centroid < 1200 and rmse < 0.04:
        return "sad"
    return "neutral"
