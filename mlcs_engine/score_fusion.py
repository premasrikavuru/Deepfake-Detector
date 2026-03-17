def compute_mlcs(visual, audio, lip, emotion, metadata):
    mlcs = (
        0.30 * visual +
        0.20 * audio +
        0.20 * lip +
        0.15 * emotion +
        0.15 * metadata
    )
    return round(mlcs, 2)
