"""Compare independent annotations to the closest telemetry row per reference."""
from pathlib import Path

import numpy as np
import pandas as pd

CONTINUOUS = {"hr_bpm", "rmssd_ms", "blink_rate_per_min", "pitch_hz", "perclos",
              "arousal_score", "valence_tendency", "vocal_tension_score"}
CATEGORIES = {"state_label", "is_self_speech", "yawn_active", "face_detected"}


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df["timestamp_s"] = pd.to_numeric(df["timestamp_s"]).astype(float)
    t = df.timestamp_s
    if df.empty or not np.isfinite(t).all() or (t < 0).any() or not t.is_monotonic_increasing or t.duplicated().any():
        raise ValueError("Use strictly increasing, finite timestamps in seconds")
    return df


def validate(telemetry, reference):
    if Path(telemetry).samefile(reference):
        raise ValueError("Provide independent reference annotations")
    observed, ref = load(telemetry), load(reference)
    keys = (CONTINUOUS | CATEGORIES | {k for k in observed if k.startswith("AU") and k.endswith(("_raw", "_z"))}) & set(ref) & set(observed)
    if not keys:
        raise ValueError("No shared measurement columns")
    observed["sample_index"] = np.arange(len(observed))
    pairs = pd.merge_asof(ref, observed, on="timestamp_s", tolerance=.25,
                          direction="nearest", suffixes=("_ref", ""))
    if pairs.sample_index.dropna().duplicated().any():
        raise ValueError("Reference is too dense for the telemetry sampling rate")
    result = {}
    groups = [("overall", pairs)]
    if "condition" in ref:
        groups.extend((f"condition={k}", v) for k, v in pairs.groupby("condition"))
    for name, rows in groups:
        metrics = {}
        for key in sorted(keys):
            x, y = rows[key], rows[key + "_ref"]
            if key in {"hr_bpm", "rmssd_ms"} and "rppg_stale" in rows:
                x = x.mask(rows.rppg_stale.str.lower() == "true")
            if key == "state_label" and "calibrated" in rows:
                x = x.where(rows.calibrated.str.lower() == "true")
            valid = x.notna() & y.notna()
            count = int(y.notna().sum())
            if not count:
                continue
            metrics[key] = m = dict(reference_count=count, matched=int(valid.sum()),
                                    coverage=float(valid.sum() / count))
            if not valid.any():
                continue
            if key in CATEGORIES:
                a, b = x[valid].str.strip().str.lower(), y[valid].str.strip().str.lower()
                m["agreement"] = float((a == b).mean())
                m["confusion_by_reference"] = pd.crosstab(b, a).to_dict(orient="index")
            else:
                error = pd.to_numeric(x[valid]) - pd.to_numeric(y[valid])
                if not np.isfinite(error).all():
                    raise ValueError(f"Nonfinite measurement in {key}")
                m.update(mae=float(error.abs().mean()), bias=float(error.mean()),
                         rmse=float(np.sqrt((error**2).mean())))
        result[name] = metrics
    return result
