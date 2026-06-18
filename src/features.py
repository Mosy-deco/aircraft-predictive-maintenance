"""
Feature engineering for turbofan degradation data.
"""

import pandas as pd
import numpy as np

SENSOR_COLS = [
    "fan_inlet_temp", "lpc_outlet_temp", "hpc_outlet_temp", "lpt_outlet_temp",
    "fan_inlet_pressure", "bypass_duct_pressure", "hpc_outlet_pressure",
    "fan_speed", "core_speed", "engine_pressure_ratio", "hpc_outlet_static_p",
    "fuel_flow_ratio", "corrected_fan_speed", "corrected_core_speed",
    "bypass_ratio", "bleed_enthalpy", "demanded_fan_speed",
    "demanded_corrected_fan_speed", "hpc_outlet_pressure_2",
    "hpc_outlet_temp_2", "lpt_outlet_pressure",
]

ROLLING_WINDOWS = [10, 30]


def add_baseline_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Delta from engine's first cycle — removes unit-to-unit baseline variation."""
    df = df.copy().sort_values(["unit", "cycle"])
    for col in SENSOR_COLS:
        baseline = df.groupby("unit")[col].transform("first")
        df[f"{col}_delta"] = df[col] - baseline
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling mean and std of delta columns."""
    df = df.copy()
    delta_cols = [f"{s}_delta" for s in SENSOR_COLS]
    for col in delta_cols:
        grouped = df.groupby("unit")[col]
        for w in ROLLING_WINDOWS:
            df[f"{col}_mean{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=1).mean()
            )
            df[f"{col}_std{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=1).std().fillna(0)
            )
    return df


def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Linear slope of last-30-cycle window for each delta sensor."""
    df = df.copy()
    W = 30

    def rolling_slope(series: pd.Series) -> pd.Series:
        result = np.zeros(len(series))
        arr = series.values
        for i in range(len(arr)):
            start = max(0, i - W + 1)
            chunk = arr[start : i + 1]
            if len(chunk) < 2:
                result[i] = 0.0
            else:
                x = np.arange(len(chunk), dtype=float)
                result[i] = np.polyfit(x, chunk, 1)[0]
        return pd.Series(result, index=series.index)

    for col in [f"{s}_delta" for s in SENSOR_COLS]:
        df[f"{col}_slope"] = df.groupby("unit")[col].transform(rolling_slope)

    return df


def clip_rul(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    df = df.copy()
    df["RUL"] = df["RUL"].clip(upper=max_rul)
    return df


def build_features(df: pd.DataFrame, clip: bool = True) -> pd.DataFrame:
    df = add_baseline_delta(df)
    df = add_rolling_features(df)
    df = add_trend_features(df)
    if clip and "RUL" in df.columns:
        df = clip_rul(df)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"unit", "RUL"}
    return [c for c in df.columns if c not in exclude]
