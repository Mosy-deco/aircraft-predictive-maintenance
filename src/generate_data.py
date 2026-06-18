"""
Generate synthetic CMAPSS-like turbofan engine degradation dataset.
Mimics NASA C-MAPSS structure: multi-unit, multi-sensor time series.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Sensor baselines and whether they increase (1) or decrease (-1) with degradation
SENSORS = {
    "fan_inlet_temp":            (288.1, +1),
    "lpc_outlet_temp":           (641.8, +1),
    "hpc_outlet_temp":           (1590.0, +1),
    "lpt_outlet_temp":           (1400.0, +1),
    "fan_inlet_pressure":        (14.62, -1),
    "bypass_duct_pressure":      (21.61, -1),
    "hpc_outlet_pressure":       (553.4, -1),
    "fan_speed":                 (2388.0, -1),
    "core_speed":                (9050.0, -1),
    "engine_pressure_ratio":     (1.3, -1),
    "hpc_outlet_static_p":       (47.47, -1),
    "fuel_flow_ratio":           (521.7, +1),
    "corrected_fan_speed":       (2388.0, -1),
    "corrected_core_speed":      (8140.0, -1),
    "bypass_ratio":              (8.4, -1),
    "bleed_enthalpy":            (0.03, +1),
    "demanded_fan_speed":        (392.0, +1),
    "demanded_corrected_fan_speed": (2388.0, -1),
    "hpc_outlet_pressure_2":     (38.8, -1),
    "hpc_outlet_temp_2":         (23.4, +1),
    "lpt_outlet_pressure":       (100.0, +1),
}

OPERATIONAL_SETTINGS = ["altitude", "throttle_resolver_angle", "mach_number"]


def _degradation_signal(cycle: np.ndarray, max_cycle: int) -> np.ndarray:
    """Smooth sigmoid degradation: minimal change early, accelerating at end."""
    t = cycle / max_cycle
    # sigmoid centred at 0.7 of life
    return 1 / (1 + np.exp(-12 * (t - 0.65)))


def generate_dataset(
    n_engines: int = 100,
    min_rul: int = 150,
    max_rul: int = 400,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_rows, test_rows, rul_rows = [], [], []

    for unit in range(1, n_engines + 1):
        max_cycle = int(rng.integers(min_rul, max_rul))
        cycles = np.arange(1, max_cycle + 1)
        deg = _degradation_signal(cycles, max_cycle)

        # Slight unit-to-unit variation in sensor sensitivity
        sensitivity = rng.uniform(0.8, 1.2, size=len(SENSORS))

        op_setting = rng.choice([0, 1, 2])
        altitude   = [25000, 10000, 0][op_setting] + rng.normal(0, 50)
        throttle   = [100.0, 42.0, 0.0][op_setting] + rng.normal(0, 0.3)
        mach       = [0.84, 0.25, 0.0][op_setting]  + rng.normal(0, 0.005)

        rows = []
        for i, cyc in enumerate(cycles):
            sensors = {}
            for j, (name, (base, direction)) in enumerate(SENSORS.items()):
                # degradation effect: up to 5% of baseline
                drift = direction * 0.05 * base * deg[i] * sensitivity[j]
                noise = rng.normal(0, 0.002 * base)
                sensors[name] = base + drift + noise

            rows.append({
                "unit": unit,
                "cycle": cyc,
                "altitude": altitude,
                "throttle_resolver_angle": throttle,
                "mach_number": mach,
                **sensors,
                "RUL": max_cycle - cyc,
            })

        train_rows.extend(rows)

        cutoff = int(max_cycle * rng.uniform(0.65, 0.85))
        test_rows.extend([r for r in rows if r["cycle"] <= cutoff])
        rul_rows.append({"unit": unit, "RUL": max_cycle - cutoff})

    return pd.DataFrame(train_rows), pd.DataFrame(test_rows), pd.DataFrame(rul_rows)


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)

    train, test, rul = generate_dataset(n_engines=100)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    rul.to_csv(out / "rul_true.csv", index=False)

    print(f"Train: {train.shape} | engines: {train['unit'].nunique()}")
    print(f"Test:  {test.shape}")
    print(f"RUL range: {rul['RUL'].min():.0f} – {rul['RUL'].max():.0f} cycles")
    print(f"Saved to {out}")
