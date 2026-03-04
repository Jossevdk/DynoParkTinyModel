"""
Demand model: generates hourly arrival counts and parking durations for one year.

Approach:
- 24-hour weekly pattern (weekday vs weekend) defines base lambda per hour.
- Event multiplier boosts lambda during event windows.
- Gaussian noise (multiplicative) adds stochasticity.
- Arrivals are Poisson-drawn from the final lambda.
- Durations are sampled from a categorical distribution.
- Demand regime (low / high / peak) is determined by lambda quantiles.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def build_hourly_lambdas(config: dict) -> np.ndarray:
    """Return array of shape (8760,) with base arrival rates per hour for one year."""
    year = config["year"]
    n_hours = config["hours_per_year"]
    demand_cfg = config["demand"]

    weekday_pattern = np.array(demand_cfg["base_lambda_weekday"], dtype=float)
    weekend_pattern = np.array(demand_cfg["base_lambda_weekend"], dtype=float)

    start = datetime(year, 1, 1)
    lambdas = np.zeros(n_hours, dtype=float)

    for h in range(n_hours):
        dt = start + timedelta(hours=h)
        hour_of_day = dt.hour
        day_of_week = dt.weekday()  # 0=Monday ... 6=Sunday
        if day_of_week < 5:
            lambdas[h] = weekday_pattern[hour_of_day]
        else:
            lambdas[h] = weekend_pattern[hour_of_day]

    return lambdas


def apply_event_multiplier(lambdas: np.ndarray, config: dict) -> tuple:
    """Apply event multiplier to lambda array. Returns (modified_lambdas, is_event_hour_mask)."""
    year = config["year"]
    start = datetime(year, 1, 1)
    events = config["events"]
    event_mult = config["demand"]["event_multiplier"]

    is_event = np.zeros(len(lambdas), dtype=bool)

    for ev in events:
        ev_start = datetime.strptime(ev["start"], "%Y-%m-%d")
        ev_end = ev_start + timedelta(days=ev["days"])
        for h in range(len(lambdas)):
            dt = start + timedelta(hours=h)
            if ev_start <= dt < ev_end:
                is_event[h] = True

    modified = lambdas.copy()
    modified[is_event] *= event_mult

    return modified, is_event


def add_noise(lambdas: np.ndarray, config: dict, rng: np.random.Generator) -> np.ndarray:
    """Apply multiplicative Gaussian noise to lambdas."""
    noise_std = config["demand"]["noise_std"]
    noise = 1.0 + rng.normal(0, noise_std, size=len(lambdas))
    noise = np.clip(noise, 0.5, 1.5)  # prevent extreme values
    return lambdas * noise


def generate_arrivals(lambdas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw Poisson arrivals for each hour."""
    return rng.poisson(lam=np.maximum(lambdas, 0))


def sample_durations(n_cars: int, config: dict, rng: np.random.Generator) -> np.ndarray:
    """Sample parking durations for n_cars from categorical distribution."""
    demand_cfg = config["demand"]
    values = np.array(demand_cfg["duration_values"], dtype=int)
    probs = np.array(demand_cfg["duration_probabilities"], dtype=float)
    probs = probs / probs.sum()  # normalize
    return rng.choice(values, size=n_cars, p=probs)


def classify_demand_regimes(lambdas: np.ndarray, config: dict) -> np.ndarray:
    """Classify each hour into demand regime: 'low', 'high', or 'peak'."""
    q = config["demand"]["regime_quantiles"]
    low_thresh = np.quantile(lambdas, q["low_upper"])
    high_thresh = np.quantile(lambdas, q["high_upper"])

    regimes = np.full(len(lambdas), "low", dtype=object)
    regimes[lambdas > low_thresh] = "high"
    regimes[lambdas > high_thresh] = "peak"

    return regimes


def generate_demand(config: dict, rng: np.random.Generator) -> dict:
    """
    Generate the full demand realization for one year.

    Returns dict with:
        - lambdas: final arrival rates (8760,)
        - arrivals: actual arrival counts (8760,)
        - is_event: boolean mask for event hours (8760,)
        - regimes: demand regime labels (8760,)
        - durations: dict mapping hour -> array of durations for each car arriving
    """
    base_lambdas = build_hourly_lambdas(config)
    event_lambdas, is_event = apply_event_multiplier(base_lambdas, config)
    noisy_lambdas = add_noise(event_lambdas, config, rng)
    arrivals = generate_arrivals(noisy_lambdas, rng)
    regimes = classify_demand_regimes(noisy_lambdas, config)

    # Pre-sample durations for each hour
    durations = {}
    for h in range(config["hours_per_year"]):
        n = int(arrivals[h])
        if n > 0:
            durations[h] = sample_durations(n, config, rng)
        else:
            durations[h] = np.array([], dtype=int)

    return {
        "lambdas": noisy_lambdas,
        "arrivals": arrivals,
        "is_event": is_event,
        "regimes": regimes,
        "durations": durations,
    }
