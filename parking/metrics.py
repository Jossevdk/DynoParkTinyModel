"""
Metrics: compute weekly aggregates, citywide totals, and summary KPIs.
"""

import pandas as pd
import numpy as np


def hourly_to_dataframe(records: list) -> pd.DataFrame:
    """Convert simulation records to a DataFrame."""
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def add_week_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add ISO week number column."""
    df = df.copy()
    df["week"] = df["timestamp"].dt.isocalendar().week.astype(int)
    return df


def add_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add date string column for daily aggregation."""
    df = df.copy()
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    return df


def compute_weekly_facility(df: pd.DataFrame) -> pd.DataFrame:
    """Compute weekly aggregates per facility."""
    df = add_week_column(df)
    weekly = df.groupby(["week", "facility"]).agg(
        avg_occupancy=("occupancy", "mean"),
        avg_occupancy_rate=("occupancy_rate", "mean"),
        max_occupancy=("occupancy", "max"),
        peak_occupancy_rate=("occupancy_rate", "max"),
        total_entries=("entries", "sum"),
        total_turnaways=("turnaways", "sum"),
        total_revenue=("revenue_this_hour", "sum"),
        capacity=("capacity", "first"),
    ).reset_index()
    
    # Calculate price metrics (excluding hours with 0 entries to avoid true min=0)
    df_entries = df[df["entries"] > 0]
    prices = df_entries.groupby(["week", "facility"]).agg(
        min_price=("nominal_price", "min"),
        max_price=("nominal_price", "max"),
        avg_price=("nominal_price", "mean"),
    ).reset_index()
    
    weekly = weekly.merge(prices, on=["week", "facility"], how="left").fillna(0)
    return weekly


def compute_daily_facility(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily aggregates per facility."""
    df = add_date_column(df)
    daily = df.groupby(["date", "facility"]).agg(
        avg_occupancy=("occupancy", "mean"),
        avg_occupancy_rate=("occupancy_rate", "mean"),
        max_occupancy=("occupancy", "max"),
        peak_occupancy_rate=("occupancy_rate", "max"),
        total_entries=("entries", "sum"),
        total_turnaways=("turnaways", "sum"),
        total_revenue=("revenue_this_hour", "sum"),
        capacity=("capacity", "first"),
    ).reset_index()
    
    df_entries = df[df["entries"] > 0]
    prices = df_entries.groupby(["date", "facility"]).agg(
        min_price=("avg_price_per_hour_for_entries", "min"),
        max_price=("avg_price_per_hour_for_entries", "max"),
        avg_price=("avg_price_per_hour_for_entries", "mean"),
    ).reset_index()
    
    daily = daily.merge(prices, on=["date", "facility"], how="left").fillna(0)
    return daily


def compute_weekly_citywide(df: pd.DataFrame) -> pd.DataFrame:
    """Compute weekly citywide totals."""
    df = add_week_column(df)
    city = df.groupby(["week", "hour"]).agg(
        total_occupancy=("occupancy", "sum"),
        total_capacity=("capacity", "sum"),
        total_entries=("entries", "sum"),
        total_turnaways=("turnaways", "sum"),
        total_revenue=("revenue_this_hour", "sum"),
    ).reset_index()
    
    city["city_occupancy_rate"] = city["total_occupancy"] / city["total_capacity"]
    
    weekly_city = city.groupby("week").agg(
        avg_occupancy=("total_occupancy", "mean"),
        avg_occupancy_rate=("city_occupancy_rate", "mean"),
        max_occupancy=("total_occupancy", "max"),
        total_entries=("total_entries", "sum"),
        total_turnaways=("total_turnaways", "sum"),
        total_revenue=("total_revenue", "sum"),
    ).reset_index()
    return weekly_city


def compute_daily_citywide(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily citywide totals."""
    df = add_date_column(df)
    city = df.groupby(["date", "hour"]).agg(
        total_occupancy=("occupancy", "sum"),
        total_capacity=("capacity", "sum"),
        total_entries=("entries", "sum"),
        total_turnaways=("turnaways", "sum"),
        total_revenue=("revenue_this_hour", "sum"),
    ).reset_index()
    
    city["city_occupancy_rate"] = city["total_occupancy"] / city["total_capacity"]
    
    daily_city = city.groupby("date").agg(
        avg_occupancy=("total_occupancy", "mean"),
        avg_occupancy_rate=("city_occupancy_rate", "mean"),
        max_occupancy=("total_occupancy", "max"),
        total_entries=("total_entries", "sum"),
        total_turnaways=("total_turnaways", "sum"),
        total_revenue=("total_revenue", "sum"),
    ).reset_index()
    return daily_city


def compute_summary_kpis(baseline_df: pd.DataFrame, optimized_df: pd.DataFrame, scenario: str) -> dict:
    """Compute summary KPIs comparing baseline vs optimized."""
    facilities = baseline_df["facility"].unique().tolist()
    
    base_rev = baseline_df["revenue_this_hour"].sum()
    opt_rev = optimized_df["revenue_this_hour"].sum()
    
    base_turnaways = baseline_df[baseline_df["facility"] == "Centre"]["turnaways"].sum()
    opt_turnaways = optimized_df[optimized_df["facility"] == "Centre"]["turnaways"].sum()
    
    facility_kpis = {}
    for fac in facilities:
        bfac = baseline_df[baseline_df["facility"] == fac]
        ofac = optimized_df[optimized_df["facility"] == fac]
        facility_kpis[fac] = {
            "baseline_revenue": round(bfac["revenue_this_hour"].sum(), 2),
            "optimized_revenue": round(ofac["revenue_this_hour"].sum(), 2),
            "baseline_avg_occupancy_rate": round(bfac["occupancy_rate"].mean(), 4),
            "optimized_avg_occupancy_rate": round(ofac["occupancy_rate"].mean(), 4),
            "baseline_peak_occupancy_rate": round(bfac["occupancy_rate"].max(), 4),
            "optimized_peak_occupancy_rate": round(ofac["occupancy_rate"].max(), 4),
        }
    
    return {
        "scenario": scenario,
        "total_baseline_revenue": round(base_rev, 2),
        "total_optimized_revenue": round(opt_rev, 2),
        "revenue_vs_baseline_pct": round(opt_rev / base_rev * 100, 2) if base_rev > 0 else 0,
        "total_baseline_turnaways": int(base_turnaways),
        "total_optimized_turnaways": int(opt_turnaways),
        "facility_kpis": facility_kpis,
    }
