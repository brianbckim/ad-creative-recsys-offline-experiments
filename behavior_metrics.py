from __future__ import annotations

import numpy as np
import pandas as pd


def _counts_by_variant(event_log: pd.DataFrame, variant_col: str = "variant") -> pd.DataFrame:
    if variant_col not in event_log.columns:
        raise ValueError(f"event_log missing '{variant_col}' column")

    if "event_type" not in event_log.columns:
        raise ValueError("event_log missing 'event_type' column")

    counts = (
        event_log.groupby([variant_col, "event_type"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    if "impression" not in counts.columns:
        counts["impression"] = 0
    if "response" not in counts.columns:
        counts["response"] = 0

    counts = counts.rename(columns={"impression": "impressions", "response": "responses"})
    return counts[[variant_col, "impressions", "responses"]]


def compute_response_rate(event_log: pd.DataFrame, variant_col: str = "variant") -> pd.DataFrame:
    counts = _counts_by_variant(event_log, variant_col=variant_col)
    counts["response_rate"] = np.where(
        counts["impressions"] > 0,
        counts["responses"] / counts["impressions"],
        np.nan,
    )
    return counts[[variant_col, "impressions", "responses", "response_rate"]]


def compute_user_response_rate(
    event_log: pd.DataFrame,
    user_col: str = "user_id",
    variant_col: str = "variant",
) -> pd.DataFrame:
    if "event_type" not in event_log.columns:
        raise ValueError("event_log missing 'event_type' column")
    for c in [user_col, variant_col]:
        if c not in event_log.columns:
            raise ValueError(f"event_log missing '{c}' column")

    exposed = event_log[event_log["event_type"] == "impression"][ [variant_col, user_col] ].drop_duplicates()
    responded = event_log[event_log["event_type"] == "response"][ [variant_col, user_col] ].drop_duplicates()

    users_exposed = exposed.groupby(variant_col).size().rename("users_exposed")
    users_responded = responded.groupby(variant_col).size().rename("users_responded")

    out = pd.concat([users_exposed, users_responded], axis=1).fillna(0).reset_index()
    out["users_exposed"] = out["users_exposed"].astype(int)
    out["users_responded"] = out["users_responded"].astype(int)

    out["user_response_rate"] = np.where(
        out["users_exposed"] > 0,
        out["users_responded"] / out["users_exposed"],
        np.nan,
    )
    return out[[variant_col, "users_exposed", "users_responded", "user_response_rate"]]


def compute_avg_response_rank(
    event_log: pd.DataFrame,
    rank_col: str = "rank",
    variant_col: str = "variant",
) -> pd.DataFrame:
    if "event_type" not in event_log.columns:
        raise ValueError("event_log missing 'event_type' column")
    for c in [rank_col, variant_col]:
        if c not in event_log.columns:
            raise ValueError(f"event_log missing '{c}' column")

    responses = event_log[event_log["event_type"] == "response"].copy()
    if len(responses) == 0:
        return pd.DataFrame({variant_col: sorted(event_log[variant_col].dropna().unique()), "avg_response_rank": np.nan})

    out = responses.groupby(variant_col)[rank_col].mean().reset_index().rename(columns={rank_col: "avg_response_rank"})
    return out[[variant_col, "avg_response_rank"]]


def summarize_experiment(event_log: pd.DataFrame) -> pd.DataFrame:
    rate = compute_response_rate(event_log)
    sel = compute_user_response_rate(event_log)
    acr = compute_avg_response_rank(event_log)

    summary = rate.merge(sel, on="variant", how="outer").merge(acr, on="variant", how="outer")
    if "variant" in summary.columns:
        summary = summary.sort_values("variant", kind="mergesort")

    ren = {
        "responses": "simulated_responses",
        "response_rate": "simulated_response_rate",
        "users_responded": "users_with_simulated_response",
        "user_response_rate": "simulated_user_response_rate",
        "avg_response_rank": "avg_simulated_response_rank",
    }
    summary = summary.rename(columns={k: v for k, v in ren.items() if k in summary.columns})

    cols = [
        "variant",
        "impressions",
        "simulated_responses",
        "simulated_response_rate",
        "users_exposed",
        "users_with_simulated_response",
        "simulated_user_response_rate",
        "avg_simulated_response_rank",
    ]
    summary = summary[[c for c in cols if c in summary.columns]].reset_index(drop=True)
    return summary


def add_pct_diff_vs_baseline(
    summary_df: pd.DataFrame,
    baseline_variant: str = "A",
    metrics: tuple[str, ...] = (
        "simulated_response_rate",
        "simulated_user_response_rate",
        "avg_simulated_response_rank",
    ),
) -> pd.DataFrame:
    if "variant" not in summary_df.columns:
        return summary_df

    out = summary_df.copy()
    base = out[out["variant"] == baseline_variant]
    if len(base) != 1:
        for m in metrics:
            out[f"{m}_pct_diff_vs_{baseline_variant}"] = np.nan
        return out

    base_row = base.iloc[0]

    for m in metrics:
        col = f"{m}_pct_diff_vs_{baseline_variant}"
        b = base_row.get(m, np.nan)
        if not np.isfinite(b) or b == 0:
            out[col] = np.nan
        else:
            out[col] = (out[m] - b) / abs(b)

    return out
