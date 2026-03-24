from __future__ import annotations

import numpy as np
import pandas as pd


def _ensure_rank(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    score_col: str,
    rank_col: str,
) -> pd.DataFrame:
    if rank_col in df.columns:
        return df

    if score_col not in df.columns:
        raise ValueError(f"Missing '{rank_col}' and cannot infer because '{score_col}' is missing.")

    out = df.copy()

    sort_cols = [user_col, score_col]
    ascending = [True, False]
    if item_col in out.columns:
        sort_cols.append(item_col)
        ascending.append(True)

    out = out.sort_values(sort_cols, ascending=ascending, kind="mergesort")
    out[rank_col] = out.groupby(user_col, sort=False).cumcount() + 1
    return out


def simulate_exposure(
    ranked_df: pd.DataFrame,
    user_col: str = "user_id",
    item_col: str = "item_id",
    score_col: str = "score",
    rank_col: str = "rank",
    top_k: int = 10,
    variant_name: str = "A",
) -> pd.DataFrame:
    if user_col not in ranked_df.columns:
        raise ValueError(
            f"simulate_exposure requires '{user_col}' column. "
            "If your ranking is global (no per-user rows), assign a synthetic user_id first."
        )
    if item_col not in ranked_df.columns:
        raise ValueError(f"simulate_exposure requires '{item_col}' column.")

    df = ranked_df.copy()
    if score_col not in df.columns:
        df[score_col] = np.nan

    df = _ensure_rank(df, user_col=user_col, item_col=item_col, score_col=score_col, rank_col=rank_col)
    df = df[df[rank_col].between(1, int(top_k), inclusive="both")]

    out_cols = [c for c in [user_col, item_col, score_col, rank_col] if c in df.columns]
    exposure = df[out_cols].copy()

    exposure["event_type"] = "impression"
    exposure["variant"] = variant_name
    exposure["exposed"] = True
    exposure = exposure.sort_values([user_col, rank_col], kind="mergesort").reset_index(drop=True)
    return exposure


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - np.max(x)
    ex = np.exp(x)
    s = ex.sum()
    if not np.isfinite(s) or s <= 0:
        return np.ones_like(x, dtype=np.float64) / len(x)
    return ex / s


def _position_weights(ranks: np.ndarray) -> np.ndarray:
    ranks = ranks.astype(np.float64)
    return 1.0 / np.clip(ranks, 1.0, None)


def _infer_any_response_probability(scores: np.ndarray) -> float:
    smax = float(np.nanmax(scores)) if len(scores) else float("nan")
    if not np.isfinite(smax):
        return 0.05

    smin = float(np.nanmin(scores))
    if np.isfinite(smin) and smin >= 0.0 and smax <= 1.0:
        p = 0.02 + 0.48 * smax
        return float(np.clip(p, 0.02, 0.80))
    p = 1.0 / (1.0 + np.exp(-smax))
    return float(np.clip(p, 0.02, 0.98))


def simulate_responses(
    exposure_df: pd.DataFrame,
    score_col: str = "score",
    user_col: str = "user_id",
    item_col: str = "item_id",
    rank_col: str = "rank",
    variant_col: str = "variant",
    response_model: str = "softmax",
    temperature: float = 1.0,
    position_bias: bool = True,
    random_seed: int = 42,
    max_responses_per_user: int = 1,
) -> pd.DataFrame:
    if response_model != "softmax":
        raise ValueError(f"Unsupported response_model='{response_model}'. Only 'softmax' is implemented.")

    need = {user_col, item_col, rank_col, variant_col}
    missing = [c for c in need if c not in exposure_df.columns]
    if missing:
        raise ValueError(f"simulate_responses: missing required columns: {missing}")

    if score_col not in exposure_df.columns:
        raise ValueError(f"simulate_responses: missing '{score_col}' column; cannot simulate score-based responses.")

    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    rng = np.random.default_rng(int(random_seed))

    response_rows = []
    df = exposure_df.sort_values([variant_col, user_col, rank_col], kind="mergesort")

    for (variant, user_id), g in df.groupby([variant_col, user_col], sort=False):
        scores = g[score_col].to_numpy(dtype=np.float64)
        ranks = g[rank_col].to_numpy(dtype=np.int64)
        scores_jittered = scores + rng.normal(loc=0.0, scale=1e-3, size=len(scores))

        p_any_response = _infer_any_response_probability(scores_jittered)
        if rng.random() > p_any_response:
            continue

        logits = scores_jittered / float(temperature)
        p = _softmax(logits)

        if position_bias:
            wpos = _position_weights(ranks)
            p = p * wpos
            psum = p.sum()
            p = p / psum if psum > 0 else np.ones_like(p) / len(p)

        n_responses = int(max_responses_per_user)
        n_responses = max(0, min(n_responses, len(g)))
        if n_responses == 0:
            continue
        chosen_idx = rng.choice(len(g), size=n_responses, replace=False, p=p)

        chosen = g.iloc[np.sort(chosen_idx)].copy()
        chosen["event_type"] = "response"
        cols = [c for c in [user_col, item_col, rank_col, score_col, variant_col, "event_type"] if c in chosen.columns]
        response_rows.append(chosen[cols])

    if not response_rows:
        return pd.DataFrame(columns=[user_col, item_col, rank_col, score_col, variant_col, "event_type"]).copy()

    responses = pd.concat(response_rows, ignore_index=True)
    return responses


def build_event_log(impression_df: pd.DataFrame, response_df: pd.DataFrame) -> pd.DataFrame:
    if response_df is None or len(response_df) == 0:
        events = impression_df.copy()
    elif impression_df is None or len(impression_df) == 0:
        events = response_df.copy()
    else:
        events = pd.concat([impression_df, response_df], ignore_index=True, sort=False)
    if "event_type" in events.columns:
        order_map = {"impression": 0, "response": 1}
        events["_event_order"] = events["event_type"].map(order_map).fillna(99).astype(int)
        sort_cols = ["_event_order"]
        if "variant" in events.columns:
            sort_cols.append("variant")
        if "user_id" in events.columns:
            sort_cols.append("user_id")
        if "rank" in events.columns:
            sort_cols.append("rank")
        events = events.sort_values(sort_cols, kind="mergesort").drop(columns=["_event_order"])

    events = events.reset_index(drop=True)
    events.insert(0, "event_id", np.arange(len(events), dtype=np.int64))
    base = pd.Timestamp.utcnow().floor("s")
    events["timestamp"] = base + pd.to_timedelta(np.arange(len(events)), unit="s")

    return events
