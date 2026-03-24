from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from behavior_metrics import add_pct_diff_vs_baseline, summarize_experiment
from behavior_simulation import build_event_log, simulate_exposure, simulate_responses


def _load_embedding_table_csv(path: str | Path, id_col: str) -> tuple[dict[int, np.ndarray], int]:
    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise ValueError(f"{path} must contain column '{id_col}'")

    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError(f"{path} must contain at least one column prefixed with 'emb_'")

    emb = df[emb_cols].to_numpy(dtype=np.float32)
    ids = df[id_col].to_numpy(dtype=np.int64)
    mapping: dict[int, np.ndarray] = {int(i): emb[idx] for idx, i in enumerate(ids)}
    return mapping, int(emb.shape[1])


def _choose_user_themes_from_samples(train_samples_csv: str | Path, exclude_theme_id: int | None) -> dict[int, int]:
    samples = pd.read_csv(train_samples_csv)
    need = {"user_id", "theme_id", "label"}
    if not need.issubset(samples.columns):
        raise ValueError(f"{train_samples_csv} must contain columns {sorted(need)}")

    pos = samples[samples["label"] >= 1.0].copy()
    if exclude_theme_id is not None:
        pos = pos[pos["theme_id"].astype("int64") != int(exclude_theme_id)]
    if pos.empty:
        raise ValueError("No positive samples available to infer per-user theme context.")

    pos["user_id"] = pos["user_id"].astype("int64")
    pos["theme_id"] = pos["theme_id"].astype("int64")

    counts = (
        pos.groupby(["user_id", "theme_id"], sort=False)
        .size()
        .reset_index(name="cnt")
        .sort_values(["user_id", "cnt", "theme_id"], ascending=[True, False, True], kind="mergesort")
    )
    top = counts.drop_duplicates(subset=["user_id"], keep="first")
    return {int(r.user_id): int(r.theme_id) for r in top.itertuples(index=False)}


def _replicate_global_ranking_across_users(df: pd.DataFrame, user_col: str, user_ids: list[int]) -> pd.DataFrame:
    base = df.copy()
    reps = []
    for uid in user_ids:
        t = base.copy()
        t[user_col] = int(uid)
        reps.append(t)
    return pd.concat(reps, ignore_index=True)


def _build_personalized_ranking_b(
    copy_head_model_path: str | Path,
    user_emb_csv: str | Path,
    theme_emb_csv: str | Path,
    copy_emb_csv: str | Path,
    train_samples_csv: str | Path,
    exclude_theme_id: int | None,
    user_col: str,
    item_col: str,
    score_col: str,
    rank_col: str,
    users_limit: int | None,
) -> pd.DataFrame:
    try:
        import tensorflow as tf

        try:
            tf.config.experimental.set_visible_devices([], "GPU")
        except Exception:
            pass

        from tensorflow import keras
    except Exception as e:
        raise RuntimeError(
            "TensorFlow/Keras is required to build personalized rankings. "
            "Install dependencies from requirements.txt or provide --ranking_csv_b instead."
        ) from e

    model = keras.models.load_model(copy_head_model_path)

    user_embs, _user_dim = _load_embedding_table_csv(user_emb_csv, "user_id")
    theme_embs, theme_dim = _load_embedding_table_csv(theme_emb_csv, "theme_id")
    copy_embs, copy_dim = _load_embedding_table_csv(copy_emb_csv, "copy_id")

    if theme_dim != copy_dim:
        raise ValueError("Theme and copy embedding dimensions must match.")

    user_to_theme = _choose_user_themes_from_samples(train_samples_csv, exclude_theme_id=exclude_theme_id)
    user_ids = sorted(user_to_theme.keys())
    if users_limit is not None:
        user_ids = user_ids[: max(0, int(users_limit))]

    copy_ids = sorted(copy_embs.keys())
    if not copy_ids:
        raise ValueError("No copy embeddings found.")
    copy_matrix = np.vstack([copy_embs[cid] for cid in copy_ids]).astype(np.float32)

    rows: list[dict[str, object]] = []

    for uid in user_ids:
        if uid not in user_embs:
            continue
        tid = user_to_theme[uid]
        if tid not in theme_embs:
            continue

        user_vec = user_embs[uid].astype(np.float32)
        theme_vec = theme_embs[tid].astype(np.float32)

        user_batch = np.repeat(user_vec[None, :], len(copy_ids), axis=0)
        theme_batch = np.repeat(theme_vec[None, :], len(copy_ids), axis=0)

        preds = model.predict(
            {"user_emb": user_batch, "theme_emb": theme_batch, "copy_emb": copy_matrix},
            verbose=0,
            batch_size=min(1024, len(copy_ids)),
        ).reshape(-1)

        cid_arr = np.asarray(copy_ids, dtype=np.int64)
        order = np.lexsort((cid_arr, -preds))

        for r, idx in enumerate(order, start=1):
            rows.append(
                {
                    user_col: int(uid),
                    item_col: int(cid_arr[idx]),
                    score_col: float(preds[idx]),
                    rank_col: int(r),
                }
            )

    if not rows:
        raise ValueError("Personalized ranking generation produced 0 rows.")
    return pd.DataFrame(rows)


def _maybe_map_columns(df: pd.DataFrame, user_col: str, item_col: str, score_col: str, rank_col: str) -> pd.DataFrame:
    out = df.copy()
    if item_col not in out.columns:
        for candidate in ["item_id", "copy_id", "id"]:
            if candidate in out.columns:
                out = out.rename(columns={candidate: item_col})
                break
    if score_col not in out.columns:
        for candidate in ["score", "pred", "prediction", "logit", "prob"]:
            if candidate in out.columns:
                out = out.rename(columns={candidate: score_col})
                break
    if rank_col not in out.columns:
        for candidate in ["rank", "position", "pos"]:
            if candidate in out.columns:
                out = out.rename(columns={candidate: rank_col})
                break
    if user_col not in out.columns:
        for candidate in ["user", "uid", "user_idx"]:
            if candidate in out.columns:
                out = out.rename(columns={candidate: user_col})
                break

    return out


def _ensure_user_col(
    df: pd.DataFrame,
    user_col: str,
    synthetic_users: int = 1,
) -> tuple[pd.DataFrame, bool]:
    if user_col in df.columns:
        return df, False

    n = int(synthetic_users)
    if n <= 0:
        raise ValueError("synthetic_users must be >= 1")

    base = df.copy()
    if n == 1:
        base[user_col] = 0
        return base, True
    reps = []
    for uid in range(n):
        t = base.copy()
        t[user_col] = uid
        reps.append(t)
    out = pd.concat(reps, ignore_index=True)
    return out, True


def _load_ranking_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


def _load_replay_positives(
    replay_samples_csv: str | Path,
    user_col: str,
    item_col: str,
    label_threshold: float,
) -> pd.DataFrame:
    df = pd.read_csv(replay_samples_csv)
    if user_col not in df.columns:
        for c in ["user_id", "user", "uid", "user_idx"]:
            if c in df.columns:
                df = df.rename(columns={c: user_col})
                break
    if item_col not in df.columns:
        for c in ["copy_id", "item_id", "id"]:
            if c in df.columns:
                df = df.rename(columns={c: item_col})
                break
    if "label" not in df.columns:
        raise ValueError(f"{replay_samples_csv} must contain column 'label'")
    need = {user_col, item_col, "label"}
    if not need.issubset(df.columns):
        raise ValueError(f"{replay_samples_csv} must contain columns {sorted(need)}")
    df = df[[user_col, item_col, "label"]].copy()
    df[user_col] = df[user_col].astype("int64")
    df[item_col] = df[item_col].astype("int64")
    df = df[df["label"].astype("float64") >= float(label_threshold)]
    df = df.drop_duplicates(subset=[user_col, item_col], keep="first")
    return df[[user_col, item_col]]


def _compute_replay_metrics(
    impressions_df: pd.DataFrame,
    positives_df: pd.DataFrame,
    user_col: str,
    item_col: str,
    rank_col: str,
    variant_col: str = "variant",
) -> pd.DataFrame:
    need_imp = {variant_col, user_col, item_col, rank_col}
    if not need_imp.issubset(impressions_df.columns):
        missing = sorted(need_imp - set(impressions_df.columns))
        raise ValueError(f"impressions_df missing required columns: {missing}")
    need_pos = {user_col, item_col}
    if not need_pos.issubset(positives_df.columns):
        missing = sorted(need_pos - set(positives_df.columns))
        raise ValueError(f"positives_df missing required columns: {missing}")

    imp = impressions_df[[variant_col, user_col, item_col, rank_col]].copy()
    imp[user_col] = imp[user_col].astype("int64")
    imp[item_col] = imp[item_col].astype("int64")
    imp[rank_col] = imp[rank_col].astype("int64")

    pos = positives_df[[user_col, item_col]].copy()
    pos[user_col] = pos[user_col].astype("int64")
    pos[item_col] = pos[item_col].astype("int64")

    pos_cnt = pos.groupby(user_col).size().rename("pos_cnt").reset_index()

    hits = imp.merge(pos.assign(_hit=1), on=[user_col, item_col], how="left")
    hits["_hit"] = hits["_hit"].fillna(0).astype("int64")
    hits["_hit_rank"] = np.where(hits["_hit"].to_numpy(dtype=np.int64) > 0, hits[rank_col].to_numpy(dtype=np.int64), np.nan)

    per_user = hits.groupby([variant_col, user_col], dropna=False).agg(
        k=(item_col, "size"),
        hits=("_hit", "sum"),
        min_hit_rank=("_hit_rank", "min"),
    )
    per_user = per_user.reset_index()
    per_user = per_user.merge(pos_cnt, on=user_col, how="left")
    per_user["pos_cnt"] = per_user["pos_cnt"].fillna(0).astype("int64")

    per_user["precision_at_k"] = np.where(per_user["k"] > 0, per_user["hits"] / per_user["k"], np.nan)
    per_user["recall_at_k"] = np.where(per_user["pos_cnt"] > 0, per_user["hits"] / per_user["pos_cnt"], np.nan)
    per_user["mrr"] = np.where(
        per_user["pos_cnt"] > 0,
        np.where(np.isfinite(per_user["min_hit_rank"].to_numpy(dtype=np.float64)), 1.0 / per_user["min_hit_rank"].to_numpy(dtype=np.float64), 0.0),
        np.nan,
    )

    agg = per_user.groupby(variant_col, dropna=False).agg(
        replay_users=(user_col, "nunique"),
        replay_users_with_pos=("pos_cnt", lambda s: int((s > 0).sum())),
        replay_pos_total=("pos_cnt", "sum"),
        replay_hits=("hits", "sum"),
        precision_at_k=("precision_at_k", "mean"),
        recall_at_k=("recall_at_k", "mean"),
        mrr=("mrr", "mean"),
    )

    agg = agg.reset_index().rename(columns={variant_col: "variant"})
    return agg


def _run_variant(
    ranking_df: pd.DataFrame,
    variant_name: str,
    top_k: int,
    random_seed: int,
    synthetic_users: int,
    user_col: str,
    item_col: str,
    score_col: str,
    rank_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    df = _maybe_map_columns(ranking_df, user_col=user_col, item_col=item_col, score_col=score_col, rank_col=rank_col)
    df, used_global = _ensure_user_col(df, user_col=user_col, synthetic_users=synthetic_users)
    missing = [c for c in [user_col, item_col, score_col] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Ranking file for variant {variant_name} is missing required columns {missing}. "
            f"Available: {sorted(df.columns.tolist())}"
        )

    impressions = simulate_exposure(
        df,
        user_col=user_col,
        item_col=item_col,
        score_col=score_col,
        rank_col=rank_col,
        top_k=top_k,
        variant_name=variant_name,
    )

    responses = simulate_responses(
        impressions,
        score_col=score_col,
        user_col=user_col,
        item_col=item_col,
        rank_col=rank_col,
        variant_col="variant",
        random_seed=random_seed,
        max_responses_per_user=1,
        position_bias=True,
        temperature=1.0,
    )

    return impressions, responses, used_global


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Simulate behavior on ranking outputs and summarize metrics.")

    p.add_argument("--ranking_csv_a", required=True, help="Ranking CSV for variant A")
    p.add_argument("--ranking_csv_b", default=None, help="Optional ranking CSV for variant B")

    p.add_argument(
        "--build_personalized_b",
        action="store_true",
        help=(
            "Build variant B as a per-user ranking using copy-head + embeddings (no retraining). "
            "When set, --ranking_csv_b must be omitted."
        ),
    )
    p.add_argument("--copy_head_model", default=None, help="Keras copy-head model path (for --build_personalized_b)")
    p.add_argument("--user_emb_csv", default=None, help="DIN user embedding CSV (for --build_personalized_b)")
    p.add_argument("--theme_emb_csv", default=None, help="DIN theme embedding CSV (for --build_personalized_b)")
    p.add_argument("--copy_emb_csv", default=None, help="Copy embedding CSV (for --build_personalized_b)")
    p.add_argument("--train_samples_csv", default=None, help="Copy-head train samples CSV (for --build_personalized_b)")
    p.add_argument(
        "--exclude_theme_id",
        type=int,
        default=None,
        help="Exclude this theme_id when inferring per-user theme context (for --build_personalized_b)",
    )
    p.add_argument(
        "--personalized_users_limit",
        type=int,
        default=None,
        help="Optional cap on number of users used for personalized B (for faster runs)",
    )

    p.add_argument("--top_k", type=int, default=10, help="Top-K exposures per user")
    p.add_argument("--random_seed", type=int, default=42, help="Random seed for deterministic simulation")

    p.add_argument(
        "--synthetic_users",
        type=int,
        default=1,
        help="If user_id is missing (global ranking), repeat it across N synthetic users (default: 1).",
    )

    p.add_argument("--out_events_csv", default=None, help="Optional path to write combined event log CSV")
    p.add_argument("--out_summary_csv", default=None, help="Optional path to write summary metrics CSV")

    p.add_argument(
        "--replay_samples_csv",
        default=None,
        help=(
            "Optional CSV of proxy positives to compute replay-style offline metrics (precision@K / recall@K / MRR). "
            "Typically a copy-head train samples CSV produced by the pipeline."
        ),
    )
    p.add_argument(
        "--replay_label_threshold",
        type=float,
        default=1.0,
        help="Label threshold for positives in --replay_samples_csv (default: 1.0)",
    )

    p.add_argument("--user_col", default="user_id", help="User column name in ranking CSV")
    p.add_argument("--item_col", default="item_id", help="Item column name in ranking CSV")
    p.add_argument("--score_col", default="score", help="Score column name in ranking CSV")
    p.add_argument("--rank_col", default="rank", help="Rank column name in ranking CSV")

    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    if args.build_personalized_b and args.ranking_csv_b:
        raise SystemExit("Use either --ranking_csv_b or --build_personalized_b, not both.")

    rank_a = _load_ranking_csv(args.ranking_csv_a)
    print(f"[load] A: {args.ranking_csv_a} rows={len(rank_a)} cols={len(rank_a.columns)}")

    rank_b: pd.DataFrame | None = None
    if args.build_personalized_b:
        need_paths = {
            "--copy_head_model": args.copy_head_model,
            "--user_emb_csv": args.user_emb_csv,
            "--theme_emb_csv": args.theme_emb_csv,
            "--copy_emb_csv": args.copy_emb_csv,
            "--train_samples_csv": args.train_samples_csv,
        }
        missing = [k for k, v in need_paths.items() if not v]
        if missing:
            raise SystemExit(f"Missing required args for --build_personalized_b: {missing}")

        print("[build] B personalized ranking from copy-head + embeddings")
        rank_b = _build_personalized_ranking_b(
            copy_head_model_path=args.copy_head_model,
            user_emb_csv=args.user_emb_csv,
            theme_emb_csv=args.theme_emb_csv,
            copy_emb_csv=args.copy_emb_csv,
            train_samples_csv=args.train_samples_csv,
            exclude_theme_id=args.exclude_theme_id,
            user_col=args.user_col,
            item_col=args.item_col,
            score_col=args.score_col,
            rank_col=args.rank_col,
            users_limit=args.personalized_users_limit,
        )
        n_users_b = int(pd.Series(rank_b[args.user_col].astype("int64")).nunique())
        print(f"[build] B rows={len(rank_b)} users={n_users_b}")
    elif args.ranking_csv_b:
        rank_b = _load_ranking_csv(args.ranking_csv_b)
        print(f"[load] B: {args.ranking_csv_b} rows={len(rank_b)} cols={len(rank_b.columns)}")

    if rank_b is not None and args.user_col not in rank_a.columns and args.user_col in rank_b.columns:
        b_users = sorted(pd.unique(rank_b[args.user_col].astype("int64")))
        rank_a = _replicate_global_ranking_across_users(rank_a, user_col=args.user_col, user_ids=[int(u) for u in b_users])
        print(f"[align] Replicated global A across B users={len(b_users)} (rows={len(rank_a)})")

    impressions_a, responses_a, used_global_a = _run_variant(
        rank_a,
        variant_name="A",
        top_k=args.top_k,
        random_seed=args.random_seed,
        synthetic_users=args.synthetic_users,
        user_col=args.user_col,
        item_col=args.item_col,
        score_col=args.score_col,
        rank_col=args.rank_col,
    )
    print(f"[simulate] A impressions={len(impressions_a)} simulated_responses={len(responses_a)}")

    impressions_all = [impressions_a]
    responses_all = [responses_a]

    used_global_any = used_global_a

    if rank_b is not None:
        impressions_b, responses_b, used_global_b = _run_variant(
            rank_b,
            variant_name="B",
            top_k=args.top_k,
            random_seed=args.random_seed + 1,
            synthetic_users=args.synthetic_users,
            user_col=args.user_col,
            item_col=args.item_col,
            score_col=args.score_col,
            rank_col=args.rank_col,
        )
        print(f"[simulate] B impressions={len(impressions_b)} simulated_responses={len(responses_b)}")

        impressions_all.append(impressions_b)
        responses_all.append(responses_b)
        used_global_any = used_global_any or used_global_b

    impression_df = pd.concat(impressions_all, ignore_index=True)
    response_df = pd.concat(responses_all, ignore_index=True)

    event_log = build_event_log(impression_df, response_df)
    summary = summarize_experiment(event_log)

    if rank_b is not None:
        summary = add_pct_diff_vs_baseline(summary, baseline_variant="A")

    if args.replay_samples_csv:
        positives = _load_replay_positives(
            args.replay_samples_csv,
            user_col=args.user_col,
            item_col=args.item_col,
            label_threshold=args.replay_label_threshold,
        )
        replay = _compute_replay_metrics(
            impression_df,
            positives_df=positives,
            user_col=args.user_col,
            item_col=args.item_col,
            rank_col=args.rank_col,
            variant_col="variant",
        )
        summary = summary.merge(replay, on="variant", how="left")

    if used_global_any:
        if int(args.synthetic_users) == 1:
            synth_msg = "used a single synthetic user_id=0 fallback"
        else:
            synth_msg = f"replicated the global ranking across synthetic_users={int(args.synthetic_users)}"

        print(
            "[note] user_id column was missing in at least one ranking file; "
            f"{synth_msg}. "
            "For more meaningful selection-rate metrics, prefer true per-user rankings."
        )

    print("\n[summary]")
    with pd.option_context("display.max_columns", 50, "display.width", 120):
        print(summary)

    if args.out_events_csv:
        event_log.to_csv(args.out_events_csv, index=False)
        print(f"[write] events -> {args.out_events_csv} rows={len(event_log)}")

    if args.out_summary_csv:
        summary.to_csv(args.out_summary_csv, index=False)
        print(f"[write] summary -> {args.out_summary_csv} rows={len(summary)}")


if __name__ == "__main__":
    main()
