"""Evaluate Causal Rolling Calibration, Regime Conditioning, and Event/Lead-Time metrics on Fold 2 + Aug."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ALERTS_ROOT = REPO_ROOT / "outputs/tuning_worktrees/alerts"
if str(ALERTS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALERTS_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(1, str(REPO_ROOT))

from src.audit import INCIDENTS
from src.evaluate import (
    TIMELINE_COLUMNS,
    align_split,
    compute_quantile_threshold,
    evaluate_split,
    load_scores,
    load_timeline,
)

MODELS = ("mad", "ecod", "isolation_forest", "autoencoder")
ALL_METHODS = list(MODELS) + ["ens_if_ecod_mean", "ens_if_ecod_max"]
ACTIVE_THRESHOLD_AMP = 0.5
QUANTILE = 0.90
M_PERSIST = 5
K_PERSIST = 10


def apply_persistence(period: pd.DataFrame, exceeds_mask: pd.Series, m: int, k: int) -> pd.Series:
    """Causal m-of-k persistence alerting on a strictly aligned minute-grid period."""
    timestamps = period["timestamp"]
    valid = period["is_valid"].eq(1)
    exceeds = valid & exceeds_mask.astype(bool)
    consecutive = timestamps.diff(k - 1).eq(pd.Timedelta(minutes=k - 1))
    warm = valid.rolling(k).sum().eq(k)
    enough = exceeds.rolling(k).sum().ge(m)
    alerts = (exceeds & consecutive & warm & enough).to_numpy()
    return pd.Series(alerts, index=pd.DatetimeIndex(timestamps), name="alert")


def ecdf_transform(cal_vals: np.ndarray, target_vals: np.ndarray) -> np.ndarray:
    sorted_cal = np.sort(np.asarray(cal_vals, dtype=np.float64))
    ranks = np.searchsorted(sorted_cal, np.asarray(target_vals, dtype=np.float64), side="right")
    return ranks / (len(sorted_cal) + 1.0)


def load_fold2_and_aug_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.Series]]:
    """Load Fold 2 (calibration + test) and Aug stability aligned timelines + Motor_current_mean + raw scores."""
    tl_f2 = load_timeline(REPO_ROOT / "data/processed/fold2/timeline.csv")
    tl_aug = load_timeline(REPO_ROOT / "data/processed/fold2_aug_stability/timeline.csv")

    feat_f2 = pd.read_csv(
        REPO_ROOT / "data/processed/fold2/features.csv",
        usecols=["timestamp", "Motor_current_mean"],
    )
    feat_f2["timestamp"] = pd.to_datetime(feat_f2["timestamp"])
    feat_aug = pd.read_csv(
        REPO_ROOT / "data/processed/fold2_aug_stability/features.csv",
        usecols=["timestamp", "Motor_current_mean"],
    )
    feat_aug["timestamp"] = pd.to_datetime(feat_aug["timestamp"])

    cal_tl = tl_f2.loc[tl_f2["split"].eq("calibration")].copy().reset_index(drop=True)
    test_tl = tl_f2.loc[tl_f2["split"].eq("test")].copy().reset_index(drop=True)
    aug_tl = tl_aug.loc[tl_aug["split"].eq("test")].copy().reset_index(drop=True)

    cal_tl = cal_tl.merge(feat_f2, on="timestamp", how="left")
    test_tl = test_tl.merge(feat_f2, on="timestamp", how="left")
    aug_tl = aug_tl.merge(feat_aug, on="timestamp", how="left")

    test_ts = set(test_tl.loc[test_tl["is_valid"].eq(1), "timestamp"])
    cal_ts = set(cal_tl.loc[cal_tl["is_valid"].eq(1), "timestamp"])

    raw_scores: dict[str, dict[str, np.ndarray]] = {"cal": {}, "test": {}, "aug": {}}
    for name in MODELS:
        s_cal = load_scores(REPO_ROOT / f"outputs/benchmark_2fold/fold2/{name}/scores/calibration_scores.csv")
        s_all = load_scores(REPO_ROOT / f"outputs/benchmark_2fold/fold2/{name}/scores/all_scores.csv")
        s_aug = load_scores(REPO_ROOT / f"outputs/benchmark_2fold/fold2_aug_stability/{name}_scores.csv")

        a_cal = align_split(s_cal, tl_f2, "calibration")
        s_test = s_all.loc[s_all["timestamp"].isin(test_ts)].reset_index(drop=True)
        a_test = align_split(s_test, tl_f2, "test")
        a_aug = align_split(s_aug, tl_aug, "test")

        raw_scores["cal"][name] = a_cal.loc[a_cal["is_valid"].eq(1), "score"].to_numpy()
        raw_scores["test"][name] = a_test.loc[a_test["is_valid"].eq(1), "score"].to_numpy()
        raw_scores["aug"][name] = a_aug.loc[a_aug["is_valid"].eq(1), "score"].to_numpy()

    return cal_tl, test_tl, aug_tl, raw_scores


def build_daily_rolling_thresholds(
    combined_df: pd.DataFrame,
    raw_scores_dict: dict[str, np.ndarray],
    method_name: str,
    quantile: float = QUANTILE,
    lookback_days: int = 14,
    regime_conditioned: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """
    Causal day-by-day rolling calibration on trailing `lookback_days` of valid,
    non-incident minutes strictly before day D.
    """
    df = combined_df.copy()
    valid_mask = df["is_valid"].eq(1)
    df["day"] = df["timestamp"].dt.normalize()
    df["active"] = df["Motor_current_mean"].gt(ACTIVE_THRESHOLD_AMP)

    # Clean calibration eligibility: valid, label == 0, and outside 5m post-incident overlap
    clean_cal = valid_mask & df["label"].eq(0)
    for inc_id in ("E03", "E04"):
        inc_start = pd.Timestamp(INCIDENTS[inc_id]["start"])
        inc_end = pd.Timestamp(INCIDENTS[inc_id]["end"])
        overlap = (df["timestamp"] - pd.Timedelta(minutes=5) <= inc_end) & (df["timestamp"] > inc_start)
        clean_cal &= ~overlap

    # Assign raw arrays for base models onto combined valid rows
    for m in MODELS:
        df[f"raw_{m}"] = np.nan
        df.loc[valid_mask, f"raw_{m}"] = raw_scores_dict[m]

    days = sorted(df.loc[df["timestamp"] >= pd.Timestamp("2020-06-01"), "day"].unique())
    exceeds = pd.Series(False, index=df.index)
    score_out = pd.Series(np.nan, index=df.index, dtype="float64")

    for day in days:
        day_mask = df["day"].eq(day) & valid_mask
        if not day_mask.any():
            continue
        win_end = day
        win_start = day - pd.Timedelta(days=lookback_days)
        # Fallback if fewer than 3000 clean rows in trailing 14d (e.g. early June)
        cal_mask = clean_cal & df["timestamp"].ge(win_start) & df["timestamp"].lt(win_end)
        if cal_mask.sum() < 3000:
            cal_mask = clean_cal & df["timestamp"].lt(win_end)

        if method_name in MODELS:
            cal_vals = df.loc[cal_mask, f"raw_{method_name}"].to_numpy()
            day_vals = df.loc[day_mask, f"raw_{method_name}"].to_numpy()
            score_out.loc[day_mask] = day_vals
            if not regime_conditioned:
                thr = float(np.quantile(cal_vals, quantile))
                exceeds.loc[day_mask] = day_vals > thr
            else:
                for is_act in (True, False):
                    sub_cal = df.loc[cal_mask & df["active"].eq(is_act), f"raw_{method_name}"].to_numpy()
                    sub_day_mask = day_mask & df["active"].eq(is_act)
                    if len(sub_cal) < 200:
                        sub_cal = cal_vals
                    thr = float(np.quantile(sub_cal, quantile))
                    exceeds.loc[sub_day_mask] = df.loc[sub_day_mask, f"raw_{method_name}"].to_numpy() > thr
        else:
            # ECDF-normalized ensemble on causal rolling calibration window
            u_cal = {}
            u_day = {}
            for m in ("isolation_forest", "ecod"):
                c_arr = df.loc[cal_mask, f"raw_{m}"].to_numpy()
                d_arr = df.loc[day_mask, f"raw_{m}"].to_numpy()
                u_cal[m] = ecdf_transform(c_arr, c_arr)
                u_day[m] = ecdf_transform(c_arr, d_arr)
            if method_name == "ens_if_ecod_mean":
                cal_vals = 0.5 * (u_cal["isolation_forest"] + u_cal["ecod"])
                day_vals = 0.5 * (u_day["isolation_forest"] + u_day["ecod"])
            else:
                cal_vals = np.maximum(u_cal["isolation_forest"], u_cal["ecod"])
                day_vals = np.maximum(u_day["isolation_forest"], u_day["ecod"])

            score_out.loc[day_mask] = day_vals
            if not regime_conditioned:
                thr = float(np.quantile(cal_vals, quantile))
                exceeds.loc[day_mask] = day_vals > thr
            else:
                act_cal_arr = df.loc[cal_mask, "active"].to_numpy()
                act_day_arr = df.loc[day_mask, "active"].to_numpy()
                day_idx = df.index[day_mask]
                for is_act in (True, False):
                    sub_cal = cal_vals[act_cal_arr == is_act]
                    if len(sub_cal) < 200:
                        sub_cal = cal_vals
                    thr = float(np.quantile(sub_cal, quantile))
                    sub_pos = act_day_arr == is_act
                    exceeds.loc[day_idx[sub_pos]] = day_vals[sub_pos] > thr

    return score_out, exceeds


def compute_event_and_regime_metrics(
    period_df: pd.DataFrame,
    score_series: pd.Series,
    alerts: pd.Series,
    split_name: str,
) -> dict[str, Any]:
    valid_mask = period_df["is_valid"].eq(1)
    scores_df = pd.DataFrame({
        "timestamp": period_df.loc[valid_mask, "timestamp"],
        "score": score_series.loc[valid_mask],
    })
    # Dummy threshold=0.0 since explicit `alerts` are supplied
    rep = evaluate_split(scores_df, period_df[TIMELINE_COLUMNS], split_name, 0.0, alerts=alerts)

    # Active-only recall
    act_inc = valid_mask & period_df["label"].eq(1) & period_df["Motor_current_mean"].gt(ACTIVE_THRESHOLD_AMP)
    alert_aligned = alerts.to_numpy()
    active_recall = float(alert_aligned[act_inc.to_numpy()].mean()) if act_inc.any() else None

    # 2-hour pre-failure early warning check
    early_2h = {}
    for ev in rep["incidents"]:
        ev_id = ev["event_id"]
        t_start = pd.Timestamp(INCIDENTS[ev_id]["start"])
        pre_mask = (
            period_df["timestamp"].ge(t_start - pd.Timedelta(hours=2))
            & period_df["timestamp"].lt(t_start)
        ).to_numpy()
        pre_hit = bool(alert_aligned[pre_mask].any()) if pre_mask.any() else False
        early_2h[ev_id] = {
            "detected": ev["detected"],
            "delay_minutes": ev["delay_minutes"],
            "pre_2h_warning": pre_hit,
        }

    return {
        "ap": rep["ap"],
        "f1": rep["f1"],
        "precision": rep["precision"],
        "recall": rep["recall"],
        "active_recall": active_recall,
        "fa_per_day": rep["false_alarm_episodes_per_day"],
        "incidents_detected": rep["incidents_detected"],
        "events": early_2h,
    }


def main() -> None:
    cal_tl, test_tl, aug_tl, raw_scores = load_fold2_and_aug_frames()
    combined = pd.concat([cal_tl, test_tl, aug_tl], ignore_index=True)

    # Concatenate raw score arrays matching combined valid rows
    combined_raw = {
        m: np.concatenate([raw_scores["cal"][m], raw_scores["test"][m], raw_scores["aug"][m]])
        for m in MODELS
    }

    test_slice = combined["timestamp"].ge(pd.Timestamp("2020-06-01")) & combined["timestamp"].lt(pd.Timestamp("2020-08-01"))
    aug_slice = combined["timestamp"].ge(pd.Timestamp("2020-08-01"))

    summary: dict[str, Any] = {}

    for q in (0.90, 0.95, 0.975):
        for mode_key, reg_cond in ((f"rolling_14d_q{q}", False), (f"rolling_14d_regime_q{q}", True)):
            summary[mode_key] = {}
            print(f"\n=== {mode_key.upper()} (m/k={M_PERSIST}/{K_PERSIST}) ===")
            for name in ALL_METHODS:
                scores_all, exceeds_all = build_daily_rolling_thresholds(
                    combined,
                    combined_raw,
                    name,
                    quantile=q,
                    lookback_days=14,
                    regime_conditioned=reg_cond,
                )

                test_df = combined.loc[test_slice].copy().reset_index(drop=True)
                test_scores = scores_all.loc[test_slice].reset_index(drop=True)
                test_exceeds = exceeds_all.loc[test_slice].reset_index(drop=True)
                test_alerts = apply_persistence(test_df, test_exceeds, M_PERSIST, K_PERSIST)
                m_test = compute_event_and_regime_metrics(test_df, test_scores, test_alerts, "test")

                aug_df = combined.loc[aug_slice].copy().reset_index(drop=True)
                aug_scores = scores_all.loc[aug_slice].reset_index(drop=True)
                aug_exceeds = exceeds_all.loc[aug_slice].reset_index(drop=True)
                aug_alerts = apply_persistence(aug_df, aug_exceeds, M_PERSIST, K_PERSIST)
                m_aug = compute_event_and_regime_metrics(aug_df, aug_scores, aug_alerts, "test")

                summary[mode_key][name] = {
                    "fold2_test": m_test,
                    "aug_fa_per_day": m_aug["fa_per_day"],
                }
                ev_s = ", ".join(
                    f"{eid}:{'OK' if info['detected'] else 'MISS'}(d={info['delay_minutes']},pre2h={info['pre_2h_warning']})"
                    for eid, info in m_test["events"].items()
                )
                print(
                    f"{name:18s} | AP={m_test['ap']:.4f} F1={m_test['f1']:.4f} "
                    f"P={m_test['precision']:.4f} R={m_test['recall']:.4f} "
                    f"FA/d={m_test['fa_per_day']:.2f} [{ev_s}] | AugFA/d={m_aug['fa_per_day']:.2f}"
                )

    out_path = REPO_ROOT / "outputs/rolling_regime_eval/summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
