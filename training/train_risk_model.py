"""Train, select and evaluate the flood-event model.

    python -m training.train_risk_model

1. Label each city-day from the India Flood Inventory (day-precise events only).
2. Compare five classifiers (plus monotone variants of the boosted ones) with expanding-window validation inside 2000-2019.
3. Select by out-of-fold average precision; choose the risk bands on the same predictions.
4. Refit the winner on 2000-2019 and evaluate it once on 2020-2023.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.tree import DecisionTreeClassifier

from src.config import RISK_LEVELS
from src.data_loader import load_events, load_rainfall
from src.feature_engineering import (
    FEATURE_LABELS,
    FEATURES,
    add_relative_features,
    fit_climatology,
    label_days,
    rolling_features,
)
from src.risk_prediction import METRICS_FILE, MODEL_FILE

# Delhi and Pune rainfall starts in 2010, so the first fold leaves them two years to learn from.
FOLDS = [(2012, 2014), (2015, 2017), (2018, 2019)]
TRAIN_END, TEST_END = 2019, 2023
MODERATE_RECALL = 0.80
# Validation scores closer than this are treated as a tie; ties go to a monotone model,
# because its explanations are physically consistent.
TIE = 0.005
SEED = 42

# More rain, a longer wet spell or a worse past record may never lower the estimate.
MONOTONE = {f: 0 if f.startswith("season") else 1 for f in FEATURES}


def candidates() -> dict:
    models = {
        "Logistic Regression": make_pipeline(PowerTransformer(), LogisticRegression(C=0.3, max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=150, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=9, min_samples_leaf=25, max_features="sqrt", n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.04, max_iter=150, max_leaf_nodes=12, min_samples_leaf=60,
            l2_regularization=5.0, early_stopping=False, random_state=SEED,
        ),
    }
    models["Gradient Boosting (monotone)"] = clone(models["Gradient Boosting"]).set_params(monotonic_cst=MONOTONE)
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=10, reg_lambda=5, eval_metric="logloss", random_state=SEED,
        )
        models["XGBoost (monotone)"] = clone(models["XGBoost"]).set_params(monotone_constraints=MONOTONE)
    except ImportError:
        print("xgboost is not installed; skipping it (pip install -r requirements-dev.txt)")
    return models


def build_frame() -> tuple[pd.DataFrame, pd.Series]:
    x = rolling_features(load_rainfall())
    x = x[x["date"].dt.year <= TEST_END].reset_index(drop=True)
    y = label_days(x, load_events())
    keep = y.notna() & x["rain_30d"].notna()
    return x[keep].reset_index(drop=True), y[keep].astype(int).reset_index(drop=True)


def split_matrix(x, y, train, test):
    """Fit climatology on the training rows only, then build both matrices."""
    clim = fit_climatology(x[train], y[train])
    return clim, add_relative_features(x[train], clim), add_relative_features(x[test], clim)


def ranking_scores(y, p) -> dict:
    return {"average_precision": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}


def threshold_scores(y, p, t) -> dict:
    hat = p >= t
    tn, fp, fn, tp = confusion_matrix(y, hat).ravel()
    return {
        "threshold": t,
        "accuracy": accuracy_score(y, hat),
        "precision": precision_score(y, hat, zero_division=0),
        "recall": recall_score(y, hat),
        "f1": f1_score(y, hat),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def choose_bands(y, p) -> tuple[float, float]:
    """Moderate keeps 80% recall; High maximises F1. Both on out-of-fold predictions."""
    prec, rec, thr = precision_recall_curve(y, p)
    moderate = thr[np.where(rec[:-1] >= MODERATE_RECALL)[0].max()]
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    return float(moderate), float(thr[np.argmax(f1)])


def select_model(scores: dict[str, float]) -> str:
    top = max(scores.values())
    tied = [k for k, v in scores.items() if v >= top - TIE]
    monotone = [k for k in tied if "monotone" in k]
    return max(monotone or tied, key=scores.get)


def block_bootstrap(x, y, p, n=500) -> dict:
    """95% intervals, resampling city-months so that wet spells stay together."""
    rng = np.random.default_rng(SEED)
    groups = (x["location"] + x["date"].dt.strftime("%Y%m")).to_numpy()
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    y = np.asarray(y)
    ap, auc = [], []
    for _ in range(n):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if y[s].sum() > 1:
            ap.append(average_precision_score(y[s], p[s]))
            auc.append(roc_auc_score(y[s], p[s]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"average_precision": ci(ap), "roc_auc": ci(auc)}


def rounded(o):
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rounded(v) for v in o]
    return round(float(o), 4) if isinstance(o, (float, np.floating)) else o


def main() -> None:
    x, y = build_frame()
    year = x["date"].dt.year
    oof = {name: [] for name in candidates()}
    oof["Baseline: rain amount"], oof["Baseline: city and month"] = [], []
    oof_y = []
    for lo, hi in FOLDS:
        tr, va = year < lo, year.between(lo, hi)
        _, xtr, xva = split_matrix(x, y, tr, va)
        for name, m in candidates().items():
            oof[name].append(clone(m).fit(xtr[FEATURES], y[tr]).predict_proba(xva[FEATURES])[:, 1])
        oof["Baseline: rain amount"].append(xva["rain_1d_vs_normal"].to_numpy())
        rate = y[tr].groupby([x.loc[tr, "location"], x.loc[tr, "date"].dt.month]).mean()
        key = pd.MultiIndex.from_arrays([x.loc[va, "location"], x.loc[va, "date"].dt.month])
        oof["Baseline: city and month"].append(rate.reindex(key).fillna(y[tr].mean()).to_numpy())
        oof_y.append(y[va].to_numpy())
    yv = np.concatenate(oof_y)
    oof = {k: np.concatenate(v) for k, v in oof.items()}
    comparison = {k: ranking_scores(yv, p) for k, p in oof.items()}
    print(pd.DataFrame(comparison).T.sort_values("average_precision", ascending=False).round(4))

    best = select_model({k: comparison[k]["average_precision"] for k in candidates()})
    moderate, high = choose_bands(yv, oof[best])
    print("Selected:", best, "bands:", moderate, high)

    # Final fit on 2000-2019, single evaluation on 2020-2023.
    tr, te = year <= TRAIN_END, year > TRAIN_END
    clim, xtr, xte = split_matrix(x, y, tr, te)
    model = clone(candidates()[best]).fit(xtr[FEATURES], y[tr])
    p, yt = model.predict_proba(xte[FEATURES])[:, 1], y[te].to_numpy()
    rate = y[tr].groupby([x.loc[tr, "location"], x.loc[tr, "date"].dt.month]).mean()
    key = pd.MultiIndex.from_arrays([x.loc[te, "location"], x.loc[te, "date"].dt.month])
    season = rate.reindex(key).fillna(y[tr].mean()).to_numpy()

    band = np.digitize(p, [moderate, high])
    bands = [
        {"band": n, "days": int((band == i).sum()), "event_days": int(yt[band == i].sum()),
         "event_rate": float(yt[band == i].mean()) if (band == i).any() else None,
         "mean_predicted": float(p[band == i].mean()) if (band == i).any() else None}
        for i, n in enumerate(RISK_LEVELS)
    ]
    by_city = []
    for c, g in pd.DataFrame({"c": xte["location"].to_numpy(), "y": yt, "p": p}).groupby("c"):
        by_city.append({"city": c, "days": len(g), "event_days": int(g.y.sum()),
                        "roc_auc": roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else None,
                        "flagged_moderate_or_high": int((g.p >= moderate).sum()),
                        "events_flagged": int(g.y[g.p >= moderate].sum())})

    rng = np.random.default_rng(SEED)
    base_ap = average_precision_score(yt, p)
    importance = []
    for f in FEATURES:
        drops = []
        for _ in range(10):
            z = xte[FEATURES].copy()
            z[f] = rng.permutation(z[f].to_numpy())
            drops.append(base_ap - average_precision_score(yt, model.predict_proba(z)[:, 1]))
        importance.append({"feature": f, "label": FEATURE_LABELS[f], "importance": float(np.mean(drops))})

    metrics = {
        "model": best,
        "target": "IMD-recorded flood or damaging heavy-rain event in the city's district on that day",
        "train_period": "2000-01-31 to 2019-12-31",
        "test_period": "2020-01-01 to 2023-12-31",
        "train_days": int(tr.sum()), "train_event_days": int(y[tr].sum()),
        "test_days": int(te.sum()), "test_event_days": int(yt.sum()),
        "base_rate_test": float(yt.mean()),
        "validation": {"folds": [f"{a}-{b}" for a, b in FOLDS], "scores": comparison},
        "bands": {"moderate": moderate, "high": high},
        "test": {
            **ranking_scores(yt, p),
            "ci95": block_bootstrap(xte, yt, p),
            "brier": brier_score_loss(yt, p),
            "brier_base_rate_only": brier_score_loss(yt, np.full(len(yt), y[tr].mean())),
            "mean_predicted": float(p.mean()),
            "at_moderate": threshold_scores(yt, p, moderate),
            "at_high": threshold_scores(yt, p, high),
        },
        "test_baselines": {
            "Baseline: rain amount": ranking_scores(yt, xte["rain_1d_vs_normal"]),
            "Baseline: city and month": ranking_scores(yt, season),
        },
        "test_bands": bands,
        "test_by_city": by_city,
        "importance": sorted(importance, key=lambda d: -d["importance"]),
    }
    METRICS_FILE.write_text(json.dumps(rounded(metrics), indent=2) + "\n")

    typical = xtr.groupby(["location", xtr["date"].dt.month])[FEATURES].median()
    joblib.dump(
        {"estimator": model, "climatology": clim, "typical": typical,
         "moderate": moderate, "high": high, "name": best},
        MODEL_FILE, compress=3,
    )
    print(json.dumps(rounded({k: metrics[k] for k in ("test", "test_baselines", "test_bands", "test_by_city", "importance")}), indent=1))


if __name__ == "__main__":
    main()
