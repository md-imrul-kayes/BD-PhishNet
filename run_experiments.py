#!/usr/bin/env python3
"""BD-PhishNet experiments: lexical URL features + comparative ML models.
All numbers in the paper come from results/results.json produced here.
"""
import json, math, re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).parent
BRANDS = ["bkash", "nagad", "rocket", "upay", "sonali", "janata", "agrani",
          "dutch-bangla", "dbbl", "brac", "citybank", "islami", "pubali",
          "grameenphone", "banglalink", "robi", "teletalk", "daraz", "pathao",
          "facebook", "google", "paypal", "microsoft", "apple", "amazon",
          "netflix", "instagram", "whatsapp", "binance"]
SUSPICIOUS_TLDS = {"xyz", "top", "club", "online", "site", "fun", "icu", "buzz",
                   "work", "live", "click", "link", "shop", "store", "vip",
                   "quest", "rest", "monster", "cfd", "sbs", "bond", "cyou"}
KEYWORDS = ["login", "verify", "secure", "account", "update", "confirm",
            "signin", "password", "banking", "free", "offer", "prize",
            "bonus", "wallet", "payment", "otp", "reward", "gift"]

def entropy(s):
    if not s:
        return 0.0
    c = Counter(s); n = len(s)
    return -sum((v / n) * math.log2(v / n) for v in c.values())

def features(url: str) -> dict:
    u = url.strip()
    low = u.lower()
    p = urlparse(u if "://" in u else "http://" + u)
    host = (p.hostname or "").lower()
    path = p.path or ""
    query = p.query or ""
    labels = host.split(".") if host else []
    tld = labels[-1] if labels else ""
    is_ip = 1 if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host) else 0
    digits = sum(c.isdigit() for c in u)
    letters = sum(c.isalpha() for c in u)
    brand_in_host = any(b in host for b in BRANDS)
    brand_in_url = any(b in low for b in BRANDS)
    return {
        "url_length": len(u),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots_host": host.count("."),
        "num_subdomains": max(0, len(labels) - 2),
        "num_hyphens_host": host.count("-"),
        "num_hyphens_url": u.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / max(1, len(u)),
        "letter_ratio": letters / max(1, len(u)),
        "num_special_chars": sum(not c.isalnum() for c in u),
        "has_at": int("@" in u),
        "has_ip_host": is_ip,
        "is_https": int(p.scheme == "https"),
        "has_port": int(p.port is not None) if _safe_port(p) else 0,
        "path_depth": path.count("/"),
        "num_query_params": query.count("&") + (1 if query else 0),
        "has_double_slash_path": int("//" in path),
        "tld_length": len(tld),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "bd_tld": int(host.endswith(".bd")),
        "host_entropy": entropy(host),
        "url_entropy": entropy(low),
        "longest_label_len": max((len(x) for x in labels), default=0),
        "brand_in_host": int(brand_in_host),
        "brand_in_url_not_host": int(brand_in_url and not brand_in_host),
        "keyword_count": sum(k in low for k in KEYWORDS),
        "has_login_keyword": int(any(k in low for k in ("login", "signin", "verify"))),
        "num_underscores": u.count("_"),
        "num_percent": u.count("%"),
        "num_equals": u.count("="),
        "vowel_ratio_host": (sum(c in "aeiou" for c in host) / max(1, len(host))),
    }

def _safe_port(p):
    try:
        return p.port
    except Exception:
        return None

def evaluate(name, model, Xtr, Xte, ytr, yte, cv):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else None
    cv_scores = cross_val_score(model, Xtr, ytr, cv=cv, scoring="f1", n_jobs=-1)
    res = {
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred, zero_division=0),
        "f1": f1_score(yte, pred, zero_division=0),
        "auc": roc_auc_score(yte, proba) if proba is not None else None,
        "cv_f1_mean": float(cv_scores.mean()),
        "cv_f1_std": float(cv_scores.std()),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    }
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    return res, proba

def run(df, tag):
    X = pd.DataFrame([features(u) for u in df["url"]])
    y = df["label"].astype(int).values
    Xtr, Xte, ytr, yte, idx_tr, idx_te = train_test_split(
        X, y, df.index, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Naive Bayes": GaussianNB(),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                          subsample=0.9, colsample_bytree=0.9,
                                          eval_metric="logloss", random_state=42, n_jobs=-1)
    except ImportError:
        print("xgboost not available, Gradient Boosting stands in")
    results, probas = {}, {}
    for name, m in models.items():
        results[name], probas[name] = evaluate(name, m, Xtr, Xte, ytr, yte, cv)
    # feature importance from RF
    rf = models["Random Forest"]
    imp = sorted(zip(X.columns, rf.feature_importances_), key=lambda t: -t[1])
    # localized slice performance of best-F1 model on test rows flagged localized
    best = max(results, key=lambda k: results[k]["f1"])
    loc_mask = df.loc[idx_te, "localized_bd"].values == 1
    loc = {}
    if loc_mask.sum() > 10 and len(set(yte[loc_mask])) == 2:
        pred_best = (probas[best] >= 0.5).astype(int)
        loc = {
            "model": best, "n_localized_test": int(loc_mask.sum()),
            "accuracy": accuracy_score(yte[loc_mask], pred_best[loc_mask]),
            "f1": f1_score(yte[loc_mask], pred_best[loc_mask], zero_division=0),
            "recall": recall_score(yte[loc_mask], pred_best[loc_mask], zero_division=0),
        }
    out = {"tag": tag, "n_total": int(len(df)), "n_train": int(len(Xtr)),
           "n_test": int(len(Xte)), "features": list(X.columns),
           "models": results, "best_model_by_f1": best,
           "rf_feature_importance": [[k, float(v)] for k, v in imp],
           "localized_test_slice": loc}
    # figures
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pr in probas.items():
        if pr is not None:
            fpr, tpr, _ = roc_curve(yte, pr)
            ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8); ax.set_title(f"ROC curves ({tag})")
    fig.tight_layout(); fig.savefig(BASE / "figures" / f"roc_{tag}.png", dpi=300); plt.close(fig)

    top = imp[:12][::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh([k for k, _ in top], [v for _, v in top])
    ax.set_xlabel("Random Forest importance"); ax.set_title(f"Top features ({tag})")
    fig.tight_layout(); fig.savefig(BASE / "figures" / f"importance_{tag}.png", dpi=300); plt.close(fig)
    return out

def main():
    df = pd.read_csv(BASE / "bd_phishnet_dataset.csv")
    print("dataset", df.shape, df["label"].value_counts().to_dict(),
          "localized", int(df["localized_bd"].sum()))
    main_res = run(df, "main")
    # BD-localized subset experiment if both classes reasonably present
    bd = df[df["localized_bd"] == 1]
    print("bd subset", bd.shape, bd["label"].value_counts().to_dict())
    bd_res = None
    if bd["label"].nunique() == 2 and bd["label"].value_counts().min() >= 100:
        bd_res = run(bd.reset_index(drop=True), "bd_localized")
    payload = {"main": main_res, "bd_localized": bd_res}
    (BASE / "results" / "results.json").write_text(json.dumps(payload, indent=2))
    # flat CSV of model metrics
    rows = []
    for tag, r in payload.items():
        if r:
            for m, v in r["models"].items():
                rows.append({"experiment": tag, "model": m,
                             **{k: v[k] for k in ("accuracy", "precision", "recall", "f1", "auc", "cv_f1_mean", "cv_f1_std")}})
    pd.DataFrame(rows).to_csv(BASE / "results" / "model_metrics.csv", index=False)
    print("saved results/results.json and model_metrics.csv")

if __name__ == "__main__":
    main()

# --- appended analyses: host-only ablation + cross-localization generalization ---
def extra_analyses():
    import json as _json
    df = pd.read_csv(BASE / "bd_phishnet_dataset.csv")
    X = pd.DataFrame([features(u) for u in df["url"]])
    y = df["label"].astype(int).values
    host_cols = [c for c in X.columns if c not in
                 ("url_length", "path_length", "query_length", "path_depth",
                  "num_query_params", "has_double_slash_path", "num_equals",
                  "num_percent", "num_underscores", "keyword_count",
                  "has_login_keyword", "brand_in_url_not_host", "has_at",
                  "num_hyphens_url", "url_entropy", "digit_ratio",
                  "letter_ratio", "num_special_chars", "num_digits")]
    Xtr, Xte, ytr, yte = train_test_split(X[host_cols], y, test_size=0.2,
                                          random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    host_models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        host_models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                               subsample=0.9, colsample_bytree=0.9,
                                               eval_metric="logloss", random_state=42, n_jobs=-1)
    except ImportError:
        pass
    host_res = {}
    for name, m in host_models.items():
        host_res[name], _ = evaluate("host-only " + name, m, Xtr, Xte, ytr, yte, cv)

    # Generalization: train on non-localized rows only, test on BD-localized rows
    gen = df[df["localized_bd"] == 0]; bd = df[df["localized_bd"] == 1]
    Xg = pd.DataFrame([features(u) for u in gen["url"]]); yg = gen["label"].astype(int).values
    Xb = pd.DataFrame([features(u) for u in bd["url"]]); yb = bd["label"].astype(int).values
    gen_res = {}
    for name, m in {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }.items():
        m.fit(Xg, yg); pred = m.predict(Xb)
        gen_res[name] = {
            "accuracy": accuracy_score(yb, pred),
            "precision": precision_score(yb, pred, zero_division=0),
            "recall": recall_score(yb, pred, zero_division=0),
            "f1": f1_score(yb, pred, zero_division=0),
            "confusion_matrix": confusion_matrix(yb, pred).tolist(),
        }
        print("general->BD", name, gen_res[name])
    payload = _json.loads((BASE / "results" / "results.json").read_text())
    payload["host_only"] = {"features": host_cols, "models": host_res}
    payload["general_to_bd"] = {"n_train_general": int(len(gen)),
                                "n_test_bd": int(len(bd)), "models": gen_res}
    (BASE / "results" / "results.json").write_text(_json.dumps(payload, indent=2))
    print("extra analyses saved")

if __name__ == "__main__" and "--extra" in __import__("sys").argv:
    extra_analyses()
