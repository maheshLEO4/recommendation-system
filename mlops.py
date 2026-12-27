"""Simple MLOps for the recommender. Everything is stored in local files.

python mlops.py retrain amazon.csv   train a new version, promote it only if it is not worse
python mlops.py retrain new.csv --canary   try the new version on some visitors first
python mlops.py promote | abort      finish or cancel a canary
python mlops.py drift new_data.csv   compare new data with the current version's data
python mlops.py monitor              quality of the current version and website usage
python mlops.py versions             list versions
python mlops.py rollback             go back to the previous version
"""
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no usage reporting
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from river.drift import ADWIN
from scipy.stats import chi2_contingency, ks_2samp

from recommender import Recommender, load_listings, split_ids

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")
LOGS = os.path.join(ROOT, "logs")
REPORTS = os.path.join(ROOT, "reports")
TRACKING = ROOT
LOG_FIELDS = ["time", "event", "user_id", "product_id", "query", "version"]
CANARY_SHARE = 0.1
PSI_LIMIT = 0.2    # common rule of thumb for a meaningful shift
TOLERANCE = 0.005  # NDCG@10 drop still accepted when promoting


# ---------- interaction logging ----------
def log_event(event, user_id="", product_id="", query="", version=""):
    os.makedirs(LOGS, exist_ok=True)
    path = os.path.join(LOGS, "interactions.csv")
    new = not os.path.exists(path)
    if not new:  # add columns to a log written by an earlier version
        with open(path, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != LOG_FIELDS:
            pd.read_csv(path, dtype=str).reindex(columns=LOG_FIELDS).to_csv(path, index=False)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(LOG_FIELDS)
        writer.writerow([datetime.now().isoformat(timespec="seconds"), event, user_id, product_id, query, version])


# ---------- versions ----------
def registry():
    path = os.path.join(MODELS, "registry.json")
    if not os.path.exists(path):
        return {"current": None, "history": [], "versions": []}
    with open(path) as f:
        return json.load(f)


def save_registry(reg):
    os.makedirs(MODELS, exist_ok=True)
    with open(os.path.join(MODELS, "registry.json"), "w") as f:
        json.dump(reg, f, indent=2)


def version_file(version, ext):
    return os.path.join(MODELS, f"v{version}.{ext}")


def current_files():
    """(model path, data path) of the version in use, or None if nothing is registered."""
    v = registry()["current"]
    return None if v is None else (version_file(v, "pkl"), version_file(v, "csv"))


def load_model(version):
    with open(version_file(version, "pkl"), "rb") as f:
        return pickle.load(f)


# ---------- drift ----------
def psi(reference, current):
    """Population Stability Index between two sets of counts."""
    p = np.clip(reference / reference.sum(), 1e-4, None)
    q = np.clip(current / current.sum(), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def category_psi(reference, current):
    a, b = reference.value_counts(), current.value_counts()
    keys = a.index.union(b.index)
    return psi(a.reindex(keys, fill_value=0).to_numpy(float), b.reindex(keys, fill_value=0).to_numpy(float))


def number_psi(reference, current):
    reference, current = reference.dropna(), current.dropna()
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
    count = lambda s: np.bincount(np.searchsorted(edges, s), minlength=len(edges) + 1).astype(float)
    return psi(count(reference), count(current))


def data_drift(reference_csv, current_csv):
    a, b = load_listings(reference_csv), load_listings(current_csv)
    price = lambda d: pd.to_numeric(d["discounted_price"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                                    errors="coerce")
    return {"category": category_psi(a["main_category"], b["main_category"]),
            "rating": number_psi(a["rating"], b["rating"]),
            "price": number_psi(price(a), price(b))}


def statistical_tests(reference_csv, current_csv):
    """KS test (numbers), chi-square test and KL divergence (categories)."""
    a, b = load_listings(reference_csv), load_listings(current_csv)
    out = {}
    for name in ["rating", "discounted_price"]:
        number = lambda d: pd.to_numeric(d[name].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                                         errors="coerce").dropna()
        test = ks_2samp(number(a), number(b))
        out[f"KS {name}"] = {"statistic": float(test.statistic), "p_value": float(test.pvalue)}
    table = pd.concat([a["main_category"].value_counts(), b["main_category"].value_counts()],
                      axis=1).fillna(0).to_numpy(float).T
    chi = chi2_contingency(table)
    out["chi-square category"] = {"statistic": float(chi.statistic), "p_value": float(chi.pvalue)}
    p, q = (np.clip(row / row.sum(), 1e-4, None) for row in table)
    out["KL category"] = {"statistic": float(np.sum(p * np.log(p / q))), "p_value": None}
    return out


def adwin_changes(values):
    """Positions in a stream where ADWIN sees the average change."""
    detector, changes = ADWIN(), []
    for i, value in enumerate(values):
        detector.update(value)
        if detector.drift_detected:
            changes.append(i)
    return changes


def evidently_report(reference_csv, current_csv):
    """Write an Evidently data drift report to reports/drift.html."""
    def table(path):
        d = load_listings(path)
        number = lambda c: pd.to_numeric(d[c].astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
        return pd.DataFrame({"category": d["main_category"], "rating": d["rating"],
                             "rating_count": d["rating_count"], "price": number("discounted_price"),
                             "description_length": d["about_product"].fillna("").str.len()})
    a, b = table(reference_csv), table(current_csv)
    shape = DataDefinition(categorical_columns=["category"],
                           numerical_columns=["rating", "rating_count", "price", "description_length"])
    result = Report([DataDriftPreset()]).run(Dataset.from_pandas(b, data_definition=shape),
                                             Dataset.from_pandas(a, data_definition=shape))
    os.makedirs(REPORTS, exist_ok=True)
    path = os.path.join(REPORTS, "drift.html")
    result.save_html(path)
    return path


def track(run_name, params, metrics, files=()):
    """Record a run in MLflow (view with: mlflow ui --backend-store-uri sqlite:///mlflow.db)."""
    mlflow.set_tracking_uri("sqlite:///" + os.path.join(TRACKING, "mlflow.db").replace(os.sep, "/"))
    if mlflow.get_experiment_by_name("recommender") is None:
        mlflow.create_experiment("recommender", artifact_location=Path(TRACKING, "mlruns").as_uri())
    mlflow.set_experiment("recommender")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in metrics.items()})
        for path in files:
            mlflow.log_artifact(path)


# ---------- quality ----------
def held_out(rec, seed=42):
    """One hidden product per reviewer who has 2 or more items: [(user, hidden, others)]."""
    products = {}
    for pid, users in zip(rec.listings["product_id"], rec.listings["user_id"]):
        for user in split_ids(users):
            products.setdefault(user, {})[rec.family_of[pid]] = pid
    rng = np.random.default_rng(seed)
    pairs = []
    for user in sorted(products):
        ids = [products[user][f] for f in sorted(products[user])]
        if len(ids) >= 2:
            hidden = ids[rng.integers(len(ids))]
            pairs.append((user, hidden, [p for p in ids if p != hidden]))
    return pairs


def score(rec, pairs, k=10):
    """Recall@k and NDCG@k on the hidden products, which are removed before fitting."""
    if not pairs:
        return None
    train = {u: set(h) for u, h in rec.histories.items()}
    for user, hidden, _ in pairs:
        train.get(user, set()).discard(rec.family_of.get(hidden))
    recall, ndcg = [], []
    try:
        rec.fit_collaborative(train)
        for _, hidden, others in pairs:
            history = sorted({rec.family_of[p] for p in others if p in rec.family_of})
            ranked = rec._rank(history, "hybrid", k)
            target = rec.family_of.get(hidden)  # unknown to an old model: a miss
            hit = target in ranked
            recall.append(float(hit))
            ndcg.append(1 / np.log2(ranked.index(target) + 2) if hit else 0.0)
    finally:
        rec.fit_collaborative(rec.histories)
    return {"recall@10": float(np.mean(recall)), "ndcg@10": float(np.mean(ndcg)), "test_users": len(pairs)}


def coverage_and_diversity(rec, k=10):
    """Coverage: share of items ever recommended. Diversity: share of distinct sub-categories in a list."""
    seen, diversity = set(), []
    subcategory = rec.items["category"].fillna("").to_numpy()
    for item in range(len(rec.items)):
        top = rec._rank([item], "hybrid", k)
        seen.update(top)
        diversity.append(len(set(subcategory[top])) / max(len(top), 1))
    return {"coverage": len(seen) / len(rec.items), "diversity": float(np.mean(diversity))}


def usage():
    path = os.path.join(LOGS, "interactions.csv")
    if not os.path.exists(path):
        return None
    log = pd.read_csv(path, parse_dates=["time"])
    weekly = log.groupby([log["time"].dt.strftime("%G-W%V"), "event"]).size().unstack(fill_value=0)
    for name in ["view", "recommendation_click", "search", "search_click", "buy_click"]:
        if name not in weekly:
            weekly[name] = 0
    opened = weekly["view"] + weekly["recommendation_click"] + weekly["search_click"]
    weekly["click_through_rate"] = (weekly["recommendation_click"] / opened.replace(0, np.nan)).fillna(0).round(3)
    weekly["buy_click_rate"] = (weekly["buy_click"] / opened.replace(0, np.nan)).fillna(0).round(3)
    return log, weekly


def interest_drift(log, listings, minimum=100):
    """Did the categories people open change between the older and newer half of the log?"""
    category = dict(zip(listings["product_id"], listings["main_category"]))
    seen = log.sort_values("time", kind="stable")["product_id"].map(category).dropna()
    if len(seen) < minimum:
        return None
    half = len(seen) // 2
    return category_psi(seen.iloc[:half], seen.iloc[half:])


# ---------- retraining and rollback ----------
def retrain(data_csv, canary=False):
    reg = registry()
    if reg.get("canary"):
        print("A canary is running. Run promote or abort first.")
        return False
    canary = canary and reg["current"] is not None
    version = 1 + max([v["version"] for v in reg["versions"]], default=0)
    os.makedirs(MODELS, exist_ok=True)
    shutil.copy(data_csv, version_file(version, "csv"))
    candidate = Recommender(version_file(version, "csv"))
    with open(version_file(version, "pkl"), "wb") as f:
        pickle.dump(candidate, f)

    pairs = held_out(candidate)  # both models are tested on the same hidden products
    new = score(candidate, pairs)
    old = score(load_model(reg["current"]), pairs) if reg["current"] else None
    promote = reg["current"] is None or (new is not None and new["ndcg@10"] >= old["ndcg@10"] - TOLERANCE)

    with open(data_csv, "rb") as f:
        fingerprint = hashlib.sha256(f.read()).hexdigest()[:12]
    reg["versions"].append({"version": version, "created": datetime.now().isoformat(timespec="seconds"),
                            "data_hash": fingerprint, "items": len(candidate.items),
                            "metrics": new, "promoted": bool(promote)})
    if promote and canary:
        reg["canary"] = version
    elif promote:
        _make_current(reg, version)
    save_registry(reg)
    print(f"New v{version}: {new}")
    if old:
        print(f"Current model on the same test: {old}")
    if promote and canary:
        print(f"v{version} is a canary for {CANARY_SHARE:.0%} of visitors. Restart the website.")
    else:
        print(f"v{version} promoted" if promote else f"v{version} rejected; still using v{reg['current']}")
    track(f"retrain-v{version}", {"version": version, "data_hash": fingerprint, "promoted": promote,
                                  "canary": canary, "alpha": candidate.alpha},
          new or {}, [version_file(version, "pkl")])
    return promote


def _make_current(reg, version):
    if reg["current"]:
        reg["history"].append(reg["current"])
    reg["current"] = version


def finish_canary(promote):
    reg = registry()
    version = reg.pop("canary", None)
    if version is None:
        print("No canary is running.")
        return False
    if promote:
        _make_current(reg, version)
    save_registry(reg)
    print(f"v{version} {'promoted' if promote else 'cancelled'}. Restart the website.")
    return True


def rollback():
    reg = registry()
    if not reg["history"]:
        print("No earlier version to roll back to.")
        return False
    reg.pop("canary", None)
    reg["current"] = reg["history"].pop()
    save_registry(reg)
    print(f"Now using v{reg['current']}. Restart the website to load it.")
    return True


def report_drift(values):
    for name, value in values.items():
        print(f"{name:10s} PSI {value:.3f}  {'CHANGED' if value > PSI_LIMIT else 'ok'}")
    if any(v > PSI_LIMIT for v in values.values()):
        print("Drift found. Check what changed before retraining.")


def monitor():
    reg = registry()
    if not reg["current"]:
        print("No model yet. Run: python mlops.py retrain amazon.csv")
        return
    rec = load_model(reg["current"])
    quality = {**(score(rec, held_out(rec)) or {}), **coverage_and_diversity(rec)}
    print(f"Version v{reg['current']}")
    for name, value in quality.items():
        print(f"  {name}: {round(value, 4)}")
    os.makedirs(LOGS, exist_ok=True)
    path = os.path.join(LOGS, "quality.csv")
    row = {"time": datetime.now().isoformat(timespec="seconds"), "version": reg["current"], **quality}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

    track(f"monitor-v{reg['current']}", {"version": reg["current"]}, quality)
    used = usage()
    if used is None:
        print("No website activity logged yet.")
        return
    log, weekly = used
    print("\nWebsite activity by week:")
    print(weekly.to_string())
    pages = log[log["event"].isin(["view", "recommendation_click", "search_click"])]
    changes = adwin_changes((pages["event"] == "recommendation_click").astype(int))
    print(f"ADWIN click-rate changes: {len(changes)} (in {len(pages)} page views)")
    if log["version"].notna().any():
        print("\nEvents by model version:")
        print(log.groupby(["version", "event"]).size().unstack(fill_value=0).to_string())
    shift = interest_drift(log, rec.listings)
    if shift is None:
        print("Too few product views to check for a change in interests (need 100).")
    else:
        report_drift({"interests": shift})


if __name__ == "__main__":
    args = sys.argv[1:]
    command = args[0] if args else ""
    if command == "retrain" and len(args) in (2, 3):
        retrain(args[1], canary="--canary" in args)
    elif command in ("promote", "abort"):
        finish_canary(command == "promote")
    elif command == "drift" and len(args) == 2:
        if not current_files():
            print("No model yet, so there is nothing to compare with.")
            sys.exit(0)
        reference = current_files()[1]
        report_drift(data_drift(reference, args[1]))
        for name, r in statistical_tests(reference, args[1]).items():
            p = "" if r["p_value"] is None else f"  p={r['p_value']:.3g}"
            print(f"{name:22s} {r['statistic']:.3f}{p}")
        print("Evidently report:", evidently_report(reference, args[1]))
    elif command == "monitor":
        monitor()
    elif command == "versions":
        reg = registry()
        for v in reg["versions"]:
            mark = "*" if v["version"] == reg["current"] else " "
            print(mark, f"v{v['version']}", v["created"], v["data_hash"], v["metrics"],
                  "" if v["promoted"] else "(rejected)")
    elif command == "rollback":
        rollback()
    else:
        print(__doc__)
