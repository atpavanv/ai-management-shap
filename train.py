"""Train a small reproducible project-outcome model and write an offline report."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
FEATURES = (
    "Schedule adherence", "Budget control", "Scope stability", "Test coverage",
    "Team availability", "Risk mitigation", "Stakeholder support", "Task completion",
)
SEED = 42


def simulate(seed=SEED):
    """Generate 400 fictional project snapshots. Every input is on a 0–100 scale."""
    rng = np.random.default_rng(seed)
    # A shared project effect makes the eight indicators moderately correlated.
    base = rng.normal(66, 9, size=(400, 1))
    scores = np.rint(np.clip(base + rng.normal(0, 16, size=(400, 8)), 0, 100))
    x = (scores - 65) / 20
    weights = np.array([.68, .58, .25, .32, .26, .41, .25, .63])
    # A schedule slip hurts more when little work has been completed.
    interaction = (scores[:, 0] < 55) & (scores[:, 7] < 60)
    log_odds = x @ weights - 1.15 * interaction
    success = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    return scores.astype(np.float32), success


def split(seed=SEED):
    order = np.random.default_rng(seed + 1).permutation(400)
    return order[:320], order[320:]


def explain(seed=SEED):
    x, y = simulate(seed)
    train, test = split(seed)
    training = xgb.DMatrix(x[train], label=y[train], feature_names=list(FEATURES), nthread=1)
    holdout = xgb.DMatrix(x[test], feature_names=list(FEATURES), nthread=1)
    model = xgb.train(
        {"objective": "binary:logistic", "max_depth": 3, "eta": .08, "seed": seed,
         "min_child_weight": 4, "tree_method": "hist", "nthread": 1},
        training, num_boost_round=45,
    )
    probability = model.predict(holdout)
    margin = model.predict(holdout, output_margin=True)
    shap = model.predict(holdout, pred_contribs=True)
    # Contributions add in log-odds space. The last column is the base value.
    np.testing.assert_allclose(shap.sum(axis=1), margin, atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(1 / (1 + np.exp(-margin)), probability, atol=1e-6)
    rows = [
        {"id": int(idx + 1), "kpis": x[idx].astype(int).tolist(), "label": int(y[idx]),
         "score": float(probability[i]), "impact": shap[i, :-1].tolist(),
         "bias": float(shap[i, -1]), "margin": float(margin[i])}
        for i, idx in enumerate(test)
    ]
    return {
        "seed": seed, "features": list(FEATURES), "train": len(train), "rows": rows,
        "brier": float(np.mean((probability - y[test]) ** 2)),
        "baseline_brier": float(np.mean((float(y[train].mean()) - y[test]) ** 2)),
        "train_rate": float(y[train].mean()),
    }


def render(report, path):
    template = (ROOT / "report.html").read_text(encoding="utf-8")
    encoded = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("/*REPORT_DATA*/null", encoded), encoding="utf-8")


def export_csv(report, path):
    """Write one held-out prediction per row, with SHAP values in log-odds."""
    names = [feature.lower().replace(" ", "_") for feature in report["features"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "seed", "project_id", "outcome", "probability", "bias", "margin",
            *names, *(f"shap_{name}" for name in names),
        ])
        for row in report["rows"]:
            writer.writerow([
                report["seed"], row["id"], row["label"], row["score"],
                row["bias"], row["margin"], *row["kpis"], *row["impact"],
            ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=ROOT / "examples" / "inspection.html",
                        help="Destination of the offline HTML report")
    parser.add_argument("--csv", type=Path, metavar="PATH",
                        help="Also export held-out scores, indicators and SHAP values")
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 2**31 - 1:
        parser.error("--seed must be between 0 and 2147483647")
    if args.csv and args.csv.resolve() == args.output.resolve():
        parser.error("--csv and --output must use different files")
    for path in (args.output, args.csv):
        if path and path.resolve() in {ROOT / "report.html", ROOT / "train.py"}:
            parser.error(f"refusing to overwrite source file: {path}")
    report = explain(args.seed)
    render(report, args.output)
    if args.csv:
        export_csv(report, args.csv)
        print(args.csv)
    n = len(report["rows"])
    hits = sum((r["score"] >= .5) == r["label"] for r in report["rows"])
    print(f"Seed {args.seed} | {n} synthetic test cases | {hits} correct at 0.50")
    print(f"Brier score {report['brier']:.4f} | Constant baseline {report['baseline_brier']:.4f}")
    print(args.output)


if __name__ == "__main__":
    main()
