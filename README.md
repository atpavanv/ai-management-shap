# Explaining project outcomes with XGBoost and SHAP

[Download the offline report](https://github.com/atpavanv/ai-management-shap/raw/refs/heads/main/examples/inspection.html) · [Training code](train.py) · [Model checks](test_train.py)

Project 168 has strong stakeholder support and a high risk mitigation score. Why does the model give it only a **27.1%** chance of success? Schedule adherence contributes −1.742 to the log-odds. That outweighs the combined +1.013 from those two strengths. You can inspect the other five indicators in the report.

This educational demo uses 400 synthetic projects. It trains a binary classifier on 320 records and explains each of the 80 held-out predictions with TreeSHAP. No project reports or trained weights are required.

![Offline report showing Project 168 and the eight factors behind its score](preview.png)

## Explore the report

Save [inspection.html](examples/inspection.html) using **Download raw file** and open it in a browser. The file contains its own data and works offline.

1. Start with **Project 168**. Compare the direction and magnitude of the eight bars.
2. Select **Inspect a mistake** to see a case where the decision differs from the simulated outcome.
3. Select **Closest call** and move the threshold. Watch the false positives and false negatives change while the probability stays fixed.

## Run locally

Use Python 3.11 or 3.12. The CPU package targets Linux x86-64 and Windows x64. On other platforms, use the same version of `xgboost` in place of `xgboost-cpu` in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/atpavanv/ai-management-shap.git
cd ai-management-shap
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell uses .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
```

The default run rebuilds `examples/inspection.html` with seed 42. To compare another split and inspect the same predictions in a spreadsheet, write both outputs to a separate directory.

```bash
python train.py --seed 71 --output outputs/run71/report.html --csv outputs/run71/holdout.csv
```

Each CSV row contains the seed, project ID, simulated outcome, predicted probability, base value, raw margin, eight input scores and eight matching `shap_*` columns. [Export tests](test_export.py) compare each row with its HTML counterpart.

## Evaluate the predictions

A shared project effect correlates the eight indicators. The simulated outcome depends on a weighted combination of the scores, an interaction between schedule adherence and completion, and random variation. The split happens before training.

| Seed 42 on held-out data | Result |
| --- | ---: |
| Correct decisions at a threshold of 0.50 | 58 / 80 (72.5%) |
| False positives | 14 |
| False negatives | 8 |
| Model Brier score | 0.1894 |
| Constant baseline Brier score | 0.2527 |

The baseline predicts the training success rate for every project. A lower Brier score means a smaller mean squared probability error. These numbers describe one synthetic run. Using this model for real project decisions would require independent validation on representative data.

## Check an explanation

For each prediction, the base value plus all eight SHAP contributions equals the raw margin. Applying the logistic function to that margin recovers the probability. The tests check both identities for every held-out case and confirm that the training and test sets are disjoint.

SHAP explains how the fitted model uses an indicator. It cannot establish how changing that indicator would affect a real project.
