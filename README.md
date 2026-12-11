# BD-PhishNet

**BD-PhishNet: A Localized Dataset and Comparative Analysis for Phishing URL Detection**

Authors: Md. Imrul Kayes and Md. Shareare Pervez Opi
Department of Computer Science and Engineering, American International University–Bangladesh (AIUB), Dhaka.

A 12,000-URL dataset (6,000 phishing / 6,000 legitimate) with a flagged
Bangladesh-localized subset of 1,038 URLs, plus a comparison of six
classifiers using 33 lexical URL features. Data collected 12 December 2026.
No live phishing site was visited; only URL strings were analyzed.

> ⚠️ The dataset contains real phishing URLs from public feeds. Do not visit
> them. They are released for defensive research only.

## Headline findings

- Of 732,309 deduplicated phishing URLs screened from global feeds, only
  **433** carried a Bangladesh-localized signal — localized coverage in
  global feeds is very thin.
- Full-URL test: Random Forest / Gradient Boosting / XGBoost F1 = 1.000,
  but this is inflated by collection bias (legitimate URLs are bare
  domains, phishing URLs carry long paths).
- Host-only control (15 features): **XGBoost accuracy 0.951, F1 = 0.950**;
  Random Forest 0.943 / 0.942. This is the honest headline number.
- Train on general → test on Bangladesh-localized: RF & Gradient Boosting
  perfect (full features), Logistic Regression recall 0.968.

## Data sources

- Phishing: [Phishing.Database](https://github.com/Phishing-Database/Phishing.Database)
  active-links feed (789,054 lines at access) + [OpenPhish](https://openphish.com)
  free feed (300 URLs). PhishTank was unreachable and URLhaus required an
  auth key, so neither was used.
- Legitimate: [Tranco](https://tranco-list.eu) top-1M list (file dated
  10 December 2026, downloaded 12 December 2026) — all 605 `.bd` domains
  plus a sample from the top 100,000 ranks.
- A phishing URL is flagged `localized_bd` if its host ends in `.bd`, has a
  `bd`-lookalike host pattern, or contains a token matching a curated list
  of Bangladeshi brands/place names (token-level matching).

## Files

| Path | Contents |
|---|---|
| `bd_phishnet_dataset.csv` | Full 12,000-URL dataset with labels, `localized_bd` flag, source |
| `bd_localized_subset.csv` | 1,038 Bangladesh-localized URLs (433 phishing / 605 legitimate) |
| `build_dataset.py` | Dataset construction from the feeds above |
| `run_experiments.py` | 33 lexical features, 6 models, main/localized/host-only/generalization settings (`--extra` adds host-only + generalization) |
| `results/results.json` | Full experiment output |
| `results/model_metrics.csv` | Per-model metrics |
| `results/dataset_stats.json` | Dataset statistics |
| `figures/` | ROC and feature-importance plots |
| `paper/bd-phishnet.tex` | IEEE conference paper source (IEEEtran) |
| `BANGLA-SUMMARY.md` | Bangla summary for the authors |

## Reproduce

```bash
pip install pandas numpy scikit-learn xgboost matplotlib
python build_dataset.py      # rebuilds the dataset from public feeds
python run_experiments.py --extra
```

Note: feeds change daily, so a rebuild will not reproduce the exact
12 December 2026 snapshot; the released CSVs are the snapshot used in the paper.

## Citation

If you use this dataset, please cite the paper (details to be added after
publication) and link this repository:
https://github.com/md-imrul-kayes/BD-PhishNet
