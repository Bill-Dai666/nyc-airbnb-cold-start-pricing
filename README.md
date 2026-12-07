# Pricing New Airbnb Listings in New York City

Cold-start price prediction for new NYC Airbnb listings. We predict ln(price) from listing attributes and text, and compare two final candidates, **RF + text** and **Avg(RF, LightGBM) + text**, evaluated separately for long-term rentals (minimum stay of 30 nights or more), short-term rentals, and all listings combined (one model is trained on all listings; rental length is only a feature and a reporting segment).

## Design
- **Stage A (validation):** train on March 2026 (21,165 listings), predict new June listings (2,369).
- **Stage B (final test):** train on March + June (42,364), predict new September listings (1,369). Scored once, after the specification was frozen.
- **Text correction:** Ridge on TF-IDF of title and description, trained on out-of-fold residuals of the base model.
- **Average:** equal-weight mean in log space of the RF and LightGBM predictions, each with its own text correction.
- **Inference:** 2,000-resample host-cluster bootstrap, paired differences.

## Main result (September, combined log RMSE; lower is better)
| Model | Log RMSE | MAE ($) |
|---|---|---|
| Baseline (hierarchical median by tier) | 0.5101 | 112.8 |
| RF | 0.4402 | 98.6 |
| LightGBM | 0.4341 | 98.0 |
| RF + text | 0.4289 | 95.2 |
| **Avg(RF, LightGBM) + text** | **0.4218** | **94.1** |

Avg + text beats RF + text by 0.0071 log RMSE (95% CI 0.0009 to 0.0138). The gap is significant for long-term rentals and not significant for short-term rentals. See `figures/` and `report/` for all categories and both stages.

## Repository layout
| Folder | Content |
|---|---|
| `data/` | `clean_all.csv` (cleaned data), `text_stoplist.txt` |
| `01_data_cleaning/` | `clean.py` (raw snapshots to `clean_all.csv`), `common.py`, `cleaning_report.json` |
| `02_baseline/` | hierarchical-median baseline |
| `03_ridge_lasso/` | Ridge and Lasso notebook |
| `04_random_forest/` | RF tuning and forward-addition notebook |
| `05_lightgbm/` | LightGBM notebook, tuned parameters and feature list |
| `06_text_analysis/` | text cleaning and TF-IDF residual correction, RF and LightGBM text checks |
| `07_final_pipeline/` | unified Stage A/B pipeline, evaluation, sensitivity check, figures |
| `results/` | metrics, paired differences, test predictions, folds, out-of-fold predictions |
| `figures/` | figures and result tables (csv) |
| `report/` | LaTeX source of the project report (needs the PNGs from `report_figs/` placed in a `figures/` folder) |
| `report_figs/` | all figures made for the report (fig_* are in the report, extra_* were cut from it) (made by `07_final_pipeline/make_report_figures.py`) |

## Setup
```
pip install -r requirements.txt
```
Use scikit-learn 1.6.1. Group fold assignment differs across scikit-learn versions, so the pipeline uses its own deterministic, group-balanced folds (`07_final_pipeline/spec.json`, seed 42).

## Reproduce (run from the repository root)
1. Baseline: `python 02_baseline/baseline.py --data data/clean_all.csv --include-test`
2. Ridge, Lasso, RF, LightGBM: run the notebooks in `03` to `05` (written for Colab; edit the data path in the first cells).
3. Stage A: `python -I 07_final_pipeline/run_stage.py --stage A`
4. Stage B: `python -I 07_final_pipeline/run_stage.py --stage B --confirm-spec-frozen`
5. Metrics and paired differences: `python -I 07_final_pipeline/evaluate_final.py A` and `python -I 07_final_pipeline/evaluate_final.py B`
6. Figures and tables: first `python -I 07_final_pipeline/rf_forward_order.py` (refits the RF forward addition in the common group order for Figure A.3), then `python -I 07_final_pipeline/make_figures.py` and `python -I 07_final_pipeline/make_report_figures.py` (the second one reads the teammates result files in `team_results/`; the missing-value figure needs the raw March snapshot at `raw/26_3_1.csv` or `RAW_MARCH`)
6b. Map figures: `python -I 07_final_pipeline/make_map_figures.py` (borough and ZIP boundaries in `data/geo/`, from github.com/dwillis/nyc-maps and github.com/fedhere/PUI2015_EC)
7. RF-initial sensitivity: `python -I 07_final_pipeline/rf_initial.py A` (and `B`), then `python -I 07_final_pipeline/sens_rf_initial.py`

Stage A took about 4 minutes in our run. Stage B refuses to run without `--confirm-spec-frozen`.

## Raw data (optional)
`clean_all.csv` is included, so the raw snapshots are only needed to rerun cleaning. Download the three snapshots (`26_3_1.csv`, `26_6_1.csv`, `26_9_1.csv`, about 240 MB in total) from Inside Airbnb (https://insideairbnb.com/get-the-data/), New York City, then run:
```
python 01_data_cleaning/clean.py --input-dir <folder with the csv files> --out-dir <output folder>
```
`clean.py` also needs `langdetect`.

## Notes
- `clean_all.csv` is about 50 MB, which triggers a GitHub size warning on push but is accepted. Git LFS is optional.
- Data file md5: `65679597f8bf04b38f410197bded5771`.

## License
MIT for the code (see `LICENSE`).
