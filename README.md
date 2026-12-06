# NASA Nearest Earth Objects: Binary Classification

Predicting whether a near-Earth object is flagged as **potentially hazardous** from a handful of
orbital and physical measurements, with a leakage-safe evaluation setup.

**Report:** [nasa_report.pdf](nasa_report.pdf)
**Notebook:** [final-nasa.ipynb](final-nasa.ipynb)

## Summary

- **Task:** binary classification of `hazardous` (about 9.7% of rows are positive)
- **Data:** NASA Nearest Earth Objects (`neo_v2.csv`), 90,836 rows covering 27,423 unique asteroids
- **Models:** majority-class baseline, logistic regression, random forest, CatBoost
- **Feature sets:** 3 base features, and base plus 5 engineered features
- **Selected model:** CatBoost on base + engineered features (chosen on validation F1)

## Evaluation design

- **Grouped split by asteroid `id`:** 70% train / 15% validation / 15% test. Each asteroid appears in
  exactly one part, so repeated approaches of the same object cannot leak across splits.
- **Hyperparameters** are chosen by PR-AUC (average precision), which does not depend on the threshold.
- **Decision threshold** is tuned on validation data to maximise F1.
- **Class imbalance** is handled with balanced class weights.
- **The test set is used once**, at the end. The final model is picked by validation F1.

## Engineered features

| Feature | Meaning |
|---|---|
| `log_miss_distance`, `log_relative_velocity` | Log transforms of skewed columns |
| `log_kinetic_energy` | log(diameter³ × velocity²), an impact-energy proxy |
| `min_miss_distance_id` | Smallest recorded miss distance of the same asteroid, a rough proxy for the missing MOID variable |
| `n_approaches_id` | Number of recorded approaches of the asteroid |

These use only input columns, never the label.

## Results (test set, 13,990 rows)

| Feature set | Model | Threshold | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|
| Base + engineered | **CatBoost** | 0.88 | 0.812 | 0.549 | **0.655** | 0.777 |
| Base + engineered | Random forest | 0.75 | 0.600 | 0.684 | 0.639 | 0.757 |
| Base + engineered | Logistic regression | 0.60 | 0.366 | 0.785 | 0.500 | 0.408 |
| Base | CatBoost | 0.72 | 0.319 | 0.856 | 0.464 | 0.488 |
| Base | Random forest | 0.61 | 0.314 | 0.952 | 0.472 | 0.480 |
| Base | Logistic regression | 0.59 | 0.303 | 0.760 | 0.433 | 0.295 |
| n/a | Majority baseline | n/a | 0.000 | 0.000 | 0.000 | 0.095 |

Selected model test accuracy: 0.945. The majority baseline already reaches 0.905 accuracy, so
accuracy is not a useful metric here and the report focuses on precision, recall, F1 and PR-AUC.

**Main findings**

- Feature engineering helped every model. CatBoost test F1 rose from 0.464 to 0.655.
- `absolute_magnitude` (brightness, a proxy for size) is the most important feature in every model.
  `min_miss_distance_id` is the second most important in the engineered feature set.
- The engineered features mostly raised precision at the cost of recall, so choose the model and
  threshold according to whether false alarms or missed hazards matter more to you.

## Dataset

Source: [NASA - Nearest Earth Objects on Kaggle](https://www.kaggle.com/datasets/sameepvani/nasa-nearest-earth-objects),
derived from NASA/JPL data (https://cneos.jpl.nasa.gov/). The data file is not stored in this
repository. Download `neo_v2.csv` from the link above.

## How to run

**On Kaggle (easiest):** create a notebook, add the dataset above, upload `final-nasa.ipynb`, run all.

**Locally:**

```bash
git clone https://github.com/lianaphoenix/NASA-Nearest-Earth-Objects-Binary-Classification.git
cd NASA-Nearest-Earth-Objects-Binary-Classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The notebook looks for the CSV under `/kaggle/input`. Outside Kaggle, put `neo_v2.csv` next to the
notebook and add this line at the top of the first code cell:

```python
CSV_PATH = "neo_v2.csv"
```

Then run `jupyter notebook final-nasa.ipynb`. Seeds are fixed (`SEED = 42`). If the random forest and
CatBoost searches are slow, lower `N_RF_ITER` and `N_CAT_TRIALS` in the first cell.

## Limitations

- The `hazardous` label comes from NASA's own rule, which depends on size and orbit closeness
  (MOID), and MOID is not in this dataset. The model therefore approximates a known rule rather than
  discovering new physics.
- Results come from a single grouped split and a single seed, with no confidence intervals.
- Thresholds are tuned for F1; other costs of false alarms and misses would give different thresholds.

## License

Code is released under the [MIT License](LICENSE). The underlying data belongs to NASA/JPL, so please
cite the original source.

## Author

Liana · [GitHub](https://github.com/lianaphoenix)
