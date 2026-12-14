# Car Evaluation: Rule-Based Classifiers

This project compares two transparent rule-based classifiers on the UCI Car Evaluation dataset: an ID3-derived decision tree represented as root-to-leaf rules, and a custom greedy sequential-covering learner.

## Dataset

- `car.data` contains 1,728 categorical examples with six input attributes.
- Target classes: `unacc`, `acc`, `good` and `vgood`.
- Class counts: 1,210 `unacc`, 384 `acc`, 69 `good` and 65 `vgood`.

## Experiment

The comparison uses one stratified 10-fold cross-validation run with random seed 42. Both models use the same folds. Accuracy and macro-F1 are reported as mean fold scores with population standard deviations; class recall is calculated from pooled out-of-fold predictions. Rule counts and conditions per rule are fold averages.

Both classifiers and the evaluation pipeline use Python's standard library only.

## Run

From the project directory:

```powershell
python src/experiment.py --data car.data --folds 10 --seed 42 --output-dir results
```

In VS Code, select **Car Evaluation: stratified 10-fold experiment** from Run and Debug.

The script writes `results/results.json`, `results/summary.csv` and `results/predictions.csv`.

## Reported cross-validation results

| Classifier | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) | Rules per fold | Conditions per rule |
|---|---:|---:|---:|---:|
| ID3-derived path rules | 92.60% ± 2.25 pp | 83.89% ± 5.13 pp | 268.0 | 5.46 |
| Sequential covering | 91.79% ± 1.74 pp | 77.98% ± 5.94 pp | 159.1 | 5.01 |

These results describe prediction of the dataset's model-generated labels. They do not establish real-world vehicle quality, safety or consumer preference.
