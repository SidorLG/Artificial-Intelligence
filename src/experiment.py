#!/usr/bin/env python3
"""Compare two interpretable rule-based classifiers on the UCI Car Evaluation data.

The implementation uses only the Python standard library. Run from any directory:
    python src/experiment.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


FEATURES = ("buying", "maint", "doors", "persons", "lug_boot", "safety")
CLASSES = ("unacc", "acc", "good", "vgood")


def load_data(path: Path) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for line_no, fields in enumerate(csv.reader(stream), start=1):
            if not fields or all(not field.strip() for field in fields):
                continue
            row = tuple(field.strip() for field in fields)
            if len(row) != len(FEATURES) + 1:
                raise ValueError(f"Line {line_no}: expected 7 fields, found {len(row)}")
            if row[-1] not in CLASSES:
                raise ValueError(f"Line {line_no}: unknown class {row[-1]!r}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No data rows found in {path}")
    return rows


def entropy(labels: Sequence[str]) -> float:
    counts = Counter(labels)
    total = len(labels)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def majority_label(rows: Sequence[tuple[str, ...]]) -> str:
    counts = Counter(row[-1] for row in rows)
    return max(CLASSES, key=lambda label: (counts[label], -CLASSES.index(label)))


@dataclass
class TreeNode:
    prediction: str
    feature: int | None = None
    children: dict[str, "TreeNode"] | None = None


class ID3RuleTree:
    """An ID3 categorical tree whose root-to-leaf paths are IF--THEN rules."""

    def __init__(self) -> None:
        self.root: TreeNode | None = None
        self.rule_lengths: list[int] = []

    def fit(self, rows: Sequence[tuple[str, ...]]) -> "ID3RuleTree":
        if not rows:
            raise ValueError("Cannot train on an empty set")
        self.root = self._grow(list(rows), tuple(range(len(FEATURES))))
        self.rule_lengths = []
        self._collect_lengths(self.root, 0)
        return self

    def _grow(self, rows: list[tuple[str, ...]], available: tuple[int, ...]) -> TreeNode:
        fallback = majority_label(rows)
        labels = {row[-1] for row in rows}
        if len(labels) == 1 or not available:
            return TreeNode(fallback)

        parent_entropy = entropy([row[-1] for row in rows])
        gains: list[tuple[float, int]] = []
        for feature in available:
            groups: dict[str, list[tuple[str, ...]]] = defaultdict(list)
            for row in rows:
                groups[row[feature]].append(row)
            remainder = sum(
                (len(group) / len(rows)) * entropy([row[-1] for row in group])
                for group in groups.values()
            )
            gains.append((parent_entropy - remainder, feature))

        best_gain, best_feature = max(gains, key=lambda item: (item[0], -item[1]))
        if best_gain <= 1e-12:
            return TreeNode(fallback)

        groups = defaultdict(list)
        for row in rows:
            groups[row[best_feature]].append(row)
        remaining = tuple(feature for feature in available if feature != best_feature)
        children = {
            value: self._grow(group, remaining)
            for value, group in sorted(groups.items())
        }
        return TreeNode(fallback, best_feature, children)

    def _collect_lengths(self, node: TreeNode, depth: int) -> None:
        if node.feature is None or not node.children:
            self.rule_lengths.append(depth)
            return
        for child in node.children.values():
            self._collect_lengths(child, depth + 1)

    def predict_one(self, row: tuple[str, ...]) -> str:
        if self.root is None:
            raise RuntimeError("Model has not been fitted")
        node = self.root
        while node.feature is not None and node.children:
            child = node.children.get(row[node.feature])
            if child is None:
                return node.prediction
            node = child
        return node.prediction

    @property
    def rule_count(self) -> int:
        return len(self.rule_lengths)

    @property
    def mean_rule_length(self) -> float:
        return sum(self.rule_lengths) / len(self.rule_lengths) if self.rule_lengths else 0.0


@dataclass(frozen=True)
class ProductionRule:
    conditions: tuple[tuple[int, str], ...]
    label: str
    positive_support: int
    support: int

    @property
    def precision(self) -> float:
        return self.positive_support / self.support if self.support else 0.0

    @property
    def laplace_precision(self) -> float:
        return (self.positive_support + 1) / (self.support + 2)


class SequentialCoveringRules:
    """A deterministic, CN2-inspired greedy separate-and-conquer rule learner.

    For each class, it grows conjunctions of categorical tests by Laplace-smoothed
    precision, removes covered positive examples, and repeats. At prediction time,
    the matching rule with the strongest training evidence fires first.
    """

    def __init__(self) -> None:
        self.rules: list[ProductionRule] = []
        self.default_label = CLASSES[0]

    def fit(self, rows: Sequence[tuple[str, ...]]) -> "SequentialCoveringRules":
        if not rows:
            raise ValueError("Cannot train on an empty set")
        self.default_label = majority_label(rows)
        self.rules = []
        row_by_id = {index: row for index, row in enumerate(rows)}

        for label in CLASSES:
            remaining_positive = {
                index for index, row in enumerate(rows) if row[-1] == label
            }
            while remaining_positive:
                pool = [
                    index for index, row in enumerate(rows)
                    if row[-1] != label or index in remaining_positive
                ]
                covered = list(pool)
                conditions: list[tuple[int, str]] = []
                used_features: set[int] = set()
                current_quality = (len(remaining_positive) + 1) / (len(pool) + 2)

                while True:
                    current_positive = sum(row_by_id[i][-1] == label for i in covered)
                    current_negative = len(covered) - current_positive
                    if current_positive == 0 or current_negative == 0:
                        break
                    candidates: list[tuple[float, int, int, int, str, list[int]]] = []
                    for feature in range(len(FEATURES)):
                        if feature in used_features:
                            continue
                        values = sorted({row_by_id[i][feature] for i in covered})
                        for value in values:
                            subset = [i for i in covered if row_by_id[i][feature] == value]
                            positive = sum(row_by_id[i][-1] == label for i in subset)
                            if positive == 0 or not subset:
                                continue
                            laplace = (positive + 1) / (len(subset) + 2)
                            # Prefer reliable rules with more positive evidence;
                            # feature/value order resolves remaining ties.
                            candidates.append((
                                laplace, positive, -len(subset), -feature, value, subset
                            ))
                    if not candidates:
                        break
                    best = max(candidates, key=lambda item: item[:5])
                    if best[0] <= current_quality + 1e-12:
                        break
                    current_quality = best[0]
                    feature = -best[3]
                    conditions.append((feature, best[4]))
                    used_features.add(feature)
                    covered = best[5]

                if not conditions:
                    break
                positive_support = sum(row_by_id[i][-1] == label for i in covered)
                if positive_support == 0:
                    break
                rule = ProductionRule(
                    tuple(conditions), label, positive_support, len(covered)
                )
                self.rules.append(rule)
                newly_covered = {
                    i for i in covered
                    if row_by_id[i][-1] == label and i in remaining_positive
                }
                if not newly_covered:
                    break
                remaining_positive.difference_update(newly_covered)

        self.rules.sort(
            key=lambda rule: (
                rule.precision,
                rule.laplace_precision,
                rule.positive_support,
                len(rule.conditions),
                -CLASSES.index(rule.label),
            ),
            reverse=True,
        )
        return self

    def predict_one(self, row: tuple[str, ...]) -> str:
        for rule in self.rules:
            if all(row[feature] == value for feature, value in rule.conditions):
                return rule.label
        return self.default_label

    @property
    def rule_count(self) -> int:
        return len(self.rules)

    @property
    def mean_rule_length(self) -> float:
        return (
            sum(len(rule.conditions) for rule in self.rules) / len(self.rules)
            if self.rules else 0.0
        )


def stratified_folds(rows: Sequence[tuple[str, ...]], folds: int, seed: int) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row[-1]].append(index)
    smallest = min(len(groups[label]) for label in CLASSES)
    if folds < 2 or folds > smallest:
        raise ValueError(f"folds must be between 2 and the smallest class count ({smallest})")
    rng = random.Random(seed)
    result: list[list[int]] = [[] for _ in range(folds)]
    for label in CLASSES:
        indices = groups[label]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            result[position % folds].append(index)
    for fold in result:
        fold.sort()
    return result


def confusion_matrix(actual: Sequence[str], predicted: Sequence[str]) -> list[list[int]]:
    matrix = [[0 for _ in CLASSES] for _ in CLASSES]
    positions = {label: index for index, label in enumerate(CLASSES)}
    for truth, guess in zip(actual, predicted):
        matrix[positions[truth]][positions[guess]] += 1
    return matrix


def metrics(actual: Sequence[str], predicted: Sequence[str]) -> dict[str, object]:
    matrix = confusion_matrix(actual, predicted)
    total = len(actual)
    correct = sum(matrix[i][i] for i in range(len(CLASSES)))
    recalls: dict[str, float] = {}
    f1s: list[float] = []
    for index, label in enumerate(CLASSES):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(matrix[row][index] for row in range(len(CLASSES)))
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted_count if predicted_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls[label] = recall
        f1s.append(f1)
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1s) / len(f1s),
        "macro_recall": sum(recalls.values()) / len(recalls),
        "per_class_recall": recalls,
        "confusion_matrix": matrix,
    }


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)


def run_experiment(rows: list[tuple[str, ...]], folds: int, seed: int) -> tuple[dict[str, object], list[dict[str, object]]]:
    partitions = stratified_folds(rows, folds, seed)
    model_specs = (
        ("ID3-derived rules", ID3RuleTree),
        ("Sequential covering", SequentialCoveringRules),
    )
    results: dict[str, object] = {}
    prediction_rows: list[dict[str, object]] = [
        {"record_id": index + 1, "true_label": row[-1]} for index, row in enumerate(rows)
    ]

    for model_name, model_type in model_specs:
        oof_predictions = [""] * len(rows)
        fold_accuracies: list[float] = []
        fold_macro_f1s: list[float] = []
        fold_rule_counts: list[float] = []
        fold_rule_lengths: list[float] = []
        for test_indices in partitions:
            test_set = set(test_indices)
            train = [row for index, row in enumerate(rows) if index not in test_set]
            model = model_type().fit(train)
            fold_predictions = [model.predict_one(rows[index]) for index in test_indices]
            for index, prediction in zip(test_indices, fold_predictions):
                oof_predictions[index] = prediction
            fold_actual = [rows[index][-1] for index in test_indices]
            fold_metric = metrics(fold_actual, fold_predictions)
            fold_accuracies.append(float(fold_metric["accuracy"]))
            fold_macro_f1s.append(float(fold_metric["macro_f1"]))
            fold_rule_counts.append(float(model.rule_count))
            fold_rule_lengths.append(float(model.mean_rule_length))

        overall = metrics([row[-1] for row in rows], oof_predictions)
        accuracy_mean, accuracy_sd = mean_sd(fold_accuracies)
        f1_mean, f1_sd = mean_sd(fold_macro_f1s)
        results[model_name] = {
            "out_of_fold_accuracy": overall["accuracy"],
            "out_of_fold_macro_f1": overall["macro_f1"],
            "out_of_fold_macro_recall": overall["macro_recall"],
            "per_class_recall": overall["per_class_recall"],
            "confusion_matrix": overall["confusion_matrix"],
            "fold_accuracy_mean": accuracy_mean,
            "fold_accuracy_sd": accuracy_sd,
            "fold_macro_f1_mean": f1_mean,
            "fold_macro_f1_sd": f1_sd,
            "mean_rules_per_fold": sum(fold_rule_counts) / folds,
            "mean_conditions_per_rule": sum(fold_rule_lengths) / folds,
        }
        for index, prediction in enumerate(oof_predictions):
            prediction_rows[index][model_name] = prediction

    report: dict[str, object] = {
        "dataset": "UCI Car Evaluation",
        "records": len(rows),
        "features": list(FEATURES),
        "classes": list(CLASSES),
        "class_counts": dict(Counter(row[-1] for row in rows)),
        "folds": folds,
        "seed": seed,
        "evaluation": "one-pass stratified k-fold out-of-fold predictions",
        "algorithms": results,
    }
    return report, prediction_rows


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=project_root / "data" / "car.data")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=project_root / "results")
    args = parser.parse_args()

    rows = load_data(args.data)
    report, predictions = run_experiment(rows, args.folds, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("algorithm", "OOF accuracy", "OOF macro-F1", "mean rules/fold", "mean conditions/rule"))
        for name, values in report["algorithms"].items():
            writer.writerow((name, values["out_of_fold_accuracy"], values["out_of_fold_macro_f1"],
                             values["mean_rules_per_fold"], values["mean_conditions_per_rule"]))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
