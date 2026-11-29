"""Fit all models, compute feature effects and store scores, curves and plots.

Usage::

    uv run python scripts/run_experiment.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from iml_feature_effects import Dataset, PartialDependence, load_diamonds, load_white_wine_quality
from iml_feature_effects.models import make_tree

RESULTS = Path("results")
SEED = 0
TEST_SIZE = 0.25


def evaluate_selected_trees(
    dataset: Dataset,
    feature: str,
    good_fit_depth: int,
    *,
    encode_diamonds_categories: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the selected trees and explain one feature for each fitted tree."""
    # Reproduce the holdout used by evaluate_tree_depths.
    X_dev, X_test, y_dev, y_test = train_test_split(
        dataset.X, dataset.y, test_size=TEST_SIZE, random_state=SEED
    )
    effect = PartialDependence()
    score_rows, curves = [], []
    for fit, depth in [("underfit", 1), ("good_fit", good_fit_depth), ("overfit", None)]:
        tree = make_tree(depth, encode_diamonds_categories=encode_diamonds_categories, seed=SEED)
        tree.fit(X_dev, y_dev)
        predictions = tree.predict(X_test)
        depth_label = "unrestricted" if depth is None else str(depth)
        score_rows.append(
            {
                "dataset": dataset.name,
                "fit": fit,
                "max_depth": depth_label,
                "train_r2": r2_score(y_dev, tree.predict(X_dev)),
                "test_r2": r2_score(y_test, predictions),
                "test_mae": mean_absolute_error(y_test, predictions),
            }
        )

        # Explain the same fitted tree. Using the same reference rows also gives
        # every tree in this dataset the same partial dependence grid.
        curve = effect.explain(tree, X_test, feature)
        curves.append(curve.assign(dataset=dataset.name, feature=feature, model=f"{fit} ({depth_label})"))
    return pd.DataFrame(score_rows), pd.concat(curves, ignore_index=True)


def plot_curves(curves: pd.DataFrame, dataset: str, path: Path) -> None:
    """One panel per feature, one line per model."""
    data = curves[curves["dataset"] == dataset]
    features = data["feature"].unique()
    fig, axes = plt.subplots(1, len(features), figsize=(6 * len(features), 4), squeeze=False)
    for ax, feature in zip(axes[0], features, strict=True):
        for model, curve in data[data["feature"] == feature].groupby("model", sort=False):
            ax.plot(curve["value"], curve["effect"], marker=".", label=model)
        ax.set_xlabel(feature)
        ax.set_ylabel("centered partial dependence")
    axes[0][0].legend()
    fig.suptitle(dataset)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    '''before
    scores, curves = evaluate(
        datasets=[(load_bike_sharing(), ["hour", "temp", "humidity"])],
        models=get_models(seed=SEED),
        effect=PartialDependence(),
        properties=[Roughness()],
        seed=SEED,
    )'''

    # The development-set depth sweep selected a different intermediate depth for each dataset.
    diamond_scores, diamond_curves = evaluate_selected_trees(
        load_diamonds(), "carat", 16, encode_diamonds_categories=True
    )
    wine_scores, wine_curves = evaluate_selected_trees(load_white_wine_quality(), "alcohol", 4)
    scores = pd.concat([diamond_scores, wine_scores], ignore_index=True)
    curves = pd.concat([diamond_curves, wine_curves], ignore_index=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)
    for dataset in curves["dataset"].unique():
        plot_curves(curves, dataset, RESULTS / f"effects_{dataset}.png")
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
