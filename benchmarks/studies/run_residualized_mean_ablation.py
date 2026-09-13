"""Compare raw and mean-residualized distributional split criteria on real data.

The residualized variants use out-of-fold LightGBM predictions on the training
set and the matching fold-model ensemble on the test set. Forests are fitted to
the out-of-fold residuals; scoring against test residuals is exactly equivalent
to translating each predicted residual distribution by its LightGBM mean.
"""

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
from loguru import logger

from benchmarks.real_datasets import make_real_dataset
from benchmarks.results_io import write_json_result
from benchmarks.studies.run_ablation import _criterion_factory, _scores
from drforest.forest import DistributionalRandomForest
from drforest.metrics import rmse

STUDY_NAME = "run_residualized_mean_ablation"
DEFAULT_CRITERIA = ("mmd_rff", "sliced_wasserstein", "centered_sliced_wasserstein")


def _cross_fitted_lightgbm_mean(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    seed: int,
    n_folds: int,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from lightgbm import LGBMRegressor
        from sklearn.model_selection import KFold
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency is present in the benchmark environment
        raise ModuleNotFoundError("this study requires the Pixi bench environment with lightgbm") from exc

    if not 2 <= n_folds <= X_train.shape[0]:
        raise ValueError(f"n_folds must be between 2 and {X_train.shape[0]}; got {n_folds}")

    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.empty_like(Y_train, dtype=np.float64)
    test_sum = np.zeros((X_test.shape[0], Y_train.shape[1]), dtype=np.float64)

    for output in range(Y_train.shape[1]):
        y = Y_train[:, output]
        for fold, (fit_idx, heldout_idx) in enumerate(splitter.split(X_train)):
            model = LGBMRegressor(
                objective="regression",
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=20,
                reg_lambda=1.0,
                verbosity=-1,
                n_jobs=1,
                random_state=seed + fold,
            )
            model.fit(X_train[fit_idx], y[fit_idx])
            oof[heldout_idx, output] = model.predict(X_train[heldout_idx])
            test_sum[:, output] += model.predict(X_test) / n_folds

    return oof, test_sum


def _mean_scores(Y_pred: np.ndarray, Y_true: np.ndarray) -> dict[str, float]:
    error = Y_pred - Y_true
    componentwise_absolute = np.mean(np.abs(error), axis=0)
    return {
        "RMSE": rmse(Y_true, Y_pred),
        "energy": float(np.mean(np.linalg.norm(error, axis=1))),
        "CRPS": float(np.mean(componentwise_absolute)),
    }


def _fit_forest(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    criterion: str,
    model_seed: int,
    n_trees: int,
    n_features: int,
    sliced_projections: int,
    max_cutpoints: int | None,
    honesty_fraction: float,
):
    forest = DistributionalRandomForest(
        criterion_factory=_criterion_factory(criterion, n_features, sliced_projections),
        random_state=model_seed,
        n_estimators=n_trees,
        subsample=0.5,
        min_samples_leaf=5,
        alpha=0.05,
        honesty_fraction=honesty_fraction,
        colsample=0.7,
        max_cutpoints=max_cutpoints,
    ).fit(X_train, Y_train)
    return forest.predict_weights(X_test)


def run(
    *,
    datasets,
    criteria,
    seed: int,
    repeats: int,
    n_train: int,
    n_test: int,
    n_trees: int,
    n_features: int,
    sliced_projections: int,
    max_cutpoints: int | None,
    honesty_fraction: float,
    mean_folds: int,
    results_dir: Path | None = None,
    write_json: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "study": STUDY_NAME,
        "params": {
            "datasets": list(datasets),
            "criteria": list(criteria),
            "seed": seed,
            "repeats": repeats,
            "n_train": n_train,
            "n_test": n_test,
            "n_trees": n_trees,
            "n_features": n_features,
            "sliced_projections": sliced_projections,
            "max_cutpoints": max_cutpoints,
            "honesty_fraction": honesty_fraction,
            "mean_folds": mean_folds,
            "mean_model": "lightgbm",
        },
        "runs": [],
    }

    for repeat in range(repeats):
        data_seed = seed + repeat
        model_seed = seed + 10_000 + repeat
        for dataset_name in datasets:
            logger.info(f"dataset={dataset_name} repeat={repeat + 1}/{repeats} mean=lightgbm")
            data = make_real_dataset(dataset_name, n_train=n_train, n_test=n_test, seed=data_seed)
            train_mean, test_mean = _cross_fitted_lightgbm_mean(
                data.X_train,
                data.Y_train,
                data.X_test,
                seed=model_seed,
                n_folds=mean_folds,
            )
            train_residual = data.Y_train - train_mean
            test_residual = data.Y_test - test_mean

            mean_row = {
                "dataset": dataset_name,
                "variant": "lightgbm_mean",
                "data_seed": data_seed,
                "model_seed": model_seed,
                "scores": _mean_scores(test_mean, data.Y_test),
                "oof_mean_rmse": rmse(data.Y_train, train_mean),
            }
            cast(list[dict[str, Any]], payload["runs"]).append(mean_row)

            for criterion in criteria:
                for target, Y_fit, Y_score in (
                    ("raw", data.Y_train, data.Y_test),
                    ("residualized", train_residual, test_residual),
                ):
                    logger.info(
                        f"dataset={dataset_name} repeat={repeat + 1}/{repeats} "
                        f"target={target} criterion={criterion}"
                    )
                    weights = _fit_forest(
                        data.X_train,
                        Y_fit,
                        data.X_test,
                        criterion=criterion,
                        model_seed=model_seed,
                        n_trees=n_trees,
                        n_features=n_features,
                        sliced_projections=sliced_projections,
                        max_cutpoints=max_cutpoints,
                        honesty_fraction=honesty_fraction,
                    )
                    row = {
                        "dataset": dataset_name,
                        "variant": f"{target}_{criterion}",
                        "data_seed": data_seed,
                        "model_seed": model_seed,
                        "scores": _scores(weights, Y_fit, Y_score),
                    }
                    cast(list[dict[str, Any]], payload["runs"]).append(row)

    if write_json:
        path = write_json_result(STUDY_NAME, payload, results_dir)
        logger.info(f"wrote JSON: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--criteria", nargs="+", default=list(DEFAULT_CRITERIA))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--n-trees", type=int, default=100)
    parser.add_argument("--n-features", type=int, default=64)
    parser.add_argument("--sliced-projections", type=int, default=64)
    parser.add_argument("--max-cutpoints", type=int, default=16)
    parser.add_argument("--all-cutpoints", action="store_true")
    parser.add_argument("--honesty-fraction", type=float, default=0.5)
    parser.add_argument("--mean-folds", type=int, default=5)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--no-write-json", action="store_true")
    args = parser.parse_args()
    run(
        datasets=args.datasets,
        criteria=args.criteria,
        seed=args.seed,
        repeats=args.repeats,
        n_train=args.n_train,
        n_test=args.n_test,
        n_trees=args.n_trees,
        n_features=args.n_features,
        sliced_projections=args.sliced_projections,
        max_cutpoints=None if args.all_cutpoints else args.max_cutpoints,
        honesty_fraction=args.honesty_fraction,
        mean_folds=args.mean_folds,
        results_dir=args.results_dir,
        write_json=not args.no_write_json,
    )


if __name__ == "__main__":
    main()
