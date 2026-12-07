"""Deterministic classifier-only grids for the tuning workflow."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


MODEL_ORDER: tuple[str, ...] = (
    "random_forest",
    "logistic_regression",
    "svm",
    "xgboost",
)

# The grids intentionally tune classifier parameters only. The 45-feature
# median imputer and optional scaler are fixed.
DEFAULT_PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "random_forest": {
        "random_forest__n_estimators": [100, 200],
        "random_forest__max_depth": [None, 10],
        "random_forest__min_samples_split": [2],
    },
    "logistic_regression": {
        "logistic_regression__C": [0.1, 1.0, 10.0],
    },
    "svm": {
        "svm__C": [0.1, 1.0, 10.0],
        "svm__gamma": ["scale"],
    },
    "xgboost": {
        "xgboost__n_estimators": [100, 200],
        "xgboost__max_depth": [3, 6],
        "xgboost__learning_rate": [0.05, 0.1],
    },
}


def get_hyperparameter_grid(model_name: str) -> dict[str, list[Any]]:
    """Return a defensive copy of one model's deterministic parameter grid."""
    if model_name not in DEFAULT_PARAM_GRIDS:
        raise ValueError(
            f"unknown model {model_name!r}; expected one of {list(MODEL_ORDER)}"
        )
    return {
        parameter: list(values)
        for parameter, values in DEFAULT_PARAM_GRIDS[model_name].items()
    }


def get_all_hyperparameter_grids() -> dict[str, dict[str, list[Any]]]:
    """Return defensive copies of all classifier grids."""
    return {model: get_hyperparameter_grid(model) for model in MODEL_ORDER}


def validate_hyperparameter_grids(
    param_grids: Mapping[str, Mapping[str, list[Any]]],
) -> None:
    """Validate that all four model grids are present and non-empty."""
    missing = [model for model in MODEL_ORDER if model not in param_grids]
    if missing:
        raise ValueError(f"missing hyperparameter grid(s): {missing}")

    for model_name in MODEL_ORDER:
        grid = param_grids[model_name]
        if not grid:
            raise ValueError(f"hyperparameter grid for {model_name!r} must not be empty")
        for parameter, values in grid.items():
            if not isinstance(parameter, str) or "__" not in parameter:
                raise ValueError(
                    f"invalid hyperparameter name {parameter!r} for {model_name!r}"
                )
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(
                    f"hyperparameter grid {model_name!r}/{parameter!r} must contain values"
                )


__all__ = [
    "DEFAULT_PARAM_GRIDS",
    "MODEL_ORDER",
    "get_all_hyperparameter_grids",
    "get_hyperparameter_grid",
    "validate_hyperparameter_grids",
]
