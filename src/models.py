"""Models that are fitted with fit(X, y) and predict(X) on the clean listings."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CATEGORIES, SUPPLY_OPTIONS, model_features

SEED = 42
# A fixed year near the middle of the data. Without it year and year squared would be
# almost the same column.
CENTRE_YEAR = 2010


class RareModels(TransformerMixin, BaseEstimator):
    """Join brand and model into one name, with "other" for models that are rare or unknown."""

    def __init__(self, min_count: int = 10):
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y=None) -> "RareModels":
        counts = X.groupby(["Band", "Model"]).size()
        self.common_ = counts.index[counts.ge(self.min_count)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        common = pd.MultiIndex.from_frame(X[["Band", "Model"]]).isin(self.common_)
        return pd.DataFrame({"model": X["Band"] + " | " + X["Model"].where(common, "other")})


def year_curve(X: pd.DataFrame) -> np.ndarray:
    """Return the centred year and its square."""
    year = X.to_numpy(dtype="float64") - CENTRE_YEAR
    return np.hstack([year, year**2])


def log_or_missing(X: pd.DataFrame) -> np.ndarray:
    """Return the log, with NaN for 0.

    Only electric cars have an engine volume of 0. They get the median like a missing
    value, and the fuel column carries the difference between them and other cars.
    """
    values = X.to_numpy(dtype="float64")
    return np.log(np.where(values > 0, values, np.nan))


def linear_model(log_price: bool, alpha: float = 1.0) -> Pipeline:
    """Return Ridge with all of its preparation, for price or log(price).

    predict returns AZN in both cases.
    """
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    prepare = ColumnTransformer([
        ("brand", one_hot, ["Band"]),
        ("model", make_pipeline(RareModels(), one_hot), ["Band", "Model"]),
        ("year", make_pipeline(FunctionTransformer(year_curve), StandardScaler()), ["Year"]),
        (
            "engine",
            make_pipeline(FunctionTransformer(log_or_missing), SimpleImputer(strategy="median"), StandardScaler()),
            ["Engine volume", "Horsepower"],
        ),
        ("categories", one_hot, list(CATEGORIES)),
        ("options", "passthrough", list(SUPPLY_OPTIONS)),
        ("option_count", StandardScaler(), ["supply_count"]),
    ])
    transform = {"func": np.log, "inverse_func": np.exp} if log_price else {}
    return Pipeline([
        ("features", FunctionTransformer(model_features)),
        ("prepare", prepare),
        ("model", TransformedTargetRegressor(Ridge(alpha=alpha), **transform)),
    ])


def folds(train: pd.DataFrame, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split the training part for cross-validation, with each car_id in one fold only."""
    splitter = GroupKFold(n_splits, shuffle=True, random_state=SEED)
    return list(splitter.split(train, groups=train["car_id"]))


def search(model: Pipeline, grid: dict, train: pd.DataFrame, n_jobs: int = 6) -> GridSearchCV:
    """Choose parameters by the cross-validated MAE in AZN, then fit the best ones on all of train."""
    found = GridSearchCV(
        model, grid, scoring="neg_mean_absolute_error", cv=folds(train), return_train_score=True, n_jobs=n_jobs
    )
    return found.fit(train, train["price_azn"])


def search_table(found: GridSearchCV, parameter: str) -> pd.DataFrame:
    """Return the mean MAE of the training and the held out folds for each value of parameter."""
    results = found.cv_results_
    return pd.DataFrame(
        {
            "train_mae": -results["mean_train_score"],
            "cv_mae": -results["mean_test_score"],
            "cv_std": results["std_test_score"],
        },
        index=pd.Index(results[f"param_{parameter}"].astype(float), name=parameter.split("__")[-1]),
    )
