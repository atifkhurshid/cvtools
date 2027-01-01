"""
SVM model training.
"""

# Author: Atif Khurshid
# Created: 2027-01-01
# Modified: None
# Version: 1.0
# Changelog:
#      - None

import numpy as np

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold


def train_svm(
        X: np.ndarray,
        y: np.ndarray,
        use_scaler: bool = True,
        kernels: list = ["linear", "rbf", "poly", "sigmoid"],
        C: list = [0.01, 0.1, 1, 10, 100],
        gamma: list = ["scale", 0.001, 0.01, 0.1, 1],
        degree: list = [2, 3, 4],
        coef0: list = [0, 1],
        cross_validation_k: int = 5,
        scoring: str = "accuracy",
        random_state: int = 42,
        verbose: int = 1,
    ) -> SVC:
    """
    Tune an SVM with k-fold CV, then refit it on all of (X, y).

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target vector.
    use_scaler : bool, optional
        Whether to use a scaler.
    kernels : list, optional
        The kernels to try.
    C : list, optional
        The values of C to try.
    gamma : list, optional
        The values of gamma to try.
    degree : list, optional
        The values of degree to try for the polynomial kernel.
    coef0 : list, optional
        The values of coef0 to try for the polynomial and sigmoid kernels.
    cross_validation_k : int, optional
        Number of folds for cross-validation.
    random_state : int, optional
        Random seed for reproducibility.
    verbose : int, optional
        Verbosity level for the grid search.

    Returns
    -------
    SVC
        The trained SVM model.
    """
    pipe = []
    if use_scaler:
        pipe.append(("scaler", StandardScaler()))
    pipe.append(("svm", SVC()))

    pipe = Pipeline(pipe)

    param_grid = []
    if "linear" in kernels:
        param_grid.append({"svm__kernel": ["linear"], "svm__C": C})
    if "rbf" in kernels:
        param_grid.append({"svm__kernel": ["rbf"], "svm__C": C, "svm__gamma": gamma})
    if "poly" in kernels:
        param_grid.append({"svm__kernel": ["poly"], "svm__C": C, "svm__gamma": gamma,
                           "svm__degree": degree, "svm__coef0": coef0})

    cv = StratifiedKFold(
        n_splits=cross_validation_k,
        shuffle=True,
        random_state=random_state
    )
    search = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        refit=True,
        verbose=verbose
    )
    search.fit(X, y)

    print("Best parameters:", search.best_params_)
    print("Best CV score:", search.best_score_)
    return search.best_estimator_
