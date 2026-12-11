"""Inference-only custom estimator definitions required for unpickling saved models."""

from __future__ import annotations

import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class LogisticRegressionScratch(ClassifierMixin, BaseEstimator):
    """Inference-only mirror of the custom OVR Logistic Regression from 04_logistic_regression.ipynb."""

    fit = None  # Satisfies sklearn check_is_fitted attribute check; training is disabled.

    def __init__(self, learning_rate=5.0, iterations=500, C=10.0, momentum=0.9):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.C = C
        self.momentum = momentum

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def decision_function(self, X):
        scores = [
            (X @ self.weights[cls]) + self.biases[cls]
            for cls in self.classes_
        ]
        return np.column_stack(scores)

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]


def register_main_aliases() -> None:
    """Register custom estimators on ``__main__`` for joblib/pickle unpickling."""
    main_module = sys.modules.get("__main__")
    if main_module is not None:
        setattr(main_module, "LogisticRegressionScratch", LogisticRegressionScratch)
