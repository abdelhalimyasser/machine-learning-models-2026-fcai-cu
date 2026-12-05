"""Custom scikit-learn estimators required for unpickling trained models."""

from __future__ import annotations

import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class LogisticRegressionScratch(ClassifierMixin, BaseEstimator):
    def __init__(self, learning_rate=5.0, iterations=500, C=10.0, momentum=0.9):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.C = C
        self.momentum = momentum # keeps part of previous step to speed up training (accelerate convergence)
        
    def sigmoid(self, z):
        z = np.clip(z, -500, 500) # clip to avoid overflow in exp
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y) 
        m, n = X.shape # number of samples and features
        self.weights = {} # dictionary to store weights for each class
        self.biases = {} # dictionary to store biases for each class

        for cls in self.classes_: # one-vs-rest approach (OVR)
            y_binary = (y == cls).astype(float) # convert to binary labels for the current class
            w = np.zeros(n) # initialize weights for the current class
            b = 0.0 # initialize bias for the current class
            vw = np.zeros(n) # initialize velocity for weights (momentum)
            vb = 0.0 # initialize velocity for bias (momentum)

            for _ in range(self.iterations): # gradient descent loop
                z = (X @ w) + b
                h = self.sigmoid(z)
                dw = (1 / m) * (X.T @ (h - y_binary)) + (1 / (self.C * m)) * w # weight gradient with L2 regularization
                db = (1 / m) * np.sum(h - y_binary) # bias gradient (no regularization on bias)
                vw = self.momentum * vw + dw 
                vb = self.momentum * vb + db 
                w -= self.learning_rate * vw
                b -= self.learning_rate * vb

            self.weights[cls] = w
            self.biases[cls] = b

        return self

    def decision_function(self, X): # returns the raw scores for each class
        scores = []
        for cls in self.classes_:
            z = (X @ self.weights[cls]) + self.biases[cls] # compute the linear combination of inputs and weights for the current class
            scores.append(z)
        return np.column_stack(scores)

    def predict(self, X): # returns the predicted class labels for the input samples
        scores = self.decision_function(X) 
        best_class_index = np.argmax(scores, axis=1) # get the index of the class with the highest score for each sample
        return self.classes_[best_class_index]


def register_main_aliases() -> None:
    """Register custom estimators on ``__main__`` for pickle/joblib compatibility."""
    main_module = sys.modules.get("__main__")
    if main_module is not None:
        setattr(main_module, "LogisticRegressionScratch", LogisticRegressionScratch)
