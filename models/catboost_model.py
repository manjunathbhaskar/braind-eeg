"""
CatBoost classifier for rapid EEG-triggered actions (e.g. jump).

Wraps sklearn's BaseEstimator interface so it slots directly into
the existing train_ml.py / MLModel pattern.

Install:  pip install catboost
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from features.feature_extractor import CEEMDANFeatureExtractor


class CatBoostEEGModel(BaseEstimator, ClassifierMixin):
    """
    CEEMDAN → statistical features → CatBoost.

    Designed for discrete, rapid actions (jump, click) where low latency and
    high precision on clean features matter more than sequence context.

    Parameters
    ----------
    sfreq : float
        EEG sampling frequency.
    iterations : int
        Number of CatBoost trees (default 500).
    depth : int
        Tree depth (default 6).
    learning_rate : float
        CatBoost learning rate (default 0.05).
    ceemdan_kwargs : dict
        Forwarded to CEEMDANDenoiser.
    catboost_kwargs : dict
        Any additional CatBoost parameters.
    """

    def __init__(
        self,
        sfreq: float = 250.0,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.05,
        ceemdan_kwargs: dict = None,
        catboost_kwargs: dict = None,
    ):
        self.sfreq = sfreq
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.ceemdan_kwargs = ceemdan_kwargs or {}
        self.catboost_kwargs = catboost_kwargs or {}

        self.feature_extractor = None
        self.model = None

    # ------------------------------------------------------------------

    def _build_extractor(self):
        return CEEMDANFeatureExtractor(sfreq=self.sfreq, **self.ceemdan_kwargs)

    def _build_model(self, n_classes: int):
        try:
            from catboost import CatBoostClassifier
        except ImportError as e:
            raise ImportError("Install catboost: pip install catboost") from e

        task_type = "GPU" if self._gpu_available() else "CPU"
        return CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function="MultiClass" if n_classes > 2 else "Logloss",
            eval_metric="Accuracy",
            task_type=task_type,
            verbose=100,
            **self.catboost_kwargs,
        )

    @staticmethod
    def _gpu_available():
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Parameters
        ----------
        X : (n_samples, n_channels, n_times)
        y : (n_samples,)
        """
        self.feature_extractor = self._build_extractor()
        X_feat = self.feature_extractor.fit_transform(X)

        n_classes = len(np.unique(y))
        self.model = self._build_model(n_classes)
        self.model.fit(X_feat, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_feat = self.feature_extractor.transform(X)
        return self.model.predict(X_feat).flatten()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_feat = self.feature_extractor.transform(X)
        return self.model.predict_proba(X_feat)

    def get_params(self, deep=True):
        return {
            "sfreq": self.sfreq,
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "ceemdan_kwargs": self.ceemdan_kwargs,
            "catboost_kwargs": self.catboost_kwargs,
        }

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self
