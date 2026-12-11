#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Regression and classification evaluators.
#
# Last rev: 11/12/2026

import numpy as np, torch

from typing import Optional, Dict

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss,
    precision_recall_curve, confusion_matrix, matthews_corrcoef,
    balanced_accuracy_score, brier_score_loss
)

from ... import pprint
from ...utils import raiseError


def _score_f1(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int) -> float:
    r"""
    F1 score.

    Args:
        y_true (np.ndarray): True labels.
        y_pred (np.ndarray): Predicted labels.
        pos_label (int): Positive class label.
    """
    return f1_score(y_true, y_pred, pos_label=pos_label)


def _score_accuracy(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int) -> float:
    r"""
    Accuracy; pos_label is not used.

    Args:
        y_true (np.ndarray): True labels.
        y_pred (np.ndarray): Predicted labels.
        pos_label (int): Positive class label.
    """
    return accuracy_score(y_true, y_pred)


def _score_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int) -> float:
    r"""
    Balanced accuracy; pos_label is not used.

    Args:
        y_true (np.ndarray): True labels.
        y_pred (np.ndarray): Predicted labels.
        pos_label (int): Positive class label.
    """
    return balanced_accuracy_score(y_true, y_pred)


def _score_youden(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int) -> float:
    r"""
    Youden index, sensitivity plus specificity minus 1; pos_label is not used.

    Args:
        y_true (np.ndarray): True labels.
        y_pred (np.ndarray): Predicted labels.
        pos_label (int): Positive class label.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    return sens + spec - 1.0


class RegressionEvaluator():
    r"""
    Evaluator class for regression tasks. 
    Includes methods to calculate the mean squared error (MSE), mean absolute error (MAE), 
    mean relative error (MRE), quantiles of the absolute errors, L2 error, and R-squared.

    Args:
        tolerance (float, optional): Lower bound of the denominator of the MRE, as a fraction of the largest absolute true value, so that true values close to zero do not make the relative error blow up (default: ``1e-2``).
    """

    def __init__(
        self,
        tolerance: float = 1e-2,
    ) -> None:
        self.tolerance = tolerance
        self._metrics: Optional[dict] = None

    @property
    def tolerance(self) -> float:
        r"""float: Lower bound of the denominator of the MRE, as a fraction of the largest absolute true value, in (0, 1]."""
        return self._tolerance
    
    @tolerance.setter
    def tolerance(self, value: float) -> None:
        # The tolerance is a fraction of the largest absolute true value, in (0, 1]
        if value < 0:
            raiseError("<tolerance> must be a positive value.")
        if value == 0:
            raiseError("<tolerance> cannot be zero.")
        if value > 1:
            raiseError("<tolerance> should not be greater than 1, as it is a fraction of the largest absolute true value.")
        self._tolerance = value

    def mean_squared_error(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        r"""
        Compute the mean squared error (MSE) between the true values and the predicted values.

        Args:
            y_true (numpy.ndarray): The true values.
            y_pred (numpy.ndarray): The predicted values.

        Returns:
            float: The mean squared error.
        """
        return np.mean((y_true - y_pred) ** 2)
    
    def mean_absolute_error(self, y_true, y_pred):
        r"""
        Compute the mean absolute error (MAE) between the true values and the predicted values.

        Args:
            y_true (numpy.ndarray): The true values.
            y_pred (numpy.ndarray): The predicted values.

        Returns:
            float: The mean absolute error.
        """
        return np.mean(np.abs(y_true - y_pred))
    
    def mean_relative_error(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        r"""
        Compute the mean relative error (MRE) between the true values and the predicted values, in percent.
        The denominator is ``max(|y_true|, tolerance * max(|y_true|))``: the true values close to zero (e.g. a pressure
        coefficient that changes sign) are divided by a fraction of the scale of the data instead of by a value close to zero,
        so that they do not dominate the mean. All the values are kept.

        Args:
            y_true (numpy.ndarray): The true values.
            y_pred (numpy.ndarray): The predicted values.

        Returns:
            float: The mean relative error, in percent.
        """
        denominator = np.maximum(np.abs(y_true), self.tolerance * np.max(np.abs(y_true)))
        relative_errors = np.abs(y_true - y_pred) / denominator
        return np.mean(relative_errors) * 100
    
    def ae_q(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        quantile: int,
    ) -> float:
        r"""
        Calculate the quantile of the absolute errors between the true and predicted values.

        Args:
            y_true (numpy.ndarray): The true values.
            y_pred (numpy.ndarray): The predicted values.
            quantile (int): The quantile to calculate. Must be between 0 and 100.

        Returns:
            float: The quantile of the absolute errors.
        """
        absolute_errors = np.abs(y_true - y_pred)
        return np.percentile(absolute_errors, quantile)    

    def l2_error(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        r"""
        Calculate the relative L2 error between the true and predicted values, ``||y_true - y_pred|| / ||y_true||``.

        Args:
            y_true (numpy.ndarray): The true values.
            y_pred (numpy.ndarray): The predicted values.

        Returns:
            float: The L2 error.
        """
        return np.linalg.norm(y_true - y_pred) / np.linalg.norm(y_true)
    
    def R2(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        r"""
        Calculate the R-squared (coefficient of determination) for a set of true and predicted values.

        Args:
            y_true (numpy.ndarray): The true values.
            y_pred (numpy.ndarray): The predicted values.

        Returns:
            float: The R-squared value.
        """
        y_mean = np.mean(y_true)
        total_sum_of_squares = np.sum((y_true - y_mean) ** 2)
        residual_sum_of_squares = np.sum((y_true - y_pred) ** 2)
        r_squared = 1 - (residual_sum_of_squares / total_sum_of_squares)
        return r_squared

    def _compute_metrics_single(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict:
        r"""
        Compute all metrics for a single output column.

        Args:
            y_true (np.ndarray): True values of the column.
            y_pred (np.ndarray): Predicted values of the column.
        """
        mse = self.mean_squared_error(y_true, y_pred)
        return {
            "mse":      mse,
            "rmse":     np.sqrt(mse),
            "mae":      self.mean_absolute_error(y_true, y_pred),
            "mre":      self.mean_relative_error(y_true, y_pred),
            "ae_95":    self.ae_q(y_true, y_pred, 95),
            "ae_99":    self.ae_q(y_true, y_pred, 99),
            "r2":       self.R2(y_true, y_pred),
            "l2_error": self.l2_error(y_true, y_pred),
        }

    def print_metrics(self):
        r"""
        Print the calculated regression metrics.
        """
        if self._metrics is None:
            raiseError("No metrics have been calculated yet.")

        def _print_block(label, metrics):
            r"""
            Print a set of metrics under a label.

            Args:
                label (str): Label of the block.
                metrics (dict): Metrics to print.
            """
            pprint(0, f"\n{label}")
            for key, value in metrics.items():
                if key == "mre":
                    pprint(0, f"  {key}: {value:.4f}%")
                elif key == "r2":
                    pprint(0, f"  {key}: {value:.4f}")
                else:
                    pprint(0, f"  {key}: {value:.4e}" if (value < 1e-3 or value > 1e3) else f"  {key}: {value:.4f}")

        if "per_column" in self._metrics:
            for col_name, col_metrics in self._metrics["per_column"].items():
                _print_block(f"Column: {col_name}", col_metrics)
            _print_block("Aggregated (mean across columns)", self._metrics["aggregated"])
        else:
            _print_block("Regression evaluator metrics:", self._metrics)

    def __call__(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        column_names: list[str] | None = None,
    ) -> dict:
        r"""
        Calculate multiple regression metrics between the true and predicted values.
        If y_true and y_pred have multiple columns, metrics are computed per column and also aggregated (mean across columns).

        Args:
            y_true (numpy.ndarray): An array-like object containing the true values, shape (N,), (N, 1), or (N, C).
            y_pred (numpy.ndarray): An array-like object containing the predicted values, shape (N,), (N, 1), or (N, C).
            column_names (list[str], optional): Names for each output column (default: ``None``).

        Returns:
            dict: A dictionary containing the calculated regression metrics.
        """
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        elif not isinstance(y_true, np.ndarray):
            raiseError("y_true must be a numpy array.")
        
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.detach().cpu().numpy()
        elif not isinstance(y_pred, np.ndarray):
            raiseError("y_pred must be a numpy array.")

        # Ensure shape (N, C)
        y_true = np.atleast_2d(y_true.T).T
        y_pred = np.atleast_2d(y_pred.T).T

        n_cols = y_true.shape[1]

        if column_names is None:
            column_names = [f"col_{i}" for i in range(n_cols)]
        elif len(column_names) != n_cols:
            raiseError(f"Expected {n_cols} column names, got {len(column_names)}.")

        if n_cols == 1:
            self._metrics = self._compute_metrics_single(y_true[:, 0], y_pred[:, 0])
            return self._metrics

        per_column = {
            name: self._compute_metrics_single(y_true[:, i], y_pred[:, i])
            for i, name in enumerate(column_names)
        }
        metric_keys = list(next(iter(per_column.values())).keys())
        aggregated = {
            k: np.mean([per_column[name][k] for name in column_names])
            for k in metric_keys
        }

        self._metrics = {"per_column": per_column, "aggregated": aggregated}
        return self._metrics

class ClassificationEvaluator:
    r"""
    Evaluator class for binary classification tasks (labels in {0, 1}).
    Works with probabilities or hard labels.
    Learns an operating threshold from validation by maximizing a chosen metric
    ("f1", "accuracy", "balanced_accuracy", "youden").
    Reports common classification metrics, including confusion-matrix entries.

    Args:
        threshold_metric (str, optional): Metric to maximize when selecting threshold on validation (default: ``'f1'``).
        pos_label (int, optional): Positive class label (default: ``1``).
    """

    def __init__(
        self,
        threshold_metric: str = "f1",
        pos_label: int = 1,
    ) -> None:
        self.threshold_metric = threshold_metric
        self.pos_label = pos_label
        self.threshold_: float = 0.5
        self._metrics: Optional[Dict[str, float]] = None

    @property
    def threshold_metric(self) -> str:
        r"""
        str: Metric maximized to choose the threshold, one of ``"f1"``, ``"accuracy"``, ``"balanced_accuracy"`` or ``"youden"``.
        """
        return self._threshold_metric

    @threshold_metric.setter
    def threshold_metric(self, value: str) -> None:
        allowed = {"f1", "accuracy", "balanced_accuracy", "youden"}
        if value not in allowed:
            raiseError(f"threshold_metric must be one of {allowed}")
        self._threshold_metric = value

    @property
    def pos_label(self) -> int:
        r"""int: Positive class label, 0 or 1."""
        return self._pos_label

    @pos_label.setter
    def pos_label(self, value: int) -> None:
        if value not in (0, 1):
            raiseError("pos_label must be 0 or 1 for binary classification.")
        self._pos_label = int(value)

    def _choose_threshold(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
    ) -> float:
        """
        Pick threshold that maximizes the configured metric on validation.
        Uses precision_recall_curve thresholds (plus a couple of extras).

        Args:
            y_true (np.ndarray): True labels.
            y_prob (np.ndarray): Predicted probabilities of the positive class.
        """
        # precision_recall_curve gives thresholds spanning (0,1) where decisions change
        p, r, th = precision_recall_curve(y_true, y_prob, pos_label=self.pos_label)
        candidates = list(th) + [0.5, 0.0, 1.0]

        metric = self.threshold_metric

        best_val = -np.inf
        best_th = 0.5

        for t in candidates:
            y_pred = (y_prob >= t)
            if metric == "f1":
                val = _score_f1(y_true, y_pred, self.pos_label)
            elif metric == "accuracy":
                val = _score_accuracy(y_true, y_pred, self.pos_label)
            elif metric == "balanced_accuracy":
                val = _score_balanced_accuracy(y_true, y_pred, self.pos_label)
            else:
                val = _score_youden(y_true, y_pred, self.pos_label)
            if val > best_val:
                best_val, best_th = val, float(t)

        return best_th

    @staticmethod
    def _confmat_counts(y_true: np.ndarray, y_pred: np.ndarray):
        r"""
        True negatives, false positives, false negatives and true positives.

        Args:
            y_true (np.ndarray): True labels, 0 or 1.
            y_pred (np.ndarray): Predicted labels, 0 or 1.
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return tn, fp, fn, tp

    @staticmethod
    def _to_1d(a: np.ndarray) -> np.ndarray:
        r"""
        Flatten labels or probabilities; from 2 columns, keep the probability of class 1.

        Args:
            a (np.ndarray): Labels or probabilities.
        """
        a = np.asarray(a)
        if a.ndim == 2:
            if a.shape[1] == 2:
                # assume [:, 1] is P(y=1)
                a = a[:, 1]
            elif a.shape[1] == 1:
                a = a[:, 0]
        return a.reshape(-1)

    def print_metrics(self) -> None:
        r"""Print the metrics of the last evaluation."""
        if self._metrics is None:
            raiseError("No metrics have been calculated yet.")
        pprint(0, "\nClassification evaluator metrics:")
        ordered = [
            "threshold",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc",
            "pr_auc",
            "mcc",
            "log_loss",
            "brier",
            "tp", "fp", "tn", "fn",
        ]
        for k in ordered:
            if k in self._metrics:
                v = self._metrics[k]
                if isinstance(v, float):
                    if np.isnan(v):
                        pprint(0, f"{k}: NaN")
                    elif v < 1e-3 or v > 1e3:
                        pprint(0, f"{k}: {v:.4e}")
                    else:
                        pprint(0, f"{k}: {v:.4f}")
                else:
                    pprint(0, f"{k}: {v}")

    def __call__(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        is_probability: Optional[bool] = None,
        pick_threshold: bool = True,
        given_threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        r"""
        Evaluate classification metrics.

        Args:
            y_true (np.ndarray or torch.Tensor): Array of true labels (0/1).
            y_pred (np.ndarray or torch.Tensor): Either probabilities P(y=1|x) or hard labels {0,1}.
                Shapes accepted: (N,), (N,1), or (N,2) with column 1 = P(y=1).
            is_probability (bool, optional): If ``None``, auto-detect (non-binary means probabilities) (default: ``None``).
            pick_threshold (bool, optional): If ``True`` and the inputs are probabilities, choose the threshold on the fly
                by maximizing ``threshold_metric`` (default: ``True``).
            given_threshold (float, optional): If provided, use this threshold (overrides the learned one) (default: ``None``).

        Returns:
            Dict[str, float]: The metrics and the chosen threshold.
        """
        # Ensure arrays
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        elif not isinstance(y_true, np.ndarray):
            raiseError("y_true must be a numpy array.")
        y_true = self._to_1d(y_true).astype(int)
        
        if isinstance(y_pred, np.ndarray):
            y_in = y_pred
        elif isinstance(y_pred, torch.Tensor):
            y_in = y_pred.detach().cpu().numpy()
        else:
            raiseError("y_pred must be a numpy array.")

        # Validate inputs
        if len(np.unique(y_true)) < 2:
            raiseError("<y_true> must contain two classes to choose threshold.")
        if np.any((y_true != 0) & (y_true != 1)):
            raiseError("y_true must contain only binary labels {0, 1}.")
        if len(y_in) != len(y_true):
            raiseError("<y_pred> and <y_true> must have the same length.")
        if np.any(y_in < 0) or np.any(y_in > 1):
            raiseError("y_pred must contain valid probabilities in [0, 1].")

        # Detect if y_pred are probabilities or labels
        if is_probability is None:
            # If values are only {0,1}, treat as labels; otherwise probabilities
            uniques = np.unique(y_in)
            is_probability = not np.array_equal(uniques, np.array([0, 1])) and not np.array_equal(uniques, np.array([0])) and not np.array_equal(uniques, np.array([1]))

        # Prepare labels and probs
        if is_probability:
            y_prob = self._to_1d(y_in)
            # Choose threshold if requested
            thr = float(self.threshold_)
            if given_threshold is not None:
                thr = float(given_threshold)
            elif pick_threshold:
                thr = self._choose_threshold(y_true, y_prob)
            self.threshold_ = thr
            y_hat = (y_prob >= thr).astype(int)
        else:
            y_hat = self._to_1d(y_in).astype(int)
            # If labels provided and a threshold was passed, ignore it (labels already hard)
            y_prob = None

        # Confusion counts
        tn, fp, fn, tp = self._confmat_counts(y_true, y_hat)

        # Basic metrics
        accuracy = accuracy_score(y_true, y_hat)
        bal_acc = (tp / max(1, tp + fn) + tn / max(1, tn + fp)) / 2.0  # robust balanced accuracy
        precision = precision_score(y_true, y_hat, zero_division=0, pos_label=self.pos_label)
        recall = recall_score(y_true, y_hat, zero_division=0, pos_label=self.pos_label)
        specificity = tn / max(1, tn + fp)
        f1 = f1_score(y_true, y_hat, zero_division=0, pos_label=self.pos_label)
        mcc = matthews_corrcoef(y_true, y_hat) if (tp+tn+fp+fn) > 0 else np.nan

        # Prob-based metrics
        if y_prob is not None:
            roc_auc = roc_auc_score(y_true, y_prob)
            pr_auc = average_precision_score(y_true, y_prob)
            ce = log_loss(y_true, y_prob, labels=[0, 1])
            brier = brier_score_loss(y_true, y_prob, pos_label=self.pos_label)
            threshold_used = self.threshold_
        else:
            roc_auc = pr_auc = ce = brier = np.nan
            threshold_used = self.threshold_

        self._metrics = {
            "threshold": float(threshold_used),
            "accuracy": float(accuracy),
            "balanced_accuracy": float(bal_acc),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
            "roc_auc": float(roc_auc) if roc_auc == roc_auc else np.nan,
            "pr_auc": float(pr_auc) if pr_auc == pr_auc else np.nan,
            "mcc": float(mcc) if mcc == mcc else np.nan,
            "log_loss": float(ce) if ce == ce else np.nan,
            "brier": float(brier) if brier == brier else np.nan,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        }
        return self._metrics