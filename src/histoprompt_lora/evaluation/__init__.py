"""Downstream frozen-representation evaluation."""

from .linear_probe import accuracy, binary_roc_auc

__all__ = ["accuracy", "binary_roc_auc"]
