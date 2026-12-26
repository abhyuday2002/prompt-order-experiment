"""Evaluate two independent repeats of the same estimator."""
import numpy as np


def measure(a, b, t):
    """Return mean accuracy, disagreement and trace of score covariance."""
    ans, ans2 = a.argmax(1), b.argmax(1)
    dif = a - b
    dif -= dif.mean(1, keepdims=True)
    return ((ans == t).mean() + (ans2 == t).mean()) / 2, (ans != ans2).mean(), .5 * (dif**2).sum(1).mean()
