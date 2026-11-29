"""Diebold-Mariano test and Holm correction (spec ST1, ST2).

ST1: squared-error loss, two-sided, HAC variance with lag h-1, Harvey-Leybourne-Newbold
(HLN) small-sample correction, applied to the test-set forecasts at every horizon h.
The two references (Diebold and Mariano 1995; Harvey, Leybourne and Newbold 1997) must be
confirmed by the user before they are cited (ST1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class DMResult:
    statistic: float          # HLN-corrected when hln=True; NaN if the variance is not positive
    p_value: float
    n: int
    mean_loss_diff: float     # mean of e_a^2 - e_b^2: negative when model a is more accurate
    long_run_variance: float  # gamma_0 + 2 * sum of gamma_k for k = 1 .. h-1


def dm_test(errors_a: np.ndarray, errors_b: np.ndarray, h: int,
            alternative: str = "two-sided", hln: bool = True) -> DMResult:
    """spec ST1: compare the squared errors of model a and model b at horizon h.

    `errors_*` are the forecast errors on the same origins, in origin order. The long-run
    variance of the loss differential d = e_a^2 - e_b^2 uses its autocovariances up to lag
    h-1 (the rectangular window of the original test). With HLN, the statistic is scaled by
    sqrt((n + 1 - 2h + h(h-1)/n) / n) and compared with Student's t with n-1 degrees of
    freedom; without it, with the standard normal.

    alternative: "two-sided" (ST1), "less" (H1: model a has the smaller expected loss) or
    "greater". If the long-run variance is not positive, the statistic and the p-value are
    NaN: the spec does not fix a fallback, so the caller reports the case instead.
    """
    a = np.asarray(errors_a, dtype="float64")
    b = np.asarray(errors_b, dtype="float64")
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("The two error series must be one-dimensional and of equal length.")
    if h < 1:
        raise ValueError("h must be at least 1.")
    d = a ** 2 - b ** 2
    n = d.size
    if n < 2 * h + 1:
        raise ValueError(f"Too few origins ({n}) for h = {h}.")
    mean = float(d.mean())
    centred = d - mean
    gamma = [float(centred[k:] @ centred[: n - k]) / n for k in range(h)]
    variance = gamma[0] + 2.0 * sum(gamma[1:])
    if variance <= 0:
        return DMResult(float("nan"), float("nan"), n, mean, variance)
    statistic = mean / np.sqrt(variance / n)
    if hln:
        statistic *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        dist = stats.t(df=n - 1)
    else:
        dist = stats.norm()
    if alternative == "two-sided":
        p_value = 2.0 * dist.sf(abs(statistic))
    elif alternative == "less":
        p_value = dist.cdf(statistic)
    elif alternative == "greater":
        p_value = dist.sf(statistic)
    else:
        raise ValueError(f"Unknown alternative {alternative!r}.")
    return DMResult(float(statistic), float(p_value), n, mean, variance)


def holm(p_values: np.ndarray) -> np.ndarray:
    """spec ST1: Holm step-down adjusted p-values for one family of tests.

    Missing p-values (NaN) stay missing and do not count towards the family size.
    """
    p = np.asarray(p_values, dtype="float64")
    adjusted = np.full(p.shape, np.nan)
    present = np.flatnonzero(~np.isnan(p))
    m = present.size
    if m == 0:
        return adjusted
    order = present[np.argsort(p[present], kind="mergesort")]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted
