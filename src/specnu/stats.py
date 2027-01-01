"""Statistics of weighted least-squares fits.

The functions here know nothing about molecules. They work on a Jacobian and residuals and are used
by the line fit in :mod:`specnu.fit`; they can also be used on their own, for example to fit a
polynomial to a series of lines.

Notation, as in the documentation page *Fitting and statistics*:

- ``r``: residuals, observed minus calculated; ``w = 1 / sigma_i**2``: weights.
- ``J``: derivatives of the calculated values with respect to the parameters.
- ``r~ = sqrt(w) r`` and ``J~ = sqrt(w) J``: the whitened problem, in which every observation has
  unit variance.
- ``sigma_bar = sqrt(chisq / (N - M))``: the (dimensionless) standard deviation of the fit.

References: Bevington & Robinson, *Data Reduction and Error Analysis* (2003); Golub & Van Loan,
*Matrix Computations*; Watson, J. Mol. Spectrosc. 66, 500 (1977); Le Roy, J. Mol. Spectrosc. 191,
223 (1998); Huber, *Robust Statistics* (1981).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _sp

#: Default tuning constants of the robust weight functions, in units of the residual scale.
#: They give 95 % efficiency for normally distributed errors (Huber, bisquare). For "watson" the
#: number is the factor lambda in  sigma_eff^2 = sigma^2 + lambda (r / sigma_bar)^2.
ROBUST = {"huber": 1.345, "bisquare": 4.685, "watson": 1.0}


# ---- numbers as text --------------------------------------------------------------------------

def format_value_error(value, error, digits: int = 2) -> str:
    """`value` with its standard error in parentheses: ``1.234568(12)`` means 1.234568 ± 0.000012.

    The error is rounded to `digits` significant digits (at least 1) and the value to the same
    decimal place. Very large or very small numbers get an exponent: ``1.2346(21)e-06``. An error
    that is None or not finite gives the value alone; an error of 0 gives the value with 12
    significant digits.
    """
    value = float(value)
    if error is None or not math.isfinite(error) or error < 0:
        return f"{value:.10g}"
    if error == 0:
        return f"{value:.12g}"
    digits = max(1, int(digits))
    place = math.floor(math.log10(error)) - digits + 1             # power of ten of the last digit
    count = round(error / 10.0 ** place)
    if count >= 10 ** digits:                                    # 0.0999 -> 0.10, one more place
        place += 1
        count = round(error / 10.0 ** place)
    top = max(abs(value), error)
    if 1e-5 <= top < 1e9:
        if place < 0:
            return f"{value:.{-place}f}({count})"
        rounded = round(value / 10.0 ** place) * 10 ** place
        return f"{rounded:.0f}({count * 10 ** place})"
    power = math.floor(math.log10(top))
    if abs(value) < error:
        power = math.floor(math.log10(error))
    decimals = max(0, power - place)
    return f"{value / 10.0 ** power:.{decimals}f}({count})e{power:+03d}"


def rounding_sensitivity(jacobian_w, sigma_bar: float) -> np.ndarray:
    """Watson's parameter rounding sensitivity for each column of the whitened Jacobian.

        S_k = (0.1 sigma_bar / M) [ (1/N) sum_i J~_ik^2 ]^(-1/2)

    Rounding every parameter by less than its S_k raises sigma_bar by at most about 10 %. A column
    without any effect gives infinity.
    """
    j = np.asarray(jacobian_w, float)
    n, m = j.shape
    size = np.sqrt((j ** 2).sum(0) / n)
    with np.errstate(divide="ignore"):
        return np.where(size > 0, 0.1 * sigma_bar / m / np.where(size > 0, size, 1), np.inf)


def error_digits(error, sensitivity) -> int:
    """How many digits the error needs so that the value is quoted to its rounding sensitivity:
    ``max(2, floor(log10(error / S)) + 1)``, at most 15."""
    if error is None or not sensitivity or not math.isfinite(sensitivity) or not error > 0:
        return 2
    return int(min(15, max(2, math.floor(math.log10(error / sensitivity)) + 1)))


def round_to_sensitivity(value: float, sensitivity: float) -> tuple[float, str]:
    """`value` with as few digits as its rounding sensitivity allows, as (number, text).

    The last digit kept is the largest power of ten d with d / 2 <= S, so that the rounding error is
    at most S."""
    if not sensitivity or not math.isfinite(sensitivity) or sensitivity <= 0:
        return float(value), repr(float(value))
    power = math.floor(math.log10(2 * sensitivity))
    if power < 0:
        text = f"{value:.{-power}f}"
        return float(text), text
    rounded = round(value / 10.0 ** power) * 10 ** power
    return float(rounded), f"{rounded:.0f}"


# ---- pieces of the linear statistics ---------------------------------------------------------

def correlation(covariance) -> np.ndarray:
    """Correlation matrix of a covariance matrix; rows and columns of NaN stay NaN."""
    c = np.asarray(covariance, float)
    d = np.sqrt(np.diag(c))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.clip(c / np.outer(d, d), -1, 1)
    ok = np.isfinite(d) & (d > 0)
    out[np.ix_(ok, ok)] = np.where(np.isfinite(out[np.ix_(ok, ok)]), out[np.ix_(ok, ok)], 0.0)
    out[np.diag_indices_from(out)] = np.where(ok, 1.0, np.nan)
    return out


def largest_correlations(corr, labels) -> list[dict]:
    """For each parameter, the other parameter it is most strongly correlated with."""
    corr = np.asarray(corr, float)
    out = []
    for i, name in enumerate(labels):
        row = np.abs(np.where(np.isfinite(corr[i]), corr[i], 0.0))
        row[i] = -1.0
        j = int(np.argmax(row)) if len(row) > 1 else -1
        if j < 0 or row[j] <= 0:
            out.append({"param": name, "with": None, "value": None})
        else:
            out.append({"param": name, "with": labels[j], "value": float(corr[i, j])})
    return out


def studentised(weighted_residuals, leverage, sigma_bar: float = 1.0) -> np.ndarray:
    """Internally Studentised residuals r~_i / (sigma_bar sqrt(1 - h_ii)); NaN where h_ii = 1,
    that is where one observation alone determines a combination of the parameters."""
    r, h = np.asarray(weighted_residuals, float), np.asarray(leverage, float)
    room = 1.0 - h
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(room > 1e-10, r / (sigma_bar * np.sqrt(np.maximum(room, 1e-300))), np.nan)


def information_criteria(chisq: float, n: int, m: int) -> dict:
    """Akaike and Bayesian information criteria of a least-squares fit with `n` observations and
    `m` fitted parameters. Only differences between fits to the same observations mean anything.

    - ``aic``, ``aicc``, ``bic``: the uncertainties are known only up to a common factor, which is
      fitted too (m + 1 parameters): ``n ln(chisq / n) + 2 (m + 1)`` and so on. Use these when
      sigma_bar is far from 1.
    - ``aic_known``, ``aicc_known``, ``bic_known``: the uncertainties are true standard deviations:
      ``chisq + 2 m``, ``chisq + m ln n``.
    """
    out = {}
    k = m + 1
    if chisq > 0 and n > 0:
        base = n * math.log(chisq / n)
        out["aic"] = base + 2 * k
        out["aicc"] = out["aic"] + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else None
        out["bic"] = base + k * math.log(n)
    else:
        out["aic"] = out["aicc"] = out["bic"] = None
    out["aic_known"] = chisq + 2 * m
    out["aicc_known"] = out["aic_known"] + 2 * m * (m + 1) / (n - m - 1) if n - m - 1 > 0 else None
    out["bic_known"] = chisq + m * math.log(n) if n > 0 else None
    return out


def f_test(chisq_small: float, m_small: int, chisq_large: float, m_large: int, n: int) -> dict:
    """F-test between two nested fits to the same `n` observations; the large model has the extra
    parameters. ``F = ((chisq_s - chisq_l) / (m_l - m_s)) / (chisq_l / (n - m_l))``.

    `p_value` is the chance of an F this large if the extra parameters were really zero; below
    0.05 (or, more strictly, 0.01) the extra parameters are justified."""
    d1, d2 = int(m_large - m_small), int(n - m_large)
    if d1 <= 0 or d2 <= 0:
        raise ValueError("The larger fit needs more parameters than the smaller one and fewer "
                         "parameters than observations.")
    if chisq_large <= 0:
        f = math.inf if chisq_small > 0 else 0.0
    else:
        f = max(0.0, (chisq_small - chisq_large) / d1 / (chisq_large / d2))
    p = 0.0 if math.isinf(f) else float(_sp.f.sf(f, d1, d2))
    return {"f": f, "df1": d1, "df2": d2, "p_value": p}


# ---- groups of residuals ----------------------------------------------------------------------

def group_residuals(groups, residuals, weighted, leverage=None, sigma_bar: float = 1.0) -> list[dict]:
    """Statistics of the residuals of each group, in the order of the groups' names.

    `groups` names the group of every observation; `residuals` are observed minus calculated and `weighted`
    the same divided by the uncertainties. Each entry has

    - ``group``, ``n``, ``rms``, ``mean``, ``max`` (the largest absolute residual),
    - ``sigma``: sqrt(sum r~^2 / (n - sum h)) with the leverages h (or n in place of n - sum h without
      them). The residuals of a group take up sum(h) degrees of freedom, so for a good fit every group has
      a sigma near that of the whole fit; None if nothing is left,
    - ``ratio`` = sigma / sigma_bar: well above 1 for data that are worse than their uncertainties say, or
      that the model does not describe,
    - ``bias`` = mean(r~) sqrt(n) / sigma_bar: how many standard errors the mean residual is from zero.
    """
    r, w = np.asarray(residuals, float), np.asarray(weighted, float)
    h = None if leverage is None else np.asarray(leverage, float)
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    out = []
    for g in sorted(members, key=lambda g: (isinstance(g, str), g)):
        at = np.array(members[g])
        left = len(at) - (0.0 if h is None else float(h[at].sum()))
        s = math.sqrt(float(w[at] @ w[at]) / left) if left > 1e-6 else None
        out.append({"group": g, "n": len(at), "rms": float(np.sqrt(np.mean(r[at] ** 2))),
                    "mean": float(r[at].mean()), "max": float(np.abs(r[at]).max()), "sigma": s,
                    "ratio": s / sigma_bar if s is not None and sigma_bar > 0 else None,
                    "bias": float(w[at].mean() * math.sqrt(len(at)) / sigma_bar) if sigma_bar > 0 else None})
    return out


# ---- robust weights ---------------------------------------------------------------------------

def robust_scale(weighted_residuals) -> float:
    """Scale of the residuals that ignores outliers: 1.4826 times the median absolute residual.
    For normally distributed residuals this estimates their standard deviation."""
    r = np.abs(np.asarray(weighted_residuals, float))
    return float(1.4826 * np.median(r)) if len(r) else 0.0


def robust_weights(method: str, u, tuning: float | None = None) -> np.ndarray:
    """Factors (between 0 and 1) that multiply the weights, as a function of the scaled residual u.

    - ``huber``:    1 for |u| <= c, c / |u| beyond.
    - ``bisquare``: (1 - (u/c)^2)^2 for |u| < c, 0 beyond (Tukey's biweight).
    - ``watson``:   1 / (1 + lambda u^2): the uncertainty grows in quadrature with the residual,
      sigma_eff^2 = sigma^2 + lambda (r / sigma_bar)^2, as in Watson, J. Mol. Spectrosc. 219, 326
      (2003). The scale of u is then sigma_bar, not a median.
    """
    if method not in ROBUST:
        raise ValueError(f"Unknown robust method {method!r}; use one of {', '.join(ROBUST)}.")
    c = ROBUST[method] if tuning is None else float(tuning)
    if not c > 0:
        raise ValueError("The robust tuning constant must be greater than 0.")
    a = np.abs(np.asarray(u, float))
    if method == "huber":
        return np.where(a <= c, 1.0, c / np.maximum(a, 1e-300))
    if method == "bisquare":
        return np.where(a < c, (1 - (a / c) ** 2) ** 2, 0.0)
    return 1.0 / (1.0 + c * a * a)


# ---- a complete linear fit ---------------------------------------------------------------------

def linear_fit(design, y, sigma=None, *, scale_errors: bool = True, threshold: float = 1e-8) -> dict:
    """Weighted linear least squares ``y ≈ design @ p`` with the statistics of the line fit.

    `sigma` holds the standard uncertainty of each y (default 1). Columns are scaled to unit length
    and the problem is solved by singular value decomposition; singular values below `threshold`
    times the largest are dropped, and the parameters they mix get an error of NaN. With
    `scale_errors` the covariance is multiplied by sigma_bar^2 (the usual convention); without it,
    the sigma are taken as absolute.

    Returns a dict of numpy arrays and numbers: values, errors, covariance, correlation, residuals,
    weighted_residuals, leverage, studentised, chisq, sigma (= sigma_bar), dof, rank,
    condition_number, singular_values, sensitivity (rounding sensitivity).
    """
    a = np.asarray(design, float)
    if a.ndim == 1:
        a = a[:, None]
    y = np.asarray(y, float)
    n, m = a.shape
    if n != len(y):
        raise ValueError("The design matrix needs one row per observation.")
    if n <= m:
        raise ValueError(f"{m} parameters need at least {m + 1} observations.")
    s_i = np.ones(n) if sigma is None else np.asarray(sigma, float) * np.ones(n)
    if not (np.isfinite(s_i) & (s_i > 0)).all():
        raise ValueError("Every uncertainty must be a positive number.")
    root_w = 1.0 / s_i
    jw, yw = a * root_w[:, None], y * root_w
    norm = np.linalg.norm(jw, axis=0)
    scale = np.where(norm > 0, norm, 1.0)
    u, s, vt = np.linalg.svd(jw / scale, full_matrices=False)
    kept = s > threshold * max(s[0], 1e-300)
    inv = np.where(kept, 1.0 / np.where(kept, s, 1.0), 0.0)
    p = vt.T @ (inv * (u.T @ yw)) / scale
    rw = yw - jw @ p
    chisq = float(rw @ rw)
    dof = n - m
    sigma_bar = math.sqrt(chisq / dof)
    half = vt[kept] / s[kept][:, None]
    c0 = (half.T @ half) / np.outer(scale, scale)
    unknown = np.sqrt((vt[~kept] ** 2).sum(0)) > 1e-5
    cov = c0 * (sigma_bar ** 2 if scale_errors else 1.0)
    cov[unknown] = cov[:, unknown] = np.nan
    h = (u[:, kept] ** 2).sum(1)
    return {"values": p, "errors": np.sqrt(np.diag(cov)), "covariance": cov,
            "correlation": correlation(cov), "residuals": y - a @ p, "weighted_residuals": rw,
            "leverage": h, "studentised": studentised(rw, h, sigma_bar if scale_errors else 1.0),
            "chisq": chisq, "sigma": sigma_bar, "dof": dof, "rank": int(kept.sum()),
            "condition_number": float(s[0] / s[kept][-1]), "singular_values": s,
            "sensitivity": rounding_sensitivity(jw, sigma_bar)}


def json_safe(x):
    """`x` with numpy types made plain and NaN or infinity made None, for JSON."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


__all__ = ["ROBUST", "correlation", "error_digits", "f_test", "format_value_error",
           "group_residuals", "information_criteria", "json_safe", "largest_correlations", "linear_fit",
           "robust_scale", "robust_weights", "round_to_sensitivity", "rounding_sensitivity",
           "studentised"]
