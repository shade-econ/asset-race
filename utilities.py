import numpy as np
import pandas as pd
from scipy.integrate import quad
import copy


def df_nonlinear_decomp(f, df):
    """If f is function applied to df, nonlinearly decompose change in f from first to all subsequent rows,
    create new dataframe with contributions of each."""
    cols = list(df.columns)
    contributions = pd.DataFrame(index=df.index, columns=cols, dtype=float)
    fpos = lambda x: f(**dict(zip(cols, x)))
    contributions.iloc[0] = 0
    for t in range(1, len(df)):
        x0 = df.iloc[0].values
        x1 = df.iloc[t].values
        contributions.iloc[t] = nonlinear_decomp(fpos, x0, x1)
    return contributions


def nonlinear_decomp(f, x0, x1):
    """Decompose change in f(x) from x0 to x1 into contributions from each component."""
    contributions = np.empty(len(x0))
    for i in range(len(x0)):
        contributions[i] = quad(lambda t: num_diff(f, x0 + (x1 - x0) * t, i), 0, 1)[0] * (x1[i] - x0[i])

    # make sure close (any error from numerical differentiation), rescale so exact
    assert np.isclose(contributions.sum(), f(x1) - f(x0), atol=1E-4)
    contributions *= (f(x1) - f(x0)) / contributions.sum()
    return contributions


def df_log_level_decomp(df):
    """If df is dataframe of log changes, convert each row to level changes that sum to exp(row)"""
    return df.apply(log_decomp_to_level, axis=1, result_type='expand')


def log_decomp_to_level(dlog):
    """Given changes dlog in log values, convert to level changes that sum to exp(dlog)"""
    if dlog.sum() == 0:
        return dlog.copy()
    else:
        return (np.exp(dlog.sum()) - 1) * dlog / dlog.sum()


def num_diff(f, x, i, h=1E-5):
    """Compute numerical derivative of f wrt input i at x using central difference."""
    x_plus = x.copy()
    x_minus = x.copy()
    x_plus[i] += h
    x_minus[i] -= h
    return (f(x_plus) - f(x_minus)) / (2 * h)


def num_diff_advanced(f, xs, dx, k, o=None, h=1E-5):
    """Compute numerical derivative of f (entry 'o' if output is a dict)
    wrt perturbation dx in key k of dict input xs, using central difference."""
    y_up = f(**{**xs, k: xs[k] + h*dx})
    y_dn = f(**{**xs, k: xs[k] - h*dx})
    if o is not None:
        y_up = y_up[o]
        y_dn = y_dn[o]
    return (y_up - y_dn) / (2*h)


class Settable:
    def set(self, **kwargs):
        """Set new values, return new instance"""
        new = copy.copy(self)
        for k, v in kwargs.items():
            setattr(new, k, v)
        return new
