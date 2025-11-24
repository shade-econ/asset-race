import pandas as pd
import numpy as np
from inspect import signature

from utilities import df_nonlinear_decomp


"""High-level functions: get level/log decompositions and semielasticity of asset supply"""

def get_decompositions(agg, r=None):
    """Decompose change in asset supply in agg_data into level and log contributions from each component"""
    if r is None:
        r = agg['r'].mean()
    
    agg = agg.copy()
    agg['r'] = r
    agg = agg[supply_params]

    decomp_level = df_nonlinear_decomp(get_asset_supply, agg)
    decomp_log = df_nonlinear_decomp(lambda **kwargs: np.log(get_asset_supply(**kwargs)), agg)
    assert np.all(decomp_level['r'] == 0) and np.all(decomp_log['r'] == 0) # r is held constant
    decomp_level, decomp_log = decomp_level.drop(columns='r'), decomp_log.drop(columns='r')

    return decomp_level, decomp_log


def get_eps_s_series(agg):
    """Semielasticity of asset supply wrt r in any time series data (like agg)"""
    return agg.apply(lambda row: get_eps_s(**row[supply_params].to_dict()), axis=1)


"""Underlying functions for asset supply in model"""

def get_asset_supply(n, gamma, mu, B_Y, tau, alpha, delta, rp, r, sbar):
    rr = r + sbar * rp
    g = (1 + n) * (1 + gamma) - 1
    return B_Y + get_K_Y(alpha, mu, rr, tau, delta) + get_Pi_Y(mu, g, rr, tau)

supply_params = signature(get_asset_supply).parameters


def get_K_Y(alpha, mu, rr, tau, delta):
    return alpha / mu / (rr / (1 - tau) + delta)


def get_Pi_Y(mu, g, rr, tau):
    return (1-tau) * (1 - 1/mu) / (rr - g)


def get_eps_s(n, gamma, mu, B_Y, tau, alpha, delta, rp, r, sbar):
    rr = r + sbar * rp
    g = (1 + n) * (1 + gamma) - 1
    A_Y = get_asset_supply(n, gamma, mu, B_Y, tau, alpha, delta, rp, r, sbar)
    K_Y = get_K_Y(alpha, mu, rr, tau, delta)
    Pi_Y = get_Pi_Y(mu, g, rr, tau)
    return 1 / (rr + (1 - tau)*delta) * K_Y/A_Y + 1 / (rr - g)*Pi_Y/A_Y


