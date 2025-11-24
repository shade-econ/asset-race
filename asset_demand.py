import pandas as pd
import numpy as np

import life_cycle as lc
import utilities as util


"""High-level functions: get level/log decompositions and semielasticity of asset demand"""

def get_decompositions_historical(agg_t, profiles_j, pi_jt, base_year):
    """Decompose changes in asset demand into level and log contributions from each component.
    'agg_t' must have r, gamma, n, g, tau, s_L, Ah_Y, SS_Y, NFA_Y, A_Y, Za
    'profiles_j' must have ctilde, a, e, ss."""

    shift_dem, shift_prod, shift_ineq = compositional_shifts(agg_t, profiles_j, pi_jt, base_year)

    shift_ss = socialsecurity_shift(profiles_j['ctilde'], profiles_j['e'], profiles_j['ss'],
                                    pi_jt, agg_t['SS_Y'], agg_t['Ah_Y'],
                                    agg_t['r'], agg_t['g'], agg_t['tau'], agg_t['s_L'])
    
    shift_laborshare = np.log(agg_t['s_L']) - np.log(agg_t['s_L'].iloc[0])
    shift_tau = np.log(1-agg_t['tau']) - np.log(1-agg_t['tau'].iloc[0])

    log_shifts = pd.DataFrame(dict(dem=shift_dem, prod=shift_prod, ineq=shift_ineq,
                                  ss=shift_ss, laborshare=shift_laborshare, tau=shift_tau))
    level_shifts = agg_t['Ah_Y'].iloc[0] * util.df_log_level_decomp(log_shifts)

    # now add change in NFA_Y, which we are treating separately, to both
    level_shifts['nfa'] = -(agg_t['NFA_Y'] - agg_t['NFA_Y'].iloc[0])
    log_shifts['nfa'] = level_shifts['nfa'] / agg_t['A_Y'].mean()

    return level_shifts, log_shifts


def get_decompositions_projection(agg_t, profiles_j, pi_jt, base_year, projection_year):
    """Similar to get_decompositions_historical, but for projections that start in projection_year.
    Assume, as in our implementation, that only the compositional shifts are active."""

    shift_dem, shift_prod, shift_ineq = compositional_shifts(agg_t, profiles_j, pi_jt, base_year)
    log_shifts = pd.DataFrame(dict(dem=shift_dem, prod=shift_prod, ineq=shift_ineq))
    log_shifts = log_shifts.loc[projection_year:] - log_shifts.loc[projection_year]
    level_shifts = agg_t.loc[projection_year, 'Ah_Y'] * util.df_log_level_decomp(log_shifts)

    return level_shifts, log_shifts


def get_eps_d_series(agg_t, profiles_j, pi_jt, phi_jt, eis):
    """Compute the series of semi-elasticities of asset demand in data."""
    Ctilde_Y = (agg_t['C_Y'] + get_bequest_consumption(profiles_j['a'], phi_jt, pi_jt, agg_t['Ah_Y'])
                + get_convenience_consumption(*[agg_t[k] for k in ['Ah_Y', 'A_Y', 'B_Y', 'rp', 'sbar']]))
    eps_d = get_eps_d(profiles_j['ctilde'], profiles_j['a'], pi_jt, Ctilde_Y / agg_t['Ah_Y'],
                      agg_t['Ah_Y'] / agg_t['A_Y'], agg_t['r'], agg_t['g'], eis)
    return eps_d


"""Functions for computing each non-trivial shift and eps_d"""

def compositional_shifts(agg_t, profiles_j, pi_jt, base_year):
    """Compute the three log compositional effects: demographics, productivity, and inequality."""
    initial_year, final_year = agg_t.index.min(), agg_t.index.max()
    shift_dem = demographic_shift(pi_jt, profiles_j['a'], profiles_j['e'])
    shift_prod = productivity_shift(agg_t['gamma'], pi_jt[base_year], profiles_j['a'],
                                    profiles_j['e'], initial_year, final_year, base_year)
    shift_ineq = inequality_shift(agg_t['Za'], pi_jt[base_year], profiles_j['a'], initial_year, final_year)
    return shift_dem, shift_prod, shift_ineq


def demographic_shift(pi_jt, a_j, e_j):
    """Return log compositional effect from demographics in each year, given pop shares pi_jt over time
    and base profiles a_j and e_j (pi_jt dataframe, a_j/e_j series)"""
    result = np.log(a_j @ pi_jt) - np.log(e_j @ pi_jt)
    return result - result.iloc[0]


def productivity_shift(gamma_t, pi_j, a_j, e_j, initial_year, final_year, base_year):
    """Return log compositional effect from cohort-loaded productivity growth, given growth rate gamma_t,
    base profiles a_j and e_j, and base population distribution pi_j"""
    cohort_effect_age = 45
    gamma_t = fill_years(gamma_t, initial_year, final_year, cohort_effect_age, max_age=a_j.index.max())

    Z_t = np.cumprod(1 + gamma_t)
    Z_t.index = Z_t.index - cohort_effect_age

    a_jt = build_age_year_profiles(Z_t, a_j, initial_year, final_year, base_year)
    e_jt = build_age_year_profiles(Z_t, e_j, initial_year, final_year, base_year)

    result = np.log(pi_j @ a_jt) - np.log(pi_j @ e_jt)
    return result - result.iloc[0]


def inequality_shift(Za_t, pi_j, a_j, initial_year, final_year):
    """Return log compositional effect from inequality in each year, given paths Za_t of implied increased assets,
    base profile a_j, and base population distribution pi_j"""
    cohort_effect_age = 35
    Za_t = fill_years(Za_t, initial_year, final_year, cohort_effect_age, max_age=a_j.index.max())
    Za_t.index = Za_t.index - cohort_effect_age

    a_jt = build_age_year_profiles(Za_t, a_j, initial_year, final_year, base_year=2016)
    result = np.log(pi_j @ a_jt)
    return result - result.iloc[0]


def socialsecurity_shift(ctilde_j, e_j, ssa_j, pi_jt, SSY_t, AhY_t, r_t, g_t, tau_t, sL_t):
    """Return overall log effect from social security on asset demand in each year"""
    costliness_t = get_ss_costliness(e_j, ssa_j, pi_jt, tau_t, sL_t)
    coef_t = get_ss_coefficient_series(ctilde_j, ssa_j, pi_jt, r_t, g_t)

    # calculate change in 'generosity' index
    generosity_t = SSY_t / costliness_t
    generosity_t -= generosity_t.iloc[0]

    # now, get *average* conversion between 'generosity' and log assets
    # for consistency with historical data, if also projecting, only use historical data for this mean
    # 'generosity' translates to spending via costliness, divide by AhY_t for log effect on AhY
    effect = (coef_t * costliness_t / AhY_t).mean()

    return effect * generosity_t


def get_eps_d(ctilde_j, a_j, pi_jt, CA_t, AhA_t, r_t, g_t, eis):
    """Compute the series of semi-elasticities of asset demand."""
    eps_d = pd.Series(dtype=float, index=r_t.index)
    eps_d_sub = pd.Series(dtype=float, index=r_t.index)
    eps_d_inc = pd.Series(dtype=float, index=r_t.index)
    for year in r_t.index: 
        eps_d.loc[year] = lc.suffstat_eps_d(ctilde_j, a_j, pi_jt[year],
                r_t.loc[year], g_t.loc[year], eis, C_A=CA_t.loc[year]) * AhA_t.loc[year]
        eps_d_sub.loc[year] = lc.suffstat_eps_d_sub(ctilde_j, a_j, pi_jt[year],
                r_t.loc[year], g_t.loc[year], C_A=CA_t.loc[year]) * AhA_t.loc[year]
        eps_d_inc.loc[year] = lc.suffstat_income_change(ctilde_j, a_j, pi_jt[year],
                r_t.loc[year], g_t.loc[year]) / (pi_jt[year] @ a_j) * AhA_t.loc[year]
    return eps_d, eps_d_sub, eps_d_inc


"""Support functions for shifters and elasticity"""


def get_ss_coefficient_series(ctilde_j, ssa_j, pi_jt, r_t, g_t):
    """Get coefficient converting change in social security spending to change in assets, by year"""
    return pd.Series({year: get_ss_coefficient(ctilde_j, ssa_j, pi_jt[year], r_t.loc[year], g_t.loc[year])
                      for year in r_t.index})


def get_ss_coefficient(ctilde_j, ssa_j, pi_j, r, g):
    """Get coefficient converting change in social security spending to change in assets, for a single year"""
    return lc.suffstat_income_change(ctilde_j, ssa_j, pi_j, r, g) / (pi_j @ ssa_j)


def get_ss_costliness(e_j, ssa_j, pi_jt, tau_t, sL_t):
    """Get "costliness" ratio, which converts 'generosity' index into actual spending over GDP"""
    return (1-tau_t) * sL_t * (ssa_j @ pi_jt) / (e_j @ pi_jt)


def get_bequest_consumption(a_j, phi_jt, pi_jt, AhY_t):
    """Compute time series for aggregate 'bequest' consumption Beq_t over GDP"""
    # compute implied aggregate 'bequest' consumption (assuming no annuitization in initial ss)
    a_j1 = a_j.shift(-1).ffill(limit=1)         # assets going into next age
    BeqY_t = a_j1 @ ((1-phi_jt)*pi_jt)          # assume all those assets consumed as 'bequests' 

    # rescale by year so that a_j aggregates in each year to AhY_t
    # this assumes shape of asset profile constant across years, only scale changes
    scale_t = AhY_t / (a_j @ pi_jt)
    BeqY_t *= scale_t

    return BeqY_t


def get_convenience_consumption(AhY_t, AY_t, BY_t, rp_t, sbar):
    BhY_t = BY_t / AY_t * AhY_t          # assume same safe share by foreigners and households
    return rp_t * (BhY_t - sbar * AhY_t) # excess over safe share 'sbar' is convenience consumption


def fill_years(X_t, initial_year, final_year, cohort_effect_age, max_age):
    """Fill in X_t so that everyone alive from initial_year to final_year has a cohort effect."""
    # people of age max_age got their cohort effect 'max_age - cohort_effect_age' years ago
    X_start_year = initial_year - (max_age - cohort_effect_age)

    # people of age 0 get their cohort effect from 'cohort_effect_age' in the future
    X_end_year = final_year + cohort_effect_age

    full_index = pd.RangeIndex(X_start_year, X_end_year + 1)
    return X_t.reindex(full_index).ffill().bfill()


def build_age_year_profiles(Z_t, x_j, initial_year, final_year, base_year):
    """If cohort effects are given by Z_t, where t is birth year, and x_j is "pure" profile by age,
    return a DataFrame of profiles by age and year from initial_year to final_year."""
    max_age = x_j.index.max()
    assert Z_t.index.min() <= min(initial_year, base_year) - max_age
    assert Z_t.index.max() >= max(final_year, base_year)

    x_jt = pd.DataFrame(index=x_j.index, columns=pd.RangeIndex(initial_year, final_year + 1), dtype=float)
    for age in x_j.index:
        x_jt.loc[age] = (x_j.loc[age] * Z_t.loc[initial_year - age:final_year - age] / Z_t.loc[base_year - age]).values
    return x_jt
