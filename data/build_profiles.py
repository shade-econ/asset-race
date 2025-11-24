import pandas as pd
import numpy as np

def build_final_profiles():
    from data.load_demo_data import get_N, get_pi, get_phi
    base_year = 2016

    # get aggregate and population data, only needed in base year
    agg = pd.read_csv('data/final_data/aggregate_series.csv', index_col=0)
    agg.index = agg.index.astype(int)
    C_Y, Ah_Y, B_Y, A_Y, sbar, rp = agg.loc[base_year, ['C_Y', 'Ah_Y', 'B_Y', 'A_Y', 'sbar', 'rp']]
    pi = get_pi()[base_year]
    mortality = 1 - get_phi()[base_year]

    # load profile data, check all data goes to age 92 and extend to age 100
    profiles = pd.read_csv('data/intermediate_data/profiles.csv', index_col='AGE')
    profiles.index = profiles.index.astype(int)
    assert (profiles.apply(lambda s: s.last_valid_index()) >= 92).all()
    profiles = profiles.ffill()
    assert np.allclose(profiles['MEDIC'], profiles['MEDICAID'] + profiles['MEDICARE'])

    # for interpretation, rescale some profiles to be in units of base-year GDP per capita
    profiles['CONSUMPTION'] *= C_Y / (pi * profiles['CONSUMPTION']).sum()
    profiles['ASSET'] *= Ah_Y / (pi * profiles['ASSET']).sum()

    # scale safe share to be consistent with aggregate data (assuming NFA has same ratio as hh)
    profiles.loc[21, 'SAFE_SHARE'] = profiles.loc[22, 'SAFE_SHARE'] # SAFE_SHARE missing for 21, use 22
    safe_share_base = B_Y / A_Y
    safe_share_from_profile = (pi * profiles['ASSET'] * profiles['SAFE_SHARE']).sum() / Ah_Y
    profiles['SAFE_SHARE'] *= safe_share_base / safe_share_from_profile
    profiles['SAFE_ASSET'] = profiles['SAFE_SHARE'] * profiles['ASSET']

    # adjust SSA profile to be constant after age 90 (otherwise it spikes, weird artifact)
    profiles.loc[90:, 'SSA'] = profiles.loc[90, 'SSA']

    # build adjusted consumption ctilde
    mortality_term = mortality * profiles['ASSET']
    convenience_term = rp * (profiles['SAFE_SHARE'] - sbar) * profiles['ASSET']
    profiles['ADJ_CONS'] = profiles['CONSUMPTION'] + mortality_term + convenience_term

    # simplified profiles
    profiles = profiles[['CONSUMPTION', 'ADJ_CONS', 'ASSET', 'INCOME', 'SSA', 'MEDICARE', 'MEDICAID', 'SAFE_ASSET']].rename(columns={
        'CONSUMPTION': 'c',
        'ADJ_CONS': 'ctilde',
        'ASSET': 'a',
        'INCOME': 'e',
        'SSA': 'ss',
        'MEDICARE': 'medicare',
        'MEDICAID': 'medicaid',
        'SAFE_ASSET': 'a_safe'
    }).fillna(0)
    profiles.to_csv('data/final_data/profiles.csv')
