import numpy as np
import pandas as pd
from inspect import signature

import asset_supply as supply
from data.load_data import get_agg
agg = get_agg()


As_parameters = signature(supply.get_asset_supply).parameters
KY_parameters = signature(supply.get_K_Y).parameters
PiY_parameters = signature(supply.get_Pi_Y).parameters

def test_data_consistency():
    # test entire asset supply function
    As_inputs = agg[As_parameters]
    As_Y = As_inputs.apply(lambda row: supply.get_asset_supply(**row.to_dict()), axis=1)
    assert np.allclose(As_Y, agg['A_Y'])

    # test K_Y and Pi_Y functions
    KY_inputs = agg[KY_parameters]
    K_Y = KY_inputs.apply(lambda row: supply.get_K_Y(**row.to_dict()), axis=1)
    assert np.allclose(K_Y, agg['K_Y'])

    PiY_inputs = agg[PiY_parameters]
    Pi_Y = PiY_inputs.apply(lambda row: supply.get_Pi_Y(**row.to_dict()), axis=1)
    assert np.allclose(Pi_Y, agg['Pi_Y'])


def test_eps_s():
    row = agg.loc[1998, ['n', 'gamma', 'mu', 'B_Y', 'tau', 'alpha', 'delta', 'rp', 'r', 'sbar']] # arbitrary year
    eps_s = supply.get_eps_s(**row.to_dict())
    h = 1E-5
    eps_s_numerical = -(supply.get_asset_supply(**{**row.to_dict(), 'r': row['r'] + h})
                       - supply.get_asset_supply(**{**row.to_dict(), 'r': row['r'] - h})) / (2 * h * agg.loc[1998, 'A_Y'])
    assert np.isclose(eps_s, eps_s_numerical, rtol=1E-5, atol=1E-5), f"eps_s mismatch: {eps_s} vs {eps_s_numerical}"

