"""Centralize loading data. To avoid accidentally editing main data, call functions
that return copies, don't access data directly."""

import pandas as pd
import numpy as np

"""DEMOGRAPHIC DATA"""

pop_low = pd.read_csv('data/downloaded_data/UN/pop_by_age_low.csv', index_col='age')
pop_med = pd.read_csv('data/downloaded_data/UN/pop_by_age_medium.csv', index_col='age')
pop_high = pd.read_csv('data/downloaded_data/UN/pop_by_age_high.csv', index_col='age')
pop_low.columns, pop_med.columns, pop_high.columns = pop_low.columns.astype(int), pop_med.columns.astype(int), pop_high.columns.astype(int)
pop = np.sqrt(pop_low * pop_med)
mortality = pd.read_csv('data/downloaded_data/UN/mortality.csv', index_col='age')
mortality.columns = mortality.columns.astype(int)
tfr = pd.read_csv('data/downloaded_data/UN/tfr.csv', index_col=0)

def get_N(option=None):
    if option is None:
        return pop.copy()
    elif option == 'low':
        return pop_low.copy()
    elif option == 'med':
        return pop_med.copy()
    else:
        raise ValueError("Option must be 'low', 'med', or None")

def get_pi(option=None):
    if option is None:
        return pop / pop.sum()
    elif option == 'low':
        return pop_low / pop_low.sum()
    elif option == 'med':
        return pop_med / pop_med.sum()
    else:
        raise ValueError("Option must be 'low', 'med', or None")

def get_phi():
    phi = (1 - mortality)
    return phi

def get_tfr():
    return tfr.copy()
