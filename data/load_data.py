"""Centralize loading data. To avoid accidentally editing main data, call functions
that return copies, don't access data directly."""

import pandas as pd
import numpy as np

"""DEMOGRAPHIC DATA"""
from data.load_demo_data import *

"""AGGREGATE DATA, PROFILES, LABOR FORCE GROWTH"""
agg = pd.read_csv('data/final_data/aggregate_series.csv', index_col=0)
profiles = pd.read_csv('data/final_data/profiles.csv', index_col=0)
labor_growth = pd.read_csv('data/final_data/laborforce_growth.csv', index_col=0)
agg.index, profiles.index = agg.index.astype(int), profiles.index.astype(int)
labor_growth.index = labor_growth.index.astype(int)

def get_agg():
    return agg.copy()

def get_profiles():
    return profiles.copy()

def get_labor_growth(option=None, raw=False):
    rawstr = '_raw' if raw else ''
    if option is None:
        return labor_growth['n_L' + rawstr].copy()
    elif option == 'low':
        return labor_growth['n_L_low' + rawstr].copy()
    elif option == 'med':
        return labor_growth['n_L_med' + rawstr].copy()
    else:
        raise ValueError("Option must be 'low', 'med', or None")

def get_ineq_data():
    return pd.read_csv("data/intermediate_data/ineq_shiftshare.csv")
