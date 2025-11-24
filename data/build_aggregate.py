import tomllib
import pandas as pd
import numpy as np
import statsmodels.api as sm


bea_data = pd.read_csv("data/raw_data/BEA/bea_data.csv", index_col=0)
fred_meta = tomllib.load(open("data/downloaded_data/FRED/fred.toml", "rb"))


def build_aggregate_data():
    """Build aggregate data """
    fred_data = pd.read_csv("data/downloaded_data/FRED/fred_data.csv", index_col=0, parse_dates=True)

    # --- 1. load main source data series ---
    share_labor, share_netcapital, share_depreciation = build_income_shares()
    Ah_Y, NFA_Y, B_Y, K_Y, C_Y, Tax_Y, PB_Y, Y = build_aggregate_ratios(fred_data)
    rf = build_safe_rate(fred_data)[0]

    # --- 2. build and save trend growth (including effective labor calculation) ----
    gamma, n, g = build_trend_growth(share_labor)

    # --- 3. simple derived series ---
    tau = Tax_Y / (1 - share_depreciation)              # tax rate on GDP excluding depreciation
    A_Y = Ah_Y - NFA_Y                                  # total domestic assets
    Pi_Y = A_Y - K_Y - B_Y                              # assign non-capital, non-bond assets to capitalized profits
    delta = share_depreciation / K_Y

    # --- 4. more involved calculations for risky rate rr and related concepts ---

    # total return rr to (K+Pi)/Y includes imputed expected capital gains g * Pi/Y
    share_netcapital_incl_g = (1-tau)*share_netcapital + g*Pi_Y
    rr = share_netcapital_incl_g / (K_Y + Pi_Y)

    # after-tax profit income share consistent with Pi/Y and implied markup
    pi_Y = (rr - g) * Pi_Y / (1-tau)
    mu = 1 / (1 - pi_Y)

    # implied capital share of costs, given required return of rr
    alpha = (rr/(1-tau) + delta) * K_Y * mu

    # --- 5. add risk premium, sbar, and overall real rate r ---
    rp = rr - rf
    sbar = (B_Y / A_Y).loc[1950:2024].mean()
    r = sbar * rf + (1 - sbar) * rr

    # --- 6. add social security, medicare, medicaid data from CBO/OMB ---
    SS_Y, Medicare_Y, Medicaid_Y = load_entitlements(Y)

    # --- 7. add inequality data (built from PSID / DINA)
    Za = load_inequality()

    # --- 8. combine into dataframe  ---
    df = pd.DataFrame(dict(B_Y=B_Y, NFA_Y=NFA_Y, K_Y=K_Y, Pi_Y=Pi_Y, Ah_Y=Ah_Y, A_Y=A_Y,
                           Tax_Y=Tax_Y, PB_Y=PB_Y, C_Y=C_Y, s_L=share_labor, s_K=alpha/mu, s_Pi=pi_Y,
                           tau=tau, mu=mu, delta=delta, alpha=alpha,
                           rr=rr, rf=rf, gamma=gamma, n=n, g=g, rp=rp, sbar=sbar, r=r,
                           SS_Y=SS_Y, Medicare_Y=Medicare_Y, Medicaid_Y=Medicaid_Y, Za=Za))
    df.index.name = 'year'
    df = df.loc[1950:2024]

    # --- 9. final checks and save ---
    assert df.notna().all().all()
    df.to_csv("data/final_data/aggregate_series.csv")


def nipa_table(table_num):
    """Get dataframe whose columns are specific nipa table"""
    t = bea_data[[col for col in bea_data.columns if col.startswith(f"nipa.{table_num}:")]].copy()
    t.columns = t.columns.str.replace(f"nipa.{table_num}:", "", regex=False).astype(int)
    return t


def build_income_shares():
    """Build labor, net capital, and depreciation shares of GDP from BEA data"""

    # note: all data used is specified in bea.toml, which gives contents bea_data.csv (see also bea_metadata.json)
    gdp = nipa_table('1.1.5')[1]

    # split net domestic national income in table 1.13 into unambiguous labor & capital vs. "ambiguous" income
    t = nipa_table('1.13')

    # unambiguous labor: comp of employees for corp, hh, institutions, gov
    unambiguous_labor = t[4] + t[43] + t[50] + t[57]

    # unambiguous capital: profits/rents & interest for corp, hh, inst
    # include corp current transfer payments too (from table 1.14)
    unambiguous_capital = t[7] + t[8] + t[46] + t[47] + t[53].fillna(0) + t[54] + nipa_table('1.14')[10]

    # ambiguous non-corp bus: all income except production taxes (counted elsewhere)
    # need to add back current transfer payments (inferred from tables 1.12 and 1.14) since grouped w/taxes
    ambiguous_noncorp = t[10] - t[17] + (nipa_table('1.12')[21] - nipa_table('1.14')[10])

    # other ambiguous income: all production taxes, gov depreciation, and statistical discrepancy
    t = nipa_table('1.10')
    ambiguous_taxes = t[7] - t[8]
    ambiguous_govdep = t[23]
    ambiguous_statdisc = t[24]
    ambiguous_total = (ambiguous_noncorp + ambiguous_taxes 
                    + ambiguous_govdep + ambiguous_statdisc)
    
    # also need depreciation for later
    depreciation = t[22]

    # validate that we get GDP from summing everything up (up to rounding error)
    gdp_summed = unambiguous_labor + unambiguous_capital + ambiguous_total + depreciation
    assert (((gdp_summed - gdp)/gdp).loc[1950:2023]).abs().max() < 1E-5
    assert (((gdp_summed - gdp)/gdp).loc[2000:2023]).abs().max() < 1E-6

    # apply net labor share for unambiguous income to ambiguous income to get total breakdown
    unambiguous_net_labor_share = unambiguous_labor / (unambiguous_labor + unambiguous_capital)
    labor = unambiguous_labor + unambiguous_net_labor_share * ambiguous_total
    net_capital = unambiguous_capital + (1 - unambiguous_net_labor_share) * ambiguous_total
    assert ((labor - unambiguous_net_labor_share * (gdp - depreciation))/gdp).abs().max() < 1E-5

    # tricky part: table 1.13 currently ends in 2023, need to extrapolate to 2024
    # use compensation share of net factor income from table 1.10, assume it stays in constant proportion to above
    t10 = nipa_table('1.10')
    share_alt = t10[2] / (t10[1] - t10[7] + t10[8] - t10[21])   # comp share of net factor income, NIPA 1.10
    ratio = unambiguous_net_labor_share.dropna() / share_alt
    assert ratio.loc[1960:].std() < 0.011                       # check ratio reasonably stable over time

    labor.loc[2024] = ratio.loc[2023] * share_alt.loc[2024] * (gdp.loc[2024] - depreciation.loc[2024])
    net_capital.loc[2024] = gdp.loc[2024] - labor.loc[2024] - depreciation.loc[2024]

    # we're done, let's calculate shares, validate sum close to 1, purge remaining error from rounding
    share_labor = labor / gdp
    share_netcapital = net_capital / gdp
    share_depreciation = depreciation / gdp
    cursum = share_labor + share_netcapital + share_depreciation
    assert (cursum - 1).abs().max() < 1E-5

    share_labor /= cursum
    share_netcapital /= cursum
    share_depreciation /= cursum

    return share_labor, share_netcapital, share_depreciation


def ave_stock(series):
    """Average end-of-period stock with previous, to get better estimate of average stock over period"""
    # this is important to avoid distorting effects of inflation!
    return (series + series.shift(1)) / 2


def is_annual(series):
    """Check that series is annual, with only one observation per year"""
    return series.index.year.value_counts().eq(1).all()


def build_aggregate_ratios(fred_data):
    """Build key aggregate ratios from a mix of BEA, financial accounts, and other data"""
    # first load simplest BEA data
    Y = nipa_table('1.1.5')[1]
    C = nipa_table('1.1.5')[2]

    # now load federal government spending data
    t = nipa_table('3.2')
    Tax = t[40]                                            # federal government total receipts TODO subtract net interest
    Exp = t[44] + t[45] + t[46] + t[47].fillna(0) - t[48]  # federal government total expenditures

    assert ((Exp - t[43])/Exp).abs().max() < 1E-5          # check matches total when available
    PB = (Tax - Exp) + (t[33] - t[14].fillna(0))  # total receipts minus expenditures, plus net interest

    # household and nonprofit net worth from financial accounts
    id = 'HNONWRA027N'
    Ah = fred_data[id].dropna()
    assert fred_meta[id]['units'].startswith("Millions")
    assert fred_meta[id]['frequency'] == 'Annual, End of Period'
    assert is_annual(Ah)
    Ah = ave_stock(Ah)
    Ah.index = Ah.index.year

    # "rest of world" net worth from financial accounts, equals -NFA
    id = 'ROWNETA027N'
    NFA = -fred_data[id].dropna()
    assert fred_meta[id]['units'].startswith("Millions")
    assert fred_meta[id]['frequency'] == 'Annual, End of Period'
    assert is_annual(NFA)
    NFA = ave_stock(NFA)
    NFA.index = NFA.index.year

    # Treasury debt held by the public, end of *fiscal* year, from CEA
    # Fiscal year ends in June through 1970, changes afterward, so only use this through 1970
    id = 'FYGFDPUB'
    B_cea = fred_data[id].dropna()
    assert fred_meta[id]['units'].startswith("Billions")
    assert fred_meta[id]['frequency'] == 'Annual, Fiscal Year'
    B_cea *= 1000
    assert (B_cea[:'1970'].dropna().index.month == 6).all() # fiscal year ends in June thru 1970, so take this as yearly ave

    # Treasury debt held by public, end of calendar quarter, from Treasury (from 1970 onward)
    B_treas = fred_data['FYGFDPUN'].dropna()
    assert fred_meta['FYGFDPUN']['units'].startswith("Millions")
    assert np.abs(B_treas.loc['1970-04-01'] / B_cea.loc['1970-06-30'] - 1) < 0.03 # series roughly line up for end of 1970Q2
    B_treas = ave_stock(B_treas.resample('YS').last())

    # combine CEA and Treasury data to get overall debt series
    B = pd.concat([B_cea[:'1970'], B_treas['1971':]])
    B.index = B.index.year

    # private capital from fixed assets accounts, extend to 2024 using IMA data
    K = bea_data['fa.2.1:1'].loc[1947:].copy()
    K_ima = capital_from_ima(fred_data)
    assert (K_ima / K - 1).abs().max() < 1E-5
    K.loc[2024] = K_ima.loc[2024]
    K = ave_stock(K)

    return Ah/Y, NFA/Y, B/Y, K/Y, C/Y, Tax/Y, PB/Y, Y


def capital_from_ima(fred_data):
    """Alternate private capital series from IMA data, extends to 2024"""
    # load lines 8, 12, and 13 from L.4.s via FRED (total, fed, and state/local fixed capital)
    lines = {8: 'BOGZ1FL885019865A', 12: 'BOGZ1FL315015005A', 13: 'BOGZ1FL215015005A'}
    assert all(fred_meta[v]['units'].startswith("Millions") for v in lines.values())
    K_ima = fred_data[lines[8]] - fred_data[lines[12]] - fred_data[lines[13]]
    K_ima = K_ima.resample('YS').last().dropna()
    K_ima.index = K_ima.index.year
    return K_ima


def build_safe_rate(fred_data):
    # --- 1: get annual nominal 5-year yield ---

    # load 5-year and 3-month monthly Treasury yields via Fred
    i5, i3m = fred_data['GS5'].dropna() / 100, fred_data['TB3MS'].dropna() / 100
    assert (fred_meta[k]['units'] == "Percent" and fred_meta[k]['frequency'] == 'Monthly' for k in ('GS5', 'TB3MS'))

    # want 5-year, but this only starts in 1953-04, use fitted from 3-month until then
    X = sm.add_constant(i3m.loc["1953-04-01":"1959"])
    y = i5.loc["1953-04-01":"1959"]
    model = sm.OLS(y, X).fit()
    assert model.rsquared > 0.8

    alpha, beta = model.params
    i5 = i5.reindex(i3m.index).fillna(alpha + beta * i3m)
    i5a = i5.resample('YS').mean()['1950':]
    i5a.index = i5a.index.year
    
    # --- 2: get expected inflation ---

    # Cleveland Fed has 5-year expected inflation starting in 1982
    pi_e5 = pd.read_excel(pd.ExcelFile('data/raw_data/Cleveland Fed/Inflation expectations.xlsx'),
                          sheet_name='Expected Inflation', header=0, index_col=0)[' 5 year Expected Inflation']
    
    # prior to that, use a 5-year centered average of realized CPI inflation
    cpi = fred_data['CPIAUCSL'].dropna()
    assert fred_meta['CPIAUCSL']['units'] == "Index" and fred_meta['CPIAUCSL']['frequency'] == 'Monthly'
    pi_c5 = (cpi.shift(-30) / cpi.shift(30))**(1/5) - 1

    # validate that in overlapping period until pandemic, these were roughly similar
    assert pi_e5.loc['1982':'2019'].corr(pi_c5.loc['1982':'2019']) > 0.8
    assert np.abs((pi_e5.loc['1982':'2019'] - pi_c5.loc['1982':'2019']).mean()) < 0.0015

    # take annual averages, phase in equally in 1982
    pi_e5a, pi_c5a = pi_e5.resample('YS').mean(), pi_c5.resample('YS').mean()
    pi_e5a.index, pi_c5a.index = pi_e5a.index.year, pi_c5a.index.year

    pi_e5a = pd.concat([pi_c5a.loc[1950:1981], 
                        pd.Series([(pi_c5a.loc[1982] + pi_e5a.loc[1982])/2], index=[1982]),
                        pi_e5a.loc[1983:]])
    
    
    # --- 3: combine to get real rate, get slow-moving trend component ---
    rf_raw = (1 + i5a) / (1 + pi_e5a) - 1
    rf = sm.tsa.filters.hpfilter(rf_raw, lamb=100)[1]

    return rf, rf_raw


def build_trend_growth(share_labor):
    """Build effective labor trend growth and overall growth, save labor csv and return gamma, n, g"""
    from data.load_demo_data import get_N

    # load baseline gross labor profile
    profiles = pd.read_csv('data/intermediate_data/profiles.csv', index_col='AGE')
    profiles.index = profiles.index.astype(int)
    e_j = profiles['INCOME'].ffill().fillna(0)

    # calculate population growth weighted by baseline labor profile, raw and smoothed
    pops = [get_N(), get_N('low'), get_N('med')]
    cols = ['n_L', 'n_L_low', 'n_L_med']
    df = {}
    for pop_cur, col in zip(pops, cols):
        L = e_j @ pop_cur
        n_L = (L / L.shift(1) - 1).bfill()
        df[col] = sm.tsa.filters.hpfilter(n_L, lamb=100)[1]
        df[col + '_raw'] = n_L
    df = pd.DataFrame(df, index=pops[0].columns)

    # enforce that growth is the same 2024 and before
    assert (df.loc[:2024, 'n_L_low'] - df.loc[:2024, 'n_L']).abs().max() < 2e-6
    assert (df.loc[:2024, 'n_L_med'] - df.loc[:2024, 'n_L']).abs().max() < 2e-6
    assert df.loc[:2024, 'n_L_low_raw'].equals(df.loc[:2024, 'n_L_raw'])
    assert df.loc[:2024, 'n_L_med_raw'].equals(df.loc[:2024, 'n_L_raw'])
    df.loc[:2024, 'n_L_low'] = df.loc[:2024, 'n_L']
    df.loc[:2024, 'n_L_med'] = df.loc[:2024, 'n_L']

    df.to_csv('data/final_data/laborforce_growth.csv')

    # load TFP growth from Fernald data
    df_tfp = pd.read_excel(pd.ExcelFile('data/raw_data/Fernald/fernald_tfp.xlsx'),
                        sheet_name='annual', usecols=['year','dtfp_util'])
    df_tfp = df_tfp.rename(columns={"dtfp_util":"TFP_g"})
    df_tfp.set_index('year', inplace=True)

    gamma_raw = (df_tfp['TFP_g'] / (100*share_labor)).loc[1950:2024]
    gamma = sm.tsa.filters.hpfilter(gamma_raw, lamb=100)[1]

    n = df['n_L'].loc[1950:2024]
    g = (1 + gamma) * (1 + n) - 1

    return gamma, n, g


def load_entitlements(Y):
    """Load Medicare+Medicaid data from CBO and Social Security data from OMB"""

    df_cbo = pd.read_excel(
        'data/raw_data/CBO/Historical-Budget-Data.xlsx',
        sheet_name="5a. Mandatory Outlays (GDP)", header=7, usecols="A:D").iloc[:63]
    df_cbo.columns = ['year', 'SS_Y', 'Medicare_Y', 'Medicaid_Y']
    df_cbo['year'] = df_cbo['year'].astype(int)
    df_cbo = df_cbo.set_index('year')
    df_cbo = df_cbo.apply(lambda s: pd.to_numeric(s, errors='coerce')).astype(float) / 100

    ss_omb = pd.read_excel('data/raw_data/OMB/BUDGET-2026-HIST.xlsx', sheet_name="hist03z1", header=1).iloc[7, 1:]
    ss_omb = ss_omb.loc[ss_omb.index != 'TQ']
    ss_omb.index = ss_omb.index.astype(int)
    ss_omb = pd.to_numeric(ss_omb, errors='coerce')
    SS_Y = ss_omb / Y

    assert (df_cbo['SS_Y'] - SS_Y).abs().mean() < 0.0005    # data consistent in overlapping years
    df_cbo = df_cbo.reindex(range(1950, 2025)).fillna(0)    # early medicare / medicaid are zeros

    return SS_Y, df_cbo['Medicare_Y'], df_cbo['Medicaid_Y']


def load_inequality():
    df = pd.read_csv('data/intermediate_data/inequality.csv', index_col=0)['Za']
    return df.reindex(range(1950, 2025)).bfill().ffill()
