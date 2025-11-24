import pandas as pd
import numpy as np
from scipy import optimize
import copy

import asset_supply as supply, asset_demand as demand
import data.load_data as ld
from utilities import Settable


def ssmed_forecasts(SS_Y_0, Medicare_Y_0, Medicaid_Y_0, profiles_j, pi_jt, baseline_year):
    """Use pi_jt to forecast change in agg SS/GDP and (Medicare + Medicaid)/GDP,
    starting from baseline_year"""
    e_j, ss_j, medicare_j, medicaid_j = (profiles_j['e'], profiles_j['ss'], 
                                         profiles_j['medicare'], profiles_j['medicaid'])

    L_shift = (e_j @ pi_jt) / (e_j @ pi_jt.loc[:, baseline_year])
    SS_shift = (ss_j @ pi_jt) / (ss_j @ pi_jt.loc[:, baseline_year])
    Medicare_shift = (medicare_j @ pi_jt) / (medicare_j @ pi_jt.loc[:, baseline_year])
    Medicaid_shift = (medicaid_j @ pi_jt) / (medicaid_j @ pi_jt.loc[:, baseline_year])

    SS_Y_forecast = SS_Y_0 * SS_shift / L_shift
    Medicare_Y_forecast = Medicare_Y_0 * Medicare_shift / L_shift
    Medicaid_Y_forecast = Medicaid_Y_0 * Medicaid_shift / L_shift
    return SS_Y_forecast, Medicare_Y_forecast, Medicaid_Y_forecast


def debt_evolution(rf, g, PB_Y, B_Y_0):
    """Given agg_t with constant 'rf', and 'g', and 'PB_Y' series, as well as B_Y in initial year,
    return complete path of debt B_Y"""
    B_Y = pd.Series(dtype=float, index=g.index)
    B_Y.loc[B_Y.index[0]] = B_Y_0

    for t in B_Y.index[1:]:
        B_Y.loc[t] = (B_Y.loc[t-1] * (1 + rf) / (1 + g.loc[t]) - PB_Y.loc[t-1])

    return B_Y


def service_cost(rf, g, B_Y):
    """Compute the cost of servicing debt."""
    return (rf - g) / (1 + g) * B_Y


def tau_l_stabilize(Adj_Y, SS_Y, s_L, tau):
    """Compute tau_l increase needed to stabilize budget, given adjustment Adj_Y"""
    # we interpret recorded SS/Y as being net of 'tau', gross up for our calculation
    SS_Y_gross = SS_Y / (1 - tau) 

    # dtau_l needed to stabilize budget: divide by tax base (s_L + SS_Y)
    dtau_l = Adj_Y / (s_L + SS_Y_gross)

    # return new tax and size of adjustment
    return tau + dtau_l


def adjusted_asset_demand_change(agg_t):
    """Compute 'adjusted' asset demand change, accounting for tax changes needed for stabilization"""
    # assume agg_t has Ah_Y, PB_Y, B_Y, SS_Y, K_Y, Pi_Y, and (smoothed) g reflecting projections, plus constant rf, alpha, NFA, tau
    B_Y_capacity = agg_t.apply(lambda row: solve_fiscal_capacity(
        **row[['Ah_Y', 'PB_Y', 'SS_Y', 'K_Y', 'Pi_Y', 'g', 'rf', 's_L', 'NFA_Y', 'tau']].to_dict()), axis=1)
    Ah_Y_capacity = B_Y_capacity + agg_t['K_Y'] + agg_t['Pi_Y'] + agg_t['NFA_Y']
    return Ah_Y_capacity - agg_t['Ah_Y'].iloc[0]


def solve_fiscal_capacity(Ah_Y, PB_Y, SS_Y, K_Y, Pi_Y, g, rf, s_L, NFA_Y, tau):
    """solve for 'fiscal capacity' B_Y given other variables"""
    def B_Y_fixed_point(B_Y):
        Adj_Y = -(PB_Y - service_cost(rf, g, B_Y))
        tau_l = tau_l_stabilize(Adj_Y, SS_Y, s_L, tau)
        Ah_Y_adjusted = Ah_Y * (1 - tau_l) / (1 - tau)
        mkt_clearing = Ah_Y_adjusted - NFA_Y - K_Y - Pi_Y - B_Y
        return mkt_clearing

    return optimize.root_scalar(B_Y_fixed_point, bracket=[-2, 10]).root


"""Code for 'long-run' (2100) analysis starting in section 5 and continuing through 6"""

class AssetEntitlement:
    def __init__(self, agg, profiles, pi):
        """Tracking household asset and entitlement-to-GDP ratios, with data that can be used for shift shares."""
        self.pi = pi
        self.profiles = profiles

        # make sure that Ah_Y, etc. are immutable scalars for safety
        self.Ah_Y = float(agg['Ah_Y'])
        self.SS_Y = float(agg['SS_Y'])
        self.Medicare_Y = float(agg['Medicare_Y'])
        self.Medicaid_Y = float(agg['Medicaid_Y'])
        self.B_A = float(agg['B_Y']/agg['A_Y'])
        self.aftertaxwage_Y = (1 - float(agg['tau'])) * float(agg['s_L'])
        # TODO: deal with Asafe, not sure what's going on there

    def update_from_shifts(self, Ah_shift, L_shift, SS_shift, Medicare_shift, Medicaid_shift, Asafe_shift=None):
        # Y scales with L shift, so ratios vs. GDP include it in denominator
        self.Ah_Y *= Ah_shift / L_shift
        self.SS_Y *= SS_shift / L_shift
        self.Medicare_Y *= Medicare_shift / L_shift
        self.Medicaid_Y *= Medicaid_shift / L_shift
        if Asafe_shift is not None:
            self.B_A *= Asafe_shift / Ah_shift

    def demographic_shift(self, pi_new, gamma_shift=1, safe_shift=False):
        # cohort-loading productivity growth shift equivalent to demographic shift in pi
        pi_new = pi_new / gamma_shift ** np.arange(len(pi_new))
        pi_new /= pi_new.sum()

        # demographic shifts to assets, labor, ss, and medicaid/medicare, as ratios
        shifts = [(pi_new @ self.profiles[k]) / (self.pi @ self.profiles[k]) 
                    for k in ['a', 'e', 'ss', 'medicare', 'medicaid', 'a_safe']]
        if not safe_shift: 
            shifts[-1] = 1  # no change to safe share of assets
        self.update_from_shifts(*shifts)
        self.pi = pi_new

    def retirement_age_shift(self, ret_age):
        ss_j, medicare_j = self.profiles['ss'], self.profiles['medicare']

        # for SS, infer that level at 59 is non-retirement benefits, not subject to retirement age
        # similarly for medicare, infer everything before 65 is non-standard medicare (e.g. for SSDI recipients / dialysis)
        ss_ret_j = ss_j.loc[60:] - ss_j.loc[59]
        med_ret_j = medicare_j.loc[65:] - medicare_j.loc[64]

        # what is the implied *relative* decline in SS spending?
        SS_decline = (self.pi.loc[60:ret_age-1] @ ss_ret_j.loc[60:ret_age-1]) / (self.pi @ ss_j)
        Medicare_decline = (self.pi.loc[65:ret_age-1] @ med_ret_j.loc[65:ret_age-1]) / (self.pi @ medicare_j)

        # assume labor supply fully replaces social security income, calculate *relative* implied increase in labor supply
        # note that social security SS_Y is already in "after-tax" units, so compare to aftertaxwage_Y
        L_increase = 1 + self.SS_Y / self.aftertaxwage_Y * SS_decline 
        
        self.update_from_shifts(1, L_increase, 1 - SS_decline, 1 - Medicare_decline, 1)

    def generosity_shift(self, generosity_shift, r, g):
        coef = demand.get_ss_coefficient(self.profiles['ctilde'], self.profiles['ss'], self.pi, r, g)
        Ah_Y_shift = 1 + coef * (generosity_shift - 1) * self.SS_Y / self.Ah_Y
        dExp_Y = (generosity_shift - 1) * (self.SS_Y + self.Medicare_Y + self.Medicaid_Y)
        self.update_from_shifts(Ah_Y_shift, 1, generosity_shift, generosity_shift, generosity_shift)
        return dExp_Y
    
    def mu_shift(self, mu_shift):
        # wages decline, so asset demand and SS/Med spending decline
        self.update_from_shifts(1 / mu_shift, 1, 1 / mu_shift, 1 / mu_shift, 1 / mu_shift)
        self.aftertaxwage_Y /= mu_shift

    def optional_reset(self, agg, **kwargs):
        if not kwargs.get('use_ssmed_shift', True):
            self.SS_Y, self.Medicare_Y, self.Medicaid_Y = agg['SS_Y'], agg['Medicare_Y'], agg['Medicaid_Y']
        if not kwargs.get('use_ad_shift', True):
            self.Ah_Y = agg['Ah_Y']

    def primary_balance_change(self, agg_old):
        return (agg_old['SS_Y'] - self.SS_Y) + (agg_old['Medicare_Y'] - self.Medicare_Y) + (agg_old['Medicaid_Y'] - self.Medicaid_Y)

class Production(Settable):
    def __init__(self, mu, alpha, rr, delta, tau_l, tau_k, g):
        self.mu, self.alpha, self.rr, self.delta = mu, alpha, rr, delta
        self.tau_l, self.tau_k = tau_l, tau_k
        self.g = g

    @staticmethod
    def from_agg(agg, g):
        return Production(agg['mu'], agg['alpha'], agg['r'] + agg['sbar'] * agg['rp'], agg['delta'], agg['tau'], agg['tau'], g)

    @property
    def taxes(self):
        # total taxes out of production as fraction of GDP
        return self.tau_l * self.s_L + self.tau_k * (1 - self.delta * self.K_Y - self.s_L)
    
    @property
    def K_Y(self):
        return supply.get_K_Y(self.alpha, self.mu, self.rr, self.tau_k, self.delta)
    
    @property
    def Pi_Y(self):
        return supply.get_Pi_Y(self.mu, self.g, self.rr, self.tau_k)

    @property
    def Apriv_Y(self):
        return self.K_Y + self.Pi_Y

    @property
    def s_L(self):
        """Pre-tax labor share of GDP"""
        return (1 - self.alpha) / self.mu


class Rates(Settable):
    def __init__(self, r, rp, sbar, g):
        self.r, self.rp, self.sbar, self.g = r, rp, sbar, g

    @property
    def rf(self):
        return self.r - (1 - self.sbar) * self.rp
    
    @property
    def rr(self):
        return self.r + self.sbar * self.rp
    
    @property
    def service_rate(self):
        """What is the steady-state cost of servicing debt, as a fraction of that debt?"""
        return (self.rf - self.g) / (1 + self.g)
    
    def update_r(self, prod, fiscal):
        """If rr in 'rates' not yet in prod, update, and add implied tax change to updated fiscal"""
        if self.rr != prod.rr:
            Tax_Y_chg = prod.set(rr=self.rr).taxes - prod.taxes
            prod = prod.set(rr=self.rr)
            return prod, fiscal
        else:
            return prod, fiscal
    

class Fiscal(Settable):
    def __init__(self, B_Y, tau_l, tau_k, Exp_Y):
        self.B_Y, self.tau_l, self.tau_k, self.Exp_Y = B_Y, tau_l, tau_k, Exp_Y

    def balance(self, rates, prod):
        assert rates.rr == prod.rr and prod.tau_k == self.tau_k and prod.tau_l == self.tau_l
        return prod.taxes - rates.service_rate * self.B_Y - self.Exp_Y
    
    def adjust_tau_l(self, prod, ae, tau_l):
        """Updates fiscal, prod, ae for labor tax change"""
        dSS_Y = -ae.SS_Y / (1 - self.tau_l) * (tau_l - self.tau_l)
        ae = copy.copy(ae)
        ae.update_from_shifts((1 - tau_l) / (1 - self.tau_l), 1, dSS_Y / ae.SS_Y, 1, 1)
        fiscal = self.set(tau_l=tau_l, Exp_Y=self.Exp_Y + dSS_Y)
        prod = prod.set(tau_l=fiscal.tau_l)
        return fiscal, prod, ae
    
    def adjust_tau(self, prod, ae, tau):
        """Updates fiscal, prod, ae for overall tax change"""
        fiscal, prod, ae = self.adjust_tau_l(prod, ae, tau)
        fiscal, prod = fiscal.set(tau_k=tau), prod.set(tau_k=tau)
        return fiscal, prod, ae
    
    def adjust_generosity(self, rates, prod, ae, generosity_cut):
        ae = copy.copy(ae)
        ae.generosity_shift(1 - generosity_cut, rates.r, rates.g)

    def tau_l_stabilize(self, rates, prod, ae):
        dtau_l = -self.balance(rates, prod) / (prod.s_L + ae.SS_Y / (1 - self.tau_l))
        return self.adjust_tau_l(prod, ae, self.tau_l + dtau_l)

    def tau_stabilize(self, rates, prod, ae):
        def get_balance(tau):
            fiscal, prod_new, _ = self.adjust_tau(prod, ae, tau)
            return fiscal.balance(rates, prod_new)
        tau = optimize.root_scalar(lambda tau: get_balance(tau), bracket=[0, 0.9]).root
        return self.adjust_tau(prod, ae, tau)
    
    def generosity_stabilize(self, rates, prod, ae):
        # note: here we're computing coefficient around current r, not initial r (both valid 1st-order approximations)
        generosity_cut = -self.balance(rates, prod) / (ae.SS_Y + ae.Medicare_Y + ae.Medicaid_Y)
        ae = copy.copy(ae)
        dExp_Y = ae.generosity_shift(1 - generosity_cut, rates.r, rates.g)
        fiscal = self.set(Exp_Y=self.Exp_Y + dExp_Y)
        return fiscal, prod, ae, generosity_cut
    
    def compute_adjustment(self, rates, prod, ae, instrument):
        if instrument == 'tau_l':
            fiscal, prod, ae = self.tau_l_stabilize(rates, prod, ae)
            inst = fiscal.tau_l
        elif instrument == 'tau':
            fiscal, prod, ae = self.tau_stabilize(rates, prod, ae)
            inst = fiscal.tau_l  # note: both tau_l and tau_k are set to same value
        elif instrument == 'generosity':
            fiscal, prod, ae, inst = self.generosity_stabilize(rates, prod, ae)
        else:
            raise ValueError(f"Unknown instrument: {instrument}")
        assert np.isclose(fiscal.balance(rates, prod), 0), f'Fiscal not balanced after adjustment: {fiscal.balance(rates, prod)}'
        return fiscal, prod, ae, inst


def growth_rate(n, gamma, yr_old, yr_new, **kwargs):
    # for figure option where we shut down asset demand shift entirely, also shut down labor growth change
    n_cur = n.loc[yr_new] if kwargs.get('use_ad_shift', True) else n.loc[yr_old]
    if kwargs.get('gamma_shift', None) is not None:
        gamma = (1 + gamma) * kwargs['gamma_shift'] - 1
    g = (1 + gamma) * (1 + n_cur) - 1
    return g


def long_run_equilibrium(B_Y, agg_init, profiles, logad_other, eps_d, 
                            yr_old=2024, yr_new=2100, scenario=None, instrument='tau_l', nu=0., **kwargs):
    
    pi, n = ld.get_pi(option=scenario), ld.get_labor_growth(option=scenario)
    g = growth_rate(n, agg_init['gamma'], yr_old, yr_new, **kwargs)
    prod = Production.from_agg(agg_init, g)

    # load asset and entitlement ratios, apply demographic shift (which we always use) and other shifts
    ae = AssetEntitlement(agg_init, profiles, pi[yr_old])
    ae.demographic_shift(pi[yr_new], gamma_shift=kwargs.get('gamma_shift', 1),
                                     safe_shift=kwargs.get('portfolio_shift', False))
    ae.update_from_shifts(np.exp(logad_other), 1, 1, 1, 1)

    # special cases (always separate): change in retirement age, generosity, markup, or ignore shifts
    ae.generosity_shift(kwargs.get('generosity_shift', 1), agg_init['r'], g)
    ae.mu_shift(kwargs.get('mu_shift', 1))
    if kwargs.get('retirement_age', None) is not None:
        ae.retirement_age_shift(kwargs['retirement_age'])
    ae.optional_reset(agg_init, **kwargs)

    # primary balance change, assuming no change in tax rate; note tax base effect from markup change
    Exp_Y = agg_init['Tax_Y'] - agg_init['PB_Y'] - ae.primary_balance_change(agg_init) + kwargs.get('dG_Y', 0)
    fiscal = Fiscal(B_Y, agg_init['tau'], agg_init['tau'], Exp_Y)
    prod = Production.from_agg(agg_init, g).set(mu=prod.mu*kwargs.get('mu_shift', 1))

    # inner solve for equilibrium
    rp_bar, sbar = agg_init['rp'], agg_init['sbar']
    def get_mkt_clearing(r, rp=None, verbose=False):
        rates = Rates(r, (rp if rp is not None else rp_bar), sbar, g)
        prod_cur = prod.set(rr=rates.rr)

        # adjust asset demand to reflect return (log-linearly)
        ae_cur = copy.copy(ae)
        ae_cur.Ah_Y *= np.exp(eps_d * (r - agg_init['r']))

        # find fiscal adjustment, including effect on asset supply
        Adj_Y = -fiscal.balance(rates, prod_cur)
        _, prod_cur, ae_cur, inst = fiscal.compute_adjustment(rates, prod_cur, ae_cur, instrument)
        A_Y = B_Y + prod_cur.Apriv_Y
        mkt_clearing = A_Y - ae_cur.Ah_Y + agg_init['NFA_Y']
        if nu != 0:
            # if endogenous rp, also return error in condition for rp
            mkt_clearing = (mkt_clearing, rp - rp_bar + nu*(B_Y / A_Y - ae_cur.B_A))
        return mkt_clearing, (rates.rf, Adj_Y, rates.service_rate*B_Y, inst)

    if nu == 0:
        r = optimize.root_scalar(lambda r: get_mkt_clearing(r)[0], bracket=[g - sbar*rp_bar + 0.001, g - sbar*rp_bar + 0.08]).root
        rf, Adj_Y, PB_Y, inst = get_mkt_clearing(r)[1]
    else:
        # solve over r and rp because rp is endogenous
        result = optimize.root(lambda x: get_mkt_clearing(x[0], x[1])[0], x0=[g + 0.03 + 0.01*(B_Y-1), rp_bar - 0.02*(B_Y-1)], method='hybr')
        if not result.success:
            return np.nan, np.nan, np.nan, np.nan, np.nan # some convergence issues for extreme cases
        r, rp = result.x
        rf, Adj_Y, PB_Y, inst = get_mkt_clearing(r, rp, verbose=True)[1]
    
    return rf, Adj_Y, PB_Y, inst, r


def long_run_equilibrium_all(B_Ys, *args, **kwargs):
    xs = zip(*[long_run_equilibrium(B_Y, *args, **kwargs) for B_Y in B_Ys])
    rfs, Adjs, PB_Ys, tau_ls, rs = (np.array(x) for x in xs)
    return rfs, Adjs, PB_Ys, tau_ls, rs


def endog_rp_system(dlogB, dr, drp, B_A, eps_d, eps_s, sbar, nu):
    # given dlogB and changes in dr and drp, evaluate market clearing and risk premium conditions
    dlogAd = eps_d * dr                  # asset demand
    dlogAs = -eps_s * (dr + sbar * drp)  # asset supply (r^r enters here)
    mkt_clearing = dlogB*B_A + dlogAs - dlogAd
    drp_eq = nu*(dlogB - dlogAd)*B_A + drp
    return np.array([mkt_clearing, drp_eq])


def endog_rp_semielasticities(B_A, eps_d, eps_s, sbar, nu):
    # get total derivatives of dr, drp, etc. with respect to dlogB
    A = np.stack([endog_rp_system(*args, B_A, eps_d, eps_s, sbar, nu) for args in
                  [(1, 0, 0), (0, 1, 0), (0, 0, 1)]], axis=1)
    dr, drp = np.linalg.solve(A[:, 1:], -A[:, 0])
    assert np.allclose(endog_rp_system(1, dr, drp, B_A, eps_d, eps_s, sbar, nu), 0)
    drf = dr - (1 - sbar) * drp
    drr = dr + sbar * drp
    return dr, drp, drf, drr


def dsir_all(B_Y, A_Y, eps_d, eps_s, sbar, nus):
    return np.array([endog_rp_semielasticities(B_Y/A_Y, eps_d, eps_s, sbar, nu)[2] for nu in nus])/B_Y
