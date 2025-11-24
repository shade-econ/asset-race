import numpy as np
import pytest

import life_cycle as lc
import utilities as util


@pytest.fixture
def calib_lc():
    """Life-cycle calibration only"""
    return lc.example_calibration()

@pytest.fixture
def calib():
    """Full calibration for model, including gamma and n for cohort growth"""
    return lc.example_calibration() | {'r': 0.05, 'gamma': 0.01, 'n': 0.01216}

@pytest.fixture
def calib_simple():
    """Full calibration for model, but where r=g."""
    return lc.example_calibration() | {'r': 1.01*1.0123 - 1, 'gamma': 0.01, 'n': 0.0123}

@pytest.fixture
def ss_lc(calib_lc):
    return lc.compute_lifecycle(**calib_lc)

@pytest.fixture
def ss(calib):
    return lc.compute_economy(**calib)

@pytest.fixture
def ss_simple(calib_simple):
    return lc.compute_economy(**calib_simple)


def test_income_change(calib, ss):
    np.random.seed(14231)
    dy = np.random.rand(len(ss['y']))
    dA = lc.suffstat_income_change(ss['ctilde'], dy, ss['pi'], ss['r'], ss['g'])
    dA_numerical = util.num_diff_advanced(lc.compute_economy, calib, dy, 'y', 'A')
    np.testing.assert_allclose(dA, dA_numerical, rtol=1e-9, atol=1e-9)


def test_income_change_simple(calib_simple, ss_simple):
    np.random.seed(512)
    dy = np.random.rand(len(ss_simple['y']))
    dA = lc.suffstat_income_change_simple(ss_simple['ctilde'], dy, ss_simple['pi'], ss_simple['r'])
    dA_numerical = util.num_diff_advanced(lc.compute_economy, calib_simple, dy, 'y', 'A')
    np.testing.assert_allclose(dA, dA_numerical, rtol=1e-9, atol=1e-9)


def test_r_change(calib, ss):
    eps_d = lc.suffstat_eps_d(ss['ctilde'], ss['a'], ss['pi'], ss['r'], ss['g'], ss['eis'])
    eps_d_numerical = util.num_diff_advanced(lc.compute_economy, calib, 1, 'r', 'A') / ss['A']
    np.testing.assert_allclose(eps_d, eps_d_numerical, rtol=1e-7, atol=1e-7)


def test_r_change_simple(calib_simple, ss_simple):
    eps_d = lc.suffstat_eps_d_simple(ss_simple['ctilde'], ss_simple['a'], ss_simple['pi'], ss_simple['r'], ss_simple['eis'])
    eps_d_numerical = util.num_diff_advanced(lc.compute_economy, calib_simple, 1, 'r', 'A') / ss_simple['A']
    print(f'eps_d: {eps_d:.2f}, eps_d_numerical: {eps_d_numerical:.2f}')
    np.testing.assert_allclose(eps_d, eps_d_numerical, rtol=1e-7, atol=1e-7)


def test_mortality_change(calib, ss):
    """test claim that mortality change equivalent to income change based on annuitized assets"""

    # create arbitrary changes in survival curve by numerically differentiating Gompertz
    gomp = dict(b=0.00025, c=0.088, t=np.arange(len(ss['Phi'])))
    dPhi_1 = util.num_diff_advanced(lc.gompertz_survival, gomp, gomp['b'], 'b')
    dPhi_2 = util.num_diff_advanced(lc.gompertz_survival, gomp, gomp['c'], 'c')
    dPhi = 0.01*dPhi_1 + dPhi_2
    dphi = util.num_diff_advanced(phi_from_Phi, {'Phi': ss['Phi']}, dPhi, 'Phi')

    # get end-of-period annuitized assets, note that this is 1+gamma times today's one-period-older incoming
    x = np.append((ss['a']-ss['b'])[1:]*(1+ss['gamma']), 0)

    dA = lc.suffstat_income_change(ss['ctilde'], -dphi*x, ss['pi'], ss['r'], ss['g'])
    dA_numerical = ss['pi'] @ util.num_diff_advanced(lc.compute_economy, calib, dPhi, 'Phi', 'a')
    np.testing.assert_allclose(dA, dA_numerical, rtol=1e-7, atol=1e-7)


def test_cohort_growth_change(calib, ss):
    """Test compositional formula for cohort growth change"""
    # cohort growth change alters gamma and also the cross-sectional profile
    dA_gamma = util.num_diff_advanced(lc.compute_economy, calib, 1+ss['gamma'], 'gamma', 'A')
    dy = -np.arange(len(ss['y'])) * ss['y']
    dA_y = util.num_diff_advanced(lc.compute_economy, calib, dy, 'y', 'A')

    log_effect_numerical = (dA_gamma + dA_y) / ss['A'] - (ss['pi'] @ dy) / (ss['pi'] @ ss['y'])

    # now compute directly from compositional approach
    dpi = util.num_diff_advanced(tilted_pi, dict(pi=ss['pi'], gamma=0), 1, 'gamma')
    log_effect = (dpi @ ss['a']) / ss['A'] - (dpi @ ss['y']) / (ss['pi'] @ ss['y'])

    np.testing.assert_allclose(log_effect, log_effect_numerical, rtol=1e-7, atol=1e-7)


def test_time_growth_change(calib, ss):
    """Test life-cycle formula for time growth change"""
    # time growth change only alters gamma, not the cross-sectional profile
    log_effect_numerical = util.num_diff_advanced(lc.compute_economy, calib, 1+ss['gamma'], 'gamma', 'A') / ss['A']

    # compute directly from life-cycle formula
    # should equal compositional change plus a life-cycle effect from the "tilt"
    dpi = util.num_diff_advanced(tilted_pi, dict(pi=ss['pi'], gamma=0), 1, 'gamma')
    log_effect_cohort = (dpi @ ss['a']) / ss['A'] - (dpi @ ss['y']) / (ss['pi'] @ ss['y'])

    dy = np.arange(len(ss['y'])) * ss['y']
    log_effect_lifecycle = lc.suffstat_income_change(ss['ctilde'], dy, ss['pi'], ss['r'], ss['g']) / ss['A']
    log_effect_lifecycle -= (ss['pi'] @ dy) / (ss['pi'] @ ss['y']) # normalize by income change

    np.testing.assert_allclose(log_effect_cohort + log_effect_lifecycle, log_effect_numerical, rtol=1e-7, atol=1e-7)


# def test_time_growth_change_alternative(calib, ss):
#     log_effect_numerical = util.num_diff_advanced(lc.compute_economy, calib, 1+ss['gamma'], 'gamma', 'A') / ss['A']
#     log_effect_formula = -lc.suffstat_time_effect(ss['ctilde'], ss['a'], ss['pi'], ss['r'], ss['g'], ss['eis'])
#     np.testing.assert_allclose(log_effect_formula, log_effect_numerical, rtol=1e-7, atol=1e-7)


def test_lifecycle_functions():
    """Test reduction to simpler life-cycle model via betatilde and ctilde"""
    calib = lc.example_calibration()
    ss = lc.compute_lifecycle(**calib)
    betatilde = lc.get_betatilde(ss['kappa'], ss['beta'], ss['phi'], ss['eis'])

    # test Euler equation
    ctilde_growth_predicted = ((betatilde[1:] / betatilde[:-1]) * (1 + ss['r']))**ss['eis']
    assert np.allclose(ss['ctilde'][1:] / ss['ctilde'][:-1], ctilde_growth_predicted)

    # now test that we get the same ctilde and a from the simple version
    calib_short = {k: calib[k] for k in calib if k != 'kappa'} | {'beta': betatilde}
    ctilde_alt, a_alt = lc.compute_lifecycle_simple(**calib_short)
    np.testing.assert_allclose(ss['ctilde'], ctilde_alt)
    np.testing.assert_allclose(ss['a'], a_alt, atol=1e-10)


def phi_from_Phi(Phi):
    return np.append(Phi[1:], 0) / Phi


def tilted_pi(pi, gamma):
    pi_tilted = pi / (1 + gamma) ** np.arange(len(pi))
    return pi_tilted / np.sum(pi_tilted)
