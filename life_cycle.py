"""Life-cycle sufficient statistic formulas, and model for illustration / validation"""

import numpy as np

"""Part 1: sufficient statistic formulas for life-cycle model"""

def suffstat_income_change(ctilde_j, dy_j, pi_j, r, g):
    """Predicted aggregate asset change (in levels) from net income change by age dy_j.
    Scale of ctilde_j is irrelevant, but scale of dy_j matters."""
    J = len(pi_j)
    rhat = (1 + r) / (1 + g) - 1
    q = (1 + rhat)**(-np.arange(J)) # discount by rhat

    C = pi_j @ ctilde_j
    C_PV = pi_j @ (ctilde_j * q)
    dY = pi_j @ dy_j
    dY_PV = pi_j @ (dy_j * q)

    dA = 1/(r-g) * (C / C_PV * dY_PV - dY)
    return dA


def suffstat_income_change_simple(ctilde_j, dy_j, pi_j, r):
    """Suffstat_income_change for special case where r = g"""
    J = len(pi_j)
    EAge_c = (np.arange(J) @ (pi_j * ctilde_j)) / (pi_j @ ctilde_j)
    dA = (EAge_c - np.arange(J)) @ (pi_j * dy_j) / (1 + r)
    return dA


def suffstat_eps_d(ctilde_j, a_j, pi_j, r, g, eis, C_A=None):
    """Semielasticity of asset demand with respect to r. Scale of ctilde_j and a_j
    only matter via ratio C_A in substitution effect, can specify directly if desired."""
    ed_sub = suffstat_eps_d_sub(ctilde_j, a_j, pi_j, r, g, C_A)
    ed_inc = suffstat_income_change(ctilde_j, a_j, pi_j, r, g) / (pi_j @ a_j)
    return eis*ed_sub + ed_inc


def suffstat_eps_d_sub(ctilde_j, a_j, pi_j, r, g, C_A=None):
    """Substitution effect of r on asset demand, not scaled by eis, without income effect"""
    J = len(pi_j)
    rhat = (1 + r) / (1 + g) - 1
    q = (1 + rhat)**(-np.arange(J)) # discount by rhat

    C, C_PV = pi_j @ ctilde_j, pi_j @ (ctilde_j * q)
    A = pi_j @ a_j
    EAge_c = (np.arange(J) @ (pi_j * ctilde_j)) / C
    EAge_c_PV = (np.arange(J) @ (pi_j * ctilde_j * q)) / C_PV

    if C_A is None:
        C_A = C / A

    # following (A.43) in demowealth.pdf
    return 1 / (1 + r) * C_A / (1+g) * (EAge_c - EAge_c_PV) / rhat


def suffstat_eps_d_simple(ctilde_j, a_j, pi_j, r, eis):
    ed_sub = suffstat_eps_d_simple_sub(ctilde_j, a_j, pi_j, r)
    ed_inc = suffstat_income_change_simple(ctilde_j, a_j, pi_j, r) / (pi_j @ a_j)
    return eis*ed_sub + ed_inc


def suffstat_eps_d_simple_sub(ctilde_j, a_j, pi_j, r):
    J = len(pi_j)
    C, A = pi_j @ ctilde_j, pi_j @ a_j
    EAge_c = (np.arange(J) @ (pi_j * ctilde_j)) / C
    VarAge_c = ((np.arange(J) - EAge_c)**2 @ (pi_j * ctilde_j)) / C
    return (C / A) * VarAge_c / (1+r)**2


# Note: this seemed to be going down the wrong track, using life-cycle effect instead
# def suffstat_time_effect(ctilde_j, a_j, pi_j, r, g, C_A=None):
#     """Response to time effect growth chg (proportional), same as eps_d but without eis scaling on sub"""
#     sub = suffstat_eps_d_sub(ctilde_j, a_j, pi_j, r, g, C_A)
#     inc = suffstat_income_change(ctilde_j, a_j, pi_j, r, g) / (pi_j @ a_j)
#     print(f'log_effect_sub: {sub:.2f}, log_effect_inc: {inc:.2f}')
#     return (sub + inc)*(1+r)


"""Computing lifecycle economy with growth"""


def compute_economy(r, eis, beta, kappa, y, Phi, gamma=0., n=0.):
    """Compute cross-sectional outcomes in lifecycle model in presence of growth"""
    J = len(beta)

    # convert from cross-sectional 'y' to lifecycle income, which grows relatively by gamma
    # this overstates income level that today's age-j guy has received by (1+gamma)**j
    scale = (1+gamma)**np.arange(J)
    y_lc = scale * y
    ss_lc = compute_lifecycle(r, eis, beta, kappa, y_lc, Phi)

    # to today's cross section, scale back down by (1+gamma)**j (exploit homotheticity)
    ss = ss_lc.copy()
    for k in ('c', 'b', 'a', 'ctilde'):
        ss[k] = ss_lc[k] / scale

    # population distribution and aggregation
    pi = Phi * (1+n)**(-np.arange(J))
    pi /= pi.sum()

    C, A = ss['c'] @ pi, ss['a'] @ pi
    return dict(ss, pi=pi, C=C, A=A, y=y, n=n, gamma=gamma, g=(1+n)*(1+gamma)-1)


def compute_lifecycle(r, eis, beta, kappa, y, Phi):
    """Compute lifecycle model for individual"""
    J = len(beta)
    q = (1+r)**(-np.arange(J))
    phi = np.append(Phi[1:], 0) / Phi

    # theta_b and theta_k are ratio of current c, b to c0
    theta_c = (1+r)**(eis*np.arange(J)) * (beta / beta[0])**eis
    theta_b = theta_c * (kappa / beta)**eis
    
    # calculate total cost relative to c0
    cost_c0 = q @ (Phi * (theta_c + theta_b * (1-phi)))
    c0 = (q @ (Phi * y)) / cost_c0

    c, b = theta_c * c0, theta_b * c0
    ctilde = c + (1 - phi) * b
    b = np.append(0, b[:-1])

    # iterate backward to get assets at each age (could accelerate using Numba in richer case)
    a = np.zeros(J)
    a[J-1] = (ctilde[J-1] - y[J-1])/(1+r)
    for j in range(J-2, -1, -1):
        a[j] = (ctilde[j] - y[j] + phi[j]*a[j+1])/(1+r)

    return dict(c=c, b=b, a=a, ctilde=ctilde, phi=phi,
                r=r, eis=eis, beta=beta, kappa=kappa, y=y, Phi=Phi)


def get_betatilde(kappa, beta, phi, eis):
    """Get equivalent beta ('betatilde') that replicates more complex model in simpler lifecycle model"""
    b_ratio = (kappa / beta)**eis
    ctilde_ratio = b_ratio * (1-phi) + 1
    utility_ratio = kappa * (1-phi) * b_ratio ** (1-1/eis) + beta # utility multiplying c**(1-1/eis)
    betatilde = utility_ratio / ctilde_ratio**(1-1/eis)
    return betatilde


def compute_lifecycle_simple(r, eis, beta, y, Phi):
    """Core simple life-cycle model with no 'b' or 'kappa'"""
    J = len(beta)
    q = (1+r)**(-np.arange(J))                   # present-value discounting q_j = (1+r)^(-j)
    theta = (1+r)**(eis*np.arange(J)) * (beta / beta[0])**eis
    c0 = (q @ (Phi * y)) / (q @ (Phi * theta))
    c = theta * c0

    phi = np.append(Phi[1:], 0) / Phi            # phi_j = Phi_{j+1} / Phi_j

    # iterate backward to get assets at each age (could accelerate using Numba in richer case)
    a = np.zeros(J)
    a[J-1] = (c[J-1] - y[J-1])/(1+r)
    for j in range(J-2, -1, -1):
        a[j] = (c[j] - y[j] + phi[j]*a[j+1])/(1+r)
    
    return c, a


"""Details for example calibration"""


def gompertz_survival(t, b, c):
    return np.exp(-b/c * (np.exp(c * t) - 1))


def example_calibration():
    J = 120 - 20
    age = np.arange(20, 20+J)

    Phi = gompertz_survival(age-20, 0.00025, 0.088)
    phi = np.append(Phi[1:], 0) / Phi

    y = np.exp(-((age-47.5)/15)**2 / 2)
    y /= ((Phi @ y) / Phi.sum())

    r = 0.01
    beta = 0.985**np.arange(J)
    eis = 0.5
    kappa = 20 * beta

    return dict(
        Phi=Phi, y=y, r=r, beta=beta, eis=eis, kappa=kappa
    )
