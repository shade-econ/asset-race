import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shutil import which

from plotting.fillplot import fill_plot

plt.rc('font', family = 'serif', size=15)
if which("latex") is not None:
    # note: if you're still having issues with latex, set usetex=False instead
    plt.rc('text', usetex=True)
    plt.rc('text.latex', preamble=r'\usepackage{mathpazo}')


def plot_r_AY(r, A_Y):
    _, axes = plt.subplots(1, 2, figsize=(9, 4))
    linewidth = 3

    plt.rcParams['axes.titlesize'] = 14

    # Example content for each subplot
    axes[0].plot(r.index, 100*r.values, linewidth=linewidth, color='k')
    axes[0].set_yticks([3, 4, 5, 6])
    axes[0].set_xlim(1950, 2024)
    axes[0].set_title(r'Average real return $r$ (\%)')

    axes[1].plot(A_Y.index, 100*A_Y.values, linewidth=linewidth, color='k')
    axes[1].set_yticks([300, 400, 500, 600, 700])
    axes[1].set_xlim(1950, 2024)
    axes[1].set_title(r'Assets to GDP $A/Y$ (\%)')
    plt.tight_layout(w_pad=1.5)
    plt.savefig('figures/sec2_rAY.pdf')


def plot_rAY_evol(AY, rstar, eps_s, eps_d):

    # r - AY diagram in which actual evolution 1950 -- 2024 is plotted
   
    AY_grid = np.linspace(100, 800, 1000)
    demand_curve = rstar[0] + 100/eps_d * np.log(AY_grid / AY[0])
    supply_curve = rstar[0] - 100/eps_s * np.log(AY_grid / AY[0])

    demand_curve_end = rstar[-1] + 100/eps_d * np.log(AY_grid / AY[-1])
    supply_curve_end = rstar[-1] - 100/eps_s * np.log(AY_grid / AY[-1])

    plt.figure(figsize=(9, 6))
    plt.scatter(AY, rstar, s=15, color='black', label=r'Data')
    plt.plot(AY_grid, demand_curve, color='blue', label=r'Asset demand (1950)', linewidth=3)
    plt.plot(AY_grid, supply_curve, color='red', label=r'Asset supply (1950)', linewidth=3)
    plt.plot(AY_grid, demand_curve_end, color='blue', linestyle='--', label=r'Asset demand (2024)', linewidth=3)
    plt.plot(AY_grid, supply_curve_end, color='red', linestyle='--', label=r'Asset supply (2024)', linewidth=3)

    plt.ylabel(r'Avg. return on wealth (\%)', fontsize=16)
    plt.xlabel(r'Wealth (\% of GDP)', fontsize=16)
    plt.xlim(200, 700)
    plt.ylim(3, 8)
    plt.legend(loc='upper right', frameon=False, fontsize=18)

    plt.tight_layout(w_pad=0.6)

    plt.savefig('figures/sec2_rAY_evol.pdf', transparent=True)


def plot_rr_rf(r, A_Y):
    _, axes = plt.subplots(1, 2, figsize=(9, 4))
    linewidth = 3

    plt.rcParams['axes.titlesize'] = 14

    # Example content for each subplot
    axes[0].plot(r.index, 100*r.values, linewidth=linewidth, color='k')
    axes[0].set_yticks([4, 5, 6, 7, 8])
    axes[0].set_xlim(1950, 2024)
    axes[0].set_title(r'Average risky return $r^r$ (\%)')

    axes[1].plot(A_Y.index, 100*A_Y.values, linewidth=linewidth, color='k')
    axes[1].set_yticks([0, 1, 2, 3, 4, 5, 6])
    axes[1].set_xlim(1950, 2024)
    axes[1].set_title(r'Average safe return $r^f$ (\%)')
    plt.tight_layout(w_pad=1.5)
    plt.savefig('figures/sec2_rrrf.pdf')


def plot_realized_AsAd(B_Y, K_Y, Pi_Y, Ah_Y, NFA_Y):
    asset_supply = pd.DataFrame({'B_Y': 100*B_Y,
                             'K_Y': 100*K_Y,
                             'Pi_Y': 100*Pi_Y})

    asset_demand = pd.DataFrame({'Ah_Y': 100*Ah_Y,
                             'NFA_Y': -100*NFA_Y})

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)

    plt.rcParams['axes.titlesize'] = 14

    fill_plot(axes[0], asset_supply, ['B_Y', 'K_Y', 'Pi_Y'], 
            {'B_Y': r'Government debt $B/Y$', 'K_Y': r'Capital $K/Y$', 'Pi_Y': r'Profits $\Pi/Y$', 'total': r'Total supply'},
            ['green', 'orange', 'red'])
    # set ylim to 0 and a bit above max value
    axes[0].set_ylim(0, 700)
    axes[0].set_yticks([0, 200, 400, 600])
    axes[0].set_xlim(1950, 2024)
    axes[0].set_title(r'Asset supply $\mathcal{A}^s$')
    axes[0].set_ylabel(r'\% of GDP')
    axes[0].legend(loc='upper left', frameon=False, fontsize='small')


    fill_plot(axes[1], asset_demand, ['Ah_Y', 'NFA_Y'], 
            {'Ah_Y': r'Households $A^h/Y$', 'NFA_Y': r'Foreigners $-NFA/Y$', 'total': r'Total demand'},
            ['purple', 'brown'])
    axes[1].set_ylim(0, 700)
    axes[1].set_xlim(1950, 2024)
    axes[1].set_title(r'Asset demand $\mathcal{A}^d$')
    axes[1].legend(loc='upper left', frameon=False, fontsize='small')


    plt.tight_layout(w_pad=1.5)

    plt.savefig('figures/sec2_area_decomp.pdf')


def plot_shift_decomp(partial_As, partial_Ad, drstar_s, drstar_d, dAY_s, dAY_d):
    rstar_decomp = pd.DataFrame({'rstar_s': drstar_s, 'rstar_d': drstar_d})
    AY_decomp = pd.DataFrame({'dAY_s': dAY_s, 'dAY_d': dAY_d})

    # three panel figure with lines and area decomposition
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # first panel: shifters partial_logAs and partial_logAd, converted to percent
    axes[0].set_title(r'Shifts $\partial A^s$ and $\partial A^d$ (\% of GDP)')
    axes[0].plot(partial_As.index, partial_As*100, linewidth=2, label=r'Asset supply $\partial A^s$', color='red')
    axes[0].plot(partial_Ad.index, partial_Ad*100, linewidth=2, label=r'Asset demand $\partial A^d$', color='blue')
    axes[0].axhline(0, color='grey', linewidth=0.75, linestyle='--')
    # need legend without any of the crap
    axes[0].legend(loc='upper left', frameon=False, fontsize=13)
    axes[0].set_xlim(1950, 2024)

    # second panel: rstar_s and rstar_d in area plot decomposition
    axes[1].set_title(r'Decomp. of equilibrium $r^*$ (pp)')
    fill_plot(axes[1], 100*rstar_decomp, ['rstar_s', 'rstar_d'],
            {'rstar_s': r'Asset supply', 'rstar_d': r'Asset demand', 'total': r'Total'},
            ['red', 'blue'])
    axes[1].set_xlim(1950, 2024)
    axes[1].set_yticks([-2, -1, 0])
    # legend
    axes[1].legend(loc='lower left', frameon=False, fontsize=13)


    # third panel: dAY_s and dAY_d in area plot decomposition
    axes[2].set_title(r'Decomp. of equilibrium $A/Y$ (pp)')
    fill_plot(axes[2], 100*AY_decomp,
            ['dAY_s', 'dAY_d'],
            {'dAY_s': r'Asset supply', 'dAY_d': r'Asset demand', 'total': r'Total'},
            ['red', 'blue'])
    axes[2].set_xlim(1950, 2024)
    axes[2].legend(loc='upper left', frameon=False, fontsize=13)

    plt.tight_layout(w_pad=0.6)

    plt.savefig('figures/sec2_shift_decomp.pdf')
