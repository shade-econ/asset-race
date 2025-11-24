import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from plotting import sec2    # to make sure styling is consistent


def plot_asset_demand_shifters(Gamma_t, ineq_t, generosity_t):
    # three panel figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # first panel: productivity growth
    axes[0].set_title(r'Cumulative productivity growth', fontsize=14)
    axes[0].plot(Gamma_t.index, Gamma_t.values, linewidth=3, label=r'$\Gamma_t$', color='k')
    axes[0].legend(loc='upper left', frameon=False, fontsize=13)
    axes[0].set_ylabel('Index level', fontsize=13)

    # second panel: inequality
    axes[1].set_title(r'Inequality shifter', fontsize=14)
    axes[1].plot(ineq_t.index, ineq_t.values, linewidth=3, label=r'$Z_t$', color='k')
    axes[1].legend(loc='upper left', frameon=False, fontsize=13)

    # third panel: social security generosity
    axes[2].set_title(r'Social security generosity' , fontsize=14)
    axes[2].plot(generosity_t.index, generosity_t , linewidth=3, label=r'Generosity $\mathcal{T}_t$', color='k')
    axes[2].legend(loc='lower right', frameon=False, fontsize=13)

    plt.tight_layout(w_pad=0.6)

    plt.savefig('figures/appx_main_demand_shifters.pdf')


def plot_demo_assumptions(tfr_low, tfr_med, tfr_base, old_low, old_med, old_base):
    with mpl.rc_context(rc={'axes.grid': False, 'font.size': 15}):
        plt.figure(figsize=(13, 6))
        plt.subplot(1, 2, 1)
        tfr_base.loc[:2023].plot(label='Past data', color='black', linewidth=3)
        tfr_low.loc[2024:].plot(label='U.N low fertility scenario',  color='green', ls='dashed', linewidth=3)
        tfr_med.loc[2024:].plot(label='U.N medium fertility scenario', color='orange', ls='dashed', linewidth=3)
        tfr_base.loc[2024:].plot(label='Base scenario (avg of low and medium)', color='black', ls='dashed', linewidth=3)
        plt.scatter(2024, 1.599, color='black', label='2024 TFR', zorder=5)
        plt.title('Total Fertility Rate', fontsize=16)
        plt.ylabel('Children per woman')
        plt.xlabel('')
        plt.legend(frameon=False)

        plt.subplot(1, 2, 2)
        (100*old_base.loc[:2023]).plot(label='Data', color='black', linewidth=3)
        (100*old_low.loc[2024:]).plot(label='Low Scenario', color='green', ls='dashed', linewidth=3)
        (100*old_base.loc[2024:]).plot(label='Our Scenario', color='black', ls='dashed', linewidth=3)
        (100*old_med.loc[2024:]).plot(label='Medium Scenario', color='orange', ls='dashed', linewidth=3)

        plt.title('Share of Adult Population Aged 65+', fontsize=16)
        plt.ylabel(r'Share of Population (\%)')
        plt.tight_layout()
        plt.savefig('figures/appx_demo_assumptions.pdf', transparent=True)


def plot_taxrev_vs_entitlements(total_cost, total_cost_forecast, Tax_Y):
    plt.figure(figsize=(10, 6))
    plt.plot(100*total_cost, label='Medicare+Medicaid+Social Security', color='green', linewidth=4)
    plt.plot(100*total_cost_forecast, color='green', ls='dashed', linewidth=4)
    plt.plot(100*Tax_Y, label='Federal tax revenue', color='black', linewidth=4)
    plt.ylabel(r'\% of GDP', fontsize=18)
    plt.legend(frameon=False, fontsize=16)
    plt.savefig('figures/appx_taxrev_vs_entitlements.pdf', transparent=True)
