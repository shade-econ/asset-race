import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from plotting.fillplot import fill_plot
from plotting import sec2     # to make sure styling is consistent

def plot_ssmed_pd_projections(SS_Y, Med_Y, SS_Y_forecast, Med_Y_forecast, PD_Y):
    base_yr = 2024
    SS_Y_history = SS_Y.loc[:base_yr]
    Med_Y_history = Med_Y.loc[:base_yr]
    # SS_Y_forecast = SS_Y_proj[base_yr:] 
    # Med_Y_forecast = Med_Y_proj[base_yr:] 
    SS_Y_proj = SS_Y_forecast.loc[base_yr:]  
    Med_Y_proj = Med_Y_forecast.loc[base_yr:]
    SS_Y_proj_hist = SS_Y_forecast.loc[:base_yr]  
    Med_Y_proj_hist = Med_Y_forecast.loc[:base_yr]

    cbo_years = np.array([2025, 2035, 2045, 2055])
    cbo_social = np.array([5.2, 6.0, 5.9, 6.1])
    cbo_medic = np.array([5.8, 6.7, 7.6, 8.1])


    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    plt.rcParams['axes.titlesize'] = 14

    # first plot ss + medicare trends
    axes[0].set_title(r'Social Security and Medicare/Medicaid')

    (100*Med_Y_history).plot(label=r'Medicare + Medicaid \emph{(historical)}', color='orange', ax=axes[0])
    (100*Med_Y_proj.loc[base_yr:]).plot(label=r'\emph{Demographic proj.}', color='orange', ls='--', ax=axes[0])
    (100*Med_Y_proj_hist.loc[:base_yr]).plot(color='orange', ls='--', alpha=0.3, ax=axes[0])

    axes[0].scatter(cbo_years, cbo_medic, color='orange', label=r'\emph{CBO LTBO 03/25}', marker='x')

    (100*SS_Y_history).plot(label=r'Social Security \emph{(historical)}', color='red', ax=axes[0])
    (100*SS_Y_proj.loc[base_yr:]).plot(label=r'\emph{Demographic proj.}', color='red', ls='--', ax=axes[0])
    (100*SS_Y_proj_hist.loc[:base_yr]).plot(color='red', ls='--', label="_nolegend_", alpha=0.3, ax=axes[0])
    axes[0].scatter(cbo_years, cbo_social, color='red', label=r'\emph{CBO LTBO 03/25}', marker='x')

    axes[0].set_xlim(SS_Y_history.index[0], SS_Y_proj.index[-1])
    axes[0].set_ylim(-3, 11)
    axes[0].axvline(base_yr, color='gray', linestyle=':', alpha=0.5)
    axes[0].set_ylabel(r'\% of GDP')
    # only want first four entries of legend
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[:4], labels[:4], frameon=True, framealpha=0.75, fontsize='small', loc='lower right')

    data = pd.DataFrame({
        'SS_Y': SS_Y_proj - SS_Y_proj_hist.loc[base_yr],
        'Med_Y': Med_Y_proj - Med_Y_proj_hist.loc[base_yr],
        'PD_Y': PD_Y
    })
    data['PD_Y'] = data['PD_Y'].ffill()
    data = data.fillna(0)

    labels = {'PD_Y': r'Baseline primary deficit',
              'Med_Y': r'Medicare + Medicaid',
              'SS_Y': r'Social Security',
    }
    cols = list(labels)
    labels['total'] = 'Total'
    colors = ['green', 'orange', 'red']
    
    axes[1].set_title(r'Primary deficit')
    fill_plot(axes[1], data * 100, cols, labels, colors)

    axes[1].axvline(data['PD_Y'].index[-1], color='gray', linestyle=':', alpha=0.5)
    #axes[1].set_ylabel(r'\% of GDP')
    axes[1].set_xlim(data.index[0], data.index[-1])
    # want partial opacity for legend
    axes[1].legend(frameon=True, fontsize='small', framealpha=0.75)

    plt.tight_layout(w_pad=0.5)

    plt.savefig(f'figures/sec5_ssmed_pd_combined.pdf', transparent=True)


def plot_asset_demand_supply_decompositions(decomp_level, decomp_r, labels, colors, case):
    if case == 'demand':
        title = 'Asset demand'
        yticks = [-1, -0.5, 0]
        superscript = 'd'
    elif case == 'supply':
        title = 'Asset supply'
        yticks = None
        superscript = 's'
    else:
        raise ValueError('case must be "demand" or "supply"')

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    plt.rcParams['axes.titlesize'] = 14

    # first plot asset demand decomposition
    axes[0].set_title(title)
    col_to_plot = list(labels)
    labels = dict(labels, total=rf'Total $\partial\mathcal{{A}}^{superscript}$')
    
    fill_plot(axes[0], 100*decomp_level, col_to_plot, labels, [colors[k] for k in col_to_plot])

    axes[0].set_ylabel(r'\% of GDP')
    axes[0].legend(frameon=False, fontsize='small')
    axes[0].set_xlim(decomp_level.index[0], decomp_level.index[-1])

    # now plot interest rate decompositi
    axes[1].set_title(r'Interest rate')
    labels = dict({k: None for k in labels}, total=r'Total contribution to $dr$')
    
    fill_plot(axes[1], 100*decomp_r, col_to_plot, labels, [colors[k] for k in col_to_plot])

    axes[1].set_ylabel(r'Contributions (p.p.)')
    axes[1].legend(frameon=False, fontsize='small')
    axes[1].set_xlim(decomp_r.index[0], decomp_r.index[-1])
    if yticks is not None:
        axes[1].set_yticks(yticks)

    plt.tight_layout(w_pad=0.25)
    plt.savefig(f'figures/sec5_asset_{case}_decompositions.pdf', transparent=True)


def plot_fiscal_transition_level_debt(dAs_Y, dAd_Y, dAd_Y_adjusted):
    plt.figure(figsize=(10, 6))
    ind = dAs_Y.index
    plt.plot(ind, 100 * dAs_Y, label=r'Change in debt / GDP (no fiscal adjustment)', color='red', linewidth=4)
    plt.plot(ind, 100 * dAd_Y, label=r'Change in demand for debt / GDP (shifts)', color='blue', linestyle='--', alpha=0.5, linewidth=4)
    plt.plot(ind, 100 * dAd_Y_adjusted, label=r'Change in demand for debt / GDP (shifts + tax effects)', color='blue', linestyle='-', linewidth=4)

    # plt.plot(b_path.index, np.log(b_path) - np.log(b_path[initial_year]), label='$\log B_Y$ path', color='green')
    plt.axhline(0, color='gray', linestyle=':', alpha=0.5, linewidth=3)
    plt.xlim(dAs_Y.index[0], dAs_Y.index[-1])
    plt.ylabel(r'\% of GDP', fontsize=18)
    plt.legend(frameon=False, fontsize=16)
    plt.xticks([2040, 2060, 2080, 2100], fontsize=18)
    plt.yticks([0, 100, 200, 300, 400, 500], fontsize=18)
    plt.tight_layout()
    plt.savefig('figures/sec5_fiscal_transition_level_debt.pdf', transparent=True)


"""Long-run equilibrium analysis"""
def plot_fiscal_comparison_selected(BYs, rfs, Adjs, tau_ls, BY_initial, rf_initial, tau_initial):
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    # Titles for the three panels
    names = [r'Risk-free rate (\%)', r'Fiscal adjustment (\% of GDP)', r'Labor income tax (\%)']
    
    for i, field in enumerate([rfs, Adjs, tau_ls]):
        ax = axs[i]

        # Plot the data
        ax.plot(BYs * 100, 100 * field[2024], label='2024', lw=3, color='green', ls='--')
        ax.plot(BYs * 100, 100 * field['ssa'], label=' + Rising SSA, Medic. costs', lw=3, color='red', linestyle='-.')
        ax.plot(BYs * 100, 100 * field['baseline'], label=' + Greater asset demand', lw=3, color='black', linestyle='-')
        
        # vertical line for initial debt
        ax.axvline(BY_initial * 100, color='gray', linestyle=':', lw=1.5)
        if i == 1:
            ylim = ax.get_ylim()
            ypos = ylim[1] - 0.10 * (ylim[1] - ylim[0])
            ax.annotate(
                '2024 debt level',
                xy=(BY_initial * 100 + 0.05 * 100, ypos),
                xytext=(BY_initial * 100 + 0.6 * 100, ypos),
                arrowprops=dict(facecolor='gray', headwidth=6, edgecolor='gray', width=0.5, shrink=0.04),
                color='gray'
            )

        # horizontal line for initial risk-free rate in the first panel
        if i == 0:
            # horizontal line for initial risk-free rate in the first panel
            ax.axhline(rf_initial * 100, color='gray', linestyle=':', lw=1.5)

            text_x = 315
            text_y = rf_initial * 100 - 0.8  # a bit below the line

            ax.annotate(
                '2024 safe rate',
                xy=(text_x - 10, rf_initial * 100 - 0.1),      # arrow tip: on the dotted line
                xytext=(text_x, text_y),            # text: directly below
                ha='center', va='center',           # center the text so arrow starts from middle
                arrowprops=dict(
                    facecolor='gray',
                    headwidth=6,
                    edgecolor='gray',
                    width=0.5,
                    shrinkA=0,   # make it touch the text
                    shrinkB=0.0  # make it touch the line
                ),
                color='gray'
            )

            # horizontal line for initial labor tax in the third panel
        if i == 2:
            ax.axhline(tau_initial * 100, color='gray', linestyle=':', lw=1.5)

            text_x = 240
            text_y = tau_initial * 100 - 0.8  # adjust if too close to axis

            ax.annotate(
                '2024 tax rate',
                xy=(text_x - 25, tau_initial * 100 + 1),  # arrow tip on the line
                xytext=(text_x + 7, text_y+3.2),
                arrowprops=dict(
                    facecolor='gray',
                    headwidth=6,
                    edgecolor='gray',
                    width=0.5,
                    shrinkA=0,
                    shrinkB=0.0
                ),
                color='gray'
            )

        ax.set_title(names[i])
        ax.set_xlabel(r'Debt / GDP (\%)')
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xlim(0, 400)
        if i == 0:
            ax.legend(frameon=True, fontsize='small', framealpha=0.75)

    plt.tight_layout()
    plt.savefig('figures/sec5_fiscal_comparison_selected.pdf', transparent=True)


def plot_fiscal_comparison_fertility(BYs, rfs, Adjs, PBs):
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    # Iterate over fields and plot results
    names = [r'Risk-free rate (\%)', r'Fiscal adjustment (\% of GDP)', r'Cost of sustaining debt (\% of GDP)']
    for i, field in enumerate([rfs, Adjs, PBs]):
        ax = axs[i]

        ax.plot(BYs * 100, 100*field['baseline'], label='Baseline', lw=3, color='black', ls='-')
        ax.plot(BYs * 100, 100*field['lowfertility'], label='Low fertility (UN)', lw=3, color='blue', linestyle='--')
        ax.plot(BYs * 100, 100*field['medfertility'], label='Medium fertility (UN)', lw=3, color='orange', linestyle=':')
        
        ax.set_title(names[i])
        ax.set_xlabel(r'Debt / GDP (\%)')
        ax.set_xlim(0, 400)
        ax.set_xticks([0, 100, 200, 300, 400])

        if i == 0:
            ax.legend(frameon=False, fontsize='small')

    # Adjust layout
    plt.tight_layout()
    plt.savefig('figures/sec6_fiscal_comparison_fertility.pdf', transparent=True)


def plot_fiscal_comparison_retirement(BYs, rfs, Adjs, PBs):
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    # Iterate over fields and plot results
    names = [r'Risk-free rate (\%)', r'Fiscal adjustment (\% of GDP)', r'Cost of sustaining debt (\% of GDP)']
    for i, field in enumerate([rfs, Adjs, PBs]):
        ax = axs[i]

        # Plot the data
        colors = ['blue', 'green', 'orange', 'red']
        linestyles = ['--', '-.', ':', (0, (5, 1))]
        ax.plot(BYs * 100, 100*field['baseline'], label='Baseline', lw=3, color='black', ls='-')
        for ret_age, color, linestyle in zip((70, 75, 80, 85), colors, linestyles):
            ax.plot(BYs * 100, 100*field[ret_age], label=f'Min. retirement age = {ret_age}', lw=3, color=color, linestyle=linestyle)

        ax.set_title(names[i])
        ax.set_xlabel(r'Debt / GDP (\%)')
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xlim(0, 400)

        if i == 0:
            ax.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])

        if i == 1:
            ax.set_yticks([0, 5, 10, 15])

        if i == 2:
            ax.legend(frameon=False, fontsize='small')

    # Adjust layout
    plt.tight_layout()
    plt.savefig('figures/sec6_fiscal_comparison_retirement.pdf', transparent=True)


def plot_fiscal_comparison_instrument(BYs, rfs, Adjs, generosity):
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    # Iterate over fields and plot results
    names = [r'Risk-free rate (\%)', r'Fiscal adjustment (\% of GDP)', r'Reduction in generosity (\%)']
    for i, field in enumerate([rfs, Adjs, generosity]):
        ax = axs[i]

        # Plot the data
        ax.plot(BYs * 100, 100*field.get('labortax', np.zeros_like(BYs)), label='Labor tax adjusts', lw=3, color='black', ls='-')
        ax.plot(BYs * 100, 100*field['generosity'], label='Generosity adjusts', lw=3, color='orange', linestyle='--')
        ax.plot(BYs * 100, 100*field.get('tau', np.zeros_like(BYs)), label='Labor and capital taxes adjust', lw=3, color='blue', ls='-.')

        ax.set_title(names[i])
        ax.set_xlabel(r'Debt / GDP (\%)')
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xlim(0, 400)

        if i == 0:
            ax.legend(frameon=True, fontsize='small', framealpha=0.75)

    # Adjust layout
    plt.tight_layout()
    plt.savefig('figures/sec6_fiscal_comparison_instrument.pdf', transparent=True)


def plot_fiscal_comparison_scenarios(BYs, rfs, Adjs, PBs):
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    # Iterate over fields and plot results
    names = [r'Risk-free rate (\%)', r'Fiscal adjustment (\% of GDP)', r'Cost of sustaining debt (\% of GDP)']
    for i, field in enumerate([rfs, Adjs, PBs]):
        ax = axs[i]

        colors = ['black', 'brown', 'red', 'teal', 'orange']
        styles = ['-', '-.', '--', ':', (0, (5, 1))]
        labels = ['Baseline', 'Markups +10 pp', r'3\% productivity growth',
                    'Military spending +2 pp', r'Inequality +50\% of trend']
        fields = ['baseline', 'markup', 'growth', 'military', 'inequality']
        for f, color, style, label in zip(fields, colors, styles, labels):
            ax.plot(BYs * 100, 100*field[f], label=label, lw=3, color=color, linestyle=style)

        ax.set_title(names[i])
        ax.set_xlabel(r'Debt / GDP (\%)')
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xlim(0, 400)
        if i == 0:
            ax.set_yticks([0, 1, 2, 3, 4])
        # if i == 1:
        #     ax.set_yticks([10, 15, 20, 25, 30])
        # if i == 2:
        #     ax.set_yticks([0, 5, 10, 15, 20])

        if i == 2:
            ax.legend(frameon=False, fontsize='small', loc='upper left')

    # Adjust layout
    plt.tight_layout()
    plt.savefig('figures/sec6_fiscal_comparison_scenarios.pdf', transparent=True)


def plot_fiscal_comparison_endog_rp(BYs, rfs, Adjs, PBs):
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    # Iterate over fields and plot results
    names = [r'Risk-free rate (\%)', r'Fiscal adjustment (\% of GDP)', r'Cost of sustaining debt (\% of GDP)']
    for i, field in enumerate([rfs, Adjs, PBs]):
        ax = axs[i]

        # Plot the data
        ax.plot(BYs * 100, 100*field['baseline'], label='Baseline', lw=3, color='black', ls='-')
        ax.plot(BYs * 100, 100*field['endog_rp'], label='Endog. $rp$ (no portfolio shift)', lw=3, color='blue', linestyle=':')
        ax.plot(BYs * 100, 100 * field['endog_rp_pf'], label='Endog. $rp$ (portfolio shift)', lw=3, color='green',
                linestyle='--')

        ax.set_title(names[i])
        ax.set_xlabel(r'Debt / GDP (\%)')
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xlim(0, 400)
        if i == 1:
            ax.set_ylim(9, 31)
            ax.set_yticks([10, 15, 20, 25, 30])
        if i == 2:
            ax.legend(frameon=True, fontsize='small', framealpha=0.75)
            ax.set_ylim(-3, 21)
            #ax.set_yticks([0, 5, 10, 15, 20, 25])

        if i == 0:
            ax.set_ylim(-2.3, 6.2)

    # Adjust layout
    plt.tight_layout()
    plt.savefig('figures/sec6_fiscal_comparison_endog_rp.pdf', transparent=True)


def plot_debt_capacity_dsir(dsirs, debt_capacities, debt_capacities_pf, dsir_baseline, dsir_extension):
    """
    Plot debt capacities against DSIRs and highlight the baseline DSIR.

    Parameters:
    - dsirs: List or array of DSIR values.
    - debt_capacities: List or array of corresponding debt capacities.
    - dsir_baseline: The baseline DSIR value to highlight.
    """
    plt.figure(figsize=(10, 6))

    # Plot debt capacities vs. DSIRs
    plt.plot(100*dsirs, 100*debt_capacities, label='Demand for debt in 2100 (no portfolio shift)', color='blue', linewidth=4, linestyle=':')
    plt.plot(100*dsirs, 100*debt_capacities_pf, label='Demand for debt in 2100 (w/portfolio shift)', color='green', linewidth=4, linestyle='--')

    # Highlight the baseline DSIR
    plt.axvline(100*dsir_baseline, color='gray', label=f'Debt sensitivity in baseline model: {100*dsir_baseline:.2f}', linewidth=1.5)

    # Highlight the DSIR extension
    plt.axvline(100*dsir_extension, color='orange', label=f'Debt sensitivity in extension: {100*dsir_extension:.1f}', linewidth=1.5)

    # Add labels and legend
    plt.xlabel(r'Debt sensitivity of the interest rate (bp per 1pp increase in debt-to-GDP)', fontsize=18)
    plt.ylabel(r'\% of GDP', fontsize=18)
    # plt.title('', fontsize=20)
    #plt.grid(alpha=0.3)
    plt.legend(fontsize=16,
               framealpha=1,
               frameon=True,  # keep the box
               facecolor='white',  # white background
               edgecolor='none')  # no visible border

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig('figures/sec6_debt_capacity_dsir.pdf', transparent=True)
