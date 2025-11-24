import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from plotting.fillplot import fill_plot
from plotting import sec2     # to make sure styling is consistent

def plot_asset_demand_decomposition_levels(decomp_level, partial_Ad, labels, colors, section='sec4', ylim=(-175, 490)):
    col_to_plot = list(labels)
    labels = dict(labels, total=r'Total $\partial\mathcal{A}^d$ (shifts)')

    with mpl.rc_context(rc={'font.size': 24}):
        fig, ax = plt.subplots(figsize=(15, 10))
        fill_plot(ax, 100*decomp_level, col_to_plot, labels, [colors[k] for k in col_to_plot])

        ax.plot(partial_Ad.index, partial_Ad * 100, color='gray', label=r'Total $\partial\mathcal{A}^d$ (data)', linestyle='--', lw=2)

        ax.set_ylabel('pp. of GDP')
        ax.legend(frameon=False)
        ax.set_ylim(*ylim)
        ax.set_xlim(partial_Ad.index[0], partial_Ad.index[-1])
        plt.tight_layout()

        plt.savefig(f'figures/{section}_asset_demand_decomposition_levels.pdf', transparent=True)


def plot_interest_rate_demand_decomposition(decomp_r, drstar_d, labels, colors, section='sec4'):
    col_to_plot = list(labels)
    labels = dict(labels, total=r'Asset demand contribution to $dr$ (shifts)')

    with mpl.rc_context(rc={'font.size': 24}):
        fig, ax = plt.subplots(figsize=(15, 10))
        fill_plot(ax, 100*decomp_r, col_to_plot, labels, [colors[k] for k in col_to_plot])
        plt.plot(drstar_d.index, drstar_d * 100, color='gray', label='Asset demand contribution to $dr$ (data)', linestyle='--', lw=2)
        # plt.axvline(baseline_year, color='gray', linestyle=':', alpha=0.5)
        # plt.title('Interest Rate Decomposition')

        ax.set_xlim(drstar_d.index[0], drstar_d.index[-1])
        plt.ylabel('Contributions (pp.)')
        plt.legend(frameon=False, loc='lower left')
        plt.tight_layout()

        plt.savefig(f'figures/{section}_interest_rate_demand_decomposition.pdf', transparent=True)


def plot_asset_supply_decomposition_levels(decomp_level, partial_As, labels, colors, section='sec4'):
    col_to_plot = list(labels)
    labels = dict(labels, total=r'Total $\partial\mathcal{A}^s$ (shifts)')
    

    with mpl.rc_context(rc={'font.size': 24}):
        fig, ax = plt.subplots(figsize=(15, 10))
        fill_plot(ax, 100*decomp_level, col_to_plot, labels, [colors[k] for k in col_to_plot])

        ax.plot(partial_As.index, partial_As * 100, color='gray', label=r'Total $\partial\mathcal{A}^s$ (data)', linestyle='--', lw=2)

        ax.set_ylabel('pp. of GDP')
        ax.set_xlim(partial_As.index[0], partial_As.index[-1])
        ax.legend(frameon=False, loc='upper left', ncol=2)
        plt.tight_layout()

        plt.savefig(f'figures/{section}_asset_supply_decomposition_levels.pdf', transparent=True)


def plot_interest_rate_supply_decomposition(decomp_r, drstar_s, labels, colors, section='sec4'):
    col_to_plot = list(labels)
    labels = dict(labels, total=r'Asset supply contribution to $dr$ (shifts)')

    with mpl.rc_context(rc={'font.size': 24}):
        fig, ax = plt.subplots(figsize=(15, 10))
        fill_plot(ax, 100*decomp_r, col_to_plot, labels, [colors[k] for k in col_to_plot])
        plt.plot(drstar_s.index, drstar_s * 100, color='gray', label='Asset supply contribution to $dr$ (data)', linestyle='--', lw=2)

        ax.set_xlim(drstar_s.index[0], drstar_s.index[-1])

        plt.ylabel('Contributions (pp.)')
        plt.legend(frameon=False)
        plt.tight_layout()

        plt.savefig(f'figures/{section}_interest_rate_supply_decomposition.pdf', transparent=True)


def build_asset_demand_table(decomp_level, decomp_r, partial_Ad, drstar_d, labels):
    body, tl, tr = [], 0, 0
    for k, v in labels.items():
        lv = round((decomp_level[k].iloc[-1] - decomp_level[k].iloc[0]) * 100)
        rv = round((decomp_r[k].iloc[-1] - decomp_r[k].iloc[0]) * 1e4)
        tl += lv; tr += rv
        body.append(f"{v} & {lv} & {rv}\\\\\n\\midrule")
    total = f"\\emph{{Total shift explained}} & \\emph{{{tl}}} & \\emph{{{tr}}}\\\\"
    partial_Ad_chg = (partial_Ad.iloc[-1] - partial_Ad.iloc[0]) * 100
    drstar_d_chg = round(drstar_d.iloc[-1] - drstar_d.iloc[0], 4) * 1e4
    data  = f"\\emph{{Total shift data}} & \\emph{{{round(partial_Ad_chg)}}} & \\emph{{{round(drstar_d_chg)}}}\\\\"
    head = r"""\begin{centering}
\begin{tabular}{lrr}
\toprule
\begin{cellvarwidth}[t]\textbf{Driver}\end{cellvarwidth} &
\begin{cellvarwidth}[t]\raggedleft\textbf{Contribution to asset}\\\textbf{demand shift \emph{(\% of GDP)}}\end{cellvarwidth} &
\begin{cellvarwidth}[t]\raggedleft\textbf{Contribution to}\\\textbf{interest rate \emph{(bp)}}\end{cellvarwidth}\\
\midrule\midrule
"""
    foot = r"""\bottomrule
\end{tabular}
\par\end{centering}"""
    table = head + "\n".join(body) + f"\n\\midrule\n{total}\n\\midrule\n{data}\n" + foot
    with open('figures/sec4_asset_demand_table.tex', 'w') as f:
        f.write(table)


# TODO: this is almost identical to above, merge into one function
def build_asset_supply_table(decomp_level, decomp_r, partial_As, drstar_s, labels):
    body, tl, tr = [], 0, 0
    for k, v in labels.items():
        lv = round((decomp_level[k].iloc[-1] - decomp_level[k].iloc[0]) * 100)
        rv = round((decomp_r[k].iloc[-1] - decomp_r[k].iloc[0]) * 1e4)
        tl += lv; tr += rv
        body.append(f"{v} & {lv} & {rv}\\\\\n\\midrule")
    total = f"\\emph{{Total shift explained}} & \\emph{{{tl}}} & \\emph{{{tr}}}\\\\"
    partial_As_chg = (partial_As.iloc[-1] - partial_As.iloc[0]) * 100
    drstar_s_chg = round(drstar_s.iloc[-1] - drstar_s.iloc[0], 4) * 1e4
    data  = f"\\emph{{Total shift data}} & \\emph{{{round(partial_As_chg)}}} & \\emph{{{round(drstar_s_chg)}}}\\\\"
    head = r"""\begin{centering}
\begin{tabular}{lrr}
\toprule
\begin{cellvarwidth}[t]\textbf{Driver}\end{cellvarwidth} &
\begin{cellvarwidth}[t]\raggedleft\textbf{Contribution to asset}\\\textbf{supply shift \emph{(\% of GDP)}}\end{cellvarwidth} &
\begin{cellvarwidth}[t]\raggedleft\textbf{Contribution to}\\\textbf{interest rate \emph{(bp)}}\end{cellvarwidth}\\
\midrule\midrule
"""
    foot = r"""\bottomrule
\end{tabular}
\par\end{centering}"""
    table = head + "\n".join(body) + f"\n\\midrule\n{total}\n\\midrule\n{data}\n" + foot
    with open('figures/sec4_asset_supply_table.tex', 'w') as f:
        f.write(table)

