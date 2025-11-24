import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from plotting import sec2     # to make sure styling is consistent

"""Shift share plots"""

def plot_demo_shiftshare(pi_1950, pi_2100, a_2016, e_2016):
    ages_axis = a_2016.index

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Net Worth
    axes[0].set_xlabel('Age', fontsize=24)
    axes[0].plot(ages_axis, a_2016, linewidth=3.0, color="black", label=f'2016 wealth')
    axes[0].set_xlim([0, 100])
    axes[0].legend(loc = 2, frameon=False, fontsize=22)
    axes[0].tick_params(labelsize=24)

    axes[0].set_ylabel(r'Wealth (vs. GDP per capita)', fontsize=24)

    # Age profile
    ax2 = axes[0].twinx()
    ax2.bar(ages_axis, 100*pi_1950,
            width=1, alpha=0.5, color="black", label=f'1950 population')
    ax2.bar(ages_axis, 100*pi_2100,
            width=1, alpha=0.4, color="green", label=f'2100 population')
    ax2.grid(0)
    ax2.tick_params(labelsize=24)
    ax2.legend(loc = 4, fontsize=22)
    ax2.set_ylim(0, 2.5)


    axes[1].set_xlabel('Age', fontsize=24)

    axes[1].plot(ages_axis, e_2016, linewidth=3.0, color="black", label=f'2016 income')
    axes[1].set_xlim([0, 100])
    axes[1].legend(loc = 2, frameon=False, fontsize=22)
    axes[1].tick_params(labelsize=24)

    axes[1].set_ylabel(r'Income (vs. GDP per capita)', fontsize=24)

    # Age profile
    ax22 = axes[1].twinx()
    ax22.bar(ages_axis, 100*pi_1950,
            width=1, alpha=0.5, color="black", label=f'1950 population')
    ax22.bar(ages_axis, 100*pi_2100,
            width=1, alpha=0.4, color="green", label=f'2100 population')
    ax22.grid(0)
    ax22.tick_params(labelsize=24)
    #ax22.legend(loc = 3, fontsize=20)
    ax22.set_ylim(0, 2.5)

    ax22.set_ylabel("Pop. shares (\\%)", fontsize=24)

    plt.tight_layout()
    plt.savefig(f'figures/sec3_demo_shiftshare.pdf', transparent=True);


def plot_cohort_shiftshare(pi_2016, pi_2016_alt, a_2016, e_2016):
    ages_axis = a_2016.index

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Net Worth
    axes[0].set_xlabel('Age', fontsize=24)
    axes[0].plot(ages_axis, a_2016, linewidth=3.0, color="black", label=f'2016 wealth')
    axes[0].set_xlim([0, 100])
    axes[0].legend(loc = 2, frameon=False, fontsize=22)
    axes[0].tick_params(labelsize=24)

    axes[0].set_ylabel(r'Wealth (vs. GDP per capita)', fontsize=24)

    # Age profile
    ax2 = axes[0].twinx()
    ax2.bar(ages_axis, 100*pi_2016,
            width=1, alpha=0.5, color="black", label=f'1950 population')
    ax2.bar(ages_axis, 100*pi_2016_alt,
            width=1, alpha=0.4, color="green", label=f'2100 population')
    ax2.grid(0)
    ax2.tick_params(labelsize=24)
    ax2.set_ylim(0, 2.5)
    #ax2.legend(loc = 4, fontsize=22)


    axes[1].set_xlabel('Age', fontsize=24)

    axes[1].plot(ages_axis, e_2016, linewidth=3.0, color="black", label=f'2016 income')
    axes[1].set_xlim([0, 100])
    axes[1].legend(loc = 2, frameon=False, fontsize=22)
    axes[1].tick_params(labelsize=24)

    axes[1].set_ylabel(r'Income (vs. GDP per capita)', fontsize=24)

    # Age profile
    ax22 = axes[1].twinx()
    ax22.bar(ages_axis, 100*pi_2016,
            width=1, alpha=0.5, color="black", label=f'2016 population')
    ax22.bar(ages_axis, 100*pi_2016_alt,
            width=1, alpha=0.4, color="green", label=r'Effective population with 1\% less growth')
    ax22.grid(0)
    ax22.tick_params(labelsize=24)
    ax22.legend(loc = 3, fontsize=22)
    ax22.set_ylim(0, 2.5)

    ax22.set_ylabel("Pop. shares (\\%)", fontsize=24)

    plt.tight_layout()
    plt.savefig(f'figures/sec3_cohort_shiftshare.pdf', transparent=True);


def plot_safeasset(pi_2024, pi_2100, share_profile):
        ages_axis = share_profile.index
        _, ax1 = plt.subplots(figsize=(9, 6))
        #ax1.set_xlabel('Percentile of income', fontsize=20)
        #pctl = np.arange(0, 100)

        ax1.set_xlabel('Age', fontsize=18)
        ax1.plot(ages_axis, share_profile, linewidth=3.0, color="black", label=f'Safe assets')
        ax1.set_xlim([0, 100])
        ax1.legend(loc = 2, frameon=False, fontsize=18)
        ax1.tick_params(labelsize=18)
        ax1.set_ylabel(r'Safe asset holdings (vs GDP p.c.)', fontsize=18)
        ax1.set_ylim(-2, 8)

        # Population 
        ax2 = ax1.twinx()
        ax2.bar(ages_axis, 100*pi_2024,
                width=1, alpha=0.5, color="black", label=f'2024 population')
        ax2.bar(ages_axis, 100*pi_2100,
                width=1, alpha=0.4, color="green", label=f'2100 population')
        ax2.legend(loc = 1, frameon=False, fontsize=18)
        ax2.grid(0)
        ax2.set_ylim(0, 2.5)
        ax2.set_ylabel(r'Pop. shares (\%)', fontsize=18)
        plt.tight_layout()
        plt.savefig(f'figures/appx_profile_safeasset.pdf', transparent=True);


def plot_consumption(profiles):
        _, ax1 =  plt.subplots(figsize=(9, 6))

        ax1.set_xlabel('Age', fontsize=18)
        ax1.plot( profiles.index, profiles['ctilde'], linewidth=3.0, color="black", label=f'Effective consumption')
        ax1.plot( profiles.index, profiles['c'], linewidth=3.0, color="black", linestyle='--', label=f'Consumption')
        ax1.set_xlim([21, 98])
        ax1.legend(loc = 2, frameon=False, fontsize=18)
        ax1.tick_params(labelsize=18)
        ax1.set_ylabel(r'Consumption (vs GDP p.c.)', fontsize=18)
        ax1.set_ylim(0, 4)
        plt.tight_layout()
        plt.savefig(f'figures/appx_profile_consumption.pdf', transparent=True);


def plot_mmss(pi_2024, pi_2100, mm_profile, ss_profile):
    ages_axis = mm_profile.index

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Net Worth
    axes[0].set_xlabel('Age', fontsize=24)
    axes[0].plot(ages_axis, mm_profile, linewidth=3.0, color="black", label=f'Medicare + Medicaid')
    axes[0].set_xlim([0, 100])
    axes[0].legend(loc = 2, frameon=False, fontsize=22)
    axes[0].tick_params(labelsize=24)

    axes[0].set_ylabel(r'Health expenditure (vs. GDP p.c.)', fontsize=24)

    # Age profile
    ax2 = axes[0].twinx()
    ax2.bar(ages_axis, 100*pi_2024,
            width=1, alpha=0.5, color="black", label=f'2024 population')
    ax2.bar(ages_axis, 100*pi_2100,
            width=1, alpha=0.4, color="green", label=f'2100 population')
    ax2.grid(0)
    ax2.tick_params(labelsize=24)
    ax2.set_ylim(0, 2.5)
    #ax2.legend(loc = 4, fontsize=22)


    axes[1].set_xlabel('Age', fontsize=24)

    axes[1].plot(ages_axis, ss_profile, linewidth=3.0, color="black", label=f'Social Security')
    axes[1].set_xlim([0, 100])
    axes[1].legend(loc = 2, frameon=False, fontsize=22)
    axes[1].tick_params(labelsize=24)

    axes[1].set_ylabel(r'Social security transfers (vs. GDP p.c.)', fontsize=24)

    # Age profile
    ax22 = axes[1].twinx()
    ax22.bar(ages_axis, 100*pi_2024,
            width=1, alpha=0.5, color="black", label=f'2024 population')
    ax22.bar(ages_axis, 100*pi_2100,
            width=1, alpha=0.4, color="green", label=r'2100 population')
    ax22.grid(0)
    ax22.tick_params(labelsize=24)
    ax22.legend(loc = 3, fontsize=22)
    ax22.set_ylim(0, 2.5)

    ax22.set_ylabel("Pop. shares (\\%)", fontsize=24)

    plt.tight_layout()
    plt.savefig(f'figures/sec5_profile_mediss.pdf', transparent=True);


def plot_ineq_shiftshare(psi1, psi2, a_we):
    _, ax1 = plt.subplots(figsize=(9, 6))
    ax1.set_xlabel('Percentile of income', fontsize=20)
    pctl = np.arange(0, 100)

    ax1.bar(pctl, psi1, width=1, alpha=0.5, color="black", label=r'$\rho$ 1970')
    ax1.bar(pctl, psi2, width=1, alpha=0.4, color="green", label=r'$\rho$ 2016')
    ax1.axhline(1, color='black', linestyle='--', linewidth=1.0, alpha=0.7)
    ax1.legend(loc = 2, fontsize=20)
    ax1.set_ylabel(r'Density of income by percentile ($\rho$)', fontsize=20)

    # Age profile
    ax2 = ax1.twinx()
    ax2.plot(pctl, a_we, linewidth=2.0, color="black", label=r'$a/we$')
    ax2.set_xlim([0, 100])

    ax2.legend(loc = 1, frameon=False, fontsize=20)
    ax2.grid(0)
    ax2.set_ylabel(r'Estimated asset-to-income ratio ($a/we$)', fontsize=20)

    plt.savefig(f'figures/sec3_inequality_shiftshare.pdf', transparent=True)


"""Life-cycle plots"""

def plot_sschg_lifecycle(age, y_noss, y_ss, c_noss, c_ss, a_noss, a_ss):
    fig, axes = plt.subplots(1, 3, figsize=(10, 5))
    i = (age <= 90)
    linewidth = 2
    colors = ['green', 'dimgray']

    # Example content for each subplot
    axes[0].plot(age[i], y_noss[i], linewidth=linewidth, color=colors[0])
    axes[0].plot(age[i], y_ss[i], linestyle='--', linewidth=linewidth, color=colors[1])
    axes[0].set_title("Net income")
    axes[0].set_xlabel("Age")
    axes[0].set_yticks([0, 0.5, 1, 1.5])
    axes[0].set_xlim(20, 90)

    axes[1].plot(age[i], c_noss[i], linewidth=linewidth, color=colors[0])
    axes[1].plot(age[i], c_ss[i], linestyle='--', linewidth=linewidth, color=colors[1])
    axes[1].set_title("Effective consumption")
    axes[1].set_xlabel("Age")
    axes[1].set_xlim(20, 90)

    axes[2].plot(age[i], a_noss[i], linewidth=linewidth, color=colors[0])
    axes[2].plot(age[i], a_ss[i], linestyle='--', linewidth=linewidth, color=colors[1])
    axes[2].set_title("Assets")
    axes[2].set_xlabel("Age")
    axes[2].set_yticks([0, 5, 10, 15])
    axes[2].set_xlim(20, 90)

    # some arrow-adding code here
    for ax, y0x, y1x, xpos in zip(axes, (y_noss, c_noss, a_noss), (y_ss, c_ss, a_ss), [85, 55, 75]):
        idx = np.where(age == xpos)[0][0]
        y0 = y0x[idx]
        y1 = y1x[idx]
        y_mid = (y0 + y1) / 2
        dy = y1 - y0
        ax.annotate('', xy=(xpos, y_mid + 0.2 * dy), xytext=(xpos, y_mid - 0.2 * dy),
                        arrowprops=dict(arrowstyle='->', color='dimgray', lw=1.5))

    plt.tight_layout()

    plt.savefig('figures/sec3_lifecycle_ss.pdf', transparent=True)


def plot_rincrease_lifecycle(age, c, c_highr, a, a_highr):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    i = (age <= 90)
    linewidth = 2
    colors = ['green', 'dimgray']

    # Example content for each subplot
    axes[0].plot(age[i], c[i], linewidth=linewidth, color=colors[0])
    axes[0].plot(age[i], c_highr[i], linestyle='--', linewidth=linewidth, color=colors[1])
    axes[0].set_title("Effective consumption")
    axes[0].set_xlabel("Age")
    axes[0].set_yticks([0.5, 1, 1.5, 2.0])
    axes[0].set_xlim(20, 90)

    axes[1].plot(age[i], a[i], linewidth=linewidth, color=colors[0])
    axes[1].plot(age[i], a_highr[i], linestyle='--', linewidth=linewidth, color=colors[1])
    axes[1].set_title("Assets")
    axes[1].set_xlabel("Age")
    axes[1].set_yticks([-5, 0, 5, 10, 15, 20])
    axes[1].set_xlim(20, 90)

    # some arrow-adding code here
    for ax, y0x, y1x, xpos in zip([axes[0], axes[0], axes[1]], (c, c, a), (c_highr, c_highr, a_highr), [27, 73, 75]):
        idx = np.where(age == xpos)[0][0]
        y0 = y0x[idx]
        y1 = y1x[idx]
        y_mid = (y0 + y1) / 2
        dy = y1 - y0
        ax.annotate('', xy=(xpos, y_mid + 0.2 * dy), xytext=(xpos, y_mid - 0.2 * dy),
                    arrowprops=dict(arrowstyle='->', color='dimgray', lw=1.5))

    plt.tight_layout()

    plt.savefig('figures/sec3_lifecycle_rsub.pdf', transparent=True)