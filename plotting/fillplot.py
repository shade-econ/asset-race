import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def fill_plot(ax, df, col_to_plot, labels, colors, alpha=0.5):

    positive_contributions_so_far = np.zeros(df.shape[0])
    negative_contributions_so_far = np.zeros(df.shape[0])
    for i, col in enumerate(col_to_plot):

        # get the log shift from this contributor
        shift = df[col]

        # split into positive and negative
        positive_shift = shift.clip(lower=0)
        negative_shift = shift.clip(upper=0)

        # plot positive contributions above positive_contributions_so_far
        ax.fill_between(df.index, positive_contributions_so_far + positive_shift, positive_contributions_so_far,
                         color=colors[i], alpha=alpha, label=labels[col])
        positive_contributions_so_far[~np.isnan(positive_shift)] += positive_shift[~np.isnan(positive_shift)]

        # plot negative contributions below negative_contributions_so_far
        ax.fill_between(df.index, negative_contributions_so_far + negative_shift, negative_contributions_so_far,
                         color=colors[i], alpha=alpha)
        negative_contributions_so_far[~np.isnan(negative_shift)] += negative_shift[~np.isnan(negative_shift)]

    ax.plot(df.index, positive_contributions_so_far + negative_contributions_so_far, color='black',
             label=labels['total'], linewidth=2.5)