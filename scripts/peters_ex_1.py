import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial2

from stablib.floquetParam import floquetParametricRange


# ===============================================================
# Plot formatting
# ===============================================================

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.5,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})


colors = [
    "#264653",   # deep blue-green
    "#287C8E",   # muted teal
    "#3A86A8",   # soft blue
    "#5C8D89",   # sage teal
    "#7A5195",   # muted purple
    "#9A6A8A",   # dusty mauve
    "#C06C5B",   # muted coral
    "#D39B5E",   # warm ochre
    "#6B7280",   # slate gray
]


# ===============================================================
# Define parameter range
# ===============================================================

epsilons = np.linspace(0, 5, 50)

omega_0 = 1
omega = 1

A_vector = [None] * len(epsilons)

for iep, epsilon in enumerate(epsilons):

    A_vector[iep] = lambda t, eps=epsilon: np.array(
        [-(omega_0 + eps * np.sin(omega * t))]
    )


# ===============================================================
# Run Floquet analysis
# ===============================================================

peters_2011 = floquetParametricRange(
    [omega] * len(epsilons),
    A_vector,
    param=epsilons,
    param_label=epsilons,
)

peters_2011.runAnalyses(
    out_spec_matrix=None,
    harmonics=4,
    rtol=1e-4,
)

peters_2011.sort_results()


# ===============================================================
# Extract numerical results
# ===============================================================

vf = peters_2011.q_of_interest["vf_0_sorted"]

pf = peters_2011.q_of_interest[
    "participation_factor_for_range_sorted"
]


# ===============================================================
# Combine complex-conjugate participation factors
# ===============================================================

pf_sum = np.zeros(
    (
        pf.shape[0],
        pf.shape[1] // 2 + 1,
        pf.shape[2],
    )
)

for i in range(pf.shape[1] // 2):

    pf_sum[:, i, :] = (
        pf[:, i, :]
        + pf[:, pf.shape[1] - 1 - i, :]
    )

pf_sum[:, -1, :] = pf[:, pf_sum.shape[1] - 1, :]

# Renormalizing to one since Peters is measuring
# participation as a sum of the components he calculates

pf_sum /= np.sum(
    pf_sum,
    axis=1,
    keepdims=True,
)

x = peters_2011.param


# ===============================================================
# Analytical Peters (2011) participation factors
#
# exp(epsilon*cos(t))
#
#       infinity
# a_m = sum  epsilon^n
#       n=m,m+2,...
#       -------------------------
#       (n+m)!! (n-m)!!
#
# psi_m = a_m exp(-epsilon)
#
# ===============================================================

def analytical_participation(epsilon, m, n_terms=100):
    """
    Analytical participation factor for harmonic m.

    psi_m(epsilon) = a_m(epsilon) * exp(-epsilon)

    where

        a_m = sum_{n=m,m+2,...}
              epsilon^n / [(n+m)!! (n-m)!!]
    """

    n_max = 50

    n = np.arange(
        m,
        n_max + 1,
        2,
    )

    if m == 0:

        denominator = (
            factorial2(n)
            * factorial2(n)
        )

        a_m = np.sum(
            epsilon**n / denominator
        )

    else:

        denominator = (
            factorial2(n + m)
            * factorial2(n - m)
        )

        a_m = np.sum(
            2 * epsilon**n / denominator
        )

    return a_m * np.exp(-epsilon)


# Number of harmonics to compare

n_harmonics = pf_sum.shape[1]

pf_analytical = np.zeros(
    (len(x), n_harmonics)
)

for i, epsilon in enumerate(x):

    for m in range(n_harmonics):

        pf_analytical[i, m] = (
            analytical_participation(
                epsilon,
                m,
            )
        )


# ===============================================================
# Numerical vs Analytical Error Metrics
# ===============================================================

# Numerical participation factors

pf_numerical = np.flip(
    pf_sum[:, :, 0],
    axis=1,
)


# Difference

error = (
    pf_numerical
    - pf_analytical
)


# ---------------------------------------------------------------
# Error metrics for each harmonic
# ---------------------------------------------------------------

rmse = np.sqrt(
    np.mean(
        error**2,
        axis=0,
    )
)

mae = np.mean(
    np.abs(error),
    axis=0,
)

max_abs_error = np.max(
    np.abs(error),
    axis=0,
)


# Relative error
# Avoid division by zero for analytical values
# that are exactly zero

relative_error = np.zeros_like(error)

mask = (
    np.abs(pf_analytical)
    > 1e-12
)

relative_error[mask] = (
    np.abs(error[mask])
    / np.abs(pf_analytical[mask])
)

max_relative_error = np.max(
    relative_error,
    axis=0,
)

mean_relative_error = np.mean(
    relative_error[mask]
)


# ---------------------------------------------------------------
# Overall metrics
# ---------------------------------------------------------------

overall_rmse = np.sqrt(
    np.mean(error**2)
)

overall_mae = np.mean(
    np.abs(error)
)

overall_max_error = np.max(
    np.abs(error)
)


# ===============================================================
# Print results
# ===============================================================

print("\n" + "=" * 70)
print("Numerical vs Analytical Participation Factors")
print("=" * 70)

print(
    f"{'Harmonic':>10}"
    f"{'RMSE':>15}"
    f"{'MAE':>15}"
    f"{'Max Abs.':>15}"
    f"{'Max Rel.':>15}"
)

print("-" * 70)

for m in range(n_harmonics):

    print(
        f"{m:>10}"
        f"{rmse[m]:>15.6e}"
        f"{mae[m]:>15.6e}"
        f"{max_abs_error[m]:>15.6e}"
        f"{max_relative_error[m]:>14.3%}"
    )

print("-" * 70)

print(
    f"{'Overall':>10}"
    f"{overall_rmse:>15.6e}"
    f"{overall_mae:>15.6e}"
    f"{overall_max_error:>15.6e}"
    f"{mean_relative_error:>14.3%}"
)

print("=" * 70)


# ===============================================================
# Modal Frequencies
# ===============================================================

# Flip the frequency ordering
freqs = np.flip(vf, axis=1)

# Only plot modes 0 through 4
n_modes_to_plot = 5

fig, ax = plt.subplots(
    figsize=(9, 6)
)

# Put the mode labels at the middle of the parameter range
label_index = len(x) // 2

for i in range(n_modes_to_plot):

    curve_color = colors[i % len(colors)]

    ax.plot(
        x,
        freqs[:, i, 0],
        color=curve_color,
        linewidth=2.5,
    )

    # -----------------------------------------------------------
    # Mode number
    #
    # After flipping, i=0 is the highest frequency.
    # Therefore the labels must run 4 -> 0.
    # -----------------------------------------------------------

    mode_label = n_modes_to_plot - 1 - i

    if np.isfinite(freqs[label_index, i, 0]):

        ax.annotate(
            f"{mode_label}",
            xy=(
                x[label_index],
                freqs[label_index, i, 0],
            ),
            xytext=(0, 6),
            textcoords="offset points",
            fontsize=11,
            ha="center",
            va="bottom",
            color=curve_color,
            zorder=5,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.80,
                pad=1.5,
            ),
        )


# ---------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------

ax.set_xlabel(
    r"$\epsilon$"
)

ax.set_ylabel(
    "Frequency"
)

ax.set_xlim(
    0.0,
    5.0,
)

ax.set_ylim(
    0.0,
    1.0,
)

ax.margins(
    x=0,
    y=0,
)

ax.grid(
    True,
    linestyle="--",
    linewidth=0.8,
    alpha=0.3,
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig(
    "results/peters_2011_modal_frequencies.pdf",
)

plt.savefig(
    "results/peters_2011_modal_frequencies.png",
    transparent=True,
)

plt.show()

# ===============================================================
# Participation Factors
# Numerical vs Analytical
# ===============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


for i in range(n_harmonics):

    curve_color = colors[i % len(colors)]

    # -----------------------------------------------------------
    # Numerical solution
    # -----------------------------------------------------------

    ax.plot(
        x,
        pf_sum[:, i, 0],
        color=curve_color,
        linewidth=2.5,
        label=fr"$n={i}$",
        zorder=2,
    )

    # -----------------------------------------------------------
    # Analytical solution
    # -----------------------------------------------------------

    ax.plot(
        x,
        pf_analytical[:, i],
        color="red",
        linestyle=":",
        linewidth=2.0,
        zorder=1,
    )


# ---------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------

ax.set_xlabel(
    r"$\epsilon$"
)

ax.set_ylabel(
    r"Participation factor, $\phi_n$"
)

ax.set_xlim(
    0.0,
    5.0,
)

ax.set_ylim(
    0.0,
    1.0,
)

ax.margins(
    x=0,
    y=0,
)

ax.grid(
    True,
    linestyle="--",
    linewidth=0.8,
    alpha=0.3,
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    frameon=False,
    loc="best",
    ncol=2,
)

plt.tight_layout()

plt.savefig(
    "results/peters_2011_participation_factors.pdf",
)

plt.savefig(
    "results/peters_2011_participation_factors.png",
    transparent=True,
)

plt.show()


print("done\n")