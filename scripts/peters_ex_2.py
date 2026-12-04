import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stablib.floquetParam import floquetParametricRange
from palettable.colorbrewer.qualitative import Dark2_8


# ===============================================================
# Plot settings
# ===============================================================

plt.rcParams.update({
    "font.size": 17,
    "axes.labelsize": 20,
    "axes.titlesize": 21,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 15,
    "axes.linewidth": 1.4,
    "lines.linewidth": 2.8,
    "figure.dpi": 150,
    "savefig.dpi": 600,

    # Keep text as vector text in PDF
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ===============================================================
# Palettable qualitative color palette
# ===============================================================

colors = list(Dark2_8.mpl_colors)

# Ninth color for the 9th harmonic
colors.append("#333333")


# ===============================================================
# Parameters
# ===============================================================

epsilons = np.linspace(0, 3.5, 70)

omega_0 = 0.7
omega = 1

A_vector = [None] * len(epsilons)


# ===============================================================
# Define system matrices
# ===============================================================

for iep, epsilon in enumerate(epsilons):

    A_vector[iep] = lambda t, eps=epsilon: np.array([
        [0, 1],
        [-(omega_0**2 + eps * np.sin(omega * t)), 0],
    ])


# ===============================================================
# Floquet analysis
# ===============================================================

peters_2011 = floquetParametricRange(
    [omega] * len(epsilons),
    A_vector,
    param=epsilons,
    param_label=epsilons,
)

peters_2011.runAnalyses(
    out_spec_matrix=None,
    harmonics=3,
    rtol=1e-8,
)

peters_2011.sort_results()


# ===============================================================
# Basic quantities
# ===============================================================

period = 2 * np.pi / omega

phase_positive = np.zeros(len(epsilons))
phase_negative = np.zeros(len(epsilons))


# ===============================================================
# Harmonics
# ===============================================================

n_harmonics = np.arange(-4, 5)

pf_harmonics = np.arange(-3, 4)


# ===============================================================
# Storage for participation factors
# ===============================================================

pf_harmonics_mode0 = np.zeros(
    (len(epsilons), len(pf_harmonics))
)

pf_harmonics_mode1 = np.zeros(
    (len(epsilons), len(pf_harmonics))
)


# ===============================================================
# Extract Floquet frequencies and participation factors
# ===============================================================

for iep in range(len(epsilons)):

    result = peters_2011.operating_points[iep].results

    mu = result["eigenvalues_mon"]

    # -----------------------------------------------------------
    # Fourier coefficients
    #
    # Shape:
    #     (frequency coefficient, state, mode)
    # -----------------------------------------------------------

    fourier = result["fourier"]
    ifreq0 = result["ifreq0"]

    # -----------------------------------------------------------
    # Select the seven coefficients
    # -----------------------------------------------------------

    indices = ifreq0 + pf_harmonics

    # First state component = displacement
    #
    # Shape:
    #     (7 harmonics, 2 modes)
    # -----------------------------------------------------------

    c = fourier[indices, 0, :]

    # -----------------------------------------------------------
    # Peters participation factor
    #
    # phi_n = |c_n| / sum_k |c_k|
    # -----------------------------------------------------------

    c_mag = np.abs(c)

    c_sum = np.sum(
        c_mag,
        axis=0,
    )

    pf = c_mag / c_sum[None, :]

    # -----------------------------------------------------------
    # Store participation factors
    # -----------------------------------------------------------

    pf_harmonics_mode0[iep, :] = pf[:, 0]
    pf_harmonics_mode1[iep, :] = pf[:, 1]

    # -----------------------------------------------------------
    # Floquet phase
    # -----------------------------------------------------------

    i_positive = np.argmax(
        np.imag(mu)
    )

    i_negative = np.argmin(
        np.imag(mu)
    )

    phase_positive[iep] = np.angle(
        mu[i_positive]
    )

    phase_negative[iep] = np.angle(
        mu[i_negative]
    )


# ===============================================================
# Unwrap Floquet phase
# ===============================================================

phase_positive = np.unwrap(
    phase_positive
)

phase_negative = np.unwrap(
    phase_negative
)


# ===============================================================
# Floquet frequencies
# ===============================================================

omega_f_positive = (
    phase_positive / period
)

omega_f_negative = (
    phase_negative / period
)


# ===============================================================
# Frequency harmonics
# ===============================================================

freq_harmonics_positive = (
    omega_f_positive[:, None]
    + n_harmonics[None, :] * omega
)

freq_harmonics_negative = (
    omega_f_negative[:, None]
    + n_harmonics[None, :] * omega
)


# ===============================================================
# Load Peters Figure 2 data
# ===============================================================

peters_data = pd.read_csv(
    "results/fig_2_peters.csv",
    header=None,
)

eps = peters_data.iloc[:, 0].to_numpy()
freq = peters_data.iloc[:, 1].to_numpy()


# ===============================================================
# Figure 2 — Floquet frequencies
# ===============================================================

fig, ax = plt.subplots(
    figsize=(10, 6.5)
)

label_index = len(epsilons) // 2


for j, n in enumerate(n_harmonics):

    curve_color = colors[j]

    # ===========================================================
    # Positive Floquet branch
    # ===========================================================

    f_positive = np.abs(
        freq_harmonics_positive[:, j]
    )

    ax.plot(
        epsilons,
        f_positive,
        color=curve_color,
        linewidth=2.8,
        linestyle="-",
        zorder=2,
    )


    # ===========================================================
    # Negative Floquet branch
    # ===========================================================

    f_negative = np.abs(
        freq_harmonics_negative[:, j]
    )

    ax.plot(
        epsilons,
        f_negative,
        color=curve_color,
        linewidth=2.8,
        linestyle="--",
        zorder=2,
    )

    '''
    # -----------------------------------------------------------
    # Harmonic label
    # -----------------------------------------------------------

    negative_label = -n

    if np.isfinite(f_negative[label_index]):

        if negative_label > 0:
            x_offset = -10

        elif negative_label < 0:
            x_offset = 10

        else:
            x_offset = 0

        ax.annotate(
            (
                f"+{negative_label}"
                if negative_label > 0
                else f"{negative_label}"
                if negative_label < 0
                else "0"
            ),
            xy=(
                epsilons[label_index],
                f_negative[label_index],
            ),
            xytext=(
                x_offset,
                7,
            ),
            textcoords="offset points",
            fontsize=14,
            fontweight="bold",
            ha="center",
            va="bottom",
            color="black",
            zorder=5,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.9,
                pad=1.5,
            ),
        )

    '''
# ===============================================================
# Peters digitized data
# ===============================================================

ax.plot(
    eps,
    freq,
    linestyle="none",
    marker="o",
    markersize=4.5,
    markerfacecolor="white",
    markeredgecolor="black",
    markeredgewidth=1.2,
    #label="Peters (2011)",
    zorder=4,
)


# ===============================================================
# Formatting
# ===============================================================

ax.set_xlabel(
    r"$\epsilon$"
)

ax.set_ylabel(
    "Frequency"
)

ax.set_xlim(
    0.0,
    3.5,
)

ax.set_ylim(
    0.0,
    4.0,
)

ax.margins(
    x=0,
    y=0,
)

ax.grid(
    True,
    linestyle=":",
    linewidth=0.7,
    alpha=0.35,
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    frameon=False,
)

plt.tight_layout()

plt.savefig(
    "results/peters_floquet_fig_2_3_a_mon.pdf",
    bbox_inches="tight",
)

plt.show()


# ===============================================================
# Load Peters Figure 3 data
# ===============================================================

pf_data_file = "results/fig_3_peters.csv"

pf_data = pd.read_csv(
    pf_data_file,
    header=None,
)

eps_pf = pf_data.iloc[:, 0].to_numpy()

pf_ref = pf_data.iloc[:, 1].to_numpy()


# ===============================================================
# Figure 3 — All participation-factor curves
# ===============================================================

fig, ax = plt.subplots(
    figsize=(10, 6.5)
)


# ===============================================================
# Line styles for harmonic curves
# ===============================================================

pf_linestyles = [
    (0, (5, 2)),      # -3
    (0, (3, 2)),      # -2
    "-",              # -1
    (0, (1, 1)),      #  0
    "-",              # +1
    (0, (3, 2)),      # +2
    (0, (5, 2)),      # +3
]


# ===============================================================
# Plot all seven harmonics
# ===============================================================

for j, n in enumerate(pf_harmonics):

    curve_color = colors[j]

    ax.plot(
        epsilons,
        pf_harmonics_mode0[:, j],
        color=curve_color,
        linewidth=2.8,
        linestyle=pf_linestyles[j],
        label=rf"$\phi_{{{n}}}$",
    )


# ===============================================================
# Peters reference points
# ===============================================================

ax.plot(
    eps_pf,
    pf_ref,
    linestyle="none",
    marker="o",
    markersize=4.5,
    markerfacecolor="white",
    markeredgecolor="black",
    markeredgewidth=1.2,
    label="Peters (2011)",
    zorder=5,
)


# ===============================================================
# Formatting
# ===============================================================

ax.set_xlabel(
    r"$\epsilon$"
)

ax.set_ylabel(
    r"$\phi_n$"
)


# ===============================================================
# Exact axis limits
# ===============================================================

ax.set_xlim(
    0.0,
    3.5,
)

ax.set_ylim(
    0.0,
    1.0,
)

ax.margins(
    x=0,
    y=0,
)


# ===============================================================
# Grid / spines
# ===============================================================

ax.grid(
    True,
    linestyle=":",
    linewidth=0.7,
    alpha=0.35,
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


ax.legend(
    ncol=2,
    frameon=False,
)


plt.tight_layout()

plt.savefig(
    "results/peters_2011_fig_2_3_b_mon.pdf",
    bbox_inches="tight",
)

plt.show()


# ===============================================================
# Reference participation factor for numerical comparison
# ===============================================================

pf_reference_harmonic = -1

pf_reference_mode = 0


# ===============================================================
# Find harmonic index
# ===============================================================

pf_index = np.where(
    pf_harmonics == pf_reference_harmonic
)[0][0]


# ===============================================================
# Select mode
# ===============================================================

if pf_reference_mode == 0:

    pf_selected = pf_harmonics_mode0

else:

    pf_selected = pf_harmonics_mode1


# ===============================================================
# Extract requested harmonic
# ===============================================================

pf_calc_curve = (
    pf_selected[:, pf_index]
)


# ===============================================================
# Interpolation / error comparison
# ===============================================================

pf_interp = np.interp(
    eps_pf,
    epsilons,
    pf_calc_curve,
)


error = (
    pf_interp - pf_ref
)


mae = np.mean(
    np.abs(error)
)


rmse = np.sqrt(
    np.mean(error**2)
)


max_error = np.max(
    np.abs(error)
)


# Only calculate relative error where
# Peters' value is sufficiently large

mask = (
    np.abs(pf_ref) > 0.01
)


relative_error = np.abs(
    error[mask] / pf_ref[mask]
)


mean_relative_error = np.mean(
    relative_error
)


max_relative_error = np.max(
    relative_error
)


# ===============================================================
# Comparison table
# ===============================================================

comparison = pd.DataFrame({
    "epsilon": eps_pf,
    "Peters": pf_ref,
    "Floquet": pf_interp,
    "error": error,
})


print()
print(
    "Participation-factor comparison"
)
print(
    "--------------------------------"
)

print(
    f"MAE:                  {mae:.6e}"
)

print(
    f"RMSE:                 {rmse:.6e}"
)

print(
    f"Maximum absolute:     {max_error:.6e}"
)

print(
    f"Mean relative error:  {mean_relative_error:.6e}"
)

print(
    f"Maximum relative:     {max_relative_error:.6e}"
)


# ===============================================================
# Save comparison
# ===============================================================

comparison.to_csv(
    "results/peters_participation_comparison.csv",
    index=False,
)