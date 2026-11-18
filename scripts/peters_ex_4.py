import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stablib.floquetParam import floquetParametricRange
import stablib as stab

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
# Peters rotor-blade flapping model
# ===============================================================

mius = np.linspace(0, 3, 300)
omega = 1
gamma = 12
p = 1

A_vector = [None] * len(mius)

for iep, mu in enumerate(mius):

    Mt = lambda t: np.array([[1.0]])

    Ct = lambda t, mu=mu: np.array([[
        gamma / 8 * (1 + (4 * mu / 3) * np.sin(t))
    ]])

    Kt = lambda t, mu=mu: np.array([[
        p**2 + gamma / 8 * (
            (4 * mu / 3) * np.cos(t)
            + mu**2 * np.sin(2 * t)
        )
    ]])

    A_vector[iep] = lambda t, Mt=Mt, Ct=Ct, Kt=Kt: (
        stab.state_space.A_fromMCK(
            Mt(t),
            Ct(t),
            Kt(t)
        )
    )


# ===============================================================
# Floquet analysis
# ===============================================================

peters_2011 = floquetParametricRange(
    [omega] * len(mius),
    A_vector,
    param=mius,
    param_label=mius,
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

phase_positive = np.zeros(len(mius))
phase_negative = np.zeros(len(mius))


# ===============================================================
# Harmonics
# ===============================================================

n_harmonics = np.arange(-4, 5)

pf_harmonics = np.arange(-4, 5)


# ===============================================================
# Storage for participation factors
# ===============================================================

pf_harmonics_mode0 = np.zeros(
    (len(mius), len(pf_harmonics))
)

pf_harmonics_mode1 = np.zeros(
    (len(mius), len(pf_harmonics))
)


# ===============================================================
# Extract Floquet frequencies and participation factors
# ===============================================================

for iep in range(len(mius)):

    result = peters_2011.operating_points[iep].results

    mu = result["eigenvalues_mon"]

    # -----------------------------------------------------------
    # Fourier coefficients
    # -----------------------------------------------------------

    fourier = result["fourier"]
    ifreq0 = result[
        "ifreq0"]

    indices = ifreq0 + pf_harmonics

    if iep >132:
        # First state component = displacement
        c = fourier[indices, 1, :]
    else:
        # First state component = displacement they switch for some reason
        c = fourier[indices, 0, :]
        
    # -----------------------------------------------------------
    # Peters participation factor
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
# Load Peters Figure 6 data
# ===============================================================

peters_data = pd.read_csv(
    "results/fig_6_peters.csv",
    header=None,
)

eps = peters_data.iloc[:, 0].to_numpy()

freq = peters_data.iloc[:, 1].to_numpy()


# ===============================================================
# Figure 6 — Floquet frequencies
# ===============================================================

fig, ax = plt.subplots(
    figsize=(10, 6.5)
)

label_index = len(mius) // 2


# ===============================================================
# Plot Floquet branches
# ===============================================================

for j, n in enumerate(n_harmonics):

    curve_color = colors[j]

    # -----------------------------------------------------------
    # Positive Floquet branch
    # -----------------------------------------------------------

    f_positive = np.abs(
        freq_harmonics_positive[:, j]
    )

    ax.plot(
        mius,
        f_positive,
        color=curve_color,
        linewidth=2.8,
        linestyle="-",
        zorder=2,
    )

    # -----------------------------------------------------------
    # Negative Floquet branch
    # -----------------------------------------------------------

    f_negative = np.abs(
        freq_harmonics_negative[:, j]
    )

    ax.plot(
        mius,
        f_negative,
        color=curve_color,
        linewidth=2.8,
        linestyle="--",
        zorder=2,
    )

    # -----------------------------------------------------------
    # Label only the negative branch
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
                mius[label_index],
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
    label="Peters (2011)",
    zorder=4,
)


# ===============================================================
# Formatting
# ===============================================================

ax.set_xlabel(
    r"$\mu$"
)

ax.set_ylabel(
    "Frequency"
)

ax.set_xlim(
    0.0,
    3.0,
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
    "results/peters_floquet_fig_6_7_a_mon.pdf",
    bbox_inches="tight",
)

plt.show()


# ===============================================================
# Load Peters Figure 7 data
# ===============================================================

pf_data_file = "results/fig_7_peters.csv"

pf_data = pd.read_csv(
    pf_data_file,
    header=None,
)

eps_pf = pf_data.iloc[:, 0].to_numpy()

pf_ref = pf_data.iloc[:, 1].to_numpy()


# ===============================================================
# Figure 7 — All participation-factor curves
# ===============================================================

fig, ax = plt.subplots(
    figsize=(10, 6.5)
)


# ===============================================================
# Line styles for harmonic curves
# ===============================================================

pf_linestyles = [
    (0, (5, 2)),      # -4
    (0, (4, 2)),      # -3
    (0, (3, 2)),      # -2
    "-",               # -1
    (0, (1, 1)),      #  0
    "-",               # +1
    (0, (3, 2)),      # +2
    (0, (4, 2)),      # +3
    (0, (5, 2)),      # +4
]


# ===============================================================
# Plot all harmonics
# ===============================================================

for j, n in enumerate(pf_harmonics):

    curve_color = colors[j]

    ax.plot(
        mius,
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
    r"$\mu$"
)

ax.set_ylabel(
    r"$\phi_n$"
)

ax.set_xlim(
    0.0,
    3.0,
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
    "results/peters_2011_fig_6_7_b_mon.pdf",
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
    mius,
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