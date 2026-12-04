
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from stablib.floquetParam import floquetParametricRange
import stablib as stab

from palettable.colorbrewer.qualitative import Dark2_8


# ===============================================================
# USER SETTINGS
# ===============================================================

mius = np.linspace(0, 3, 100)

omega = 1.0
gamma = 12.0
p = 1.0

N_HARMONICS = 4

PF_REFERENCE_HARMONIC = -1

FOLD_FREQUENCIES = True

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)


# ===============================================================
# PLOT SETTINGS
# ===============================================================

plt.rcParams.update({
    "font.size": 22,
    "axes.labelsize": 26,
    "axes.titlesize": 27,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 20,
    "axes.linewidth": 1.4,
    "lines.linewidth": 2.8,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

colors = list(Dark2_8.mpl_colors)
colors.append("#333333")


# ===============================================================
# PETERS ROTOR-BLADE FLAPPING MODEL
# ===============================================================

A_vector = []

for mu in mius:

    Mt = lambda t: np.array([[1.0]])

    Ct = lambda t, mu=mu: np.array([[
        gamma / 8 * (1 + 4 * mu / 3 * np.sin(t))
    ]])

    Kt = lambda t, mu=mu: np.array([[
        p**2 + gamma / 8 * (
            4 * mu / 3 * np.cos(t)
            + mu**2 * np.sin(2 * t)
        )
    ]])

    A_vector.append(
        lambda t, Mt=Mt, Ct=Ct, Kt=Kt:
        stab.state_space.A_fromMCK(
            Mt(t),
            Ct(t),
            Kt(t)
        )
    )


# ===============================================================
# FLOQUET ANALYSIS
# ===============================================================

peters_2011 = floquetParametricRange(
    [omega] * len(mius),
    A_vector,
    param=mius,
    param_label=mius,
)

peters_2011.runAnalyses(
    out_spec_matrix=None,
    harmonics=N_HARMONICS,
    rtol=1e-8,
)

peters_2011.sort_results()


# ===============================================================
# STORAGE
# ===============================================================

period = 2 * np.pi / omega

phase_positive = np.zeros(len(mius))
phase_negative = np.zeros(len(mius))

positive_mode_index = np.zeros(len(mius), dtype=int)
negative_mode_index = np.zeros(len(mius), dtype=int)

pf_harmonics = np.arange(
    -N_HARMONICS,
    N_HARMONICS + 1
)

n_harmonics = pf_harmonics.copy()

pf_harmonics_mode0 = np.zeros(
    (len(mius), len(pf_harmonics))
)

pf_harmonics_mode1 = np.zeros(
    (len(mius), len(pf_harmonics))
)

pf_harmonics_tracked = np.zeros(
    (len(mius), len(pf_harmonics))
)


# ===============================================================
# FLOQUET EIGENVALUE BRANCH TRACKING
# ===============================================================

previous_positive = None

for iep in range(len(mius)):

    result = peters_2011.operating_points[iep].results

    eigenvalues = np.asarray(
        result["eigenvalues_mon"]
    ).ravel()

    if len(eigenvalues) != 2:
        raise ValueError(
            f"Expected 2 Floquet multipliers, "
            f"got {len(eigenvalues)} at mu={mius[iep]}"
        )

    # -----------------------------------------------------------
    # Select the positive branch at the first point.
    # Subsequently follow the closest multiplier.
    # -----------------------------------------------------------

    if previous_positive is None:

        i_positive = np.argmax(
            np.imag(eigenvalues)
        )

    else:

        i_positive = np.argmin(
            np.abs(eigenvalues - previous_positive)
        )

    i_negative = 1 - i_positive

    positive_mode_index[iep] = i_positive
    negative_mode_index[iep] = i_negative

    positive_eigenvalue = eigenvalues[i_positive]
    negative_eigenvalue = eigenvalues[i_negative]

    previous_positive = positive_eigenvalue

    # -----------------------------------------------------------
    # Extract principal Floquet phases
    # -----------------------------------------------------------

    phase_positive[iep] = np.angle(
        positive_eigenvalue
    )

    phase_negative[iep] = np.angle(
        negative_eigenvalue
    )

    # -----------------------------------------------------------
    # Fourier coefficients
    # -----------------------------------------------------------

    fourier = result["fourier"]

    ifreq0 = int(result["ifreq0"])

    indices = ifreq0 + pf_harmonics

    if np.any(indices < 0) or np.any(indices >= fourier.shape[0]):
        raise IndexError(
            f"Fourier indices out of bounds at mu={mius[iep]}. "
            f"Fourier shape: {fourier.shape}"
        )

    # First state component: displacement
    c = fourier[indices, 0, :]

    c_mag = np.abs(c)

    c_sum = np.sum(c_mag, axis=0)

    if np.any(c_sum <= 0):
        raise ValueError(
            f"Zero Fourier normalization at mu={mius[iep]}"
        )

    pf = c_mag / c_sum[None, :]

    # -----------------------------------------------------------
    # Store both modes
    # -----------------------------------------------------------

    pf_harmonics_mode0[iep, :] = pf[:, 0]
    pf_harmonics_mode1[iep, :] = pf[:, 1]

    # Follow the same Floquet eigenvalue branch
    pf_harmonics_tracked[iep, :] = pf[:, i_positive]


# ===============================================================
# UNWRAP FLOQUET PHASES
# ===============================================================

phase_positive = np.unwrap(phase_positive)
phase_negative = np.unwrap(phase_negative)


# ===============================================================
# FLOQUET FREQUENCIES
# ===============================================================

omega_f_positive = phase_positive / period
omega_f_negative = phase_negative / period


# ===============================================================
# FREQUENCY HARMONIC RECONSTRUCTION
# ===============================================================

freq_harmonics_positive = (
    omega_f_positive[:, None]
    + n_harmonics[None, :] * omega
)

freq_harmonics_negative = (
    omega_f_negative[:, None]
    + n_harmonics[None, :] * omega
)

if FOLD_FREQUENCIES:

    freq_harmonics_positive = np.abs(
        freq_harmonics_positive
    )

    freq_harmonics_negative = np.abs(
        freq_harmonics_negative
    )


# ===============================================================
# LOAD PETERS FIGURE 6 DATA
# ===============================================================

peters_data = pd.read_csv(
    results_dir / "fig_6_peters.csv",
    header=None,
)

eps = peters_data.iloc[:, 0].to_numpy()
freq = peters_data.iloc[:, 1].to_numpy()


# ===============================================================
# FIGURE 6: FLOQUET FREQUENCIES
# ===============================================================

fig, ax = plt.subplots(figsize=(10, 6.5))

label_index = len(mius) // 2

for j, n in enumerate(n_harmonics):

    curve_color = colors[j]

    f_positive = freq_harmonics_positive[:, j]
    f_negative = freq_harmonics_negative[:, j]

    # Positive Floquet branch
    ax.plot(
        mius,
        f_positive,
        color=curve_color,
        linewidth=2.8,
        linestyle="-",
        zorder=2,
    )

    # Negative Floquet branch
    ax.plot(
        mius,
        f_negative,
        color=curve_color,
        linewidth=2.8,
        linestyle="--",
        zorder=2,
    )
    '''
    # Harmonic labels
    negative_label = -n

    if np.isfinite(f_negative[label_index]):

        x_offset = (
            -10 if negative_label > 0
            else 10 if negative_label < 0
            else 0
        )

        ax.annotate(
            (
                f"+{negative_label}"
                if negative_label > 0
                else str(negative_label)
                if negative_label < 0
                else "0"
            ),
            xy=(
                mius[label_index],
                f_negative[label_index],
            ),
            xytext=(x_offset, 7),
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
# Peters digitized data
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

ax.set_xlabel(r"$\mu$ [-]")
ax.set_ylabel("Frequency [rad/s]")

ax.set_xlim(0, 3)
ax.set_ylim(0, 4)

ax.margins(x=0, y=0)

ax.grid(
    True,
    linestyle=":",
    linewidth=0.7,
    alpha=0.35,
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(frameon=False)

plt.tight_layout()

plt.savefig(
    results_dir / "peters_floquet_fig_6_7_a_mon.pdf",
    bbox_inches="tight",
)

plt.show()


# ===============================================================
# LOAD PETERS FIGURE 7 DATA
# ===============================================================

pf_data = pd.read_csv(
    results_dir / "fig_7_peters.csv",
    header=None,
)

eps_pf = pf_data.iloc[:, 0].to_numpy()
pf_ref = pf_data.iloc[:, 1].to_numpy()


# ===============================================================
# FIGURE 7: PARTICIPATION FACTORS
# ===============================================================

fig, ax = plt.subplots(figsize=(10, 6.5))

pf_linestyles = [
    (0, (5, 2)),
    (0, (4, 2)),
    (0, (3, 2)),
    "-",
    (0, (1, 1)),
    "-",
    (0, (3, 2)),
    (0, (4, 2)),
    (0, (5, 2)),
]

for j, n in enumerate(pf_harmonics):

    ax.plot(
        mius,
        pf_harmonics_tracked[:, j],
        color=colors[j],
        linewidth=2.8,
        linestyle=pf_linestyles[j],
        label=rf"$\phi_{{{n}}}$",
    )

# Peters reference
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

ax.set_xlabel(r"$\mu$ [-]")
ax.set_ylabel(r"$\phi_n$ [-]")

ax.set_xlim(0, 3)
ax.set_ylim(0, 1)

ax.margins(x=0, y=0)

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
    results_dir / "peters_2011_fig_6_7_b_mon.pdf",
    bbox_inches="tight",
)

plt.show()


# ===============================================================
# PARTICIPATION FACTOR COMPARISON
# ===============================================================

pf_index = np.where(
    pf_harmonics == PF_REFERENCE_HARMONIC
)[0][0]

pf_calc_curve = pf_harmonics_tracked[:, pf_index]

pf_interp = np.interp(
    eps_pf,
    mius,
    pf_calc_curve,
)

error = pf_interp - pf_ref

mae = np.mean(np.abs(error))

rmse = np.sqrt(np.mean(error**2))

max_error = np.max(np.abs(error))

mask = np.abs(pf_ref) > 0.01

relative_error = np.abs(
    error[mask] / pf_ref[mask]
)

mean_relative_error = np.mean(relative_error)

max_relative_error = np.max(relative_error)


# ===============================================================
# COMPARISON TABLE
# ===============================================================

comparison = pd.DataFrame({
    "epsilon": eps_pf,
    "Peters": pf_ref,
    "Floquet": pf_interp,
    "error": error,
})

print("\nParticipation-factor comparison")
print("--------------------------------")

print(f"MAE:                  {mae:.6e}")
print(f"RMSE:                 {rmse:.6e}")
print(f"Maximum absolute:     {max_error:.6e}")
print(f"Mean relative error:  {mean_relative_error:.6e}")
print(f"Maximum relative:     {max_relative_error:.6e}")

print("\nMode tracking:")
print(
    "Positive branch mode switches:",
    np.count_nonzero(np.diff(positive_mode_index))
)

print(
    "Negative branch mode switches:",
    np.count_nonzero(np.diff(negative_mode_index))
)

print("\nDifference between mode participation factors:")
print(
    "Maximum difference:",
    np.max(np.abs(
        pf_harmonics_mode0 - pf_harmonics_mode1
    ))
)

comparison.to_csv(
    results_dir / "peters_participation_comparison.csv",
    index=False,
)

print("\nSaved comparison CSV.")
