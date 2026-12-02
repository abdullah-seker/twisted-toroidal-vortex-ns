import csv
import matplotlib.pyplot as plt


def read_csv(path: str, t_limit: float = 10.0) -> dict:
    data = {"t": [], "E": [], "ens": [], "wmax": [], "R": []}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t_val = float(row["t"])
            if t_val <= t_limit:
                data["t"].append(t_val)
                data["E"].append(float(row["E"]))
                data["ens"].append(float(row["enstrophy"]))
                data["wmax"].append(float(row["omega_max"]))
                data["R"].append(float(row["R_ratio"]))
    return data


# --- FIGURE 1: Controlled Comparison (t in [0, 1.0]) ---
d_f12_short = read_csv("sonuc_kuvvetli_F12_t5/diagnostics.csv", t_limit=1.001)
d_f0_short = read_csv("sonuc_kontrol_F0/diagnostics.csv", t_limit=1.001)

fig1, axes1 = plt.subplots(2, 2, figsize=(11, 8))
fig1.suptitle(
    r"Comparison: Opposing-Phase Forcing ($F_0 = 12.0$) vs. Unforced Control ($F_0 = 0.0$) [$N = 64$]",
    fontsize=12.5,
    fontweight="bold",
)

panels1 = [
    (axes1[0, 0], "E", "tab:blue", r"Kinetic Energy $E(t)$", r"$E(t)$"),
    (axes1[0, 1], "ens", "tab:orange", r"Enstrophy $\mathcal{E}(t)$", r"$\mathcal{E}(t)$"),
    (axes1[1, 0], "wmax", "tab:red", r"Peak Vorticity $\omega_{\max}(t)$ (BKM)", r"$\|\boldsymbol{\omega}\|_{L^\infty}$"),
    (axes1[1, 1], "R", "tab:green", r"Stretching-to-Dissipation Ratio $R(t)$", r"$R(t)$"),
]

for ax, key, color, title, ylabel in panels1:
    ax.plot(d_f12_short["t"], d_f12_short[key], color=color, lw=2.2, label=r"Opposing-Phase ($F_0 = 12.0$)")
    ax.plot(d_f0_short["t"], d_f0_short[key], color="black", lw=1.8, ls="--", label=r"Control ($F_0 = 0.0$)")
    if key == "R":
        ax.axhline(1.0, color="gray", lw=1.2, ls=":", label=r"Critical Threshold $R = 1$")
    ax.set_title(title)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("fig1_comparison_en.png", dpi=300)
plt.close(fig1)

# --- FIGURE 2: Long-Term Evolution (t in [0, 5.0]) ---
d_f12_long = read_csv("sonuc_kuvvetli_F12_t5/diagnostics.csv", t_limit=5.001)

fig2, axes2 = plt.subplots(2, 2, figsize=(11, 8))
fig2.suptitle(
    r"Long-Term Evolution: Opposing-Phase Forcing ($F_0 = 12.0$, $\Gamma_0 = 1.0$, $t \in [0, 5.0]$, $N = 64$)",
    fontsize=12.5,
    fontweight="bold",
)

panels2 = [
    (axes2[0, 0], "E", "tab:blue", r"Kinetic Energy $E(t)$", r"$E(t)$"),
    (axes2[0, 1], "ens", "tab:orange", r"Enstrophy $\mathcal{E}(t)$", r"$\mathcal{E}(t)$"),
    (axes2[1, 0], "wmax", "tab:red", r"Peak Vorticity $\omega_{\max}(t)$ (BKM)", r"$\|\boldsymbol{\omega}\|_{L^\infty}$"),
    (axes2[1, 1], "R", "tab:green", r"Stretching-to-Dissipation Ratio $R(t)$", r"$R(t)$"),
]

for ax, key, color, title, ylabel in panels2:
    ax.plot(d_f12_long["t"], d_f12_long[key], color=color, lw=2.0, label=r"$R(t)$" if key == "R" else None)
    if key == "R":
        ax.axhline(1.0, color="black", lw=1.1, ls="--", label=r"Critical Threshold $R = 1$")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("fig2_long_term_en.png", dpi=300)
plt.close(fig2)

print("Saved: fig1_comparison_en.png and fig2_long_term_en.png")