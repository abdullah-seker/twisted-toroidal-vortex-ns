import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt


def smooth_step(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    """[0, 1] araliginda puruzsuz gecis fonksiyonu."""
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def plot_diagnostics(csv_path: str, out_dir: str, title_prefix: str) -> str:
    """CSV verilerinden 4 panelli makale grafigi uretir ve PNG kaydeder."""
    t_vals, E_vals, ens_vals, wmax_vals, R_vals = [], [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_vals.append(float(row["t"]))
            E_vals.append(float(row["E"]))
            ens_vals.append(float(row["enstrophy"]))
            wmax_vals.append(float(row["omega_max"]))
            R_vals.append(float(row["R_ratio"]))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(title_prefix, fontsize=13, fontweight="bold")

    axes[0, 0].plot(t_vals, E_vals, color="tab:blue", linewidth=2)
    axes[0, 0].set_title("Kinetik Enerji E(t)")
    axes[0, 0].set_xlabel("t")
    axes[0, 0].set_ylabel("E(t)")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t_vals, ens_vals, color="tab:orange", linewidth=2)
    axes[0, 1].set_title("Enstrofi (Toplam Donme Siddeti)")
    axes[0, 1].set_xlabel("t")
    axes[0, 1].set_ylabel("Enstrophy")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t_vals, wmax_vals, color="tab:red", linewidth=2)
    axes[1, 0].set_title("Zirve Vortisite Omega_max(t) (BKM)")
    axes[1, 0].set_xlabel("t")
    axes[1, 0].set_ylabel("||omega||_inf")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t_vals, R_vals, color="tab:green", linewidth=2, label="R(t)")
    axes[1, 1].axhline(1.0, color="black", linestyle="--", linewidth=1, label="Esik R=1")
    axes[1, 1].set_title("Gerilme / Viskozite Orani R(t)")
    axes[1, 1].set_xlabel("t")
    axes[1, 1].set_ylabel("R(t)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = os.path.join(out_dir, "grafikler_t5.png")
    plt.savefig(png_path, dpi=300)
    print(f"Grafik kaydedildi: {png_path}")
    plt.show()
    return png_path


class SpectralNSLongSolver:
    def __init__(
        self,
        N: int = 64,
        nu: float = 1e-3,
        dt_max: float = 1e-3,
        dt_min: float = 1e-5,
        cfl_target: float = 0.40,
        t_end: float = 5.0,
        F0: float = 12.0,
        Gamma0: float = 1.0,
        R: float = 1.4,
        delta: float = 0.40,
        delta_f: float = 0.50,
        m_twist: int = 1,
        eps_twist: float = 0.6,
        dealias: bool = True,
        out_dir: str = "sonuc_kuvvetli_F12_t5",
    ):
        self.N = N
        self.L = 2.0 * np.pi
        self.dx = self.L / N
        self.nu = nu
        self.dt_max = dt_max
        self.dt_min = dt_min
        self.cfl_target = cfl_target
        self.t_end = t_end
        self.F0 = F0
        self.Gamma0 = Gamma0
        self.R = R
        self.delta = delta
        self.delta_f = delta_f
        self.m_twist = m_twist
        self.eps_twist = eps_twist
        self.dealias = dealias
        self.out_dir = out_dir
        self.last_u_max = 1.0

        lin = np.linspace(-np.pi, np.pi, N, endpoint=False)
        self.X, self.Y, self.Z = np.meshgrid(lin, lin, lin, indexing="ij")

        self.r = np.sqrt(self.X**2 + self.Y**2)
        self.theta = np.arctan2(self.Y, self.X)
        self.er_x = np.cos(self.theta)
        self.er_y = np.sin(self.theta)
        self.etheta_x = -np.sin(self.theta)
        self.etheta_y = np.cos(self.theta)

        k1d = np.fft.fftfreq(N, d=1.0 / N).astype(np.float64)
        self.KX, self.KY, self.KZ = np.meshgrid(k1d, k1d, k1d, indexing="ij")
        self.K2 = self.KX**2 + self.KY**2 + self.KZ**2
        self.K2_safe = np.where(self.K2 == 0.0, 1.0, self.K2)

        k_max = N / 3.0
        self.dealias_mask = (
            (np.abs(self.KX) <= k_max)
            & (np.abs(self.KY) <= k_max)
            & (np.abs(self.KZ) <= k_max)
        )

        self.f_phys = self._build_opposing_phase_force()
        f_raw_hat = self._apply_dealias_hat(self._fft3_vec(self.f_phys))
        self.f_hat = self._leray_project_hat(f_raw_hat)
        self.curl_f_phys = self._ifft3_vec(self._curl_hat(f_raw_hat))

    def _fft3(self, arr: np.ndarray) -> np.ndarray:
        return np.fft.fftn(arr)

    def _ifft3(self, arr_hat: np.ndarray) -> np.ndarray:
        return np.real(np.fft.ifftn(arr_hat))

    def _fft3_vec(self, vec: np.ndarray) -> np.ndarray:
        return np.stack([self._fft3(vec[i]) for i in range(3)], axis=0)

    def _ifft3_vec(self, vec_hat: np.ndarray) -> np.ndarray:
        return np.stack([self._ifft3(vec_hat[i]) for i in range(3)], axis=0)

    def _apply_dealias_hat(self, vec_hat: np.ndarray) -> np.ndarray:
        if not self.dealias:
            return vec_hat
        return vec_hat * self.dealias_mask[None, :, :, :]

    def _leray_project_hat(self, vec_hat: np.ndarray) -> np.ndarray:
        k_dot_v = self.KX * vec_hat[0] + self.KY * vec_hat[1] + self.KZ * vec_hat[2]
        proj_scale = np.where(self.K2 == 0.0, 0.0, k_dot_v / self.K2_safe)
        out = np.empty_like(vec_hat)
        out[0] = vec_hat[0] - self.KX * proj_scale
        out[1] = vec_hat[1] - self.KY * proj_scale
        out[2] = vec_hat[2] - self.KZ * proj_scale
        return out

    def _curl_hat(self, vec_hat: np.ndarray) -> np.ndarray:
        ikx, iky, ikz = 1j * self.KX, 1j * self.KY, 1j * self.KZ
        cx = iky * vec_hat[2] - ikz * vec_hat[1]
        cy = ikz * vec_hat[0] - ikx * vec_hat[2]
        cz = ikx * vec_hat[1] - iky * vec_hat[0]
        return np.stack([cx, cy, cz], axis=0)

    def _grad_hat(self, scalar_hat: np.ndarray) -> np.ndarray:
        return np.stack(
            [1j * self.KX * scalar_hat, 1j * self.KY * scalar_hat, 1j * self.KZ * scalar_hat],
            axis=0,
        )

    def _build_opposing_phase_force(self) -> np.ndarray:
        chi = smooth_step(self.r, 0.25 * self.R, 0.50 * self.R)
        rho_sq = (self.r - self.R) ** 2 + self.Z**2
        env = np.exp(-rho_sq / (self.delta_f**2))
        fz = self.F0 * chi * env * np.sin(self.theta)
        f = np.zeros((3, self.N, self.N, self.N), dtype=np.float64)
        f[2] = fz
        return f

    def initial_velocity_hat(self) -> np.ndarray:
        chi = smooth_step(self.r, 0.25 * self.R, 0.50 * self.R)
        rho_sq = (self.r - self.R) ** 2 + self.Z**2
        amp = self.Gamma0 * chi * np.exp(-rho_sq / (self.delta**2))

        c_m = np.cos(self.m_twist * self.theta)
        s_m = np.sin(self.m_twist * self.theta)

        ax = amp * (self.etheta_x + self.eps_twist * c_m * self.er_x)
        ay = amp * (self.etheta_y + self.eps_twist * c_m * self.er_y)
        az = amp * (self.eps_twist * s_m)

        A0_hat = self._fft3_vec(np.stack([ax, ay, az], axis=0))
        u0_hat = self._curl_hat(A0_hat)
        return self._leray_project_hat(self._apply_dealias_hat(u0_hat))

    def rhs_hat(self, u_hat: np.ndarray, record_umax: bool = False) -> np.ndarray:
        u_hat = self._leray_project_hat(u_hat)
        omega_hat = self._curl_hat(u_hat)

        u = self._ifft3_vec(self._apply_dealias_hat(u_hat))
        if record_umax:
            self.last_u_max = float(np.max(np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)))

        omega = self._ifft3_vec(self._apply_dealias_hat(omega_hat))

        lx = omega[1] * u[2] - omega[2] * u[1]
        ly = omega[2] * u[0] - omega[0] * u[2]
        lz = omega[0] * u[1] - omega[1] * u[0]
        lamb_hat = self._apply_dealias_hat(self._fft3_vec(np.stack([lx, ly, lz], axis=0)))

        conv_proj_hat = self._leray_project_hat(lamb_hat)
        visc_hat = -self.nu * self.K2 * u_hat
        return visc_hat - conv_proj_hat + self.f_hat

    def compute_diagnostics(self, u_hat: np.ndarray) -> dict:
        dV = self.dx**3
        u_hat = self._leray_project_hat(u_hat)
        omega_hat = self._curl_hat(u_hat)

        u = self._ifft3_vec(u_hat)
        omega = self._ifft3_vec(omega_hat)

        u_mag = np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
        u_max = float(np.max(u_mag))
        self.last_u_max = u_max

        E = 0.5 * np.sum(u**2) * dV
        enstrophy = 0.5 * np.sum(omega**2) * dV
        omega_mag = np.sqrt(omega[0] ** 2 + omega[1] ** 2 + omega[2] ** 2)
        omega_max = float(np.max(omega_mag))

        grad_u = np.empty((3, 3, self.N, self.N, self.N), dtype=np.float64)
        for i in range(3):
            d_ui_hat = self._grad_hat(u_hat[i])
            for j in range(3):
                grad_u[i, j] = self._ifft3(d_ui_hat[j])

        S = 0.5 * (grad_u + np.swapaxes(grad_u, 0, 1))

        stretching_density = np.zeros_like(omega_mag)
        for i in range(3):
            acc = np.zeros_like(omega_mag)
            for j in range(3):
                acc += S[i, j] * omega[j]
            stretching_density += omega[i] * acc
        stretching_integral = float(np.sum(stretching_density) * dV)

        forcing_inj = float(np.sum(self.curl_f_phys * omega) * dV)

        grad_omega_sq = np.zeros_like(omega_mag)
        for i in range(3):
            d_wi_hat = self._grad_hat(omega_hat[i])
            for j in range(3):
                grad_omega_sq += self._ifft3(d_wi_hat[j]) ** 2
        visc_denom = float(self.nu * np.sum(grad_omega_sq) * dV)

        R_ratio = stretching_integral / visc_denom if visc_denom > 1e-30 else 0.0

        S_batched = np.moveaxis(S, (0, 1), (-2, -1))
        _, eigvecs = np.linalg.eigh(S_batched)
        e1 = eigvecs[..., 2]

        eps_norm = 1e-15
        xi = np.moveaxis(omega, 0, -1) / np.maximum(omega_mag[..., None], eps_norm)
        cos_phi1 = np.abs(np.sum(xi * e1, axis=-1))
        active_mask = omega_mag > (0.1 * max(omega_max, eps_norm))
        max_cos_phi1 = float(np.max(cos_phi1[active_mask])) if np.any(active_mask) else 0.0

        return {
            "u_max": u_max,
            "E": float(E),
            "enstrophy": float(enstrophy),
            "omega_max": omega_max,
            "stretching_int": stretching_integral,
            "forcing_inj": forcing_inj,
            "visc_diss": visc_denom,
            "R_ratio": float(R_ratio),
            "max_cos_phi1": max_cos_phi1,
        }

    def step_rk4(self, u_hat: np.ndarray, h: float) -> np.ndarray:
        k1 = self.rhs_hat(u_hat)
        k2 = self.rhs_hat(u_hat + 0.5 * h * k1)
        k3 = self.rhs_hat(u_hat + 0.5 * h * k2)
        k4 = self.rhs_hat(u_hat + h * k3, record_umax=True)
        u_next = u_hat + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return self._leray_project_hat(self._apply_dealias_hat(u_next))

    def run(self, log_dt: float = 0.05) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        csv_path = os.path.join(self.out_dir, "diagnostics.csv")

        u_hat = self.initial_velocity_hat()
        start_wall = time.time()

        fieldnames = [
            "step", "t", "dt", "u_max", "E", "enstrophy", "omega_max",
            "stretching_int", "forcing_inj", "visc_diss", "R_ratio", "max_cos_phi1",
        ]

        t = 0.0
        step = 0
        log_idx = 1
        next_log_t = min(log_idx * log_dt, self.t_end)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            # t = 0.0 baslangic kaydi
            diag = self.compute_diagnostics(u_hat)
            writer.writerow({"step": 0, "t": f"{t:.6f}", "dt": f"{self.dt_max:.6e}", **diag})
            f.flush()
            print(
                f"step={step:5d} t={t:.4f} | dt={self.dt_max:.1e} | E={diag['E']:.2f} | "
                f"ens={diag['enstrophy']:.2f} | w_max={diag['omega_max']:.2f} | "
                f"R(t)={diag['R_ratio']:.3f} | F_inj={diag['forcing_inj']:.1f} | wall=0.0s"
            )

            while t < self.t_end - 1e-12:
                dt_cfl = self.cfl_target * self.dx / max(self.last_u_max, 1e-8)
                h = min(self.dt_max, dt_cfl)

                if h < self.dt_min:
                    print(f"[DURDU] CFL limiti cok kuculdu: t={t:.5f}, dt={h:.2e}, u_max={self.last_u_max:.2f}")
                    break

                # Kayit zamanini tam yakalamak icin adimi hizala
                if t + h > next_log_t:
                    h = next_log_t - t

                u_hat = self.step_rk4(u_hat, h)
                t += h
                step += 1

                if t >= next_log_t - 1e-11 or t >= self.t_end - 1e-11:
                    diag = self.compute_diagnostics(u_hat)
                    writer.writerow({"step": step, "t": f"{t:.6f}", "dt": f"{h:.6e}", **diag})
                    f.flush()

                    if not np.isfinite(diag["omega_max"]) or diag["omega_max"] > 1e8:
                        print(f"[DURDU] Patlama / tasma t={t:.6f}, w_max={diag['omega_max']:.3e}")
                        break

                    # Her 0.25 saniyede bir terminale ozet yazdir
                    if log_idx % 5 == 0 or t >= self.t_end - 1e-11:
                        elapsed = time.time() - start_wall
                        print(
                            f"step={step:5d} t={t:.4f} | dt={h:.1e} | E={diag['E']:.2f} | "
                            f"ens={diag['enstrophy']:.2f} | w_max={diag['omega_max']:.2f} | "
                            f"R(t)={diag['R_ratio']:.3f} | F_inj={diag['forcing_inj']:.1f} | "
                            f"wall={elapsed:.1f}s"
                        )

                    log_idx += 1
                    next_log_t = min(round(log_idx * log_dt, 8), self.t_end)

        return csv_path


if __name__ == "__main__":
    solver = SpectralNSLongSolver(
        N=64,
        nu=1e-3,
        dt_max=1e-3,
        cfl_target=0.40,
        t_end=5.0,
        F0=12.0,
        Gamma0=1.0,
        R=1.4,
        delta=0.40,
        delta_f=0.50,
        m_twist=1,
        eps_twist=0.6,
        dealias=True,
        out_dir="sonuc_kuvvetli_F12_t5",
    )
    csv_file = solver.run(log_dt=0.05)
    print(f"CSV kaydedildi: {csv_file}")
    plot_diagnostics(
        csv_file,
        solver.out_dir,
        "Deney 1 (Uzun Sure): Zit Faz Kuvveti Acik (F0 = 12.0, Gamma0 = 1.0, t = 5.0, N = 64)",
    )