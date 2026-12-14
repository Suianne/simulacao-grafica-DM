import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Circle
from PIL import Image
from scipy import ndimage
from skimage import filters, morphology, measure
from math import factorial

# ============================================================================
# 1. PADRÃO ANSI Z80.28-2010 (OSA/ANSI SINGLE-INDEX ZERNIKE)
# ============================================================================
def osa_index(n, m):
    """Índice único OSA/ANSI Z80.28-2010: j = [n(n+2) + m] / 2."""
    return (n * (n + 2) + m) // 2

def ansi_zernike_name(n, m):
    table = {
        (0, 0): "Piston",
        (1, -1): "Vertical Tilt (Y)",
        (1, 1): "Horizontal Tilt (X)",
        (2, -2): "Oblique Astigmatism",
        (2, 0): "Defocus",
        (2, 2): "Vertical Astigmatism",
        (3, -3): "Vertical Trefoil",
        (3, -1): "Vertical Coma",
        (3, 1): "Horizontal Coma",
        (3, 3): "Oblique Trefoil",
        (4, -4): "Oblique Quadrafoil",
        (4, -2): "Oblique Secondary Astigmatism",
        (4, 0): "Primary Spherical Aberration",
        (4, 2): "Vertical Secondary Astigmatism",
        (4, 4): "Vertical Quadrafoil",
        (5, -5): "Oblique Pentafoil",
        (5, -3): "Oblique Secondary Trefoil",
        (5, -1): "Secondary Vertical Coma",
        (5, 1): "Secondary Horizontal Coma",
        (5, 3): "Vertical Secondary Trefoil",
        (5, 5): "Vertical Pentafoil",
        (6, 0): "Secondary Spherical Aberration",
    }
    return table.get((n, m), f"Z(n={n},m={m})")

def zernike_radial_ansi(n, m_abs, rho):
    if (n - m_abs) % 2 != 0 or n < m_abs:
        return np.zeros_like(rho, dtype=float)
    R = np.zeros_like(rho, dtype=float)
    for k in range((n - m_abs) // 2 + 1):
        num = (-1)**k * factorial(n - k)
        den = (factorial(k) *
               factorial((n + m_abs) // 2 - k) *
               factorial((n - m_abs) // 2 - k))
        R += (num / den) * (rho ** (n - 2 * k))
    return R

def zernike_ansi(n, m, rho, theta):
    """Zernike normalizado ANSI Z80.28-2010 (RMS = 1 no disco unitário)."""
    m_abs = abs(m)
    R = zernike_radial_ansi(n, m_abs, rho)
    if m == 0:
        return np.sqrt(n + 1.0) * R
    elif m > 0:
        return np.sqrt(2.0 * (n + 1.0)) * R * np.cos(m * theta)
    else:
        return np.sqrt(2.0 * (n + 1.0)) * R * np.sin(m_abs * theta)

def gerar_modos_ansi(N_max):
    modos = []
    for n in range(N_max + 1):
        for m in range(-n, n + 1, 2):
            j = osa_index(n, m)
            modos.append((j, n, m, ansi_zernike_name(n, m)))
    modos.sort(key=lambda x: x[0])
    return modos

# ============================================================================
# 2. GEOMETRIA DO DM SEGMENTADO DE 40 SETORES
# ============================================================================
class DeformableMirror40:
    def __init__(self):
        self.pupil_diam_mm = 14.0
        self.aperture_diam_mm = 17.0
        self.mirror_diam_mm = 18.0

        self.R_pupil = self.pupil_diam_mm / 2.0       # 7.0 mm
        self.R_aperture = self.aperture_diam_mm / 2.0 # 8.5 mm
        self.R_mirror = self.mirror_diam_mm / 2.0     # 9.0 mm

        self.R_inner_bound = 3.6
        self.R_mid_bound   = 5.9

        self.sectors = self._build_sector_table()

    def _build_sector_table(self):
        sectors = []
        # 1..8 (8 setores de 45°)
        for k in range(8):
            t1 = 90.0 + k * 45.0
            sectors.append({
                "id": 1 + k, "ring": 0,
                "r_in": 0.0, "r_out": self.R_inner_bound,
                "t1": t1 % 360.0, "t2": (t1 + 45.0) % 360.0
            })
        # 9..24 (16 setores de 22.5°)
        for k in range(16):
            t1 = 90.0 + k * 22.5
            sectors.append({
                "id": 9 + k, "ring": 1,
                "r_in": self.R_inner_bound, "r_out": self.R_mid_bound,
                "t1": t1 % 360.0, "t2": (t1 + 22.5) % 360.0
            })
        # 25..40 (16 setores de 22.5° até 18mm)
        for k in range(16):
            t1 = 90.0 + k * 22.5
            sectors.append({
                "id": 25 + k, "ring": 2,
                "r_in": self.R_mid_bound, "r_out": self.R_mirror,
                "t1": t1 % 360.0, "t2": (t1 + 22.5) % 360.0
            })
        return sectors

    def map_points_to_sector(self, x_mm, y_mm):
        r = np.hypot(x_mm, y_mm)
        theta_deg = np.degrees(np.arctan2(y_mm, x_mm)) % 360.0
        phi = (theta_deg - 90.0) % 360.0

        sid = np.zeros_like(r, dtype=int)
        valid = r <= self.R_mirror

        m0 = valid & (r <= self.R_inner_bound)
        sid[m0] = 1 + (np.floor(phi[m0] / 45.0).astype(int) % 8)

        m1 = valid & (r > self.R_inner_bound) & (r <= self.R_mid_bound)
        sid[m1] = 9 + (np.floor(phi[m1] / 22.5).astype(int) % 16)

        m2 = valid & (r > self.R_mid_bound) & (r <= self.R_mirror)
        sid[m2] = 25 + (np.floor(phi[m2] / 22.5).astype(int) % 16)

        return sid

# ============================================================================
# 3. CARREGAMENTO E MÁSCARA
# ============================================================================
def carregar_e_mascarar(caminho_imagem):
    img = np.array(Image.open(caminho_imagem).convert("L"), dtype=float)
    img = (img - img.min()) / (img.max() - img.min() + 1e-12)
    img_smooth = ndimage.gaussian_filter(img, sigma=3)

    thresh = filters.threshold_otsu(img_smooth) * 0.6
    mask = img_smooth > thresh
    mask = morphology.binary_closing(mask, morphology.disk(25))
    mask = ndimage.binary_fill_holes(mask)

    labels = measure.label(mask)
    props = measure.regionprops(labels)
    maior = max(props, key=lambda p: p.area)
    mask = (labels == maior.label)

    cy, cx = maior.centroid
    raio = np.sqrt(maior.area / np.pi)
    return img, img_smooth, mask, cx, cy, raio

# ============================================================================
# 4. ANÁLISE ANSI Z80.28 + CORREÇÃO NO DM DE 40 SETORES
# ============================================================================
def analisar_e_corrigir_dm(caminho_imagem, N_max=6, lam_reg=1e-2, stroke_max=10.0):
    dm = DeformableMirror40()
    img, img_smooth, mask, cx, cy, raio_px = carregar_e_mascarar(caminho_imagem)
    H, W = img.shape

    Y, X = np.indices((H, W))
    x_norm = (X - cx) / raio_px
    y_norm = (Y - cy) / raio_px
    rho = np.hypot(x_norm, y_norm)
    theta = np.arctan2(y_norm, x_norm)

    valid = mask & (rho <= 1.0)
    I_norm = np.where(valid, img_smooth, 0.0)
    I_mean = I_norm[valid].mean()
    I_std = I_norm[valid].std()
    flatness = I_std / (I_mean + 1e-12)

    E_total = np.sum(I_norm[valid])
    E_50 = np.sum(I_norm[valid & (rho <= 0.5)]) / E_total
    E_80 = np.sum(I_norm[valid & (rho <= 0.8)]) / E_total

    cx_int = np.sum(X * I_norm) / np.sum(I_norm)
    cy_int = np.sum(Y * I_norm) / np.sum(I_norm)
    dx_c = (cx_int - cx) / raio_px
    dy_c = (cy_int - cy) / raio_px

    # ------------------------------------------------------------------------
    # 4.1 Projeção da intensidade nos modos ANSI
    # ------------------------------------------------------------------------
    modos = gerar_modos_ansi(N_max)
    M = len(modos)
    c_int = np.zeros(M)
    I_valid = I_norm[valid]

    for idx, (j, n, m, nome) in enumerate(modos):
        Z = zernike_ansi(n, m, rho, theta)
        Z_v = Z[valid]
        c_int[idx] = np.sum(I_valid * Z_v) / (np.sum(Z_v**2) + 1e-12)

    # ------------------------------------------------------------------------
    # 4.2 Alvo de aberração / correção
    # ------------------------------------------------------------------------
    c_aberr = np.zeros(M)
    for idx, (j, n, m, nome) in enumerate(modos):
        if (n, m) == (0, 0):
            c_aberr[idx] = 0.0
        elif j <= 14:
            c_aberr[idx] = c_int[idx]
        else:
            c_aberr[idx] = 0.3 * c_int[idx]

    idx_tilt_y = [i for i, x in enumerate(modos) if (x[1], x[2]) == (1, -1)][0]
    idx_tilt_x = [i for i, x in enumerate(modos) if (x[1], x[2]) == (1, 1)][0]
    idx_piston = [i for i, x in enumerate(modos) if (x[1], x[2]) == (0, 0)][0]

    c_aberr[idx_tilt_x] = -1.5 * dx_c
    c_aberr[idx_tilt_y] = -1.5 * dy_c
    c_aberr[idx_piston] = 0.0

    c_correcao = -c_aberr
    c_correcao[idx_piston] = 0.0

    rms_aberr = np.sqrt(np.sum(c_aberr**2) - c_aberr[idx_piston]**2)
    rms_corr_target = np.sqrt(np.sum(c_correcao**2) - c_correcao[idx_piston]**2)

    # ------------------------------------------------------------------------
    # 4.3 Matriz de influência G_mat: shape (40, M)
    #     G_mat[s, m] = influência do atuador s no modo ANSI m
    #     (média do modo no setor * fração de área do setor dentro da pupila)
    # ------------------------------------------------------------------------
    Ngrid = 300
    gx = np.linspace(-1.05, 1.05, Ngrid)
    gy = np.linspace(-1.05, 1.05, Ngrid)
    GX, GY = np.meshgrid(gx, gy)
    GRHO = np.hypot(GX, GY)
    GTHETA = np.arctan2(GY, GX)

    GX_mm = GX * dm.R_pupil
    GY_mm = GY * dm.R_pupil
    G_sector = dm.map_points_to_sector(GX_mm, GY_mm)
    in_pupil = GRHO <= 1.0
    n_pupil_pts = np.sum(in_pupil)

    # Fração de área de cada setor dentro da pupila de 14 mm
    area_frac = np.zeros(40)
    for sid in range(1, 41):
        area_frac[sid - 1] = np.sum(in_pupil & (G_sector == sid)) / n_pupil_pts

    G_mat = np.zeros((40, M))
    for idx, (j, n, m, nome) in enumerate(modos):
        Zg = zernike_ansi(n, m, GRHO, GTHETA)
        for sid in range(1, 41):
            mask_s = in_pupil & (G_sector == sid)
            if np.any(mask_s):
                # Média do modo no setor multiplicada pela fração de área na pupila
                G_mat[sid - 1, idx] = np.mean(Zg[mask_s]) * area_frac[sid - 1]
            else:
                G_mat[sid - 1, idx] = 0.0

    # ------------------------------------------------------------------------
    # 4.4 Sistema linear corrigido:
    #     Modelo direto: c_gerado = A @ u, onde A = G_mat.T tem shape (M, 40)
    #     Minimizar || A u - c_correcao ||^2 + lambda * u^T D u
    # ------------------------------------------------------------------------
    A = G_mat.T  # shape (M, 40) = (28, 40)

    # Penalidade maior para atuadores com pequena área na pupila (ex.: 25..40)
    area_norm = area_frac / (area_frac.max() + 1e-12)
    penalty = 1.0 / (area_norm + 0.05)
    penalty /= penalty.mean()

    H_sys = A.T @ A + lam_reg * np.diag(penalty)   # shape (40, 40)
    b_sys = A.T @ c_correcao                       # shape (40,)

    u_cmd = np.linalg.solve(H_sys, b_sys)          # shape (40,)
    u_cmd_sat = np.clip(u_cmd, -stroke_max, stroke_max)
    saturados = np.where(np.abs(u_cmd) > stroke_max)[0] + 1

    # ------------------------------------------------------------------------
    # 4.5 Frente de onda gerada e resíduo (usando o mesmo modelo A)
    # ------------------------------------------------------------------------
    c_gerado = A @ u_cmd_sat                       # shape (M,)
    c_residual = c_aberr + c_gerado                # shape (M,)
    rms_residual = np.sqrt(np.maximum(
        0.0, np.sum(c_residual**2) - c_residual[idx_piston]**2
    ))

    # Controlabilidade por modo: norma das linhas de A (ou colunas de G_mat)
    controlabilidade = np.linalg.norm(A, axis=1)   # shape (M,)
    controlabilidade_norm = controlabilidade / (controlabilidade.max() + 1e-12)

    # Mapa espacial da frente gerada pelo DM (pistão por setor)
    W_dm_grid = np.zeros_like(GX)
    for sid in range(1, 41):
        W_dm_grid[G_sector == sid] = u_cmd_sat[sid - 1]
    W_dm_grid[~in_pupil] = 0.0

    # ------------------------------------------------------------------------
    # 4.6 Relatório
    # ------------------------------------------------------------------------
    print("=" * 78)
    print("RELATÓRIO ANSI Z80.28-2010 — ANÁLISE DO FEIXE E CORREÇÃO NO DM 40-SETORES")
    print("=" * 78)
    print(f"Pupila = {dm.pupil_diam_mm:.1f} mm | Abertura = {dm.aperture_diam_mm:.1f} mm | "
          f"Espelho = {dm.mirror_diam_mm:.1f} mm")
    print(f"Raio do feixe na imagem     : {raio_px:.1f} px")
    print(f"Intensidade média / desvio  : {I_mean:.4f} / {I_std:.4f}  (CV={flatness:.4f})")
    print(f"Centroide (dx, dy) / R      : ({dx_c:+.4f}, {dy_c:+.4f})")
    print(f"Energia encircled 0.5R/0.8R : {E_50*100:.1f}% / {E_80*100:.1f}%")
    print("-" * 78)
    print(f"{'j':>3} {'(n,m)':>8} {'Nome ANSI Z80.28':<32} {'c_int':>9} {'c_corr':>9} {'ctrl':>7}")
    print("-" * 78)
    for idx, (j, n, m, nome) in enumerate(modos):
        flag = ""
        if abs(c_correcao[idx]) > 0.05 and controlabilidade_norm[idx] < 0.25:
            flag = " [LIMITADO NO DM]"
        elif abs(c_correcao[idx]) > 0.05:
            flag = " [CORRIGÍVEL]"
        print(f"{j:3d} ({n},{m:+d})  {nome:<32} {c_int[idx]:+9.4f} "
              f"{c_correcao[idx]:+9.4f} {controlabilidade_norm[idx]:7.2f}{flag}")

    print("-" * 78)
    print(f"RMS estimado da aberração (proxy intensidade) : {rms_aberr:.4f} (norm. RMS)")
    print(f"RMS alvo de correção (Δc = -c_aberr)          : {rms_corr_target:.4f}")
    print(f"RMS residual após DM 40-setores               : {rms_residual:.4f}")
    print(f"Redução de RMS estimada                       : "
          f"{(1.0 - rms_residual/(rms_aberr+1e-12))*100:.1f}%")
    if len(saturados) > 0:
        print(f"ATENÇÃO: atuadores em saturação de curso ({stroke_max} un.): {saturados.tolist()}")
    else:
        print("Nenhum atuador saturou no limite de curso configurado.")

    print("\nCOMANDOS DE CORREÇÃO POR SETOR (1..40):")
    for ring_name, rng in [("Anel Interno (1–8)", range(1, 9)),
                           ("Anel Médio   (9–24)", range(9, 25)),
                           ("Anel Externo (25–40)", range(25, 41))]:
        print(f"  {ring_name}:")
        vals = [f"{s:2d}:{u_cmd_sat[s-1]:+6.3f}" for s in rng]
        for i in range(0, len(vals), 8):
            print("    " + "  ".join(vals[i:i+8]))

    # ------------------------------------------------------------------------
    # 4.7 Visualização
    # ------------------------------------------------------------------------
    fig = plt.figure(figsize=(18, 11))

    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(img, cmap="gray")
    ax1.add_patch(Circle((cx, cy), raio_px, color="r", fill=False, lw=1.5))
    ax1.plot(cx_int, cy_int, "c+", ms=12, label="Centroide I")
    ax1.set_title("Feixe no plano focal + Pupila 14 mm")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 3, 2)
    labels_short = [f"j{j}\n({n},{m:+d})" for (j, n, m, _) in modos[1:16]]
    x = np.arange(len(labels_short))
    w = 0.4
    ax2.bar(x - w/2, c_aberr[1:16], width=w, label="Aberração estimada", color="tab:red")
    ax2.bar(x + w/2, c_correcao[1:16], width=w, label="Correção alvo (-c)", color="tab:blue")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_short, fontsize=7)
    ax2.set_ylabel("Coef. RMS normalizado")
    ax2.set_title("Zernike ANSI Z80.28 (ordens até n=4)")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(range(1, 16), controlabilidade_norm[1:16], "o-", color="tab:green")
    ax3.axhline(0.25, color="r", ls="--", label="Limiar de baixa autoridade")
    ax3.set_xticks(range(1, 16))
    ax3.set_xticklabels([f"j{j}" for j in range(1, 16)], fontsize=8)
    ax3.set_ylabel("Controlabilidade normalizada")
    ax3.set_title("Autoridade dos Modos no DM 40-setores")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_aspect("equal")
    ax4.set_xlim(-9.5, 9.5)
    ax4.set_ylim(-9.5, 9.5)
    cmap = plt.cm.coolwarm
    vmax = max(np.max(np.abs(u_cmd_sat)), 0.5)
    for sec in dm.sectors:
        sid = sec["id"]
        t1, t2 = sec["t1"], sec["t2"]
        width = sec["r_out"] - sec["r_in"]
        t2_plot = t2 + 360.0 if t2 < t1 else t2
        val = u_cmd_sat[sid - 1]
        color = cmap(0.5 + 0.5 * val / vmax)
        wedge = Wedge((0, 0), sec["r_out"], t1, t2_plot, width=width,
                      facecolor=color, edgecolor="k", lw=0.6)
        ax4.add_patch(wedge)
        r_mid = 0.5 * (sec["r_in"] + sec["r_out"])
        theta_mid = np.radians(0.5 * (t1 + t2_plot))
        xm = r_mid * np.cos(theta_mid)
        ym = r_mid * np.sin(theta_mid)
        ax4.text(xm, ym, f"{sid}\n{val:+.2f}", ha="center", va="center",
                 fontsize=5.5, color="black", weight="bold")

    ax4.add_patch(Circle((0, 0), dm.R_pupil, color="cyan", fill=False,
                         lw=2.0, ls="-", label="Pupila 14 mm"))
    ax4.add_patch(Circle((0, 0), dm.R_aperture, color="lime", fill=False,
                         lw=1.5, ls="--", label="Abertura 17 mm"))
    ax4.add_patch(Circle((0, 0), dm.R_mirror, color="black", fill=False,
                         lw=1.5, ls=":", label="Espelho 18 mm"))
    ax4.set_title("DM 40 Setores — Comandos de Correção (u)")
    ax4.set_xlabel("X (mm)")
    ax4.set_ylabel("Y (mm)")
    ax4.legend(loc="upper right", fontsize=7)

    ax5 = fig.add_subplot(2, 3, 5)
    W_target_pupil = np.zeros_like(GX)
    for idx, (j, n, m, nome) in enumerate(modos):
        W_target_pupil += c_correcao[idx] * zernike_ansi(n, m, GRHO, GTHETA)
    W_target_pupil[~in_pupil] = np.nan
    im5 = ax5.imshow(W_target_pupil, extent=[-1, 1, -1, 1], origin="lower",
                     cmap="RdBu_r")
    ax5.set_title("Alvo de Correção Zernike ANSI (ρ ≤ 1)")
    ax5.set_xlabel("x / R_pupila")
    ax5.set_ylabel("y / R_pupila")
    plt.colorbar(im5, ax=ax5, fraction=0.046)

    ax6 = fig.add_subplot(2, 3, 6)
    W_dm_plot = W_dm_grid.copy()
    W_dm_plot[~in_pupil] = np.nan
    im6 = ax6.imshow(W_dm_plot, extent=[-1, 1, -1, 1], origin="lower",
                     cmap="RdBu_r")
    ax6.set_title("Correção Quantizada nos 40 Setores (dentro da pupila)")
    ax6.set_xlabel("x / R_pupila")
    ax6.set_ylabel("y / R_pupila")
    plt.colorbar(im6, ax=ax6, fraction=0.046)

    plt.tight_layout()
    plt.show()

    return {
        "modos": modos,
        "c_int": c_int,
        "c_aberr": c_aberr,
        "c_correcao": c_correcao,
        "u_cmd": u_cmd_sat,
        "rms_aberr": rms_aberr,
        "rms_residual": rms_residual,
        "controlabilidade": controlabilidade_norm,
        "area_frac": area_frac,
    }

if __name__ == "__main__":
    caminho = "testeZ5__1DM_plano_focal.png"
    resultado = analisar_e_corrigir_dm(
        caminho_imagem=caminho,
        N_max=6,
        lam_reg=1e-2,
        stroke_max=10.0
    )