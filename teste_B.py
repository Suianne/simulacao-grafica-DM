import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2, math
from scipy.optimize import curve_fit, minimize

# ============================================================
#  ZERNIKE (Noll ortonormal)
# ============================================================
def noll_to_zernike(j):
    n, j1 = 0, j - 1
    while j1 > n:
        n += 1; j1 -= n
    m = int((-1)**j * ((n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2.0)))
    return n, m

def zernike_radial(n, m_abs, rho):
    R = np.zeros_like(rho, float)
    for k in range((n - m_abs)//2 + 1):
        R += ((-1)**k * math.factorial(n-k)
              / (math.factorial(k)
                 * math.factorial((n+m_abs)//2 - k)
                 * math.factorial((n-m_abs)//2 - k))) * rho**(n-2*k)
    return R

def zernike_pol(j, rho, phi):
    n, m = noll_to_zernike(j)
    R = zernike_radial(n, abs(m), rho)
    if m > 0: return math.sqrt(2*(n+1)) * R * np.cos(m*phi)
    if m < 0: return math.sqrt(2*(n+1)) * R * np.sin(-m*phi)
    return math.sqrt(n+1) * R

# ============================================================
#  A) VERIFICAÇÃO DO FEIXE SIMULADO (ideal)
# ============================================================
def verify_ideal_beam(I_xy):
    """Recebe I_xy (float, sem colormap) e confirma que é Gaussiano ideal."""
    H, W = I_xy.shape
    yy, xx = np.mgrid[:H, :W]
    tot = I_xy.sum()
    cx = (xx*I_xy).sum()/tot; cy = (yy*I_xy).sum()/tot
    sx = np.sqrt(((xx-cx)**2 * I_xy).sum()/tot)
    sy = np.sqrt(((yy-cy)**2 * I_xy).sum()/tot)

    def g(xy, A, x0, y0, sx_, sy_):
        x, y = xy
        return A * np.exp(-((x-x0)**2/(2*sx_**2) + (y-y0)**2/(2*sy_**2)))

    popt, _ = curve_fit(g, (xx.ravel(), yy.ravel()), I_xy.ravel(),
                        p0=[I_xy.max(), cx, cy, sx, sy], maxfev=10000)
    fit = g((xx, yy), *popt)
    r2 = 1 - np.sum((I_xy - fit)**2) / np.sum((I_xy - I_xy.mean())**2)

    print("=== VERIFICAÇÃO DO FEIXE (I_xy do código original) ===")
    print(f"  σx = {popt[3]:.2f} px, σy = {popt[4]:.2f} px, "
          f"σx/σy = {popt[3]/popt[4]:.4f}")
    print(f"  R² do ajuste Gaussiano 2D = {r2:.6f}")
    print(f"  RMS do resíduo = {np.sqrt(np.mean((I_xy - fit)**2)):.5f}")
    if r2 > 0.999 and abs(popt[3]/popt[4] - 1) < 0.01:
        print("  → BEAM IDEAL: nenhuma aberração. Não precisa de correção.")
    return popt, r2, fit

# ============================================================
#  B) DECOMPOSIÇÃO ZERNIKE DA INTENSIDADE
# ============================================================
def decompose_intensity_zernike(I_xy, num_modes=15):
    """Decomposição puramente geométrica: Zernike como base 2D sobre disco."""
    H, W = I_xy.shape
    yy, xx = np.mgrid[:H, :W]
    tot = I_xy.sum()
    cx = (xx*I_xy).sum()/tot; cy = (yy*I_xy).sum()/tot
    sx = np.sqrt(((xx-cx)**2 * I_xy).sum()/tot)
    sy = np.sqrt(((yy-cy)**2 * I_xy).sum()/tot)
    R = 3 * max(sx, sy)

    rho = np.hypot((xx - cx)/R, (yy - cy)/R)
    phi = np.arctan2((yy - cy)/R, (xx - cx)/R)
    mask = rho <= 1

    basis = np.stack([zernike_pol(j, rho, phi).flatten()[mask.flatten()]
                      for j in range(1, num_modes+1)], axis=1)
    y_data = I_xy.flatten()[mask.flatten()]
    coeffs, *_ = np.linalg.lstsq(basis, y_data, rcond=None)

    # Energia relativa
    energy = coeffs**2
    total_e = energy[1:].sum()
    pct = np.zeros_like(coeffs)
    if total_e > 0:
        pct[1:] = energy[1:] / total_e * 100

    # % em modos assimétricos (m ≠ 0) — "sinal de aberração / desalinhamento"
    noll_idx = np.arange(1, num_modes+1)
    ms = np.array([noll_to_zernike(j)[1] for j in noll_idx])
    asym_pct = pct[ms != 0].sum()

    print(f"\n=== ZERNIKE (intensidade) ===")
    print(f"  Energia em modos m=0 (radiais):       {100 - asym_pct:.2f}%")
    print(f"  Energia em modos m≠0 (assimétricos): {asym_pct:.2f}%")
    if asym_pct < 1.0:
        print("  → Feixe circularmente simétrico. Nada a corrigir.")
    else:
        print("  → Assimetria detectada. Candidatos à correção:")
        for j in np.argsort(pct)[::-1][:5]:
            if ms[j] != 0 and pct[j] > 0.5:
                print(f"     Z{j+1} (m={ms[j]:+d}, m≠0): {pct[j]:.2f}%")
    return coeffs, pct, ms

# ============================================================
#  C) SIMULAÇÃO FISICAMENTE CORRETA (demonstração)
# ============================================================
def simulate_aberrated_psf(coeffs_rad, sigma_p=0.30, N=256, N_fft=512):
    """
    Pupila: amplitude Gaussiana (σ_p em unidades de raio da pupila),
    fase = Σ coeffs_j · Z_j. Propaga via FFT → PSF.
    Retorna PSF normalizado e a fase (para visualização).
    """
    x = np.linspace(-1, 1, N)
    xx, yy = np.meshgrid(x, x)
    rho = np.hypot(xx, yy); phi = np.arctan2(yy, xx)
    mask = rho <= 1
    amp = np.exp(-rho**2/(2*sigma_p**2)) * mask
    W = np.zeros_like(rho)
    for j, c in enumerate(coeffs_rad, start=1):
        W += c * zernike_pol(j, rho, phi) * mask
    field = amp * np.exp(1j * W)
    pad = (N_fft - N) // 2
    padded = np.zeros((N_fft, N_fft), complex)
    padded[pad:pad+N, pad:pad+N] = field
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
    psf = np.abs(F)**2
    psf /= psf.sum()
    return psf, W, mask, rho, phi

# ============================================================
#  D) PHASE RETRIEVAL (fit_phase_v2 já corrigido)
# ============================================================
def fit_phase_v2(psf_target, num_modes=15, N_fft=512, fix_tilt=True):
    N = psf_target.shape[0]
    N_fft = max(N_fft, 2*N)

    # centering por centroide
    psf = np.clip(psf_target, 0, None)
    yy, xx = np.mgrid[:N, :N]
    tot = psf.sum()
    cx, cy = (xx*psf).sum()/tot, (yy*psf).sum()/tot
    psf = np.roll(psf, (N//2 - int(round(cy)), N//2 - int(round(cx))), axis=(0, 1))
    psf = np.clip(psf, 0, None); psf /= psf.sum()

    x = np.linspace(-1, 1, N)
    xx, yy = np.meshgrid(x, x)
    rho = np.hypot(xx, yy); phi = np.arctan2(yy, xx)
    mask = rho <= 1
    Z_all = np.stack([zernike_pol(j, rho, phi)*mask
                      for j in range(1, num_modes+1)], 0)

    active = [i for i in range(num_modes) if not (fix_tilt and i in (1, 2))]
    n_act = len(active)

    target = cv2.resize(psf, (N_fft, N_fft), interpolation=cv2.INTER_CUBIC)
    target = np.clip(target, 0, None); target /= target.sum()
    pad = (N_fft - N) // 2

    # estimativa de σ_p a partir da largura do PSF
    yt, xt = np.mgrid[:N_fft, :N_fft]; c = N_fft//2
    sig_psf = np.sqrt(((xt-c)**2*target + (yt-c)**2*target).sum()/2)
    sigma_p0 = float(np.clip(0.637 * (N_fft/N) / max(sig_psf, 1), 0.05, 0.9))
    print(f"  [init] σ_psf_fft = {sig_psf:.2f} px  →  σ_p0 = {sigma_p0:.4f}")

    def forward(params):
        sigma_p = float(np.exp(params[0]))
        cf = np.zeros(num_modes)
        for i, idx in enumerate(active):
            cf[idx] = params[1+i]
        amp = np.exp(-rho**2/(2*sigma_p**2)) * mask
        W = np.tensordot(cf, Z_all, axes=1)
        field = amp * np.exp(1j*W)
        padded = np.zeros((N_fft, N_fft), complex)
        padded[pad:pad+N, pad:pad+N] = field
        F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
        p = np.abs(F)**2
        return p/(p.sum()+1e-30), cf, sigma_p

    def cost(params):
        m, _, _ = forward(params)
        w = 1 + 5*target
        return float(np.sum(w*(m-target)**2))

    x0 = np.concatenate([[np.log(sigma_p0)], np.zeros(n_act)])
    bounds = [(np.log(0.05), np.log(0.9))] + [(-10, 10)]*n_act
    res = minimize(cost, x0, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': 400, 'ftol': 1e-14})

    psf_fit, cf, sigma_p = forward(res.x)
    print(f"  [final] σ_p = {sigma_p:.4f}  custo = {res.fun:.4e}")
    return cf, sigma_p, psf_fit, target

# ============================================================
#  MAIN: demonstração completa
# ============================================================
if __name__ == "__main__":
    # ---------- 1) Reproduz a simulação do usuário (sem colormap!) ----------
    lam = 633e-9; w0 = 0.5e-3
    zR = np.pi * w0**2 / lam
    w_s = w0 * np.sqrt(2)                  # z = zR
    lim = 3 * w_s
    xs = np.linspace(-lim, lim, 500)
    XX, YY = np.meshgrid(xs, xs)
    I_xy = (w0/w_s)**2 * np.exp(-2*(XX**2 + YY**2)/w_s**2)

    # Verifica que é Gaussiano ideal
    verify_ideal_beam(I_xy)

    # Decompõe intensidade em Zernike → confirma só m=0
    coeffs_I, pct_I, ms_I = decompose_intensity_zernike(I_xy, num_modes=15)

    # ---------- 2) Demonstração: feixe COM aberrações ----------
    print("\n" + "="*60)
    print("DEMONSTRAÇÃO: feixe com aberrações conhecidas")
    print("="*60)

    N_MODES = 15
    truth = np.zeros(N_MODES)
    truth[3] = 0.50     # Z4 defocus
    truth[6] = 0.30     # Z7 coma (m=-1)
    truth[7] = 0.30     # Z8 coma (m=+1)
    print(f"Ground truth: Z4=0.50, Z7=0.30, Z8=0.30")

    psf_aberr, W_aberr, mask_aberr, _, _ = simulate_aberrated_psf(
        truth, sigma_p=0.30, N=256, N_fft=512)

    # Roda o retrieval
    print("\n--- Phase retrieval ---")
    rec, sp_fit, psf_fit, target = fit_phase_v2(
        psf_aberr, num_modes=N_MODES, N_fft=512, fix_tilt=True)

    # ---------- 3) Compara ----------
    print("\n=== RECUPERAÇÃO ===")
    print(f"{'Modo':<6}{'Verdadeiro':>14}{'Recuperado':>14}{'Erro':>12}")
    for j in [3, 6, 7]:
        print(f"Z{j+1:<5}{truth[j]:>14.4f}{rec[j]:>14.4f}"
              f"{abs(rec[j]-truth[j]):>12.4f}")

    # ---------- 4) Visualização ----------
    fig = plt.figure(figsize=(16, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(I_xy, cmap='inferno'); ax.set_title("Feixe original (ideal)")
    ax.axis('off')

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(np.log10(psf_aberr + 1e-10), cmap='inferno')
    ax.set_title("PSF simulado com aberrações (log)")
    ax.axis('off')

    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(W_aberr * mask_aberr, cmap='coolwarm')
    ax.set_title("Fase real injetada (rad)"); ax.axis('off')

    ax = fig.add_subplot(gs[1, :])
    labels = [f"Z{j}" for j in range(1, N_MODES+1)]
    x_pos = np.arange(N_MODES); w = 0.35
    ax.bar(x_pos - w/2, truth, w, label='Verdadeiro', color='steelblue')
    ax.bar(x_pos + w/2, rec,   w, label='Recuperado', color='coral')
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("Coeficiente de fase (rad)")
    ax.set_title("Recuperação dos coeficientes de fase (autoteste)")
    ax.legend()
    plt.tight_layout(); plt.show()