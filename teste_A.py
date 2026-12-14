import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2, math
from scipy.linalg import lstsq

# ---------------- Zernike (Noll, ortonormal) ----------------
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

def build_zernike(rho, phi, mask, num_modes):
    valid = mask.flatten()
    basis = np.empty((valid.sum(), num_modes))
    for j in range(1, num_modes+1):
        basis[:, j-1] = zernike_pol(j, rho, phi).flatten()[valid]
    return basis, [f"Z{j}" for j in range(1, num_modes+1)]

# ---------------- Preprocessamento robusto ----------------
def preprocess_beam(path, N=256, pupil_factor=2.5):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None: raise FileNotFoundError(path)
    img = bgr[:, :, 2].astype(float)           # canal vermelho
    img /= img.max()

    # centróide e sigma no full-res
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    tot = img.sum()
    cx0, cy0 = (xx*img).sum()/tot, (yy*img).sum()/tot
    sx2 = ((xx-cx0)**2 * img).sum()/tot
    sy2 = ((yy-cy0)**2 * img).sum()/tot
    sigma0 = np.sqrt((sx2+sy2)/2)

    # recorte quadrado em torno do feixe
    Rc = int(4*sigma0)
    cx0, cy0 = int(cx0), int(cy0)
    crop = img[max(0,cy0-Rc):cy0+Rc, max(0,cx0-Rc):cx0+Rc]
    crop = cv2.resize(crop, (N, N), interpolation=cv2.INTER_CUBIC)
    crop /= crop.max()

    # recentraliza e reestima sigma em N×N
    yy, xx = np.mgrid[:N, :N]
    tot = crop.sum()
    cx, cy = (xx*crop).sum()/tot, (yy*crop).sum()/tot
    sx2 = ((xx-cx)**2 * crop).sum()/tot
    sy2 = ((yy-cy)**2 * crop).sum()/tot
    sigma = np.sqrt((sx2+sy2)/2)

    R_pupil = pupil_factor * sigma
    rho_pix = np.hypot(xx-cx, yy-cy)
    mask = rho_pix <= R_pupil
    return crop, mask, (cx, cy), sigma, R_pupil

# ---------------- Decomposição na intensidade ----------------
def analyze(path, num_modes=15, N=256, pupil_factor=2.5, mode="intensity"):
    img, mask, (cx, cy), sigma, R_pupil = preprocess_beam(path, N, pupil_factor)

    data = np.sqrt(np.clip(img, 0, None)) if mode == "amplitude" else img.copy()

    yy, xx = np.mgrid[:N, :N]
    x_n = (xx - cx) / R_pupil
    y_n = (yy - cy) / R_pupil
    rho = np.hypot(x_n, y_n)
    phi = np.arctan2(y_n, x_n)

    basis, labels = build_zernike(rho, phi, mask, num_modes)
    coeffs, *_ = lstsq(basis, data.flatten()[mask.flatten()])

    energy = coeffs**2
    total_e = energy[1:].sum()                 # exclui piston
    pct = np.zeros_like(coeffs)
    if total_e > 0: pct[1:] = energy[1:] / total_e * 100

    recon = np.zeros_like(data)
    for j in range(1, num_modes+1):
        recon += coeffs[j-1] * zernike_pol(j, rho, phi)
    recon *= mask
    residual = data*mask - recon

    # ---------- Visualização ----------
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    for k, (arr, ttl, cm) in enumerate([
        (data*mask, f"Intensidade (dado) — modo={mode}", "inferno"),
        (recon,     "Reconstrução Zernike",               "inferno"),
        (residual,  "Resíduo",                            "coolwarm")]):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(arr, cmap=cm); ax.set_title(ttl); ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[1, :])
    bars = ax.bar(labels, pct, color='teal', edgecolor='black', alpha=0.75)
    ax.set_title(f"Contribuição por modo (ex-piston total = {total_e:.3e})")
    ax.set_ylabel("% relativa")
    ax.tick_params(axis='x', rotation=90, labelsize=8)
    for b in bars:
        h = b.get_height()
        if h > 0.3:
            ax.text(b.get_x()+b.get_width()/2, h+0.3, f"{h:.1f}%",
                    ha='center', va='bottom', fontsize=7, rotation=90)
    plt.tight_layout(); plt.show()

    print(f"\n=== Zernike ({mode}) ===")
    print(f"centro=({cx:.1f},{cy:.1f})  sigma={sigma:.2f}px  R_pupila={R_pupil:.2f}px")
    print(f"{'Modo':<6}{'Coeff':>14}{'%':>10}")
    for j in np.argsort(pct)[::-1]:
        print(f"{labels[j]:<6}{coeffs[j]:>14.4e}{pct[j]:>10.2f}")

    return dict(coeffs=coeffs, pct=pct, labels=labels,
                img=img, mask=mask, recon=recon, residual=residual,
                cx=cx, cy=cy, sigma=sigma, R_pupil=R_pupil)


if __name__ == "__main__":
    path = r"feixe_isolado.png"
    analyze(path, num_modes=15, mode="intensity")
    analyze(path, num_modes=15, mode="amplitude")