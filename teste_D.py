"""
Analise de candidatos Zernike Z4-Z15 a partir de imagem de intensidade.

IMPORTANTE:
- A imagem de intensidade nao determina unicamente a fase optica.
- Os coeficientes calculados abaixo descrevem o RESIDUO DE INTENSIDADE,
  nao coeficientes de fase nem comandos calibrados do espelho.
- A controlabilidade avalia apenas a capacidade geometrica dos 40 setores
  de aproximar o formato espacial de cada modo Zernike por pistons setoriais.
- Para transformar isso em comandos fisicos de correcao do feixe, e necessario
  calibrar experimentalmente a resposta intensidade <- atuadores do DM.

Dependencias:
    pip install numpy scipy matplotlib pillow scikit-image

Edite IMAGE_PATH e, opcionalmente, REFERENCE_IMAGE_PATH antes de executar.
"""

from math import factorial
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from scipy.optimize import curve_fit
from skimage import filters, morphology, measure


# ---------------------------------------------------------------------
# CONFIGURACAO
# ---------------------------------------------------------------------
IMAGE_PATH = "testeZ4__1DM_plano_focal.png" 

# Se houver uma imagem do perfil ideal/desejado, informe o caminho.
# Se for None, o programa ajusta uma gaussiana eliptica a imagem medida.
REFERENCE_IMAGE_PATH = "referencia.png"

PUPIL_DIAMETER_MM = 14.0
MIRROR_DIAMETER_MM = 18.0
INNER_RING_RADIUS_MM = 3.6
MIDDLE_RING_RADIUS_MM = 5.9

# Geometria: 8 setores internos + 16 medios + 16 externos.
N_SECTORS = 40

# Z4 a Z15 na convencao Noll:
# Z1 piston, Z2/Z3 tilt; portanto indices Noll 4..15.
ZERNIKE_INDICES = list(range(4, 16))

# Limiares de classificacao (ajustaveis; nao sao limites fisicos universais).
MIN_INTENSITY_CONTRIBUTION_PERCENT = 1.0
MIN_GEOMETRIC_FIT_R2 = 0.50


# ---------------------------------------------------------------------
# ZERNIKE: convencao NOLL, normalizacao RMS no disco unitario
# ---------------------------------------------------------------------
def noll_to_nm(j):
    """Converte indice Noll j (iniciando em 1) para (n,m)."""
    if j < 1:
        raise ValueError("O indice Noll deve ser >= 1.")
    n = 0
    j1 = j - 1
    while j1 > n:
        n += 1
        j1 -= n
    m = int((-1) ** j * ((n % 2) +
             2 * int((j1 + ((n + 1) % 2)) / 2.0)))
    return n, m


def zernike_radial(n, m_abs, rho):
    if n < m_abs or (n - m_abs) % 2:
        return np.zeros_like(rho, dtype=float)
    result = np.zeros_like(rho, dtype=float)
    for k in range((n - m_abs) // 2 + 1):
        result += (
            (-1) ** k * factorial(n - k)
            / (factorial(k)
               * factorial((n + m_abs) // 2 - k)
               * factorial((n - m_abs) // 2 - k))
        ) * rho ** (n - 2 * k)
    return result


def zernike_noll(j, rho, theta):
    n, m = noll_to_nm(j)
    radial = zernike_radial(n, abs(m), rho)
    if m > 0:
        return np.sqrt(2 * (n + 1)) * radial * np.cos(m * theta)
    if m < 0:
        return np.sqrt(2 * (n + 1)) * radial * np.sin(abs(m) * theta)
    return np.sqrt(n + 1) * radial


ZERNIKE_NAMES = {
    4: "Defocus",
    5: "Astigmatismo obliquo",
    6: "Astigmatismo vertical/horizontal",
    7: "Coma vertical",
    8: "Coma horizontal",
    9: "Trefoil obliquo",
    10: "Trefoil vertical",
    11: "Aberracao esferica primaria",
    12: "Astigmatismo secundario",
    13: "Astigmatismo secundario",
    14: "Quadrafoil",
    15: "Quadrafoil",
}


# ---------------------------------------------------------------------
# LEITURA E PRE-PROCESSAMENTO DA IMAGEM
# ---------------------------------------------------------------------
def load_grayscale(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Imagem nao encontrada: {path.resolve()}\n"
            "Edite IMAGE_PATH no inicio do arquivo."
        )
    image = np.asarray(Image.open(path).convert("F"), dtype=float)
    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    image -= np.min(image)
    if np.max(image) <= 0:
        raise ValueError("A imagem nao possui intensidade positiva.")
    return image / np.max(image)


def estimate_beam_geometry(image):
    """Estima centro e raio a partir da regiao iluminada dominante."""
    smooth = ndimage.gaussian_filter(image, sigma=2.0)
    positive = smooth[smooth > 0]
    threshold = filters.threshold_otsu(positive) * 0.35
    mask = smooth > threshold
    mask = morphology.binary_closing(mask, morphology.disk(5))
    mask = ndimage.binary_fill_holes(mask)

    labels = measure.label(mask)
    props = measure.regionprops(labels)
    if not props:
        raise ValueError("Nao foi possivel segmentar a regiao do feixe.")

    largest = max(props, key=lambda p: p.area)
    yy, xx = np.indices(image.shape)
    cy, cx = largest.centroid

    # Raio equivalente da regiao iluminada. O usuario deve verificar
    # visualmente se esta segmentacao corresponde a pupila de 14 mm.
    radius = np.sqrt(largest.area / np.pi)
    if radius < 3:
        raise ValueError("Raio detectado muito pequeno; verifique a imagem.")

    return smooth, (cx, cy), radius, (labels == largest.label)


def fit_elliptical_gaussian(image, mask, center):
    """Gera referencia gaussiana suave ajustada a amplitude e larguras."""
    yy, xx = np.indices(image.shape)
    cx, cy = center
    values = image[mask]
    if values.size > 30000:
        # Amostragem deterministica para manter o ajuste rapido.
        indices = np.flatnonzero(mask)
        indices = indices[::max(1, len(indices) // 30000)]
        yfit, xfit = np.unravel_index(indices, image.shape)
        zfit = image[yfit, xfit]
    else:
        yfit, xfit = np.where(mask)
        zfit = image[mask]

    def model(coords, amp, x0, y0, sx, sy, offset):
        x, y = coords
        return offset + amp * np.exp(
            -0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2)
        )

    p0 = [float(np.max(values)), cx, cy,
          max(2.0, len(image) / 8), max(2.0, len(image) / 8), 0.0]
    lower = [0, 0, 0, 1, 1, -0.2]
    upper = [2, image.shape[1], image.shape[0],
             image.shape[1], image.shape[0], 0.5]
    params, _ = curve_fit(
        model, (xfit, yfit), zfit, p0=p0,
        bounds=(lower, upper), maxfev=20000
    )
    return model((xx, yy), *params)


def make_reference(image, mask, center, reference_path=None):
    if reference_path:
        ref = load_grayscale(reference_path)
        if ref.shape != image.shape:
            raise ValueError(
                "A imagem de referencia deve ter as mesmas dimensoes "
                "da imagem medida."
            )
        return ref, "Imagem de referencia fornecida"
    return fit_elliptical_gaussian(image, mask, center), \
        "Gaussiana eliptica ajustada (referencia estimada)"


# ---------------------------------------------------------------------
# GEOMETRIA DOS 40 SETORES
# ---------------------------------------------------------------------
class DM40:
    def __init__(self):
        self.r_pupil = PUPIL_DIAMETER_MM / 2
        self.r_mirror = MIRROR_DIAMETER_MM / 2
        self.r1 = INNER_RING_RADIUS_MM
        self.r2 = MIDDLE_RING_RADIUS_MM

    def sector_map(self, x_mm, y_mm):
        r = np.hypot(x_mm, y_mm)
        angle = np.degrees(np.arctan2(y_mm, x_mm))
        phi = (angle - 90.0) % 360.0
        sid = np.zeros(r.shape, dtype=int)

        inner = r <= self.r1
        middle = (r > self.r1) & (r <= self.r2)
        outer = (r > self.r2) & (r <= self.r_mirror)

        sid[inner] = 1 + (np.floor(phi[inner] / 45.0).astype(int) % 8)
        sid[middle] = 9 + (np.floor(phi[middle] / 22.5).astype(int) % 16)
        sid[outer] = 25 + (np.floor(phi[outer] / 22.5).astype(int) % 16)
        return sid


def geometric_mode_authority(dm, mode_grid, rho_grid, theta_grid):
    """
    Ajusta um valor constante por setor para aproximar o formato do modo.
    R2 mede a fidelidade geometrica da aproximacao setorial.
    Nao e uma calibracao optica nem uma previsao de correcao da intensidade.
    """
    size = 301
    axis = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(axis, axis)
    rr = np.hypot(xx, yy)
    pupil = rr <= 1.0
    x_mm = xx * dm.r_pupil
    y_mm = yy * dm.r_pupil
    sectors = dm.sector_map(x_mm, y_mm)

    # Recalcula o modo na malha fisica do espelho.
    th = np.arctan2(yy, xx)
    target = mode_grid(rr, th)
    target = target[pupil]

    sector_values = sectors[pupil]
    design = np.zeros((target.size, N_SECTORS), dtype=float)
    for s in range(1, N_SECTORS + 1):
        design[:, s - 1] = (sector_values == s).astype(float)

    commands, *_ = np.linalg.lstsq(design, target, rcond=None)
    reconstructed = design @ commands
    residual = target - reconstructed
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-15)
    nrmse = np.sqrt(np.mean(residual ** 2)) / (
        np.sqrt(np.mean(target ** 2)) + 1e-15
    )
    return float(np.clip(r2, 0, 1)), float(nrmse), commands


# ---------------------------------------------------------------------
# ANALISE PRINCIPAL
# ---------------------------------------------------------------------
def analyze_intensity(image_path, reference_path=None):
    image = load_grayscale(image_path)
    smooth, (cx, cy), detected_radius, segmented = estimate_beam_geometry(image)

    # A pupila circular e centrada e mapeada para raio fisico de 7 mm.
    # A segmentacao limita a analise a regiao iluminada detectada.
    yy, xx = np.indices(image.shape)
    x_norm = (xx - cx) / detected_radius
    y_norm = (yy - cy) / detected_radius
    rho = np.hypot(x_norm, y_norm)
    theta = np.arctan2(y_norm, x_norm)
    pupil_mask = (rho <= 1.0) & segmented

    reference, reference_label = make_reference(
        smooth, pupil_mask, (cx, cy), reference_path
    )

    # Normalizacao independente dentro da regiao analisada.
    measured = smooth.copy()
    measured /= measured[pupil_mask].max() + 1e-15
    reference = reference.copy()
    reference /= reference[pupil_mask].max() + 1e-15

    # Residuo de intensidade. Nao e fase.
    residual_intensity = measured - reference

    modes = []
    columns = []
    for j in ZERNIKE_INDICES:
        Z = zernike_noll(j, rho, theta)
        columns.append(Z[pupil_mask])
        n, m = noll_to_nm(j)
        modes.append((j, n, m, ZERNIKE_NAMES.get(j, "Modo Zernike")))

    basis = np.column_stack(columns)
    data = residual_intensity[pupil_mask]
    coeffs, *_ = np.linalg.lstsq(basis, data, rcond=None)
    fitted = basis @ coeffs
    residual_after_fit = data - fitted

    # Percentual relativo de contribuicao: energia dos coeficientes.
    energies = coeffs ** 2
    percentages = 100 * energies / (energies.sum() + 1e-15)

    # Reconstrucao do residuo em imagem.
    residual_fit_image = np.full(image.shape, np.nan)
    residual_fit_image[pupil_mask] = fitted
    remaining_image = np.full(image.shape, np.nan)
    remaining_image[pupil_mask] = residual_after_fit

    # Autoridade geometrica do DM por modo.
    dm = DM40()
    authorities = []
    sector_patterns = {}
    for j, n, m, name in modes:
        r2, nrmse, commands = geometric_mode_authority(
            dm, lambda r, t, j=j: zernike_noll(j, r, t), rho, theta
        )
        authorities.append((r2, nrmse))
        sector_patterns[j] = commands

    # Classificacao: intensidade significativa + autoridade geometrica.
    report = []
    for i, (j, n, m, name) in enumerate(modes):
        r2, nrmse = authorities[i]
        contribution = percentages[i]
        if contribution < MIN_INTENSITY_CONTRIBUTION_PERCENT:
            status = "Nao prioritario: baixa contribuicao no residuo"
        elif r2 >= MIN_GEOMETRIC_FIT_R2:
            status = "Candidato: intensidade relevante e boa aproximacao geometrica"
        else:
            status = "Limitado: intensidade relevante, mas aproximacao setorial fraca"
        report.append({
            "j": j, "n": n, "m": m, "name": name,
            "coefficient": coeffs[i], "contribution": contribution,
            "geometric_r2": r2, "geometric_nrmse": nrmse,
            "status": status
        })

    print("\n" + "=" * 105)
    print("ANALISE DE INTENSIDADE — CANDIDATOS ZERNIKE Z4 A Z15")
    print("=" * 105)
    print(f"Imagem: {Path(image_path).resolve()}")
    print(f"Centro detectado (px): x={cx:.2f}, y={cy:.2f}")
    print(f"Raio equivalente detectado: {detected_radius:.2f} px")
    print(f"Pupila modelada: {PUPIL_DIAMETER_MM:.1f} mm de diametro")
    print(f"Referencia: {reference_label}")
    print("Coeficiente = ajuste do residuo de INTENSIDADE, nao fase.")
    print("-" * 105)
    print(f"{'Modo':<5} {'(n,m)':<9} {'Contrib.%':>11} {'Coef. I':>13} "
          f"{'R2 DM':>10} {'NRMSE':>10}  Classificacao")
    print("-" * 105)
    for item in sorted(report, key=lambda x: x["contribution"], reverse=True):
        print(f"Z{item['j']:<4} ({item['n']},{item['m']:+d})"
              f"{item['contribution']:>11.2f}"
              f"{item['coefficient']:>13.5e}"
              f"{item['geometric_r2']:>10.3f}"
              f"{item['geometric_nrmse']:>10.3f}  {item['status']}")
    print("-" * 105)
    print("R2 DM: fidelidade do formato Zernike aproximado por 40 pistons setoriais.")
    print("Este R2 nao mede a resposta optica do feixe aos atuadores.")
    print("Nao aplique os coeficientes acima diretamente como comandos do DM.")

    # Visualizacao
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    plots = [
        (measured, "Intensidade medida", "inferno"),
        (reference, "Referencia: " + reference_label, "inferno"),
        (residual_intensity, "Residuo de intensidade", "coolwarm"),
        (residual_fit_image, "Ajuste Z4-Z15 do residuo", "coolwarm"),
        (remaining_image, "Residuo nao explicado por Z4-Z15", "coolwarm"),
    ]
    for ax, (arr, title, cmap) in zip(axes.flat[:5], plots):
        im = ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes.flat[5]
    ordered = sorted(report, key=lambda x: x["contribution"], reverse=True)
    labels = [f"Z{x['j']}" for x in ordered]
    vals = [x["contribution"] for x in ordered]
    bars = ax.bar(labels, vals)
    ax.set_title("Contribuicao relativa no residuo de intensidade")
    ax.set_ylabel("Energia relativa (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    for bar, item in zip(bars, ordered):
        bar.set_alpha(0.85 if item["geometric_r2"] >= MIN_GEOMETRIC_FIT_R2 else 0.4)

    fig.suptitle("Diagnostico de intensidade e capacidade geometrica do DM", fontsize=13)
    plt.tight_layout()
    plt.show()

    return {
        "report": report,
        "coefficients_intensity": coeffs,
        "percentages": percentages,
        "measured": measured,
        "reference": reference,
        "intensity_residual": residual_intensity,
        "fitted_residual": residual_fit_image,
        "remaining_residual": remaining_image,
        "pupil_mask": pupil_mask,
        "sector_patterns": sector_patterns,
        "center_px": (cx, cy),
        "detected_radius_px": detected_radius,
    }


if __name__ == "__main__":
    results = analyze_intensity(IMAGE_PATH, REFERENCE_IMAGE_PATH)
