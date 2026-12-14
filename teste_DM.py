#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Análise experimental de feixes em plano da pupila e plano focal.

Independente de simuladores e de arquivos do modelo do DM.

NÍVEIS:
1) Pupila: geometria, intensidade/amplitude e decomposição descritiva Zernike.
   Uma imagem de intensidade na pupila NÃO mede a fase da frente de onda.
2) Plano focal: centro, larguras/FWHM, elipticidade, energia encircled e,
   opcionalmente, decomposição Zernike DESCRITIVA do resíduo de intensidade.
   Os coeficientes do plano focal não são coeficientes de fase.
3) Correção experimental: somente se forem fornecidos um mapa de fase medido
   (interferômetro/sensor de frente de onda) e uma matriz de influência medida
   experimentalmente para os atuadores. Nunca infere comandos a partir de uma
   imagem focal de intensidade isolada.

Dependências: pip install numpy scipy matplotlib pillow
Edite CONFIGURAÇÃO abaixo. As imagens devem ser dados de intensidade lineares,
preferencialmente TIFF/PNG monocromático ou FITS convertido sem aplicar colormap.
"""
from pathlib import Path
from math import factorial
import warnings
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from scipy.optimize import lsq_linear

# ============================== CONFIGURAÇÃO ==============================
PUPIL_IMAGE_PATH = None      # imagem no plano conjugado à pupila; None se indisponível
FOCAL_IMAGE_PATH = "testeZ5__1DM_plano_focal.png" # imagem no plano focal; None se indisponível
PUPIL_REFERENCE_PATH = None           # referência de intensidade/amplitude da pupila (opcional)
FOCAL_REFERENCE_PATH = "referencia.png"          # referência focal (opcional)

# Geometria/escala. Se PIXEL_SCALE_UM não for conhecido, o programa usa o
# diâmetro físico e o diâmetro detectado para estimar uma escala aproximada.
PUPIL_DIAMETER_MM = 14.0
PUPIL_PIXEL_SCALE_UM = None           # µm/pixel; recomendado informar calibração real
FOCAL_PIXEL_SCALE_UM = None           # µm/pixel no detector focal (opcional)

# Se a imagem tiver fundo significativo, estima-se pelo percentil das bordas.
BACKGROUND_PERCENTILE = 20.0
THRESHOLD_FRACTION_OF_PEAK = 0.08
ZERNIKE_INDICES = list(range(4, 16))

# Correção experimental (opcional):
PHASE_MAP_PATH = None                 # .npy ou imagem numérica de fase; unidade rad
DM_INFLUENCE_MATRIX_PATH = None       # .csv: (pixels válidos x atuadores), unidade rad/V
DM_VOLTAGE_MIN = 0.0
DM_VOLTAGE_MAX = 300.0
DM_VOLTAGES_CURRENT_PATH = None       # .csv com vetor de tensões atuais; opcional
REGULARIZATION = 1e-6

OUTPUT_DIR = "resultado_analise_experimental"
SHOW_PLOTS = True
# ===========================================================================


def load_image(path):
    """Lê intensidade sem aplicar normalização gama ou colormap."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {path.resolve()}")
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        # Conversão luminância para imagens RGB; não desfaz um falso-colormap.
        arr = arr[..., :3].astype(float) @ np.array([0.2126, 0.7152, 0.0722])
        warnings.warn("Imagem RGB convertida para luminância. Se veio de um colormap, "
                      "isso NÃO recupera a intensidade física original.")
    else:
        arr = arr.astype(float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    h, w = arr.shape
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    bg = float(np.percentile(border, BACKGROUND_PERCENTILE))
    arr = np.clip(arr - bg, 0, None)
    if not np.isfinite(arr).any() or arr.max() <= 0:
        raise ValueError(f"A imagem {path} não contém sinal positivo após subtração do fundo.")
    return arr / arr.max()


def beam_geometry(image):
    """Centroide ponderado e máscara de feixe; raio equivalente e elipse."""
    smooth = ndimage.gaussian_filter(image, 1.2)
    peak = float(smooth.max())
    mask = smooth >= THRESHOLD_FRACTION_OF_PEAK * peak
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    labels, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("Não foi possível detectar o feixe.")
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    mask = labels == int(np.argmax(sizes))
    yy, xx = np.indices(image.shape)
    weights = np.where(mask, smooth, 0.0)
    total = weights.sum()
    cx = float((xx * weights).sum() / total)
    cy = float((yy * weights).sum() / total)
    dx, dy = xx - cx, yy - cy
    cov = np.array([[(weights * dx * dx).sum(), (weights * dx * dy).sum()],
                    [(weights * dx * dy).sum(), (weights * dy * dy).sum()]]) / total
    eig = np.maximum(np.linalg.eigvalsh(cov), 0)
    # FWHM equivalente de uma gaussiana nos eixos principais.
    widths = 2.0 * np.sqrt(2.0 * np.log(2.0)) * np.sqrt(eig)
    area_radius = float(np.sqrt(mask.sum() / np.pi))
    return (cx, cy), mask, area_radius, widths, cov


def noll_to_nm(j):
    n = 0; j1 = j - 1
    while j1 > n:
        n += 1; j1 -= n
    m = int((-1) ** j * ((n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2.0)))
    return n, m


def zernike_radial(n, ma, rho):
    out = np.zeros_like(rho, dtype=float)
    if n < ma or (n - ma) % 2:
        return out
    for k in range((n - ma) // 2 + 1):
        out += ((-1)**k * factorial(n-k) /
                (factorial(k)*factorial((n+ma)//2-k)*factorial((n-ma)//2-k))) * rho**(n-2*k)
    return out


def zernike(j, rho, theta):
    n, m = noll_to_nm(j); r = zernike_radial(n, abs(m), rho)
    if m > 0: return np.sqrt(2*(n+1))*r*np.cos(m*theta)
    if m < 0: return np.sqrt(2*(n+1))*r*np.sin(abs(m)*theta)
    return np.sqrt(n+1)*r


NAMES = {4:"Desfoque", 5:"Astigmatismo oblíquo", 6:"Astigmatismo", 7:"Coma", 8:"Coma",
         9:"Trefoil", 10:"Trefoil", 11:"Aberração esférica", 12:"Astigmatismo secundário",
         13:"Astigmatismo secundário", 14:"Quadrafoil", 15:"Quadrafoil"}


def zernike_descriptive_fit(image, mask, center, radius, label):
    """Ajusta Z4-Z15 a um mapa escalar. Não interpreta intensidade como fase."""
    yy, xx = np.indices(image.shape)
    rho = np.hypot((xx-center[0])/radius, (yy-center[1])/radius)
    theta = np.arctan2(yy-center[1], xx-center[0])
    valid = mask & (rho <= 1)
    cols = [zernike(j, rho[valid], theta[valid]) for j in ZERNIKE_INDICES]
    A = np.column_stack(cols)
    vals = image[valid]
    coeff, *_ = np.linalg.lstsq(A, vals, rcond=None)
    fit = A @ coeff
    residual = vals - fit
    energy = coeff**2
    pct = 100*energy/(energy.sum()+1e-30)
    table = []
    for i,j in enumerate(ZERNIKE_INDICES):
        n,m = noll_to_nm(j)
        table.append({"j":j,"n":n,"m":m,"nome":NAMES.get(j,"Zernike"),
                      "coeficiente":float(coeff[i]),"contribuicao_pct":float(pct[i])})
    fitted_img = np.full(image.shape, np.nan); fitted_img[valid] = fit
    residual_img = np.full(image.shape, np.nan); residual_img[valid] = residual
    print(f"\nDecomposição Zernike DESCRITIVA — {label}")
    print("Coeficientes representam o mapa escalar analisado, não a fase óptica.")
    print(f"{'Modo':<5} {'(n,m)':<9} {'Coef.':>14} {'Energia rel.':>14}")
    for row in sorted(table, key=lambda x:x['contribuicao_pct'], reverse=True):
        print(f"Z{row['j']:<4} ({row['n']},{row['m']:+d}) {row['coeficiente']:>14.5e} {row['contribuicao_pct']:>12.2f}%")
    return table, fitted_img, residual_img


def compare_reference(image, ref_path, mask):
    if ref_path is None:
        return None, None
    ref = load_image(ref_path)
    if ref.shape != image.shape:
        raise ValueError(f"Referência {ref_path} tem dimensão diferente da imagem medida.")
    # Normaliza apenas dentro da região comum para comparar formato, não potência absoluta.
    a = image / (image[mask].max()+1e-30)
    b = ref / (ref[mask].max()+1e-30)
    return a-b, ref


def analyze_pupil(path, reference_path, outdir):
    image = load_image(path); center, mask, radius, widths, cov = beam_geometry(image)
    if PUPIL_PIXEL_SCALE_UM is not None:
        scale = float(PUPIL_PIXEL_SCALE_UM)
        diameter_mm = 2*radius*scale/1000
    else:
        scale = (PUPIL_DIAMETER_MM*1000)/(2*radius)
        diameter_mm = PUPIL_DIAMETER_MM
        warnings.warn("Escala da pupila estimada supondo que o diâmetro detectado corresponde "
                      f"a {PUPIL_DIAMETER_MM:g} mm. Informe PUPIL_PIXEL_SCALE_UM para calibração real.")
    # Intensidade normalizada e amplitude sqrt(I); ambas são medidas de amplitude,
    # não fase. O ajuste Zernike abaixo descreve apenas a distribuição escalar.
    intensity = image / (image[mask].max()+1e-30)
    amplitude = np.sqrt(intensity)
    table, fit, rem = zernike_descriptive_fit(intensity, mask, center, radius,
                                               "intensidade na pupila")
    diff, ref = compare_reference(image, reference_path, mask)
    print("\n[1] PLANO DA PUPILA")
    print(f"Centro ponderado: ({center[0]:.2f}, {center[1]:.2f}) px")
    print(f"Diâmetro equivalente detectado: {2*radius:.2f} px; escala: {scale:.4f} µm/px")
    print(f"Diâmetro físico usado: {diameter_mm:.3f} mm")
    print(f"FWHM nos eixos principais: {widths[0]:.2f} x {widths[1]:.2f} px")
    print("A imagem da pupila mede distribuição de intensidade/amplitude. Para fase, forneça PHASE_MAP_PATH.")
    fig, ax = plt.subplots(1,4 if diff is not None else 3, figsize=(16,4))
    panels=[(intensity,"Intensidade na pupila"),(amplitude,"Amplitude estimada √I"),(rem,"Resíduo após Z4–Z15")]
    if diff is not None: panels.append((diff,"Diferença para referência"))
    for a,(arr,title) in zip(ax,panels):
        im=a.imshow(arr,cmap="coolwarm" if "Resíduo" in title or "Diferença" in title else "inferno"); a.set_title(title); a.axis("off"); fig.colorbar(im,ax=a,fraction=.046)
    fig.tight_layout(); fig.savefig(outdir/"analise_pupila.png",dpi=160)
    if SHOW_PLOTS: plt.show()
    else: plt.close(fig)
    return {"center":center,"mask":mask,"radius_px":radius,"scale_um_px":scale,"zernike_intensity":table}


def gaussian_reference_from_geometry(image, center, cov):
    yy, xx = np.indices(image.shape)
    coords = np.stack([xx-center[0], yy-center[1]], axis=-1)
    inv = np.linalg.pinv(cov + np.eye(2)*1e-9)
    q = np.einsum("...i,ij,...j->...", coords, inv, coords)
    ref = np.exp(-0.5*q)
    return ref / (ref.max()+1e-30)


def analyze_focal(path, reference_path, outdir):
    image=load_image(path); center,mask,radius,widths,cov=beam_geometry(image)
    yy,xx=np.indices(image.shape); rr=np.hypot(xx-center[0],yy-center[1])
    signal=np.where(mask,image,0.0); total=signal.sum()+1e-30
    enc=[]
    for frac in (0.5,0.8,0.9):
        # raio que contém a fração indicada da energia total
        bins=np.argsort(rr[mask].ravel()); rad=rr[mask].ravel()[bins]; vals=image[mask].ravel()[bins]
        k=min(np.searchsorted(np.cumsum(vals),frac*vals.sum()),len(rad)-1)
        enc.append((frac,float(rad[k])))
    scale=FOCAL_PIXEL_SCALE_UM
    diff,ref=compare_reference(image,reference_path,mask)
    if ref is None:
        ref = gaussian_reference_from_geometry(image, center, cov)
        ref_label = "gaussiana elíptica estimada"
    else:
        ref_label = "referência experimental fornecida"
    measured = image / (image[mask].max()+1e-30)
    ref = ref / (ref[mask].max()+1e-30)
    focal_residual = measured - ref
    table,fit,rem=zernike_descriptive_fit(focal_residual, mask, center, radius,
                                           "resíduo de intensidade no plano focal")
    print("\n[2] PLANO FOCAL")
    print(f"Centro ponderado: ({center[0]:.2f}, {center[1]:.2f}) px")
    print(f"FWHM nos eixos principais: {widths[0]:.2f} x {widths[1]:.2f} px")
    print(f"Razão de elipticidade (maior/menor): {widths[1]/(widths[0]+1e-30):.4f}")
    if scale is not None: print(f"FWHM físico aproximado: {widths[0]*scale:.2f} x {widths[1]*scale:.2f} µm")
    for f,r in enc: print(f"Raio contendo {100*f:.0f}% da energia detectada: {r:.2f} px")
    print("A expansão Zernike aqui é apenas uma descrição matemática da INTENSIDADE focal; não identifica unicamente aberrações de fase.")
    panels=[(measured,"Intensidade focal"),(ref,"Referência: "+ref_label),
            (focal_residual,"Resíduo focal"),(fit,"Ajuste Z4–Z15 do resíduo"),(rem,"Resíduo não explicado")]
    fig,ax=plt.subplots(1,len(panels),figsize=(4*len(panels),4))
    if len(panels)==1: ax=[ax]
    for a,(arr,title) in zip(ax,panels):
        im=a.imshow(arr,cmap="coolwarm" if "Resíduo" in title or "Diferença" in title else "inferno"); a.set_title(title); a.axis("off"); fig.colorbar(im,ax=a,fraction=.046)
    fig.tight_layout(); fig.savefig(outdir/"analise_plano_focal.png",dpi=160)
    if SHOW_PLOTS: plt.show()
    else: plt.close(fig)
    return {"center":center,"mask":mask,"radius_px":radius,"fwhm_px":widths,"encircled_energy":enc,"zernike_intensity":table}


def load_numeric(path):
    p=Path(path)
    if p.suffix.lower()==".npy": return np.asarray(np.load(p),dtype=float)
    if p.suffix.lower()==".csv": return np.asarray(np.loadtxt(p,delimiter=","),dtype=float)
    return load_image(p)


def analyze_phase_and_dm(outdir):
    if PHASE_MAP_PATH is None:
        print("\n[3] CORREÇÃO EXPERIMENTAL: não executada.")
        print("Para estimar comandos físicos, forneça um mapa de fase medido e a matriz de influência experimental do DM.")
        print("Uma imagem de intensidade, inclusive no plano focal, não substitui essas medições.")
        return None
    phase=load_numeric(PHASE_MAP_PATH)
    if phase.ndim!=2: raise ValueError("O mapa de fase deve ser uma matriz 2D em radianos.")
    valid=np.isfinite(phase)
    phase=np.nan_to_num(phase)
    # Remove piston médio; não remove tilt nem outros modos.
    phase=phase-np.mean(phase[valid])
    rms_before=float(np.sqrt(np.mean(phase[valid]**2)))
    # Ajuste de fase real em Z4-Z15 (além do mapa completo/RMS).
    yy,xx=np.indices(phase.shape); cy,cx=(np.array(phase.shape)-1)/2
    rad=max(1.0,min(phase.shape)/2)
    rho=np.hypot((xx-cx)/rad,(yy-cy)/rad); theta=np.arctan2(yy-cy,xx-cx)
    valid &= rho<=1
    A=np.column_stack([zernike(j,rho[valid],theta[valid]) for j in ZERNIKE_INDICES])
    c,*_=np.linalg.lstsq(A,phase[valid],rcond=None)
    print("\n[3] MAPA DE FASE MEDIDO")
    print(f"RMS de fase antes da correção: {rms_before:.6g} rad")
    for j,v in zip(ZERNIKE_INDICES,c): print(f"Z{j}: {v:+.6e} rad")
    if DM_INFLUENCE_MATRIX_PATH is None:
        print("Matriz de influência não fornecida: nenhuma tensão será calculada.")
        return {"phase_rms_before_rad":rms_before,"phase_zernike_coefficients_rad":c}
    influence=np.loadtxt(DM_INFLUENCE_MATRIX_PATH,delimiter=",")
    target=phase[valid].ravel()
    if influence.ndim!=2 or influence.shape[0]!=target.size:
        raise ValueError("A matriz de influência deve ter uma linha por pixel válido do mapa de fase, na mesma ordem de achatamento.")
    nact=influence.shape[1]
    if DM_VOLTAGES_CURRENT_PATH:
        current=np.loadtxt(DM_VOLTAGES_CURRENT_PATH,delimiter=",").ravel()
        if current.size!=nact: raise ValueError("Vetor de tensões atuais incompatível com a matriz de influência.")
    else: current=np.full(nact,(DM_VOLTAGE_MIN+DM_VOLTAGE_MAX)/2)
    # A matriz deve conter resposta diferencial medida em rad/V para cada atuador.
    # Regularização ridge é implementada por linhas adicionais.
    Aaug=np.vstack([influence,np.sqrt(REGULARIZATION)*np.eye(nact)])
    baug=np.concatenate([-target,np.zeros(nact)])
    lower=np.full(nact,DM_VOLTAGE_MIN)-current
    upper=np.full(nact,DM_VOLTAGE_MAX)-current
    sol=lsq_linear(Aaug,baug,bounds=(lower,upper),lsmr_tol="auto")
    delta=sol.x; corrected=current+delta
    residual=target+influence@delta
    rms_after=float(np.sqrt(np.mean(residual**2)))
    np.savetxt(outdir/"tensoes_corrigidas_experimentais.csv",corrected[None,:],delimiter=",")
    np.savetxt(outdir/"incrementos_tensao_experimentais.csv",delta[None,:],delimiter=",")
    print(f"RMS previsto após correção linear: {rms_after:.6g} rad")
    print("Tensões calculadas salvas. Validar experimentalmente com nova medição de fase antes de aplicar em hardware.")
    return {"phase_rms_before_rad":rms_before,"phase_rms_predicted_after_rad":rms_after,"delta_v":delta,"voltages":corrected}


def main():
    outdir=Path(OUTPUT_DIR); outdir.mkdir(parents=True,exist_ok=True)
    results={}
    if PUPIL_IMAGE_PATH: results["pupil"]=analyze_pupil(PUPIL_IMAGE_PATH,PUPIL_REFERENCE_PATH,outdir)
    if FOCAL_IMAGE_PATH: results["focal"]=analyze_focal(FOCAL_IMAGE_PATH,FOCAL_REFERENCE_PATH,outdir)
    if not PUPIL_IMAGE_PATH and not FOCAL_IMAGE_PATH:
        raise ValueError("Configure PUPIL_IMAGE_PATH e/ou FOCAL_IMAGE_PATH no início do arquivo.")
    results["phase_dm"]=analyze_phase_and_dm(outdir)
    print(f"\nResultados e figuras salvos em: {outdir.resolve()}")
    return results

if __name__=="__main__":
    main()