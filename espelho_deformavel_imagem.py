"""
Simulação de um feixe laser gaussiano refletido por um ou dois espelhos deformáveis
segmentados de 40 atuadores (3 anéis: 8 + 16 + 16 segmentos), com geometria atualizada.

Fluxo:
    CSV (tensão por segmento) -> deformação da superfície z(x,y)
    -> fase imposta ao feixe  phi = 4*pi*z/lambda  (reflexão, incidência normal)
    -> campo no espelho E = gaussiana * pupila * exp(i*phi)
    -> propagação até o PLANO IMAGEM (plano conjugado do espelho, formado por um
       sistema de imageamento com aumento M); opcionalmente com abertura finita
       da lente (filtro passa-baixas) e/ou câmera fora do plano conjugado (desfoco)
    -> intensidade, comparada com a de um espelho plano.
    -> imagem em tons de cinza, como seria vista por uma câmera (exposição,
       saturação e quantização em níveis de cinza).

OBSERVAÇÃO FÍSICA: o DM é um elemento de fase pura. Num sistema de imageamento ideal
e com a câmera exatamente no plano conjugado, I_imagem = I_espelho (gaussiana x pupila),
isto é, a deformação NÃO altera a intensidade. A fase só se converte em contraste de
intensidade se (a) a lente de imageamento tiver abertura finita (APERTURA_LENTE_MM), ou
(b) a câmera estiver deslocada do plano conjugado (DESFOCO_MM != 0).

Uso:
    Edite apenas CAMINHO_CSV na função main() e execute:
        python espelho_deformavel.py

Formato do CSV: duas colunas (Segmento, Tensao_V), com os segmentos 1 a 40.

ATENÇÃO: a geometria (raios dos anéis) foi estimada a partir do desenho e as
sensibilidades (CURV_POR_VOLT, COEF_NM_POR_V, V_REPOUSO) são valores de partida.
Ajuste-os com os dados de calibração/datasheet do seu espelho.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.patches import Wedge, Circle
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

# ============================ GEOMETRIA (mm) ===============================
# Medidas atualizadas conforme o arquivo anexado:
R_ESPELHO = 9.5                       # raio externo do espelho (diâmetro = 19 mm)
R_ANEIS = [3.8, 7.0, R_ESPELHO]       # raios externos dos três anéis
N_SETORES = [8, 16, 16]                # segmentos por anel
PRIMEIRO_SEG = [1, 9, 25]              # numeração do 1º segmento de cada anel
N_SEG = 40

# Escalas de referência usadas para manter as proporções do modelo anterior.
R_REF = 6.35
PUPILA_REF = 10.0
W_REF = 3.0
CURV_REF = 5e-4

# ======================= PARÂMETROS PADRÃO (ajustáveis) ====================
LAMBDA_NM = 633.0        # comprimento de onda (nm)
PUPILA_MM = 14.0         # diâmetro da pupila (mm)
FOCO_MM = 500.0          # distância focal da lente de imageamento (mm)
AUMENTO = 1.0            # aumento lateral M do sistema de imageamento (|M|)
DESFOCO_MM = 0.0         # deslocamento da câmera em relação ao plano imagem exato (mm)
APERTURA_LENTE_MM = None # raio útil da lente de imageamento (mm); None = lente ideal (sem corte)
V_MIN, V_MAX = 0.0, 300.0
V_REPOUSO = 150.0        # tensão de referência (V)
COEF_NM_POR_V = 1.0      # modelo local: deformação por volt (nm/V)
SIGMA_MM = 0.6           # suavização entre segmentos (mm)

# Parâmetros derivados para conservar as proporções da configuração de referência.
W_MM = W_REF * PUPILA_MM / PUPILA_REF
CURV_POR_VOLT = CURV_REF * (R_REF / R_ESPELHO) ** 2

MODELO = "bimorfo"       # "bimorfo" ou "local"
JANELA_MM = None         # meia-largura da janela da imagem (mm, no plano da câmera); None = automática

# A malha precisa cobrir o espelho inteiro de 19 mm.
# 20 mm evita cortar a borda; N_GRID=512 mantém o custo computacional controlado.
N_GRID = 512
L_GRID = 20.0e-3         # lado da malha no plano do espelho (m)

# Orientação do 2º DM em relação ao feixe (montagem com relé óptico):
# "igual", "giro180", "espelho_x" ou "espelho_y".
ORIENTACAO_DM2 = "igual"
ORIENTACOES = {
    "igual": (1, 1),
    "giro180": (-1, -1),
    "espelho_x": (-1, 1),
    "espelho_y": (1, -1),
}

# ============================ CÂMERA (tons de cinza) =======================
# A câmera é monocromática: o que se analisa é a distribuição de intensidade,
# mostrada em níveis de cinza.
CAMERA_GANHO = 1.0   # exposição: 1.0 -> o pico do feixe SEM deformação atinge o nível
                     # máximo (branco). <1 = subexposto; >1 = saturado (estourado).
CAMERA_GAMMA = 1.0   # 1.0 = resposta linear (câmeras científicas)
CAMERA_BITS = 8      # profundidade de bits (8 -> níveis de 0 a 255)
CAMERA_RUIDO = 0.0   # ruído de leitura (desvio padrão, fração do fundo de escala); 0 = sem ruído



# ============================ LEITURA DO CSV ===============================
def ler_csv(caminho):
    """Lê o CSV e devolve um vetor com 40 tensões (índice 0 = segmento 1)."""
    df = pd.read_csv(caminho, sep=None, engine="python")
    if df.shape[1] < 2:
        raise ValueError(f"{caminho}: esperado CSV com 2 colunas (Segmento, Tensao_V).")
    seg = df.iloc[:, 0].astype(int).to_numpy()
    volt = df.iloc[:, 1].astype(str).str.replace(",", ".").astype(float).to_numpy()
    if sorted(seg) != list(range(1, N_SEG + 1)):
        raise ValueError(f"{caminho}: o CSV deve conter exatamente os segmentos 1 a {N_SEG}.")
    v = np.zeros(N_SEG)
    v[seg - 1] = volt
    return v


# ======================= GEOMETRIA DOS SEGMENTOS ===========================
def mapa_segmentos(X, Y):
    """Matriz com o número do segmento (1..40) em cada ponto; 0 fora do espelho.
    X, Y em metros. O ângulo é medido a partir do eixo vertical, no sentido
    anti-horário, como na numeração do desenho (segmento 1 à esquerda do eixo Y+)."""
    r = np.hypot(X, Y) * 1e3
    theta = np.mod(np.arctan2(Y, X) - np.pi / 2, 2 * np.pi)
    ids = np.zeros(X.shape, dtype=int)
    r_in = -1.0
    for r_out, n, primeiro in zip(R_ANEIS, N_SETORES, PRIMEIRO_SEG):
        sel = (r > r_in) & (r <= r_out)
        setor = np.floor(theta / (2 * np.pi / n)).astype(int) % n
        ids[sel] = primeiro + setor[sel]
        r_in = r_out
    return ids


# ======================== MODELOS DE DEFORMAÇÃO ============================
def deformacao_bimorfo(dV, ids, dx, curv_por_volt):
    """Espelho bimorfo: a curvatura local é proporcional à tensão aplicada,
        ∇² z = curv_por_volt * (V - V_repouso)   dentro de cada eletrodo,
    resolvida com z = 0 na borda do espelho. Devolve z em metros."""
    dentro = ids > 0
    n = int(dentro.sum())
    indice = -np.ones(ids.shape, dtype=int)
    indice[dentro] = np.arange(n)

    linhas, colunas, valores = [np.arange(n)], [np.arange(n)], [np.full(n, -4.0)]
    for desloc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        vizinho = np.roll(indice, (-desloc[0], -desloc[1]), axis=(0, 1))
        ok = dentro & (vizinho >= 0)      # vizinho fora do espelho => z = 0
        linhas.append(indice[ok])
        colunas.append(vizinho[ok])
        valores.append(np.ones(ok.sum()))
    A = coo_matrix((np.concatenate(valores), (np.concatenate(linhas), np.concatenate(colunas))),
                   shape=(n, n)).tocsc() / dx**2
    z = np.zeros(ids.shape)
    z[dentro] = spsolve(A, curv_por_volt * dV[dentro])
    return z


def deformacao_local(dV, ids, dx, coef_nm_por_v, sigma_mm):
    """Modelo simples: cada segmento empurra a superfície proporcionalmente à
    tensão, com suavização gaussiana (membrana contínua). Devolve z em metros."""
    suave = gaussian_filter(dV, sigma_mm * 1e-3 / dx)
    return coef_nm_por_v * 1e-9 * suave * (ids > 0)


# ============================ ÓPTICA ========================================
def campo_plano_imagem(E, dx, lam, f, desfoco=0.0, apertura=None):
    """Campo no plano imagem (plano conjugado do espelho).

    O sistema de imageamento é tratado como linear e invariante ao deslocamento:
    espectro angular (FFT) -> filtro da pupila da lente (raio `apertura` no plano de
    Fourier, de distância focal f) -> propagação de `desfoco` (câmera fora do plano
    conjugado) -> FFT inversa. Sem filtro e com desfoco = 0, o campo é idêntico ao do
    espelho. O aumento M apenas muda a escala espacial (feita fora desta função)."""
    n = E.shape[0]
    fx = np.fft.fftfreq(n, d=dx)
    FX, FY = np.meshgrid(fx, fx)
    f2 = FX**2 + FY**2
    H = np.ones_like(f2, dtype=complex)
    if apertura is not None:
        fc = apertura / (lam * f)                          # frequência de corte (ciclos/m)
        H = H * (f2 <= fc**2)
    if desfoco != 0.0:
        H = H * np.exp(-1j * np.pi * lam * desfoco * f2)   # propagação paraxial (Fresnel)
    return np.fft.ifft2(np.fft.fft2(E) * H)


def imagem_camera(I, ganho=CAMERA_GANHO, gamma=CAMERA_GAMMA, bits=CAMERA_BITS,
                  ruido=CAMERA_RUIDO, semente=0):
    """Converte a intensidade normalizada (I / pico do feixe sem deformação) na imagem
    de uma câmera monocromática: exposição (ganho), saturação, ruído de leitura
    opcional, gama e quantização em 2**bits níveis. Devolve contagens (0 .. 2**bits-1)."""
    niveis = 2 ** bits - 1
    img = ganho * I
    if ruido > 0:
        img = img + np.random.default_rng(semente).normal(0.0, ruido, img.shape)
    img = np.clip(img, 0.0, 1.0) ** (1.0 / gamma)          # saturação em 1.0 (branco)
    return np.round(img * niveis)


def _camera(I, args):
    """Aplica imagem_camera com os parâmetros de args (ou os padrão do arquivo)."""
    return imagem_camera(I,
                         getattr(args, "camera_ganho", CAMERA_GANHO),
                         getattr(args, "camera_gamma", CAMERA_GAMMA),
                         getattr(args, "camera_bits", CAMERA_BITS),
                         getattr(args, "camera_ruido", CAMERA_RUIDO))


def _deformacao(volt, X, Y, dx, args, sx=1, sy=1):
    """Deformação z (m) de um DM. (sx, sy) = -1 inverte a orientação do DM em x/y."""
    ids = mapa_segmentos(sx * X, sy * Y)
    dV = np.where(ids > 0, volt[np.clip(ids - 1, 0, N_SEG - 1)] - args.v_repouso, 0.0)
    if args.modelo == "bimorfo":
        z = deformacao_bimorfo(dV, ids, dx, args.curv)
    else:
        z = deformacao_local(dV, ids, dx, args.coef_nm_v, args.sigma_mm)
    return ids, z


def _rms_nm(z, inten):
    W = 2 * z                                              # erro de frente de onda
    Wm = (W * inten).sum() / inten.sum()
    return np.sqrt(((W - Wm) ** 2 * inten).sum() / inten.sum()) * 1e9


def simular(volts, args):
    """volts: vetor com as 40 tensões de um DM, ou lista [volts_dm1, volts_dm2, ...]
    com os DMs em série (o feixe reflete no DM1 e depois no DM2, em planos
    conjugados da pupila: as fases se somam)."""
    if np.ndim(volts[0]) == 0:
        volts = [volts]
    lam = args.lambda_nm * 1e-9
    f = args.foco_mm * 1e-3
    w = args.w_mm * 1e-3
    R_pupila = args.pupila_mm * 1e-3 / 2

    if args.pupila_mm > 2 * R_ESPELHO:
        raise ValueError(
            f"A pupila ({args.pupila_mm:.1f} mm) não pode ser maior que o espelho "
            f"({2 * R_ESPELHO:.1f} mm)."
        )
    if L_GRID < 2 * R_ESPELHO * 1e-3:
        raise ValueError(
            "A malha computacional é menor que o diâmetro do espelho. "
            "Aumente L_GRID para não truncar a geometria."
        )

    dx = L_GRID / N_GRID
    x = (np.arange(N_GRID) - N_GRID // 2) * dx
    X, Y = np.meshgrid(x, x)
    orient = ORIENTACOES[getattr(args, "orientacao_dm2", "igual")]

    ids_list, z_list = [], []
    for k, v in enumerate(volts):
        sx, sy = orient if k > 0 else (1, 1)               # a orientação vale para os DMs seguintes ao 1º
        ids_k, z_k = _deformacao(v, X, Y, dx, args, sx, sy)
        ids_list.append(ids_k)
        z_list.append(z_k)

    pupila = np.hypot(X, Y) <= R_pupila
    amp = np.exp(-(X**2 + Y**2) / w**2) * pupila          # amplitude gaussiana (I ∝ e^{-2r²/w²})
    inten = amp**2

    # remove o pistão (média ponderada) de cada DM
    z_list = [zk - (zk * inten).sum() / inten.sum() for zk in z_list]
    z = sum(z_list)
    fases = [4 * np.pi * zk / lam for zk in z_list]       # luz vai e volta: 2z de caminho
    fase = sum(fases)                                      # fase total (todos os DMs)

    # plano imagem (plano conjugado do espelho, com aumento M)
    M = abs(args.aumento)
    desfoco = args.desfoco_mm * 1e-3
    apertura = args.apertura_mm * 1e-3 if args.apertura_mm else None

    def imagem(campo):
        return np.abs(campo_plano_imagem(campo, dx, lam, f, desfoco, apertura)) ** 2

    I_ref_full = imagem(amp.astype(complex))
    pico_ref = I_ref_full.max()

    # intensidade na imagem após cada DM (fases acumuladas)
    I_etapas_full, acumulada = [], np.zeros_like(fase)
    for fk in fases:
        acumulada = acumulada + fk
        I_etapas_full.append(imagem(amp * np.exp(1j * acumulada)) / pico_ref)
    I_ref_full = I_ref_full / pico_ref

    # recorte da janela de observação (coordenadas no plano da câmera: x_img = M * x)
    janela = args.janela_mm * 1e-3 if args.janela_mm else 1.15 * R_pupila * M
    sel = np.abs(x * M) <= janela
    xf = (x * M)[sel]
    recorte = np.ix_(sel, sel)
    I_ref = I_ref_full[recorte]
    I_etapas = [I[recorte] for I in I_etapas_full]
    I_def = I_etapas[-1]
    # (a intensidade por unidade de área na imagem cai com 1/M²; como tudo é normalizado
    #  pela referência, esse fator comum não altera a imagem da câmera)

    # imagens em tons de cinza, como vistas pela câmera
    cam_ref = _camera(I_ref, args)
    cam_etapas = [_camera(I, args) for I in I_etapas]
    cam_max = 2 ** getattr(args, "camera_bits", CAMERA_BITS) - 1

    return dict(x=x, ids=ids_list[0], ids_list=ids_list, z=z, z_list=z_list,
                fase=fase, fases=fases, pupila=pupila, xf=xf,
                I_ref=I_ref, I_def=I_def, I_etapas=I_etapas,
                cam_ref=cam_ref, cam_def=cam_etapas[-1], cam_etapas=cam_etapas, cam_max=cam_max,
                rms_nm=_rms_nm(z, inten), rms_list=[_rms_nm(zk, inten) for zk in z_list],
                dif_rms=np.sqrt(np.mean((I_def - I_ref)[(I_ref > 0.01)] ** 2)),
                pico_def=I_def.max(), aumento=M)


# ============================ GRÁFICOS ======================================
TXT = "white"


def estilo_escuro(ax):
    ax.set_facecolor("#181818")
    ax.tick_params(colors=TXT)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)
    for s in ax.spines.values():
        s.set_color("#555")


def barra_cores(fig, im, ax, rotulo):
    cb = fig.colorbar(im, ax=ax, label=rotulo, fraction=0.046, pad=0.04)
    cb.ax.yaxis.label.set_color(TXT)
    cb.ax.tick_params(colors=TXT)


def contornos_segmentos(ax, cor="k", lw=0.6, alpha=0.6):
    """Desenha a divisão dos 40 segmentos sobre um eixo em mm."""
    r_in = 0.0
    for r_out, n in zip(R_ANEIS, N_SETORES):
        ax.add_patch(Circle((0, 0), r_out, fill=False, ec=cor, lw=lw, alpha=alpha))
        for j in range(n):
            a = np.pi / 2 + 2 * np.pi * j / n
            ax.plot([r_in * np.cos(a), r_out * np.cos(a)],
                    [r_in * np.sin(a), r_out * np.sin(a)], color=cor, lw=lw, alpha=alpha)
        r_in = r_out


def painel_tensoes(ax, fig, volt, args, titulo="Tensões nos segmentos (pupila tracejada)"):
    cmap, norm = plt.get_cmap("jet"), Normalize(args.v_min, args.v_max)
    r_in = 0.0
    for r_out, n, primeiro in zip(R_ANEIS, N_SETORES, PRIMEIRO_SEG):
        for j in range(n):
            t1 = 90 + 360 * j / n
            t2 = t1 + 360 / n
            k = primeiro + j
            ax.add_patch(Wedge((0, 0), r_out, t1, t2, width=r_out - r_in,
                               fc=cmap(norm(volt[k - 1])), ec="k", lw=0.6))
            a = np.deg2rad((t1 + t2) / 2)
            rm = (r_in + r_out) / 2
            ax.text(rm * np.cos(a), rm * np.sin(a), str(k), ha="center", va="center",
                    fontsize=6.5, color="white",
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
        r_in = r_out
    ax.add_patch(Circle((0, 0), args.pupila_mm / 2, fill=False, ec="white", ls="--", lw=0.9))
    ax.set_xlim(-R_ESPELHO * 1.03, R_ESPELHO * 1.03)
    ax.set_ylim(-R_ESPELHO * 1.03, R_ESPELHO * 1.03)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(titulo)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    barra_cores(fig, sm, ax, "Tensão (V)")


def painel_mapa(ax, fig, x, dados, mascara, titulo, rotulo, cmap, args, simetrico=True):
    ext = [x[0] * 1e3, x[-1] * 1e3, x[0] * 1e3, x[-1] * 1e3]
    mapa = np.ma.masked_where(~mascara, dados)
    vmax = np.abs(mapa).max() or 1.0
    im = ax.imshow(mapa, extent=ext, origin="lower", cmap=cmap,
                   vmin=-vmax if simetrico else None, vmax=vmax if simetrico else None)
    contornos_segmentos(ax, cor="k", lw=0.5, alpha=0.5)
    ax.set_xlim(-R_ESPELHO * 1.03, R_ESPELHO * 1.03)
    ax.set_ylim(-R_ESPELHO * 1.03, R_ESPELHO * 1.03)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(titulo)
    barra_cores(fig, im, ax, rotulo)


def painel_imagem(ax, fig, xf, img, titulo, cam_max):
    """Imagem em tons de cinza (contagens da câmera) do plano imagem."""
    ext = [xf[0] * 1e3, xf[-1] * 1e3, xf[0] * 1e3, xf[-1] * 1e3]
    im = ax.imshow(img, extent=ext, origin="lower", cmap="gray", vmin=0, vmax=cam_max,
                   interpolation="nearest")
    ax.set_xlabel("x (mm, plano imagem)")
    ax.set_ylabel("y (mm, plano imagem)")
    ax.set_title(titulo)
    barra_cores(fig, im, ax, "Nível de cinza (contagens)")


def _titulo_geral(args, res):
    return (f"modelo {args.modelo} | $\\lambda$ = {args.lambda_nm:.0f} nm, "
            f"w = {args.w_mm:.1f} mm, M = {res['aumento']:.2f}, "
            f"desfoco = {args.desfoco_mm:.1f} mm | "
            f"RMS da frente de onda = {res['rms_nm']:.0f} nm | "
            f"RMS(ΔI) = {100 * res['dif_rms']:.2f} % do pico")


def _figura_1dm(volt, res, args, nome):
    fig, axs = plt.subplots(2, 3, figsize=(17, 10), facecolor="#101010",
                            gridspec_kw={"hspace": 0.35, "wspace": 0.38})
    x, xf = res["x"], res["xf"]
    mirror = res["ids"] > 0

    painel_tensoes(axs[0, 0], fig, volt, args)
    painel_mapa(axs[0, 1], fig, x, res["z"] * 1e9, mirror,
                "Deformação da superfície do espelho", "z (nm)", "RdBu_r", args)
    painel_mapa(axs[0, 2], fig, x, res["fase"], res["pupila"],
                "Fase imposta ao feixe na pupila", "Fase (rad)", "twilight_shifted", args)
    painel_imagem(axs[1, 0], fig, xf, res["cam_ref"], "Câmera (plano imagem): espelho plano", res["cam_max"])
    painel_imagem(axs[1, 1], fig, xf, res["cam_def"], "Câmera (plano imagem): espelho deformado", res["cam_max"])

    # cortes 1D passando pelo centro da imagem
    ax = axs[1, 2]
    c = len(xf) // 2
    ax.plot(xf * 1e3, res["I_ref"][c, :], "w--", lw=1.2, label="Referência (corte em x)")
    ax.plot(xf * 1e3, res["I_def"][c, :], color="#ffa500", lw=1.6, label="Deformado (corte em x)")
    ax.plot(xf * 1e3, res["I_def"][:, c], color="#00bfff", lw=1.6, label="Deformado (corte em y)")
    ax.set_xlabel("Posição no plano imagem (mm)")
    ax.set_ylabel("Intensidade (I/I$_{0,\\,ref}$)")
    ax.set_title("Cortes do perfil de intensidade na imagem (linear, sem saturação)")
    ax.grid(alpha=0.25)
    ax.legend(facecolor="#202020", labelcolor=TXT, edgecolor="#555", fontsize=8)

    for a in axs.ravel():
        estilo_escuro(a)

    fig.suptitle(f"{nome} — " + _titulo_geral(args, res), color=TXT, fontsize=13)
    return fig


def _figura_multi(volts, res, args, nome):
    """Figura para DMs em série: uma linha por DM (tensões, deformação, fase e imagem
    acumulada até aquele DM) e, na última linha, a fase total e a imagem final."""
    n = len(volts)
    rows = n + 1
    fig = plt.figure(figsize=(22, 5.2 * rows), facecolor="#101010")
    gs = fig.add_gridspec(rows, 4, hspace=0.42, wspace=0.45)
    x, xf = res["x"], res["xf"]
    mirror = res["ids"] > 0
    eixos = []
    orient = getattr(args, "orientacao_dm2", "igual")

    for k in range(n):
        etq = f"DM{k + 1}" + (f" [{orient}]" if k > 0 and orient != "igual" else "")
        axs = [fig.add_subplot(gs[k, c]) for c in range(4)]
        eixos += axs
        painel_tensoes(axs[0], fig, volts[k], args, f"{etq}: tensões nos segmentos")
        painel_mapa(axs[1], fig, x, res["z_list"][k] * 1e9, mirror,
                    f"{etq}: deformação (RMS frente de onda = {res['rms_list'][k]:.0f} nm)",
                    "z (nm)", "RdBu_r", args)
        painel_mapa(axs[2], fig, x, res["fases"][k], res["pupila"],
                    f"{etq}: fase imposta", "Fase (rad)", "twilight_shifted", args)
        rotulo = "após DM1" if k == 0 else f"após DM1…DM{k + 1}"
        painel_imagem(axs[3], fig, xf, res["cam_etapas"][k], f"Câmera (imagem) {rotulo}", res["cam_max"])

    ax_ft = fig.add_subplot(gs[n, 0])
    ax_fr = fig.add_subplot(gs[n, 1])
    ax_c = fig.add_subplot(gs[n, 2:])
    eixos += [ax_ft, ax_fr, ax_c]
    painel_mapa(ax_ft, fig, x, res["fase"], res["pupila"],
                f"Fase total (DM1 + ... + DM{n})", "Fase (rad)", "twilight_shifted", args)
    painel_imagem(ax_fr, fig, xf, res["cam_ref"], "Câmera (imagem): espelho plano (referência)", res["cam_max"])

    c0 = len(xf) // 2
    ax_c.plot(xf * 1e3, res["I_ref"][c0, :], "w--", lw=1.2, label="Referência (corte em x)")
    cores = ["#ffa500", "#7CFC00", "#ff4fd8", "#ffee00"]
    for k, I in enumerate(res["I_etapas"]):
        nome_k = f"após DM{k + 1}" if k == 0 else f"após DM1…DM{k + 1}"
        ax_c.plot(xf * 1e3, I[c0, :], color=cores[k % 4], lw=1.6, label=f"{nome_k} (corte em x)")
    I = res["I_def"]
    ax_c.plot(xf * 1e3, I[:, c0], color="#00bfff", lw=1.6, label="Final (corte em y)")
    ax_c.set_xlabel("Posição no plano imagem (mm)")
    ax_c.set_ylabel("Intensidade (I/I$_{0,\\,ref}$)")
    ax_c.set_title("Cortes do perfil de intensidade na imagem (linear, sem saturação)")
    ax_c.grid(alpha=0.25)
    ax_c.legend(facecolor="#202020", labelcolor=TXT, edgecolor="#555", fontsize=8)

    for a in eixos:
        estilo_escuro(a)
    fig.suptitle(f"{nome} — {n} DMs em série, " + _titulo_geral(args, res),
                 color=TXT, fontsize=14, y=0.995)
    return fig


def figura(volts, res, args, nome):
    """Figura-resumo: aceita as tensões de um DM (vetor) ou a lista [DM1, DM2, ...]."""
    if np.ndim(volts[0]) == 0:
        volts = [volts]
    if len(volts) == 1:
        return _figura_1dm(volts[0], res, args, nome)
    return _figura_multi(volts, res, args, nome)


def plot_fase_3d(res, args, nome):
    """Superfície 3D da fase (em radianos) da pupila do DM"""
    x_mm = res["x"] * 1e3
    R = args.pupila_mm / 2
    
    # recortando a região da pupila e a mascara fora dela
    sel = np.abs(x_mm) <= R * 1.01
    xs = x_mm[sel]
    fase = np.where(res["pupila"], res["fase"], np.nan)[np.ix_(sel, sel)]
    X, Y = np.meshgrid(xs, xs)
    
    vmax = np.nanmax(np.abs(fase)) or 1.0
    
    fig = plt.figure(figsize=(11, 8), facecolor="#101010")
    ax = fig.add_subplot(111, projection="3d", facecolor="#101010")
    surf = ax.plot_surface(X, Y, fase, cmap="turbo", vmin = -vmax, vmax = vmax, rstride = 3, cstride=3, linewidth=0, antialiased=True)
    
    # projeção em contornos no "chão" do gráfico
    ax.contourf(X, Y, fase, zdir="z", offset=-vmax * 1.6, levels=20, cmap="turbo", vmin=-vmax, vmax=vmax, alpha=0.8)
    
    ax.set_zlim(-vmax * 1.6, vmax * 1.2)
    ax.set_box_aspect((1, 1, 0.6))
    ax.view_init(elev=28, azim=-55)
    
    ax.set_xlabel("x (mm)", color="white")
    ax.set_ylabel("y (mm)", color="white")
    ax.set_zlabel("Fase (rad)", color="white")
    ax.tick_params(colors="white")
    
    for eixo in (ax.xaxis, ax.yaxis, ax.zaxis):
        eixo.set_pane_color((0.1, 0.1, 0.1, 1.0))
    
    cb = fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.08, label="Fase (rad)")
    cb.ax.yaxis.label.set_color("white")
    cb.ax.tick_params(colors="white")
    
    ax.set_title(f"Fase imposta pelo DM - {nome}\n"
                 f"$\\lambda$ = {args.lambda_nm:.0f} nm | pico-vale = "
                 f"{np.nanmax(fase) - np.nanmin(fase):.2f} rad | RMS da frente de onda = "
                f"{res['rms_nm']:.0f} nm",
                color=TXT, fontsize=12)
    return fig    
    
def salvar_imagem(res, args, nome_arquivo_saida, dpi=200):
    # Define o tamanho da figura proporcional ao formato da matriz de dados
    ny, nx = res["I_def"].shape
    fig = plt.figure(figsize=(nx / 100, ny / 100), dpi=dpi)
    
    # Ocupa 100% da figura, sem eixos/margens
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    
    # Plota apenas a imagem da câmera (tons de cinza)
    ax.imshow(res["cam_def"], origin="lower", cmap="gray", vmin=0, vmax=res["cam_max"],
              interpolation="nearest")
    
    # Salva recortando exatamente os limites da imagem
    fig.savefig(
        nome_arquivo_saida,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0,
        facecolor="black"
    )
    plt.close(fig)
    print(f"Imagem do plano imagem salva em: {nome_arquivo_saida}")
    
def salvar_piso_fase(res, args, caminho_saida, dpi=200, niveis=20, vmax=None):
    """Salva só a projeção de contornos da fase (a que fica no "chão" do gráfico 3D),
    sem eixos, título nem barra de cores, recortada rente à pupila.
 
    niveis: número de faixas de cor dos contornos (igual ao do gráfico 3D).
    vmax:   escala de cor fixa, de -vmax a +vmax (rad). Com None, usa o máximo
            de cada arquivo (mesma escala do gráfico 3D); use um valor fixo
            para que todas as imagens de uma varredura sejam comparáveis."""
    x_mm = res["x"] * 1e3
    R = args.pupila_mm / 2
 
    sel = np.abs(x_mm) <= R * 1.01
    xs = x_mm[sel]
    fase = np.where(res["pupila"], res["fase"], np.nan)[np.ix_(sel, sel)]
    X, Y = np.meshgrid(xs, xs)
    if vmax is None:
        vmax = np.nanmax(np.abs(fase)) or 1.0
 
    n = len(xs)
    fig = plt.figure(figsize=(n / 100, n / 100), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.contourf(X, Y, fase, levels=np.linspace(-vmax, vmax, niveis + 1),
                cmap="turbo", vmin=-vmax, vmax=vmax, extend="both")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(xs[0], xs[-1])
    ax.set_aspect("equal")
    fig.savefig(caminho_saida, dpi=dpi, bbox_inches="tight", pad_inches=0, facecolor="black")
    plt.close(fig)
    print(f"Imagem do piso da fase salva em: {caminho_saida}")

# ============================ PROGRAMA ======================================
def main():
    # Informe o CSV de cada espelho.
    # Para simular apenas um DM, deixe CAMINHO_CSV_DM2 = None.
    CAMINHO_CSV_DM1 = "modos_unicos/Z4/Z4_amp0.90.csv"
    CAMINHO_CSV_DM2 = "modos_unicos/Z5/Z5_amp0.90.csv"  

    # Parâmetros ópticos e dimensões atualizados conforme a nova configuração.
    args = SimpleNamespace(
        modelo=MODELO, lambda_nm=LAMBDA_NM, w_mm=W_MM, pupila_mm=PUPILA_MM,
        foco_mm=FOCO_MM, janela_mm=JANELA_MM, v_repouso=V_REPOUSO,
        aumento=AUMENTO, desfoco_mm=DESFOCO_MM, apertura_mm=APERTURA_LENTE_MM,
        v_min=V_MIN, v_max=V_MAX, curv=CURV_POR_VOLT,
        coef_nm_v=COEF_NM_POR_V, sigma_mm=SIGMA_MM,
        orientacao_dm2=ORIENTACAO_DM2,
        camera_ganho=CAMERA_GANHO, camera_gamma=CAMERA_GAMMA,
        camera_bits=CAMERA_BITS, camera_ruido=CAMERA_RUIDO,
    )

    caminhos = [CAMINHO_CSV_DM1]
    if CAMINHO_CSV_DM2 is not None:
        caminhos.append(CAMINHO_CSV_DM2)

    volts = [ler_csv(caminho) for caminho in caminhos]
    nome = " + ".join(Path(c).name for c in caminhos)

    # O feixe passa pelo DM1 e depois pelo DM2. As fases refletidas
    # são somadas porque os espelhos estão em planos conjugados da pupila.
    res = simular(volts, args)

    base = Path(CAMINHO_CSV_DM1).with_suffix("")
    sufixo = "_2DM" if len(volts) == 2 else "_1DM"

    fig = figura(volts, res, args, nome)
    saida = Path(f"testeZ5_{sufixo}_simulacao.png")
    fig.savefig(saida, dpi=140, facecolor=fig.get_facecolor())
    print(f"RMS total = {res['rms_nm']:.1f} nm | RMS(ΔI) = {100 * res['dif_rms']:.2f} % do pico -> {saida}")
    plt.show()
    plt.close(fig)

    # Gráfico 3D da fase total resultante dos DMs.
    fig = plot_fase_3d(res, args, nome)
    saida_fase = Path(f"testeZ5_{sufixo}_fase3d.png")
    fig.savefig(saida_fase, dpi=150, facecolor=fig.get_facecolor())
    print(f"Figura da fase salva em {saida_fase}")
    plt.show()
    plt.close(fig)

    # Imagem isolada do plano imagem final.
    saida_img = Path(f"testeZ5_{sufixo}_plano_imagem.png")
    salvar_imagem(res, args, saida_img)

    # Projeção 2D da fase total, útil para comparar configurações.
    saida_piso = Path(f"testeZ5_{sufixo}_piso_fase.png")
    salvar_piso_fase(res, args, saida_piso)


if __name__ == "__main__":
    main()