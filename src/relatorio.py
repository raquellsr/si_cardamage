"""Relatório em PDF com o mesmo visual dos slides da apresentação.

Lê o que o pipeline salvou na pasta de saída (resultados.json e os 4 gráficos) e
gera `relatorio.pdf` em páginas 16:9:
    1. capa: título, data e configuração usada
    2. tabela comparativa de métricas
    3-6. um gráfico por página

Uso direto:  python -m src.relatorio [pasta_de_saida]
"""
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle

from .avaliar import CORAL, CORES, CREME, GRADE, LILAS, MENTA, ROSA, ROXO
from .pipeline import GRAFICOS, linhas_tabela

W, H = 13.333, 7.5            # slide 16:9, em polegadas
QUADRADO = W / 24             # ~80 px num slide de 1920 px
BARRA = 0.62                  # largura da barra lateral roxa
RAIO = 0.16                   # cantos arredondados dos cards
SOMBRA = [patheffects.withSimplePatchShadow(offset=(2.5, -2.5), shadow_rgbFace="#B9A9E0", alpha=0.7)]

TITULOS = {
    "comparacao_metricas.png": "Métricas no conjunto de teste",
    "curvas_validacao.png": "Acurácia de validação por época",
    "curvas_roc.png": "Curvas ROC",
    "matrizes_confusao.png": "Matrizes de confusão",
}


# ----------------------------------------------------------------------------- utilidades
def _num(v):
    """0.0001 -> '0,0001' (sem notação científica)."""
    return f"{v:.10f}".rstrip("0").rstrip(".").replace(".", ",")


def _pagina():
    """Página em branco com fundo creme, grade rosa e barra lateral roxa com '|||'."""
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor(CREME)
    pol = fig.dpi_scale_trans
    x = QUADRADO
    while x < W - BARRA:
        fig.add_artist(plt.Line2D([x, x], [0, H], transform=pol, color=GRADE, lw=1, zorder=0))
        x += QUADRADO
    y = H - QUADRADO
    while y > 0:
        fig.add_artist(plt.Line2D([0, W - BARRA], [y, y], transform=pol, color=GRADE, lw=1, zorder=0))
        y -= QUADRADO
    fig.add_artist(Rectangle((W - BARRA, 0), BARRA, H, transform=pol, color=ROXO, zorder=1))
    fig.text(W - BARRA / 2, H - 0.55, "|||", transform=pol, ha="center", va="center",
             color=CREME, fontsize=20, fontweight="bold")
    return fig


def _card(fig, x, y, w, h, cor=ROSA, borda=None):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={RAIO}",
                                  transform=fig.dpi_scale_trans, facecolor=cor,
                                  edgecolor=borda or cor, lw=1.5, zorder=2))


def _texto(fig, x, y, s, **kw):
    kw = {"color": ROXO, "fontsize": 13, "zorder": 3, **kw}
    return fig.text(x, y, s, transform=fig.dpi_scale_trans, **kw)


def _titulo(fig, s, sub=None):
    _texto(fig, 0.7, H - 0.95, s, color=CORAL, fontsize=34, fontweight="bold", path_effects=SOMBRA)
    if sub:
        _texto(fig, 0.72, H - 1.45, sub, fontsize=15)


# ----------------------------------------------------------------------------- páginas
def _capa(pdf, dados):
    cfg, nomes = dados["config"], list(dados["resultados"])
    data = dados.get("data")
    data = datetime.fromisoformat(data) if data else datetime.now()

    fig = _pagina()
    _texto(fig, 0.7, H - 1.55, " × ".join(nomes) or "Resultados", color=CORAL, fontsize=46,
           fontweight="bold", path_effects=SOMBRA)
    _texto(fig, 0.72, H - 2.15, "Reconhecimento de danos em veículos · dataset Car Damage Detection (Kaggle)",
           fontsize=16)
    _texto(fig, 0.72, H - 2.6, f"Relatório de resultados · treino em {data:%d/%m/%Y às %H:%M}",
           fontsize=13, color=LILAS, fontweight="bold")

    blocos = [("Geral", MENTA, [("Tamanho da imagem", f"{cfg['img']} × {cfg['img']} px"),
                                ("Imagens por lote", str(cfg["batch"])),
                                ("Imagens de treino usadas", f"{cfg.get('porcentagem_treino', 100)}%"),
                                ("Pesos ImageNet", "não (teste)" if cfg.get("sem_pesos") else "sim")])]
    if "artigo" in cfg["modelos"]:
        blocos.append(("VGG16", CORES["VGG16"], [
            ("Épocas", str(cfg["epocas_artigo"])),
            ("Taxa de aprendizado (SGD)", _num(cfg["lr_artigo"])),
            ("Dropout", _num(cfg["dropout_artigo"]))]))
    if "nosso" in cfg["modelos"]:
        blocos.append(("ResNet50", CORES["ResNet50"], [
            ("Épocas · fase 1 / fase 2", f"{cfg['epocas_cabeca']} / {cfg['epocas_ajuste']}"),
            ("Taxa · fase 1 (Adam)", _num(cfg["lr_cabeca"])),
            ("Taxa · fase 2 (Adam)", _num(cfg["lr_ajuste"])),
            ("Dropout", _num(cfg["dropout_nosso"])),
            ("Aumento de dados", "sim" if cfg["aumento"] else "não"),
            ("Paciência (EarlyStopping)", str(cfg["paciencia"]) if cfg["paciencia"] else "desligado")]))

    x0, gap, topo = 0.7, 0.3, H - 3.2
    altura = 1.15 + 0.48 * max(len(itens) for _, _, itens in blocos)
    larg = (W - BARRA - 0.6 - x0 - gap * (len(blocos) - 1)) / len(blocos)
    for i, (nome, cor, itens) in enumerate(blocos):
        x = x0 + i * (larg + gap)
        _card(fig, x, topo - altura, larg, altura)
        fig.add_artist(Rectangle((x + 0.3, topo - 0.62), 0.5, 0.07, transform=fig.dpi_scale_trans,
                                 color=cor, zorder=3))
        _texto(fig, x + 0.3, topo - 0.45, nome, fontsize=19, fontweight="bold")
        for j, (rot, val) in enumerate(itens):
            y = topo - 1.05 - j * 0.48
            _texto(fig, x + 0.3, y, rot, fontsize=11.5, va="center")
            _texto(fig, x + larg - 0.3, y, val, fontsize=12.5, fontweight="bold", ha="right", va="center")
    pdf.savefig(fig, facecolor=CREME)
    plt.close(fig)


def _tabela(pdf, dados):
    res = dados["resultados"]
    nomes, linhas = list(res), linhas_tabela(res)

    fig = _pagina()
    _titulo(fig, "Comparação de métricas", "Conjunto de teste · a classe positiva é Dano")
    x, larg_rot, larg_col = 0.7, 4.3, 3.0
    larg = larg_rot + larg_col * len(nomes) + 0.4
    alt_linha, topo = 0.44, H - 1.95
    altura = alt_linha * (len(linhas) + 1) + 0.4
    _card(fig, x, topo - altura, larg, altura)

    y = topo - 0.2 - alt_linha / 2
    _texto(fig, x + 0.3, y, "Métrica", fontsize=13, fontweight="bold", va="center")
    for i, n in enumerate(nomes):
        cx = x + 0.2 + larg_rot + larg_col * (i + 0.5)
        _texto(fig, cx, y, n, fontsize=15, fontweight="bold", ha="center", va="center",
               color=CORES.get(n, ROXO))
    for k, (rot, vals) in enumerate(linhas):
        y = topo - 0.2 - alt_linha * (k + 1.5)
        if k % 2 == 0:
            fig.add_artist(FancyBboxPatch((x + 0.15, y - alt_linha / 2 + 0.03), larg - 0.3, alt_linha - 0.06,
                                          boxstyle="round,pad=0,rounding_size=0.08",
                                          transform=fig.dpi_scale_trans, color=CREME, alpha=0.6, zorder=2))
        _texto(fig, x + 0.3, y, rot, fontsize=12, va="center")
        for i, v in enumerate(vals):
            cx = x + 0.2 + larg_rot + larg_col * (i + 0.5)
            _texto(fig, cx, y, v, fontsize=12.5, fontweight="bold", ha="center", va="center")
    pdf.savefig(fig, facecolor=CREME)
    plt.close(fig)


def _grafico(pdf, caminho):
    fig = _pagina()
    _titulo(fig, TITULOS.get(os.path.basename(caminho), os.path.basename(caminho)))
    x, y, w, h = 0.7, 0.45, W - BARRA - 1.3, H - 2.0
    _card(fig, x, y, w, h, cor=CREME, borda=ROSA)
    ax = fig.add_axes([(x + 0.2) / W, (y + 0.2) / H, (w - 0.4) / W, (h - 0.4) / H], zorder=3)
    ax.imshow(plt.imread(caminho))
    ax.set_axis_off()
    pdf.savefig(fig, facecolor=CREME)
    plt.close(fig)


# ----------------------------------------------------------------------------- principal
def gerar(saida="resultados", nome="relatorio.pdf"):
    """Gera o PDF a partir dos arquivos em `saida` e devolve o caminho dele."""
    with open(os.path.join(saida, "resultados.json"), encoding="utf-8") as f:
        dados = json.load(f)
    caminho = os.path.join(saida, nome)
    with PdfPages(caminho) as pdf:
        _capa(pdf, dados)
        _tabela(pdf, dados)
        for g in GRAFICOS:
            if os.path.exists(os.path.join(saida, g)):
                _grafico(pdf, os.path.join(saida, g))
        info = pdf.infodict()
        info["Title"] = "Relatório · " + " × ".join(dados["resultados"])
        info["Subject"] = "Reconhecimento de danos em veículos"
    return caminho


if __name__ == "__main__":
    print(gerar(sys.argv[1] if len(sys.argv) > 1 else "resultados"))
