"""Métricas e gráficos da comparação.

A classe positiva é DANO (como no artigo): o modelo devolve P(Sem Dano), então
P(Dano) = 1 - saída.
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from sklearn.metrics import roc_auc_score, roc_curve

from .registro import verificar

# Cores da apresentação (as mesmas da interface e do relatório PDF)
CREME, GRADE, ROSA = "#FCF6F3", "#F5DADA", "#F0CACA"
ROXO, CORAL, LILAS, MENTA = "#4F4368", "#E07A6A", "#7B68B8", "#8FD6C4"
INK, MUTED, GRID = ROXO, "#8A7FA0", "#EBDDE0"
CORES = {"VGG16": CORAL, "ResNet50": LILAS}

# Fonte sans-serif arredondada: usa a primeira instalada da lista
_instaladas = {f.name for f in font_manager.fontManager.ttflist}
FONTES = [f for f in ("Fira Sans", "Nunito", "Quicksand", "Segoe UI", "Calibri", "Arial")
          if f in _instaladas] + ["DejaVu Sans"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONTES,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlecolor": INK, "axes.titleweight": "bold"})


def prever(modelo, preprocessar, ds):
    """Devolve rótulos reais (0 = Dano, 1 = Sem Dano), P(Dano) e tempo médio por imagem (ms)."""
    ys, ps = [], []
    t0, n = time.time(), 0
    for x, y in ds:
        verificar()
        ps.append(modelo(preprocessar(x), training=False).numpy().ravel())
        ys.append(y.numpy().ravel())
        n += len(y)
    ms = (time.time() - t0) / n * 1000
    y = np.concatenate(ys).astype(int)
    p_dano = 1 - np.concatenate(ps)
    return y, p_dano, ms


def metricas(y, p_dano, limiar=0.5):
    real_dano = (y == 0)
    prev_dano = (p_dano >= limiar)
    vp = int(np.sum(real_dano & prev_dano))
    fn = int(np.sum(real_dano & ~prev_dano))
    fp = int(np.sum(~real_dano & prev_dano))
    vn = int(np.sum(~real_dano & ~prev_dano))
    sens = vp / max(vp + fn, 1)
    prec = vp / max(vp + fp, 1)
    return {
        "VP": vp, "FN": fn, "FP": fp, "VN": vn,
        "acuracia": (vp + vn) / len(y),
        "sensibilidade": sens,
        "especificidade": vn / max(vn + fp, 1),
        "precisao": prec,
        "f1": 2 * prec * sens / max(prec + sens, 1e-9),
        "auc": float(roc_auc_score(real_dano, p_dano)),
    }


def _salvar(fig, saida, nome):
    fig.tight_layout()
    fig.savefig(os.path.join(saida, nome), dpi=180, transparent=True)
    plt.close(fig)


def graficos(resultados, saida):
    nomes = list(resultados)

    # 1. Acurácia de validação por época
    fig, ax = plt.subplots(figsize=(9, 5))
    for n in nomes:
        h = resultados[n]["historico"]["val_accuracy"]
        ax.plot(range(1, len(h) + 1), np.array(h) * 100, lw=2.5, color=CORES[n], label=n)
    ax.set_title("Acurácia de validação por época", loc="left", fontsize=16)
    ax.set_xlabel("Época"); ax.set_ylabel("Acurácia (%)")
    ax.grid(axis="y", color=GRID); ax.legend(frameon=False)
    _salvar(fig, saida, "curvas_validacao.png")

    # 2. Curvas ROC (com as probabilidades, não só com as previsões 0/1)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1.5, label="Acaso (AUC 0,5)")
    for n in nomes:
        r = resultados[n]
        fpr, tpr, _ = roc_curve(r["y"] == 0, r["p_dano"])
        ax.plot(fpr, tpr, lw=2.5, color=CORES[n], label=f"{n}  AUC {r['metricas']['auc']:.3f}")
    ax.set_title("Curva ROC", loc="left", fontsize=16)
    ax.set_xlabel("Taxa de falsos positivos"); ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.grid(color=GRID); ax.legend(frameon=False, loc="lower right")
    _salvar(fig, saida, "curvas_roc.png")

    # 3. Matrizes de confusão lado a lado
    fig, axs = plt.subplots(1, len(nomes), figsize=(5.2 * len(nomes), 4.8))
    for ax, n in zip(np.atleast_1d(axs), nomes):
        m = resultados[n]["metricas"]
        mat = np.array([[m["VP"], m["FN"]], [m["FP"], m["VN"]]])
        ax.imshow([[1, 0], [0, 1]], cmap=matplotlib.colors.ListedColormap(["#F0CACA", CORES[n]]))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, mat[i, j], ha="center", va="center", fontsize=26, fontweight="bold",
                        color="white" if i == j else INK)
        ax.set_xticks([0, 1], ["Dano", "Sem Dano"]); ax.set_yticks([0, 1], ["Dano", "Sem Dano"])
        ax.set_xlabel("Previsão"); ax.set_ylabel("Real")
        ax.set_title(n, fontsize=15)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    _salvar(fig, saida, "matrizes_confusao.png")

    # 4. Métricas lado a lado
    chaves = ["acuracia", "sensibilidade", "especificidade", "precisao", "f1", "auc"]
    rotulos = ["Acurácia", "Sensibilidade", "Especificidade", "Precisão", "F1", "AUC"]
    x = np.arange(len(chaves)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, n in enumerate(nomes):
        v = [resultados[n]["metricas"][k] * 100 for k in chaves]
        barras = ax.bar(x + (i - 0.5) * w, v, w * 0.92, color=CORES[n], label=n)
        ax.bar_label(barras, fmt="%.1f", fontsize=9, color=INK, padding=2)
    ax.set_xticks(x, rotulos); ax.set_ylim(50, 102)
    ax.set_ylabel("%"); ax.grid(axis="y", color=GRID)
    ax.set_title("Comparação de métricas no conjunto de teste", loc="left", fontsize=16)
    ax.legend(frameon=False, loc="lower right")
    _salvar(fig, saida, "comparacao_metricas.png")
