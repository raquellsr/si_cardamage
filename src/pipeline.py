"""Fluxo completo da comparação, usado pelo comparar.py (terminal) e pelo app.py (interface)."""
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime

from . import avaliar, dados, modelo_artigo, modelo_nosso
from .registro import verificar


@dataclass
class Config:
    dados: str = ""                 # pasta do dataset; vazio = baixa do Kaggle
    saida: str = "resultados"
    img: int = 256
    batch: int = 16
    porcentagem_treino: int = 100   # % das imagens de treino usadas (cada classe)
    modelos: tuple = ("artigo", "nosso")
    # VGG16 (réplica do artigo)
    epocas_artigo: int = 50
    lr_artigo: float = 1e-4
    dropout_artigo: float = 0.5
    # ResNet50 (modelo do grupo)
    epocas_cabeca: int = 10
    epocas_ajuste: int = 10
    lr_cabeca: float = 1e-3
    lr_ajuste: float = 1e-5
    dropout_nosso: float = 0.3
    aumento: bool = True
    paciencia: int = 4
    sem_pesos: bool = False         # True só para testes rápidos (sem baixar pesos ImageNet)


LINHAS = [("Acurácia", "acuracia", "{:.1%}"), ("Sensibilidade (dano detectado)", "sensibilidade", "{:.1%}"),
          ("Especificidade", "especificidade", "{:.1%}"), ("Precisão", "precisao", "{:.1%}"),
          ("F1-score", "f1", "{:.1%}"), ("AUC-ROC", "auc", "{:.3f}")]
GRAFICOS = ["comparacao_metricas.png", "curvas_validacao.png", "curvas_roc.png", "matrizes_confusao.png"]


def linhas_tabela(resultados):
    """Linhas da tabela comparativa: [(rótulo, [valor de cada modelo]), ...]."""
    nomes = list(resultados)
    linhas = [(rot, [fmt.format(resultados[n]["metricas"][k]) for n in nomes]) for rot, k, fmt in LINHAS]
    linhas.append(("VP / FN / FP / VN",
                   ["{VP} / {FN} / {FP} / {VN}".format(**resultados[n]["metricas"]) for n in nomes]))
    linhas.append(("Parâmetros (total)", [f"{resultados[n]['parametros']/1e6:.1f} mi" for n in nomes]))
    linhas.append(("Tempo de treino", [f"{resultados[n]['tempo_treino_s']/60:.1f} min" for n in nomes]))
    linhas.append(("Tempo por imagem", [f"{resultados[n]['ms_por_imagem']:.1f} ms" for n in nomes]))
    return linhas


def tabela(resultados):
    nomes = list(resultados)
    md = ["| Métrica | " + " | ".join(nomes) + " |", "|---|" + "---|" * len(nomes)]
    md += [f"| {rot} | " + " | ".join(vals) + " |" for rot, vals in linhas_tabela(resultados)]
    return "\n".join(md)


def executar(cfg: Config, log=print):
    os.makedirs(cfg.saida, exist_ok=True)
    pesos = None if cfg.sem_pesos else "imagenet"

    raiz = cfg.dados or dados.baixar_dataset()
    log(f"Dataset: {raiz}")
    tr, va, te = dados.carregar(raiz, img=cfg.img, batch=cfg.batch,
                               porcentagem_treino=cfg.porcentagem_treino, log=log)

    tarefas = []
    if "artigo" in cfg.modelos:
        tarefas.append((modelo_artigo, lambda: modelo_artigo.treinar(
            tr, va, cfg.img, cfg.epocas_artigo, cfg.lr_artigo, cfg.batch, cfg.dropout_artigo,
            pesos, cfg.saida, log)))
    if "nosso" in cfg.modelos:
        tarefas.append((modelo_nosso, lambda: modelo_nosso.treinar(
            tr, va, cfg.img, cfg.epocas_cabeca, cfg.epocas_ajuste, cfg.lr_cabeca, cfg.lr_ajuste,
            cfg.dropout_nosso, cfg.aumento, cfg.paciencia, pesos, cfg.saida, log)))
    if not tarefas:
        raise ValueError("Escolha pelo menos um modelo.")

    resultados = {}
    for mod, treino in tarefas:
        verificar()
        log(f"===== Treinando {mod.NOME} =====")
        modelo, hist, tempo = treino()
        y, p_dano, ms = avaliar.prever(modelo, mod.preprocessar, te)
        m = avaliar.metricas(y, p_dano)
        log(f"[{mod.NOME}] teste: acurácia {m['acuracia']:.1%} · AUC {m['auc']:.3f}")
        resultados[mod.NOME] = {
            "metricas": m, "historico": hist, "y": y, "p_dano": p_dano,
            "tempo_treino_s": tempo, "ms_por_imagem": ms,
            "parametros": int(modelo.count_params()),
        }

    avaliar.graficos(resultados, cfg.saida)
    md = tabela(resultados)
    with open(os.path.join(cfg.saida, "resultados.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    with open(os.path.join(cfg.saida, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump({"data": datetime.now().isoformat(timespec="minutes"), "dataset": raiz,
                   "config": asdict(cfg),
                   "resultados": {n: {k: v for k, v in r.items() if k not in ("y", "p_dano", "historico")}
                                  for n, r in resultados.items()}},
                  f, ensure_ascii=False, indent=2)
    log(f"Pronto! Resultados salvos em {cfg.saida}/")
    return resultados, md, [os.path.join(cfg.saida, g) for g in GRAFICOS]
