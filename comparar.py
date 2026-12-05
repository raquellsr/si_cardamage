"""Compara o modelo do artigo (VGG16) com o nosso (ResNet50) no mesmo dataset.

Uso:
    python comparar.py                      # baixa o dataset do Kaggle e roda tudo
    python comparar.py --dados pasta/       # usa um dataset já baixado
    python comparar.py --rapido             # poucas épocas, só para testar
"""
import argparse
import json
import os

from src import avaliar, dados, modelo_artigo, modelo_nosso


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", help="pasta do dataset (se omitido, baixa do Kaggle)")
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--img", type=int, default=256, help="lado da imagem (artigo: 256)")
    ap.add_argument("--epocas-artigo", type=int, default=50)
    ap.add_argument("--epocas-cabeca", type=int, default=10)
    ap.add_argument("--epocas-ajuste", type=int, default=10)
    ap.add_argument("--rapido", action="store_true", help="2 épocas em cada etapa (teste)")
    ap.add_argument("--sem-pesos", action="store_true", help="não baixa pesos ImageNet (só para teste)")
    a = ap.parse_args()

    if a.rapido:
        a.epocas_artigo = a.epocas_cabeca = a.epocas_ajuste = 2
    pesos = None if a.sem_pesos else "imagenet"
    os.makedirs(a.saida, exist_ok=True)

    raiz = a.dados or dados.baixar_dataset()
    tr, va, te = dados.carregar(raiz, img=a.img)

    resultados = {}
    for mod, treino in [
        (modelo_artigo, lambda: modelo_artigo.treinar(tr, va, a.img, a.epocas_artigo, pesos, a.saida)),
        (modelo_nosso, lambda: modelo_nosso.treinar(tr, va, a.img, a.epocas_cabeca,
                                                    a.epocas_ajuste, pesos, a.saida)),
    ]:
        print(f"\n===== Treinando {mod.NOME} =====")
        modelo, hist, tempo = treino()
        y, p_dano, ms = avaliar.prever(modelo, mod.preprocessar, te)
        resultados[mod.NOME] = {
            "metricas": avaliar.metricas(y, p_dano),
            "historico": hist, "y": y, "p_dano": p_dano,
            "tempo_treino_s": tempo, "ms_por_imagem": ms,
            "parametros": int(modelo.count_params()),
            "treinaveis": int(sum(w.numpy().size for w in modelo.trainable_weights)),
        }

    avaliar.graficos(resultados, a.saida)

    # Tabela final
    linhas = [("Acurácia", "acuracia", "{:.1%}"), ("Sensibilidade (dano detectado)", "sensibilidade", "{:.1%}"),
              ("Especificidade", "especificidade", "{:.1%}"), ("Precisão", "precisao", "{:.1%}"),
              ("F1-score", "f1", "{:.1%}"), ("AUC-ROC", "auc", "{:.3f}")]
    nomes = list(resultados)
    md = ["| Métrica | " + " | ".join(nomes) + " |", "|---|" + "---|" * len(nomes)]
    for rot, k, fmt in linhas:
        md.append(f"| {rot} | " + " | ".join(fmt.format(resultados[n]["metricas"][k]) for n in nomes) + " |")
    md.append("| VP / FN / FP / VN | " + " | ".join(
        "{VP} / {FN} / {FP} / {VN}".format(**resultados[n]["metricas"]) for n in nomes) + " |")
    md.append("| Parâmetros (total) | " + " | ".join(f"{resultados[n]['parametros']/1e6:.1f} mi" for n in nomes) + " |")
    md.append("| Tempo de treino | " + " | ".join(f"{resultados[n]['tempo_treino_s']/60:.1f} min" for n in nomes) + " |")
    md.append("| Tempo por imagem | " + " | ".join(f"{resultados[n]['ms_por_imagem']:.1f} ms" for n in nomes) + " |")
    tabela = "\n".join(md)
    print("\n" + tabela)
    with open(os.path.join(a.saida, "resultados.md"), "w", encoding="utf-8") as f:
        f.write(tabela + "\n")
    with open(os.path.join(a.saida, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump({n: {k: v for k, v in r.items() if k not in ("y", "p_dano", "historico")}
                   for n, r in resultados.items()}, f, ensure_ascii=False, indent=2)
    print(f"\nGráficos e tabelas salvos em {a.saida}/")


if __name__ == "__main__":
    main()
