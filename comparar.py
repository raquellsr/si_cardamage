"""Compara o modelo do artigo (VGG16) com o nosso (ResNet50) no mesmo dataset, pelo terminal.

Uso:
    python comparar.py                      # baixa o dataset do Kaggle e roda tudo
    python comparar.py --dados pasta/       # usa um dataset já baixado
    python comparar.py --rapido             # poucas épocas, só para testar
    python comparar.py --epocas-artigo 20 --lr-cabeca 0.0005
    python comparar.py --pdf                # gera também resultados/relatorio.pdf

Para escolher os parâmetros com uma interface gráfica, use:  python app.py
"""
import argparse

from src import relatorio
from src.pipeline import Config, executar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", default="", help="pasta do dataset (se omitido, baixa do Kaggle)")
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--img", type=int, default=256, help="lado da imagem (artigo: 256)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--porcentagem-treino", type=int, default=100,
                    help="%% das imagens de treino usadas (1-100); o teste continua completo")
    ap.add_argument("--modelos", nargs="+", default=["artigo", "nosso"], choices=["artigo", "nosso"])
    ap.add_argument("--epocas-artigo", type=int, default=50)
    ap.add_argument("--lr-artigo", type=float, default=1e-4)
    ap.add_argument("--epocas-cabeca", type=int, default=10)
    ap.add_argument("--epocas-ajuste", type=int, default=10)
    ap.add_argument("--lr-cabeca", type=float, default=1e-3)
    ap.add_argument("--lr-ajuste", type=float, default=1e-5)
    ap.add_argument("--sem-aumento", action="store_true", help="desliga o aumento de dados da ResNet50")
    ap.add_argument("--rapido", action="store_true", help="2 épocas em cada etapa (teste)")
    ap.add_argument("--sem-pesos", action="store_true", help="não baixa pesos ImageNet (só para teste)")
    ap.add_argument("--pdf", action="store_true", help="gera o relatório relatorio.pdf na pasta de saída")
    a = ap.parse_args()

    cfg = Config(dados=a.dados, saida=a.saida, img=a.img, batch=a.batch,
                 porcentagem_treino=min(max(a.porcentagem_treino, 1), 100), modelos=tuple(a.modelos),
                 epocas_artigo=a.epocas_artigo, lr_artigo=a.lr_artigo,
                 epocas_cabeca=a.epocas_cabeca, epocas_ajuste=a.epocas_ajuste,
                 lr_cabeca=a.lr_cabeca, lr_ajuste=a.lr_ajuste, aumento=not a.sem_aumento,
                 sem_pesos=a.sem_pesos)
    if a.rapido:
        cfg.epocas_artigo = cfg.epocas_cabeca = cfg.epocas_ajuste = 2

    _, tabela, _ = executar(cfg)
    print("\n" + tabela)
    if a.pdf:
        print(f"\nRelatório PDF: {relatorio.gerar(a.saida)}")


if __name__ == "__main__":
    main()
