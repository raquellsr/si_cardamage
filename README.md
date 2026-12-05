# VGG16 × ResNet50 no reconhecimento de danos em veículos

Comparação entre o modelo do artigo **"Aplicações de Redes Neurais Convolucionais no Reconhecimento de Danos em Veículos"** (Brito, *Revista Foco*, v.16, n.10, 2023) e um modelo proposto pelo grupo, treinados e avaliados **no mesmo dataset, com a mesma divisão de dados**.

| | Modelo do artigo | Nosso modelo |
|---|---|---|
| Rede base | VGG16 (ImageNet), congelada | ResNet50 (ImageNet) |
| Entrada | 256×256×3 | 256×256×3 |
| Classificador | Flatten → Dense 256 (L2 0,01) → Dropout 0,5 → Sigmoide | GlobalAveragePooling → Dropout 0,3 → Sigmoide |
| Treino | Bottleneck features + SGD (lr 0,0001, momentum 0,9), 50 épocas | Fase 1: só o classificador (Adam 1e-3) · Fase 2: ajuste fino do bloco conv5 (Adam 1e-5) |
| Aumento de dados | Não | Espelhamento, rotação, zoom e contraste |
| Parada | 50 épocas fixas | EarlyStopping (paciência 4) |

## Dataset

[Car Damage Detection (Kaggle)](https://www.kaggle.com/datasets/anujms/car-damage-detection): classificação binária com as pastas `training/` e `validation/`, cada uma com `00-damage/` (dano) e `01-whole/` (sem dano). Os rótulos seguem o artigo: **0 = Dano, 1 = Sem Dano**.

- **Treino:** 85% da pasta `training/`
- **Validação interna:** 15% da pasta `training/`, usada só para escolher a melhor época
- **Teste:** a pasta `validation/` inteira (460 imagens, o mesmo tamanho usado no artigo), que nenhum modelo vê durante o treino

O download é automático (via `kagglehub`) na primeira execução.

## Como rodar

### Google Colab (recomendado, GPU grátis)

Abra `notebooks/comparacao_colab.ipynb` no Colab, ative a GPU (*Ambiente de execução → Alterar tipo → T4 GPU*) e rode as células.

### Na sua máquina

```bash
git clone https://github.com/SEU-USUARIO/comparacao-vgg16-resnet50.git
cd comparacao-vgg16-resnet50
pip install -r requirements.txt

python comparar.py              # roda tudo (baixa o dataset, treina os dois, gera gráficos)
python comparar.py --rapido     # 2 épocas em cada etapa, só para testar
python prever.py foto.jpg       # classifica uma foto com os dois modelos
```

Opções: `--dados PASTA` (dataset já baixado), `--saida PASTA`, `--img 224`, `--epocas-artigo 50`, `--epocas-cabeca 10`, `--epocas-ajuste 10`.

## O que sai em `resultados/`

| Arquivo | Conteúdo |
|---|---|
| `resultados.md` | Tabela comparativa: acurácia, sensibilidade, especificidade, precisão, F1, AUC, matriz, parâmetros e tempos |
| `resultados.json` | Os mesmos números em JSON |
| `curvas_validacao.png` | Acurácia de validação por época dos dois modelos |
| `curvas_roc.png` | Curvas ROC calculadas com as probabilidades |
| `matrizes_confusao.png` | Matrizes de confusão lado a lado |
| `comparacao_metricas.png` | Barras com todas as métricas |
| `modelo_vgg16.keras`, `modelo_resnet50.keras` | Modelos treinados (usados pelo `prever.py`) |

## Diferenças em relação ao código do artigo

A réplica (`src/modelo_artigo.py`) segue o artigo nos detalhes: mesma arquitetura, otimizador, taxa de aprendizado, regularização, épocas e lote. Mudamos só o que impedia uma comparação justa ou não funcionava:

1. **Checkpoint corrigido.** O artigo monitora `val_acc`, mas o Keras registra `val_accuracy`. Por isso o log do artigo mostra o aviso *"Can save best model only with val_acc available, skipping"*, e nenhum peso era salvo. Aqui monitoramos `val_accuracy`.
2. **Teste separado.** No artigo, a mesma validação serve para escolher a época e para reportar o resultado. Aqui a época é escolhida numa validação interna, e o resultado é medido num teste que o modelo nunca viu.
3. **Sem `np.delete` manual.** O `image_dataset_from_directory` lê imagens e rótulos juntos, então não é preciso remover rótulos à mão para igualar os arrays.
4. **ROC com probabilidades.** No artigo, a curva ROC foi feita com as previsões 0/1, o que gera um único ponto. Aqui ela usa a saída da sigmoide.

## Estrutura

```
├── comparar.py            # script principal
├── prever.py              # classifica uma foto
├── src/
│   ├── dados.py           # download e carregamento do dataset
│   ├── modelo_artigo.py   # VGG16, réplica do artigo
│   ├── modelo_nosso.py    # ResNet50, nosso modelo
│   └── avaliar.py         # métricas e gráficos
└── notebooks/
    └── comparacao_colab.ipynb
```

## Referência

BRITO, E. R. F. Aplicações de redes neurais convolucionais no reconhecimento de danos em veículos. *Revista Foco*, Curitiba, v. 16, n. 10, e3223, 2023. DOI: 10.54751/revistafoco.v16n10-003.
