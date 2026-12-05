# VGG16 × ResNet50 no reconhecimento de danos em veículos

Comparação entre o modelo do artigo **"Aplicações de Redes Neurais Convolucionais no Reconhecimento de Danos em Veículos"** (Brito, *Revista Foco*, v.16, n.10, 2023) e um modelo proposto pelo grupo, treinados e avaliados **no mesmo dataset, com a mesma divisão de dados**.

| | VGG16 (modelo do artigo) | ResNet50 (modelo do grupo) |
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

Abra `notebooks/comparacao_colab.ipynb` no Colab (*Arquivo → Abrir notebook → GitHub → raquellsr/si_cardamage*), ative a GPU (*Ambiente de execução → Alterar tipo → T4 GPU*) e rode as células.

### Interface gráfica (escolher épocas e parâmetros)

```bash
python app.py            # abre em http://127.0.0.1:7860
python app.py --share    # gera também um link público (use no Colab)
```

- **Aba 1 · Configurações:** escolha os modelos, o tamanho da imagem, o lote, quantas imagens de treino usar (%), as épocas, as taxas de aprendizado, o dropout, o aumento de dados e a paciência do EarlyStopping. Os botões *Configuração do artigo* e *Teste rápido* preenchem tudo de uma vez.
- **Aba 2 · Treinamento:** inicia o treino com os valores da aba 1 e mostra o progresso época por época. O botão *Parar* interrompe o treino no próximo lote de imagens.
- **Aba 3 · Métricas e gráficos:** tabela comparativa e os 4 gráficos. Quando o treino termina, o botão *Exportar PDF* é liberado e gera `resultados/relatorio.pdf` para download.
- **Aba 4 · Testar uma foto:** envie uma foto e veja a probabilidade de dano segundo cada modelo. Ou clique em *Sortear foto do teste* (qualquer, só com dano ou só sem dano): a foto vem da pasta `validation/`, que nenhum modelo viu no treino, e a interface mostra a resposta certa e se cada modelo acertou.

### Pelo terminal

```bash
git clone https://github.com/raquellsr/si_cardamage.git
cd si_cardamage
pip install -r requirements.txt

python comparar.py              # roda tudo (baixa o dataset, treina os dois, gera gráficos)
python comparar.py --rapido     # 2 épocas em cada etapa, só para testar
python comparar.py --pdf        # também gera o relatório resultados/relatorio.pdf
python prever.py foto.jpg       # classifica uma foto com os dois modelos
```

Opções: `--dados PASTA`, `--saida PASTA`, `--img 224`, `--batch 16`, `--porcentagem-treino 30`, `--modelos artigo nosso`, `--epocas-artigo 50`, `--lr-artigo 0.0001`, `--epocas-cabeca 10`, `--epocas-ajuste 10`, `--lr-cabeca 0.001`, `--lr-ajuste 0.00001`, `--sem-aumento`, `--pdf`.

> **Python:** use a versão 3.10, 3.11 ou 3.12. O TensorFlow pode ainda não ter versão para Pythons mais novos.

## O que sai em `resultados/`

| Arquivo | Conteúdo |
|---|---|
| `resultados.md` | Tabela comparativa: acurácia, sensibilidade, especificidade, precisão, F1, AUC, matriz, parâmetros e tempos |
| `resultados.json` | Os mesmos números em JSON |
| `curvas_validacao.png` | Acurácia de validação por época dos dois modelos |
| `curvas_roc.png` | Curvas ROC calculadas com as probabilidades |
| `matrizes_confusao.png` | Matrizes de confusão lado a lado |
| `comparacao_metricas.png` | Barras com todas as métricas |
| `relatorio.pdf` | Relatório com data, configuração, tabela e os 4 gráficos, no visual dos slides (botão *Exportar PDF* ou `--pdf`) |
| `modelo_vgg16.keras`, `modelo_resnet50.keras` | Modelos treinados (usados pelo `prever.py`) |

## Diferenças em relação ao código do artigo

A réplica (`src/modelo_artigo.py`) segue o artigo nos detalhes: mesma arquitetura, otimizador, taxa de aprendizado, regularização, épocas e lote. Mudamos só o que impedia uma comparação justa ou não funcionava:

1. **Checkpoint corrigido.** O artigo monitora `val_acc`, mas o Keras registra `val_accuracy`. Por isso o log do artigo mostra o aviso *"Can save best model only with val_acc available, skipping"*, e nenhum peso era salvo. Aqui monitoramos `val_accuracy`.
2. **Teste separado.** No artigo, a mesma validação serve para escolher a época e para reportar o resultado. Aqui a época é escolhida numa validação interna, e o resultado é medido num teste que o modelo nunca viu.
3. **Sem `np.delete` manual.** O `image_dataset_from_directory` lê imagens e rótulos juntos, então não é preciso remover rótulos à mão para igualar os arrays.
4. **ROC com probabilidades.** No artigo, a curva ROC foi feita com as previsões 0/1, o que gera um único ponto. Aqui ela usa a saída da sigmoide.

## Estrutura

```
├── app.py                 # interface gráfica (Gradio)
├── comparar.py            # mesmo fluxo, pelo terminal
├── prever.py              # classifica uma foto pelo terminal
├── src/
│   ├── pipeline.py        # fluxo completo: dados → treino → métricas → gráficos
│   ├── dados.py           # download e carregamento do dataset
│   ├── modelo_artigo.py   # VGG16, réplica do artigo
│   ├── modelo_nosso.py    # ResNet50, nosso modelo
│   ├── avaliar.py         # métricas, gráficos e cores da apresentação
│   ├── relatorio.py       # relatório em PDF
│   └── registro.py        # log das épocas
└── notebooks/
    └── comparacao_colab.ipynb
```

## Referência

BRITO, E. R. F. Aplicações de redes neurais convolucionais no reconhecimento de danos em veículos. *Revista Foco*, Curitiba, v. 16, n. 10, e3223, 2023. DOI: 10.54751/revistafoco.v16n10-003.
