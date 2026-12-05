"""Interface gráfica da comparação VGG16 (artigo) × ResNet50 (nosso).

Uso:
    python app.py            # abre em http://127.0.0.1:7860
    python app.py --share    # gera também um link público (use no Google Colab)
"""
import argparse
import os
import threading
import time

import gradio as gr
import numpy as np
from tensorflow import keras

from src.pipeline import Config, executar

ARGS = None
NOMES = {"VGG16 (artigo)": "artigo", "ResNet50 (nosso)": "nosso"}
ARQUIVOS = {
    "VGG16 (artigo)": ("modelo_vgg16.keras", keras.applications.vgg16.preprocess_input),
    "ResNet50 (nosso)": ("modelo_resnet50.keras", keras.applications.resnet50.preprocess_input),
}
LRS = [("0,01", 1e-2), ("0,001", 1e-3), ("0,0005", 5e-4), ("0,0001", 1e-4), ("0,00001", 1e-5)]
_modelos_carregados = {}

ARTIGO = dict(modelos=list(NOMES), img=256, batch=16, ep_art=50, lr_art=1e-4, drop_art=0.5,
              ep_cab=10, ep_aj=10, lr_cab=1e-3, lr_aj=1e-5, drop_nosso=0.3, aumento=True, paciencia=4)
RAPIDO = dict(ARTIGO, img=128, ep_art=3, ep_cab=2, ep_aj=2)


# ----------------------------------------------------------------------------- treino
def treinar(modelos, img, batch, ep_art, lr_art, drop_art, ep_cab, ep_aj, lr_cab, lr_aj,
            drop_nosso, aumento, paciencia, pasta):
    if not modelos:
        yield "Escolha pelo menos um modelo.", "", []
        return
    cfg = Config(dados=pasta.strip(), saida=ARGS.saida, img=int(img), batch=int(batch),
                 modelos=tuple(NOMES[m] for m in modelos),
                 epocas_artigo=int(ep_art), lr_artigo=float(lr_art), dropout_artigo=float(drop_art),
                 epocas_cabeca=int(ep_cab), epocas_ajuste=int(ep_aj),
                 lr_cabeca=float(lr_cab), lr_ajuste=float(lr_aj), dropout_nosso=float(drop_nosso),
                 aumento=bool(aumento), paciencia=int(paciencia), sem_pesos=ARGS.sem_pesos)

    linhas, estado = [], {}
    log = linhas.append

    def rodar():
        try:
            estado["res"] = executar(cfg, log)
        except Exception as e:  # mostra o erro na interface em vez de travar
            estado["erro"] = e
            log(f"ERRO: {e}")

    t0 = time.time()
    th = threading.Thread(target=rodar, daemon=True)
    th.start()
    while th.is_alive():
        time.sleep(1)
        yield f"⏱ {time.time() - t0:.0f}s\n" + "\n".join(linhas[-300:]), gr.update(), gr.update()

    texto = f"⏱ {time.time() - t0:.0f}s\n" + "\n".join(linhas)
    if "res" in estado:
        _modelos_carregados.clear()
        _, md, imgs = estado["res"]
        yield texto, md, [i for i in imgs if os.path.exists(i)]
    else:
        yield texto, f"**Erro:** {estado.get('erro')}", []


# ----------------------------------------------------------------------------- previsão
def _carregar(nome):
    if nome not in _modelos_carregados:
        arq = os.path.join(ARGS.saida, ARQUIVOS[nome][0])
        _modelos_carregados[nome] = keras.models.load_model(arq) if os.path.exists(arq) else None
    return _modelos_carregados[nome]


def classificar(imagem):
    saidas = []
    for nome, (_, prep) in ARQUIVOS.items():
        modelo = _carregar(nome) if imagem is not None else None
        if modelo is None:
            saidas.append(None)
            continue
        lado = modelo.input_shape[1]
        x = np.asarray(imagem.convert("RGB").resize((lado, lado)), dtype="float32")[None]
        p_sem_dano = float(modelo(prep(x), training=False)[0, 0])
        saidas.append({"Dano": 1 - p_sem_dano, "Sem dano": p_sem_dano})
    aviso = "" if any(saidas) else "Treine os modelos na primeira aba antes de classificar."
    return (*saidas, aviso)


# ----------------------------------------------------------------------------- interface
TEMA = gr.themes.Soft(primary_hue="purple", secondary_hue="pink",
                      font=[gr.themes.GoogleFont("Fira Sans"), "sans-serif"])


def interface():
    with gr.Blocks(title="VGG16 × ResNet50 · Danos em veículos", theme=TEMA) as demo:
        gr.Markdown("# VGG16 (artigo) × ResNet50 (nosso)\n"
                    "Reconhecimento de danos em veículos · dataset *Car Damage Detection* (Kaggle)")

        with gr.Tab("1 · Treinar e comparar"):
            with gr.Row():
                with gr.Column(scale=1):
                    modelos = gr.CheckboxGroup(list(NOMES), value=list(NOMES), label="Modelos")
                    with gr.Row():
                        b_artigo = gr.Button("Configuração do artigo", size="sm")
                        b_rapido = gr.Button("Teste rápido", size="sm")
                    with gr.Group():
                        gr.Markdown("**Geral**")
                        img = gr.Radio([128, 224, 256], value=256, label="Tamanho da imagem (px)")
                        batch = gr.Radio([8, 16, 32], value=16, label="Imagens por lote")
                    with gr.Accordion("VGG16 (artigo)", open=True):
                        ep_art = gr.Slider(1, 100, value=50, step=1, label="Épocas")
                        lr_art = gr.Dropdown(LRS, value=1e-4, label="Taxa de aprendizado (SGD)")
                        drop_art = gr.Slider(0, 0.8, value=0.5, step=0.1, label="Dropout")
                    with gr.Accordion("ResNet50 (nosso)", open=True):
                        ep_cab = gr.Slider(0, 30, value=10, step=1, label="Épocas · fase 1 (só classificador)")
                        ep_aj = gr.Slider(0, 30, value=10, step=1, label="Épocas · fase 2 (ajuste fino conv5)")
                        lr_cab = gr.Dropdown(LRS, value=1e-3, label="Taxa de aprendizado · fase 1 (Adam)")
                        lr_aj = gr.Dropdown(LRS, value=1e-5, label="Taxa de aprendizado · fase 2 (Adam)")
                        drop_nosso = gr.Slider(0, 0.8, value=0.3, step=0.1, label="Dropout")
                        aumento = gr.Checkbox(value=True, label="Aumento de dados (espelho, rotação, zoom, contraste)")
                        paciencia = gr.Slider(0, 10, value=4, step=1, label="Paciência do EarlyStopping (0 = desliga)")
                    pasta = gr.Textbox(label="Pasta do dataset (vazio = baixa do Kaggle)", placeholder="opcional")
                    botao = gr.Button("▶ Treinar", variant="primary", size="lg")
                with gr.Column(scale=2):
                    progresso = gr.Textbox(label="Progresso", lines=14, max_lines=14, autoscroll=True)
                    tabela = gr.Markdown()
                    galeria = gr.Gallery(label="Gráficos", columns=2, height="auto", object_fit="contain")

            campos = [modelos, img, batch, ep_art, lr_art, drop_art, ep_cab, ep_aj, lr_cab, lr_aj,
                      drop_nosso, aumento, paciencia]
            preset = lambda p: [p[k] for k in ARTIGO]
            b_artigo.click(lambda: preset(ARTIGO), outputs=campos)
            b_rapido.click(lambda: preset(RAPIDO), outputs=campos)
            botao.click(treinar, inputs=campos + [pasta], outputs=[progresso, tabela, galeria])

        with gr.Tab("2 · Testar uma foto"):
            with gr.Row():
                foto = gr.Image(type="pil", label="Foto do carro", height=360)
                with gr.Column():
                    s_vgg = gr.Label(label="VGG16 (artigo)", num_top_classes=2)
                    s_res = gr.Label(label="ResNet50 (nosso)", num_top_classes=2)
                    aviso = gr.Markdown()
            gr.Button("Classificar", variant="primary").click(
                classificar, inputs=foto, outputs=[s_vgg, s_res, aviso])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="gera link público (Colab)")
    ap.add_argument("--porta", type=int, default=7860)
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--sem-pesos", action="store_true", help="não baixa pesos ImageNet (só teste)")
    ARGS = ap.parse_args()
    interface().queue().launch(share=ARGS.share, server_port=ARGS.porta)
