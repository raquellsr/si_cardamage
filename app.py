"""Interface gráfica da comparação VGG16 × ResNet50.

Uso:
    python app.py            # abre em http://127.0.0.1:7860
    python app.py --share    # gera também um link público (use no Google Colab)
"""
import argparse
import json
import os
import random
import threading
import time

import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras

from src import dados, relatorio
from src.avaliar import CORAL, CREME, GRADE, LILAS, MENTA, ROSA, ROXO
from src.pipeline import Config, executar
from src.registro import PARAR, Interrompido

ARGS = None
NOMES = {"VGG16": "artigo", "ResNet50": "nosso"}
ARQUIVOS = {
    "VGG16": ("modelo_vgg16.keras", keras.applications.vgg16.preprocess_input),
    "ResNet50": ("modelo_resnet50.keras", keras.applications.resnet50.preprocess_input),
}
LRS = [("0,01", 1e-2), ("0,001", 1e-3), ("0,0005", 5e-4), ("0,0001", 1e-4), ("0,00001", 1e-5)]
_modelos_carregados = {}

ARTIGO = dict(modelos=list(NOMES), img=256, batch=16, pct=100, ep_art=50, lr_art=1e-4, drop_art=0.5,
              ep_cab=10, ep_aj=10, lr_cab=1e-3, lr_aj=1e-5, drop_nosso=0.3, aumento=True, paciencia=4)
RAPIDO = dict(ARTIGO, img=128, pct=25, ep_art=3, ep_cab=2, ep_aj=2)


# ----------------------------------------------------------------------------- treino
def treinar(modelos, img, batch, pct, ep_art, lr_art, drop_art, ep_cab, ep_aj, lr_cab, lr_aj,
            drop_nosso, aumento, paciencia, pasta):
    if not modelos:
        yield "Escolha pelo menos um modelo na aba 1 · Configurações.", "", [], gr.update(), gr.update()
        return
    cfg = Config(dados=pasta.strip(), saida=ARGS.saida, img=int(img), batch=int(batch),
                 porcentagem_treino=int(pct), modelos=tuple(NOMES[m] for m in modelos),
                 epocas_artigo=int(ep_art), lr_artigo=float(lr_art), dropout_artigo=float(drop_art),
                 epocas_cabeca=int(ep_cab), epocas_ajuste=int(ep_aj),
                 lr_cabeca=float(lr_cab), lr_ajuste=float(lr_aj), dropout_nosso=float(drop_nosso),
                 aumento=bool(aumento), paciencia=int(paciencia), sem_pesos=ARGS.sem_pesos)

    linhas, estado = [], {}
    log = linhas.append

    def rodar():
        try:
            estado["res"] = executar(cfg, log)
        except Interrompido as e:
            estado["parado"] = e
            log(f"■ {e}")
        except Exception as e:  # mostra o erro na interface em vez de travar
            estado["erro"] = e
            log(f"ERRO: {e}")

    PARAR.clear()
    t0 = time.time()
    yield "Preparando...", "Treinando... acompanhe na aba **2 · Treinamento**.", [], gr.update(interactive=False), None
    th = threading.Thread(target=rodar, daemon=True)
    th.start()
    while th.is_alive():
        time.sleep(1)
        yield f"⏱ {time.time() - t0:.0f}s\n" + "\n".join(linhas[-300:]), gr.update(), gr.update(), gr.update(), gr.update()

    texto = f"⏱ {time.time() - t0:.0f}s\n" + "\n".join(linhas)
    _modelos_carregados.clear()       # os arquivos dos modelos podem ter mudado
    if "parado" in estado:
        yield (texto, "Treino interrompido antes do fim. Treine de novo para ver os resultados.",
               [], gr.update(interactive=False), None)
    elif "res" in estado:
        _, md, imgs = estado["res"]
        texto += "\n\n✔ Pronto! Veja a tabela e os gráficos na aba 3 · Métricas e gráficos."
        yield texto, md, [i for i in imgs if os.path.exists(i)], gr.update(interactive=True), None
    else:
        yield texto, f"**Erro:** {estado.get('erro')}", [], gr.update(interactive=False), None


def parar():
    PARAR.set()
    gr.Info("Parando... o treino para no próximo lote de imagens.")


def exportar_pdf():
    return relatorio.gerar(ARGS.saida)


# ----------------------------------------------------------------------------- previsão
def _carregar(nome):
    if nome not in _modelos_carregados:
        arq = os.path.join(ARGS.saida, ARQUIVOS[nome][0])
        _modelos_carregados[nome] = keras.models.load_model(arq) if os.path.exists(arq) else None
    return _modelos_carregados[nome]


def classificar(imagem, real=None):
    """`real` é o rótulo verdadeiro ("Dano"/"Sem dano") quando a foto veio do conjunto de teste."""
    saidas, notas = [], []
    for nome, (_, prep) in ARQUIVOS.items():
        modelo = _carregar(nome) if imagem is not None else None
        if modelo is None:
            saidas.append(None)
            continue
        lado = modelo.input_shape[1]
        x = np.asarray(imagem.convert("RGB").resize((lado, lado)), dtype="float32")[None]
        p_sem_dano = float(modelo(prep(x), training=False)[0, 0])
        saidas.append({"Dano": 1 - p_sem_dano, "Sem dano": p_sem_dano})
        if real:
            previsto = "Dano" if p_sem_dano < 0.5 else "Sem dano"
            notas.append(f"**{nome}:** " + ("✔ acertou" if previsto == real else f"✘ errou (disse {previsto})"))
    if not any(saidas):
        aviso = "Treine os modelos na aba 2 · Treinamento antes de classificar."
    elif real:
        aviso = f"Resposta certa: **{real}**\n\n" + "  \n".join(notas)
    else:
        aviso = ""
    return (*saidas, aviso)


# ----------------------------------------------------------------------------- foto do teste
ROTULOS = {"00-damage": "Dano", "01-whole": "Sem dano"}


def _pasta_teste(pasta):
    """Pasta validation/ do dataset: a pasta da aba 1, a do último treino ou a do Kaggle."""
    raiz = pasta.strip()
    if not raiz:
        try:
            with open(os.path.join(ARGS.saida, "resultados.json"), encoding="utf-8") as f:
                raiz = json.load(f).get("dataset", "")
        except (OSError, ValueError):
            raiz = ""
    if not raiz or not os.path.isdir(raiz):
        raiz = dados.baixar_dataset()
    return dados.localizar_pastas(raiz)[1]


def sortear(classe, pasta):
    """Sorteia uma foto do conjunto de teste, que nenhum modelo viu no treino."""
    try:
        teste = _pasta_teste(pasta)
    except Exception as e:
        raise gr.Error(f"Não encontrei o dataset: {e}")
    pastas = [c for c, r in ROTULOS.items() if classe in ("Qualquer", r)]
    fotos = [(os.path.join(teste, c, f), ROTULOS[c]) for c in pastas
             for f in sorted(os.listdir(os.path.join(teste, c)))]
    caminho, real = random.choice(fotos)
    return Image.open(caminho).convert("RGB"), real, f"Foto do teste: `{os.path.basename(caminho)}`"


# ----------------------------------------------------------------------------- interface
# Visual dos slides: fundo creme quadriculado, barra lateral roxa, títulos coral, cards rosa
TEMA = gr.themes.Soft(primary_hue="purple", secondary_hue="pink", neutral_hue="stone",
                      font=[gr.themes.GoogleFont("Fira Sans"), "sans-serif"]).set(
    body_background_fill=CREME, body_text_color=ROXO, body_text_color_subdued="#8A7FA0",
    background_fill_primary=CREME, background_fill_secondary=ROSA,
    block_background_fill=ROSA, block_border_color=ROSA, block_border_width="0px",
    block_radius="16px", container_radius="16px", block_shadow="none",
    block_label_text_color=ROXO, block_label_background_fill=ROSA, block_title_text_color=ROXO,
    input_background_fill=CREME, input_radius="10px", border_color_primary=GRADE,
    button_primary_background_fill=LILAS, button_primary_background_fill_hover="#6A58A6",
    button_primary_text_color="white",
    button_secondary_background_fill=MENTA, button_secondary_background_fill_hover="#78C9B4",
    button_secondary_text_color=ROXO, button_cancel_background_fill=CORAL,
    button_cancel_background_fill_hover="#D26755", button_cancel_text_color="white",
    button_cancel_border_color=CORAL,button_large_radius="14px", button_small_radius="12px",
    color_accent=LILAS, color_accent_soft=GRADE, slider_color=LILAS,
    checkbox_background_color_selected=LILAS, checkbox_border_color_selected=LILAS,
    checkbox_label_background_fill=CREME, checkbox_label_background_fill_hover=GRADE,
    checkbox_label_background_fill_selected=LILAS, checkbox_label_text_color_selected="white",
    checkbox_label_border_color=GRADE, link_text_color=CORAL,
    table_even_background_fill=CREME, table_odd_background_fill=ROSA,
)

CSS = f"""
gradio-app, .gradio-container {{
    background-color: {CREME} !important;
    background-image: linear-gradient({GRADE} 1px, transparent 1px),
                      linear-gradient(90deg, {GRADE} 1px, transparent 1px) !important;
    background-size: 80px 80px !important;
    background-attachment: fixed !important;
}}
.gradio-container {{ padding-right: 84px !important; }}
body::after {{                        /* barra lateral roxa com ||| no topo */
    content: "|||"; position: fixed; top: 0; right: 0; width: 56px; height: 100vh;
    box-sizing: border-box; padding-top: 22px; background: {ROXO}; color: {CREME};
    font: 700 22px 'Fira Sans', sans-serif; letter-spacing: 1px; text-align: center;
    z-index: 1000; pointer-events: none;
}}
.gradio-container h1, .gradio-container h2, .gradio-container h3 {{
    color: {CORAL} !important; text-shadow: 2px 2px 0 #C9BDEB; font-weight: 700;
}}
.gradio-container, .gradio-container .prose {{ color: {ROXO}; }}
button[role="tab"] {{ color: {ROXO} !important; font-weight: 500; }}
button[role="tab"][aria-selected="true"] {{ color: {CORAL} !important; border-color: {CORAL} !important; }}
.botao-coral {{ background: {CORAL} !important; color: white !important; }}
.botao-coral:hover {{ background: #D26755 !important; }}
.tabela table {{ background: {ROSA}; border-radius: 16px; overflow: hidden; border: none; }}
.tabela th {{ color: {CORAL}; background: {ROSA}; }}
.tabela td, .tabela th {{ border-color: {CREME} !important; }}
"""

# a paleta é clara: força o modo claro mesmo se o sistema estiver no escuro
JS_CLARO = """() => {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'light') {
        url.searchParams.set('__theme', 'light');
        window.location.href = url.href;
    }
}"""


def interface():
    with gr.Blocks(title="VGG16 × ResNet50 · Danos em veículos") as demo:
        gr.Markdown("# VGG16 × ResNet50\n"
                    "Reconhecimento de danos em veículos · dataset *Car Damage Detection* (Kaggle)")

        with gr.Tab("1 · Configurações"):
            gr.Markdown("### Modelos e parâmetros\n"
                        "Escolha os valores aqui e depois vá para a aba **2 · Treinamento**.")
            with gr.Row(equal_height=True):
                modelos = gr.CheckboxGroup(list(NOMES), value=list(NOMES), label="Modelos", scale=2)
                with gr.Column(scale=1):
                    b_artigo = gr.Button("Configuração do artigo", size="sm")
                    b_rapido = gr.Button("Teste rápido", size="sm")
            with gr.Row():
                with gr.Column():
                    with gr.Group():
                        gr.Markdown("**Geral**")
                        img = gr.Radio([128, 224, 256], value=256, label="Tamanho da imagem (px)")
                        batch = gr.Radio([8, 16, 32], value=16, label="Imagens por lote")
                        pct = gr.Slider(5, 100, value=100, step=5, label="Imagens de treino usadas (%)",
                                        info="Mesma fração de cada classe. O teste usa sempre todas as imagens.")
                        pasta = gr.Textbox(label="Pasta do dataset (vazio = baixa do Kaggle)",
                                           placeholder="opcional")
                with gr.Column():
                    with gr.Accordion("VGG16", open=True):
                        ep_art = gr.Slider(1, 100, value=50, step=1, label="Épocas")
                        lr_art = gr.Dropdown(LRS, value=1e-4, label="Taxa de aprendizado (SGD)")
                        drop_art = gr.Slider(0, 0.8, value=0.5, step=0.1, label="Dropout")
                with gr.Column():
                    with gr.Accordion("ResNet50", open=True):
                        ep_cab = gr.Slider(0, 30, value=10, step=1, label="Épocas · fase 1 (só classificador)")
                        ep_aj = gr.Slider(0, 30, value=10, step=1, label="Épocas · fase 2 (ajuste fino conv5)")
                        lr_cab = gr.Dropdown(LRS, value=1e-3, label="Taxa de aprendizado · fase 1 (Adam)")
                        lr_aj = gr.Dropdown(LRS, value=1e-5, label="Taxa de aprendizado · fase 2 (Adam)")
                        drop_nosso = gr.Slider(0, 0.8, value=0.3, step=0.1, label="Dropout")
                        aumento = gr.Checkbox(value=True, label="Aumento de dados (espelho, rotação, zoom, contraste)")
                        paciencia = gr.Slider(0, 10, value=4, step=1, label="Paciência do EarlyStopping (0 = desliga)")

        with gr.Tab("2 · Treinamento"):
            gr.Markdown("### Treinamento\nUsa os valores da aba **1 · Configurações**. "
                        "Quando terminar, os resultados aparecem na aba **3 · Métricas e gráficos**.")
            botao = gr.Button("▶ Treinar", variant="primary", size="lg")
            botao_parar = gr.Button("■ Parar", variant="stop", size="lg")
            progresso = gr.Textbox(label="Progresso", lines=22, max_lines=22, autoscroll=True)

        with gr.Tab("3 · Métricas e gráficos"):
            tabela = gr.Markdown("Treine os modelos na aba **2 · Treinamento** para ver os resultados.",
                                 elem_classes="tabela")
            galeria = gr.Gallery(label="Gráficos", columns=2, height="auto", object_fit="contain")
            with gr.Row():
                botao_pdf = gr.Button("Exportar PDF", interactive=False, elem_classes="botao-coral")
            arquivo_pdf = gr.File(label="Relatório (PDF)", interactive=False)

        campos = [modelos, img, batch, pct, ep_art, lr_art, drop_art, ep_cab, ep_aj, lr_cab, lr_aj,
                  drop_nosso, aumento, paciencia]
        preset = lambda p: [p[k] for k in ARTIGO]
        b_artigo.click(lambda: preset(ARTIGO), outputs=campos)
        b_rapido.click(lambda: preset(RAPIDO), outputs=campos)
        botao.click(treinar, inputs=campos + [pasta],
                    outputs=[progresso, tabela, galeria, botao_pdf, arquivo_pdf])
        botao_parar.click(parar, queue=False)     # fora da fila: funciona com o treino rodando
        botao_pdf.click(exportar_pdf, outputs=arquivo_pdf)

        with gr.Tab("4 · Testar uma foto"):
            gr.Markdown("Envie uma foto sua **ou** sorteie uma do conjunto de teste: são fotos que "
                        "nenhum modelo viu no treino, e aí dá para conferir se cada um acertou.")
            real = gr.State(None)                 # rótulo verdadeiro da foto sorteada
            with gr.Row():
                with gr.Column():
                    foto = gr.Image(type="pil", label="Foto do carro", height=360)
                    with gr.Group():
                        classe = gr.Radio(["Qualquer", "Dano", "Sem dano"], value="Qualquer",
                                          label="Sortear foto do teste")
                        b_sortear = gr.Button("🎲 Sortear foto do teste")
                    origem = gr.Markdown()
                with gr.Column():
                    s_vgg = gr.Label(label="VGG16", num_top_classes=2)
                    s_res = gr.Label(label="ResNet50", num_top_classes=2)
                    aviso = gr.Markdown()
            gr.Button("Classificar", variant="primary").click(
                classificar, inputs=[foto, real], outputs=[s_vgg, s_res, aviso])
            # foto enviada pelo usuário: não sabemos a resposta certa
            foto.upload(lambda: (None, ""), outputs=[real, origem])
            b_sortear.click(sortear, inputs=[classe, pasta], outputs=[foto, real, origem]).then(
                classificar, inputs=[foto, real], outputs=[s_vgg, s_res, aviso])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="gera link público (Colab)")
    ap.add_argument("--porta", type=int, default=7860)
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--sem-pesos", action="store_true", help="não baixa pesos ImageNet (só teste)")
    ARGS = ap.parse_args()
    interface().queue().launch(share=ARGS.share, server_port=ARGS.porta, theme=TEMA, css=CSS, js=JS_CLARO)
