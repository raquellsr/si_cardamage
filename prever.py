"""Classifica uma foto com os modelos treinados.

Uso:
    python prever.py foto_do_carro.jpg
"""
import os
import sys

import numpy as np
from tensorflow import keras

MODELOS = {
    "VGG16 (artigo)": ("resultados/modelo_vgg16.keras", keras.applications.vgg16.preprocess_input),
    "ResNet50 (nosso)": ("resultados/modelo_resnet50.keras", keras.applications.resnet50.preprocess_input),
}


def main(caminho_img):
    for nome, (arquivo, prep) in MODELOS.items():
        if not os.path.exists(arquivo):
            print(f"{nome}: modelo não encontrado ({arquivo}). Rode comparar.py antes.")
            continue
        modelo = keras.models.load_model(arquivo)
        lado = modelo.input_shape[1]
        img = keras.utils.load_img(caminho_img, target_size=(lado, lado))
        x = prep(np.expand_dims(keras.utils.img_to_array(img), 0))
        p_dano = 1 - float(modelo(x, training=False)[0, 0])
        rotulo = "DANO" if p_dano >= 0.5 else "SEM DANO"
        print(f"{nome:18s} -> {rotulo:8s} (probabilidade de dano: {p_dano:.1%})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
