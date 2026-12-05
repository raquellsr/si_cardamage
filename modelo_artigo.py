"""Réplica do modelo do artigo (Brito, Revista Foco, 2023).

VGG16 pré-treinada na ImageNet, congelada, sem o topo denso. As características
(8x8x512) são extraídas uma vez (bottleneck features) e um classificador pequeno
é treinado em cima delas:
    Flatten -> Dense 256 ReLU (L2 0,01) -> Dropout 0,5 -> Dense 1 sigmoide
    SGD (lr 0,0001, momentum 0,9), binary crossentropy, 50 épocas, lotes de 16.

Única correção em relação ao artigo: o ModelCheckpoint monitora 'val_accuracy'
(no artigo estava 'val_acc', e por isso o Keras não salvava nenhum peso).
"""
import os
import time

import numpy as np
from tensorflow import keras

NOME = "VGG16 (artigo)"
preprocessar = keras.applications.vgg16.preprocess_input


def _extrair(base, ds):
    """Passa cada imagem uma única vez pela VGG16 e guarda a saída (bottleneck features)."""
    X, Y = [], []
    for x, y in ds:
        X.append(base(preprocessar(x), training=False).numpy())
        Y.append(y.numpy())
    return np.concatenate(X), np.concatenate(Y)


def treinar(tr, va, img=256, epocas=50, pesos="imagenet", saida="resultados"):
    base = keras.applications.VGG16(weights=pesos, include_top=False,
                                    input_shape=(img, img, 3))
    base.trainable = False

    t0 = time.time()
    Xtr, ytr = _extrair(base, tr)
    Xva, yva = _extrair(base, va)
    print(f"[artigo] características extraídas: treino {Xtr.shape}, validação {Xva.shape}")

    top = keras.Sequential([
        keras.Input(Xtr.shape[1:]),
        keras.layers.Flatten(),
        keras.layers.Dense(256, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(0.01)),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(1, activation="sigmoid"),
    ], name="classificador_artigo")
    top.compile(optimizer=keras.optimizers.SGD(learning_rate=1e-4, momentum=0.9),
                loss="binary_crossentropy", metrics=["accuracy"])

    caminho = os.path.join(saida, "pesos_artigo.weights.h5")
    ckpt = keras.callbacks.ModelCheckpoint(caminho, monitor="val_accuracy",
                                           save_best_only=True, save_weights_only=True)
    hist = top.fit(Xtr, ytr, epochs=epocas, batch_size=16,
                   validation_data=(Xva, yva), callbacks=[ckpt], verbose=2)
    top.load_weights(caminho)
    tempo = time.time() - t0

    # Modelo completo (VGG16 + classificador) para avaliação e previsão
    entrada = keras.Input((img, img, 3))
    modelo = keras.Model(entrada, top(base(entrada, training=False)), name="vgg16_artigo")
    modelo.save(os.path.join(saida, "modelo_vgg16.keras"))
    return modelo, hist.history, tempo
