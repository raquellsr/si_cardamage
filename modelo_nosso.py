"""Nosso modelo: ResNet50 com aumento de dados e ajuste fino.

Diferenças em relação ao artigo:
    - ResNet50 (conexões residuais, ~23,6 mi de parâmetros na base, contra 14,7 mi da VGG16)
    - GlobalAveragePooling no lugar do Flatten (classificador com ~2 mil parâmetros,
      contra ~8,4 mi do Dense 256 sobre 32.768 valores)
    - Aumento de dados (espelhamento, rotação, zoom e contraste)
    - Duas fases: (1) treina só o classificador com Adam; (2) descongela o último
      bloco (conv5) e ajusta com taxa de aprendizado bem baixa
    - EarlyStopping para parar quando a validação não melhora
"""
import os
import time

from tensorflow import keras

NOME = "ResNet50 (nosso)"
preprocessar = keras.applications.resnet50.preprocess_input

aumento = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.05),
    keras.layers.RandomZoom(0.1),
    keras.layers.RandomContrast(0.1),
], name="aumento_de_dados")


def _juntar(h1, h2):
    return {k: h1.get(k, []) + h2.get(k, []) for k in set(h1) | set(h2)}


def treinar(tr, va, img=256, epocas_cabeca=10, epocas_ajuste=10,
            pesos="imagenet", saida="resultados"):
    tr_aum = tr.map(lambda x, y: (preprocessar(aumento(x, training=True)), y))
    va_pre = va.map(lambda x, y: (preprocessar(x), y))

    base = keras.applications.ResNet50(weights=pesos, include_top=False,
                                       input_shape=(img, img, 3))
    base.trainable = False

    entrada = keras.Input((img, img, 3))
    x = base(entrada, training=False)          # BatchNorm sempre em modo inferência
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    saida_sig = keras.layers.Dense(1, activation="sigmoid")(x)
    modelo = keras.Model(entrada, saida_sig, name="resnet50_nosso")

    caminho = os.path.join(saida, "pesos_resnet50.weights.h5")
    cbs = [
        keras.callbacks.ModelCheckpoint(caminho, monitor="val_accuracy",
                                        save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                      restore_best_weights=True),
    ]

    t0 = time.time()
    # Fase 1: só o classificador
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="binary_crossentropy", metrics=["accuracy"])
    h1 = modelo.fit(tr_aum, validation_data=va_pre, epochs=epocas_cabeca,
                    callbacks=cbs, verbose=2).history

    # Fase 2: ajuste fino do último bloco (conv5), mantendo BatchNorm congelado
    base.trainable = True
    for camada in base.layers:
        camada.trainable = (camada.name.startswith("conv5")
                            and not isinstance(camada, keras.layers.BatchNormalization))
    modelo.compile(optimizer=keras.optimizers.Adam(1e-5),
                   loss="binary_crossentropy", metrics=["accuracy"])
    h2 = modelo.fit(tr_aum, validation_data=va_pre, epochs=epocas_ajuste,
                    callbacks=cbs, verbose=2).history
    modelo.load_weights(caminho)
    tempo = time.time() - t0

    modelo.save(os.path.join(saida, "modelo_resnet50.keras"))
    return modelo, _juntar(h1, h2), tempo
