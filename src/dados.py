"""Download e carregamento do dataset Car Damage Detection (Kaggle: anujms/car-damage-detection).

Estrutura esperada (em qualquer nível dentro da pasta raiz):
    training/00-damage   training/01-whole
    validation/00-damage validation/01-whole

Rótulos (iguais aos do artigo): 0 = Dano (00-damage), 1 = Sem Dano (01-whole).
"""
import os

import tensorflow as tf
from tensorflow import keras

KAGGLE_SLUG = "anujms/car-damage-detection"
CLASSES = ["00-damage", "01-whole"]


def baixar_dataset():
    """Baixa o dataset do Kaggle com kagglehub e devolve a pasta local."""
    import kagglehub
    return kagglehub.dataset_download(KAGGLE_SLUG)


def localizar_pastas(raiz):
    """Encontra as pastas de treino e de validação dentro de `raiz`."""
    treino = teste = None
    for dirpath, dirnames, _ in os.walk(raiz):
        if all(c in dirnames for c in CLASSES):
            nome = os.path.basename(dirpath).lower()
            if "train" in nome:
                treino = dirpath
            elif "val" in nome or "test" in nome:
                teste = dirpath
    if not (treino and teste):
        raise FileNotFoundError(
            f"Não encontrei 'training/' e 'validation/' com {CLASSES} dentro de {raiz}")
    return treino, teste


def contar(pasta):
    return {c: len(os.listdir(os.path.join(pasta, c))) for c in CLASSES}


def carregar(raiz, img=256, batch=16, val_frac=0.15, seed=42, log=print):
    """Devolve (treino, validacao_interna, teste) como tf.data.Dataset.

    - treino / validação interna: divisão 85/15 da pasta training/ (usada para
      escolher a melhor época, sem olhar o conjunto de teste).
    - teste: pasta validation/ inteira (460 imagens), igual ao tamanho usado no artigo.
    """
    treino_dir, teste_dir = localizar_pastas(raiz)
    log(f"Treino: {treino_dir} {contar(treino_dir)}")
    log(f"Teste:  {teste_dir} {contar(teste_dir)}")
    comum = dict(labels="inferred", label_mode="binary", class_names=CLASSES,
                 image_size=(img, img), batch_size=batch, seed=seed)
    tr = keras.utils.image_dataset_from_directory(
        treino_dir, validation_split=val_frac, subset="training", shuffle=True, **comum)
    va = keras.utils.image_dataset_from_directory(
        treino_dir, validation_split=val_frac, subset="validation", shuffle=False, **comum)
    te = keras.utils.image_dataset_from_directory(teste_dir, shuffle=False, **comum)
    auto = tf.data.AUTOTUNE
    return tr.prefetch(auto), va.prefetch(auto), te.prefetch(auto)
