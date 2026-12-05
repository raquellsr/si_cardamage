"""Progresso do treino: log de cada época e o sinal para interromper (botão Parar da interface)."""
import threading

from tensorflow import keras

PARAR = threading.Event()      # a interface liga este sinal; o treino para no próximo lote


class Interrompido(Exception):
    """Treino interrompido pelo usuário."""


def verificar():
    if PARAR.is_set():
        raise Interrompido("Treino interrompido pelo usuário.")


class LogEpocas(keras.callbacks.Callback):
    def __init__(self, log, prefixo):
        super().__init__()
        self.log, self.prefixo = log, prefixo

    def on_train_batch_end(self, lote, logs=None):
        verificar()

    def on_test_batch_end(self, lote, logs=None):
        verificar()

    def on_epoch_end(self, epoca, logs=None):
        logs = logs or {}
        total = self.params.get("epochs", "?")
        self.log(f"[{self.prefixo}] época {epoca + 1}/{total} · "
                 f"acurácia {logs.get('accuracy', 0):.3f} · "
                 f"validação {logs.get('val_accuracy', 0):.3f} · "
                 f"perda {logs.get('loss', 0):.3f}")
