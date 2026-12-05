"""Callback que escreve o progresso de cada época numa função de log (print ou a interface)."""
from tensorflow import keras


class LogEpocas(keras.callbacks.Callback):
    def __init__(self, log, prefixo):
        super().__init__()
        self.log, self.prefixo = log, prefixo

    def on_epoch_end(self, epoca, logs=None):
        logs = logs or {}
        total = self.params.get("epochs", "?")
        self.log(f"[{self.prefixo}] época {epoca + 1}/{total} · "
                 f"acurácia {logs.get('accuracy', 0):.3f} · "
                 f"validação {logs.get('val_accuracy', 0):.3f} · "
                 f"perda {logs.get('loss', 0):.3f}")
