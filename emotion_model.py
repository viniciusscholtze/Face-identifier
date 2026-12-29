"""Reconhecimento de expressão facial usando o modelo ONNX "emotion-ferplus".

Modelo leve (ONNX Model Zoo, Microsoft) que roda via cv2.dnn, sem precisar de
TensorFlow/pandas. Espera um rosto em escala de cinza, 64x64 pixels.
"""

import os

import cv2
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
_CAMINHO_MODELO = os.path.join(_DIR, "modelos", "emotion-ferplus-8.onnx")

# Ordem das classes do modelo FER+ (ver ONNX Model Zoo).
_ROTULOS_MODELO = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear", "contempt",
]

# Mapeia os rótulos do modelo para as chaves usadas em emoji_draw.py.
_MAPA_EXPRESSAO = {
    "neutral": "neutral",
    "happiness": "happy",
    "surprise": "surprise",
    "sadness": "sad",
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "contempt": "disgust",  # sem emoji próprio: reaproveita o de nojo (mais parecido)
}

# O modelo tende a "chutar" neutro na maior parte do tempo, mesmo quando a
# expressão já é bem perceptível (rosto parado em repouso também parece
# "neutro" pra ele). Pra deixar a detecção mais sensível às outras expressões,
# a probabilidade de "neutral" é reduzida antes de escolher a vencedora -
# assim qualquer expressão um pouco mais forte já é suficiente pra aparecer.
_PESO_POR_CLASSE = {
    "neutral": 0.45,
    "happiness": 1.0,
    "surprise": 1.0,
    "sadness": 1.0,
    "anger": 1.0,
    "disgust": 1.0,
    "fear": 1.0,
    "contempt": 1.0,
}
_PESOS = np.array([_PESO_POR_CLASSE[rotulo] for rotulo in _ROTULOS_MODELO], dtype=np.float32)


class ReconhecedorEmocao:
    def __init__(self, caminho_modelo: str = _CAMINHO_MODELO):
        if not os.path.isfile(caminho_modelo):
            raise FileNotFoundError(
                f"Modelo não encontrado em {caminho_modelo}. "
                "Baixe 'emotion-ferplus-8.onnx' do ONNX Model Zoo para a pasta 'modelos/'."
            )
        # Lê o arquivo como bytes (em vez de passar o caminho direto ao OpenCV):
        # o importador ONNX do OpenCV falha ao abrir caminhos com acentos no Windows
        # (ex.: pastas com "códigos"), mas o Python lida bem com esses caminhos.
        with open(caminho_modelo, "rb") as arquivo_modelo:
            dados_modelo = arquivo_modelo.read()
        self._rede = cv2.dnn.readNetFromONNX(bytearray(dados_modelo))

    def prever(self, frame_bgr: np.ndarray, rosto: tuple) -> str:
        """Recebe o frame completo e a caixa (x, y, w, h) do rosto.

        Retorna a chave da expressão dominante (compatível com emoji_draw).
        """
        x, y, w, h = rosto
        recorte = frame_bgr[max(y, 0):y + h, max(x, 0):x + w]
        if recorte.size == 0:
            return "neutral"

        cinza = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
        redimensionado = cv2.resize(cinza, (64, 64)).astype(np.float32)
        blob = redimensionado.reshape(1, 1, 64, 64)

        self._rede.setInput(blob)
        saida = self._rede.forward()[0]

        exp_scores = np.exp(saida - np.max(saida))
        probabilidades = exp_scores / exp_scores.sum()

        indice = int(np.argmax(probabilidades * _PESOS))
        rotulo_modelo = _ROTULOS_MODELO[indice]
        return _MAPA_EXPRESSAO[rotulo_modelo]
