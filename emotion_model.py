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
    "contempt": "contempt",
}

# O modelo tende a "chutar" neutro ou feliz na maior parte do tempo, mesmo
# quando a expressão já é bem perceptível (rosto parado em repouso também
# parece "neutro" pra ele). Pra deixar a detecção mais sensível às outras
# expressões, a probabilidade de "neutral" é reduzida e as mais "sutis"
# (raiva, medo, tristeza, surpresa) são reforçadas antes de escolher a
# vencedora - assim qualquer sinal um pouco mais forte já é suficiente.
_PESO_POR_CLASSE = {
    "neutral": 0.3,
    "happiness": 0.9,
    "surprise": 1.4,
    "sadness": 1.8,
    "anger": 1.9,
    "disgust": 1.1,
    "fear": 2.0,
    "contempt": 1.1,
}
_PESOS = np.array([_PESO_POR_CLASSE[rotulo] for rotulo in _ROTULOS_MODELO], dtype=np.float32)

# Margem (fração de cada lado) cortada da caixa do rosto antes de analisar: a
# caixa do Haar Cascade costuma sobrar testa/cabelo/fundo, o que "dilui" os
# traços finos de expressões como raiva e medo. Focar mais no centro do rosto
# ajuda o modelo a captar esses traços.
_MARGEM_CORTE = 0.08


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
        # Probabilidades (0-1) da última previsão, por rótulo do modelo -
        # exposta pra quem quiser mostrar na tela pra fins de depuração.
        self.ultimas_probabilidades: dict[str, float] = {}

    def prever(self, frame_bgr: np.ndarray, rosto: tuple) -> str:
        """Recebe o frame completo e a caixa (x, y, w, h) do rosto.

        Retorna a chave da expressão dominante (compatível com emoji_draw).
        """
        x, y, w, h = rosto
        corte_x, corte_y = int(w * _MARGEM_CORTE), int(h * _MARGEM_CORTE)
        recorte = frame_bgr[max(y + corte_y, 0):y + h - corte_y,
                             max(x + corte_x, 0):x + w - corte_x]
        if recorte.size == 0:
            return "neutral"

        cinza = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
        # Equalização de histograma: realça contraste/traços do rosto e deixa
        # a previsão menos sensível à iluminação do ambiente.
        cinza = cv2.equalizeHist(cinza)
        redimensionado = cv2.resize(cinza, (64, 64)).astype(np.float32)
        blob = redimensionado.reshape(1, 1, 64, 64)

        self._rede.setInput(blob)
        saida = self._rede.forward()[0]

        exp_scores = np.exp(saida - np.max(saida))
        probabilidades = exp_scores / exp_scores.sum()
        self.ultimas_probabilidades = dict(zip(_ROTULOS_MODELO, probabilidades.tolist()))

        indice = int(np.argmax(probabilidades * _PESOS))
        rotulo_modelo = _ROTULOS_MODELO[indice]
        return _MAPA_EXPRESSAO[rotulo_modelo]
