"""Carrega e armazena em cache as imagens de reação (emoji ou meme) por expressão.

Os dois modos usam a mesma convenção de arquivo: "<expressao>.png" dentro da
pasta do modo (assets/emojis/ ou memes/), com canal alfa (fundo transparente).
Se o arquivo da expressão não existir (ex.: pasta memes/ ainda sem aquela
expressão), cai para o emoji desenhado proceduralmente em emoji_draw.py.
"""

import os

import cv2
import numpy as np

from emoji_draw import gerar_emoji

_DIR = os.path.dirname(os.path.abspath(__file__))

PASTAS_POR_MODO = {
    "emojis": os.path.join(_DIR, "assets", "emojis"),
    "memes": os.path.join(_DIR, "memes"),
}


def _ler_imagem_bgra(caminho: str):
    """Lê um PNG como BGRA a partir de bytes (evita bugs do OpenCV com
    caminhos contendo acentos/espaços no Windows)."""
    with open(caminho, "rb") as arquivo:
        dados = np.frombuffer(arquivo.read(), dtype=np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:  # escala de cinza: converte pra BGRA opaco
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:  # sem canal alfa: adiciona um opaco
        alfa = np.full(img.shape[:2] + (1,), 255, dtype=np.uint8)
        img = np.concatenate([img, alfa], axis=2)
    return img


class CarregadorReacoes:
    def __init__(self, modo: str = "emojis"):
        if modo not in PASTAS_POR_MODO:
            raise ValueError(f"Modo inválido: {modo!r}. Use 'emojis' ou 'memes'.")
        self.modo = modo
        self._pasta = PASTAS_POR_MODO[modo]
        self._cache: dict[tuple[str, int], np.ndarray] = {}

    def obter(self, expressao: str, tamanho: int) -> np.ndarray:
        """Retorna a imagem BGRA (já redimensionada) para a expressão dada."""
        chave = (expressao, tamanho)
        if chave in self._cache:
            return self._cache[chave]

        caminho = os.path.join(self._pasta, f"{expressao}.png")
        img = _ler_imagem_bgra(caminho) if os.path.isfile(caminho) else None

        if img is None:
            # Sem arquivo disponível (comum em memes/ até o usuário adicionar
            # as imagens): usa o emoji desenhado como alternativa.
            img = gerar_emoji(expressao, tamanho=tamanho)
        else:
            img = cv2.resize(img, (tamanho, tamanho), interpolation=cv2.INTER_AREA)

        self._cache[chave] = img
        return img
