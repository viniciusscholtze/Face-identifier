"""Desenha emojis simples (rostinhos) usando primitivas do OpenCV.

Evita depender de fontes de emoji do sistema operacional: cada expressão
é desenhada manualmente com círculos, elipses e linhas.
"""

import cv2
import numpy as np

# Cor de fundo do emoji (amarelo clássico) e cor dos traços
COR_ROSTO = (0, 210, 255)   # BGR
COR_TRACO = (30, 30, 30)    # quase preto

EXPRESSOES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral", "contempt"]


def _base(tamanho: int) -> np.ndarray:
    img = np.zeros((tamanho, tamanho, 4), dtype=np.uint8)  # BGRA, transparente
    centro = tamanho // 2
    raio = int(tamanho * 0.45)
    cv2.circle(img, (centro, centro), raio, (*COR_ROSTO, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (centro, centro), raio, (*COR_TRACO, 255), 2, cv2.LINE_AA)
    return img


def _olhos(img, centro, offset_y, raio, tipo="normal"):
    cx, cy = centro
    ex = int(cx - img.shape[1] * 0.18)
    dx = int(cx + img.shape[1] * 0.18)
    ey = cy + offset_y

    if tipo == "fechado":
        cv2.line(img, (ex - raio, ey), (ex + raio, ey), (*COR_TRACO, 255), 3, cv2.LINE_AA)
        cv2.line(img, (dx - raio, ey), (dx + raio, ey), (*COR_TRACO, 255), 3, cv2.LINE_AA)
    else:
        cv2.circle(img, (ex, ey), raio, (*COR_TRACO, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (dx, ey), raio, (*COR_TRACO, 255), -1, cv2.LINE_AA)
    return ex, dx, ey


def emoji_happy(tamanho=200):
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    _olhos(img, (cx, cy), int(-tamanho * 0.08), int(tamanho * 0.05))
    cv2.ellipse(img, (cx, int(cy + tamanho * 0.05)), (int(tamanho * 0.25), int(tamanho * 0.2)),
                0, 20, 160, (*COR_TRACO, 255), 4, cv2.LINE_AA)
    return img


def emoji_sad(tamanho=200):
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    _olhos(img, (cx, cy), int(-tamanho * 0.08), int(tamanho * 0.05))
    cv2.ellipse(img, (cx, int(cy + tamanho * 0.28)), (int(tamanho * 0.22), int(tamanho * 0.15)),
                0, 200, 340, (*COR_TRACO, 255), 4, cv2.LINE_AA)
    return img


def emoji_angry(tamanho=200):
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    ex, dx, ey = _olhos(img, (cx, cy), int(-tamanho * 0.05), int(tamanho * 0.045))
    r = int(tamanho * 0.09)
    cv2.line(img, (ex - r, ey - r - 8), (ex + r, ey - r), (*COR_TRACO, 255), 3, cv2.LINE_AA)
    cv2.line(img, (dx - r, ey - r), (dx + r, ey - r - 8), (*COR_TRACO, 255), 3, cv2.LINE_AA)
    cv2.ellipse(img, (cx, int(cy + tamanho * 0.24)), (int(tamanho * 0.2), int(tamanho * 0.1)),
                0, 200, 340, (*COR_TRACO, 255), 4, cv2.LINE_AA)
    return img


def emoji_surprise(tamanho=200):
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    _olhos(img, (cx, cy), int(-tamanho * 0.08), int(tamanho * 0.06))
    cv2.circle(img, (cx, int(cy + tamanho * 0.18)), int(tamanho * 0.09), (*COR_TRACO, 255), 3, cv2.LINE_AA)
    return img


def emoji_fear(tamanho=200):
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    _olhos(img, (cx, cy), int(-tamanho * 0.08), int(tamanho * 0.05))
    cv2.ellipse(img, (cx, int(cy + tamanho * 0.2)), (int(tamanho * 0.1), int(tamanho * 0.12)),
                0, 0, 360, (*COR_TRACO, 255), 3, cv2.LINE_AA)
    return img


def emoji_disgust(tamanho=200):
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    _olhos(img, (cx, cy), int(-tamanho * 0.08), int(tamanho * 0.05), tipo="fechado")
    cv2.ellipse(img, (cx, int(cy + tamanho * 0.22)), (int(tamanho * 0.2), int(tamanho * 0.1)),
                0, 20, 160, (*COR_TRACO, 255), 4, cv2.LINE_AA)
    cv2.line(img, (cx - int(tamanho * 0.05), int(cy + tamanho * 0.14)),
              (cx + int(tamanho * 0.05), int(cy + tamanho * 0.1)), (*COR_TRACO, 255), 3, cv2.LINE_AA)
    return img


def emoji_neutral(tamanho=200):
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    _olhos(img, (cx, cy), int(-tamanho * 0.08), int(tamanho * 0.05))
    cv2.line(img, (cx - int(tamanho * 0.15), int(cy + tamanho * 0.2)),
              (cx + int(tamanho * 0.15), int(cy + tamanho * 0.2)), (*COR_TRACO, 255), 4, cv2.LINE_AA)
    return img


def emoji_contempt(tamanho=200):
    """Rostinho de desdém: um olho normal, outro meio fechado, boca torta."""
    img = _base(tamanho)
    cx, cy = tamanho // 2, tamanho // 2
    ex, dx, ey = _olhos(img, (cx, cy), int(-tamanho * 0.08), int(tamanho * 0.05))
    cv2.line(img, (ex - int(tamanho * 0.05), ey), (ex + int(tamanho * 0.05), ey),
              (*COR_TRACO, 255), 3, cv2.LINE_AA)
    cv2.ellipse(img, (cx, int(cy + tamanho * 0.2)), (int(tamanho * 0.18), int(tamanho * 0.08)),
                10, 10, 170, (*COR_TRACO, 255), 4, cv2.LINE_AA)
    return img


_GERADORES = {
    "happy": emoji_happy,
    "sad": emoji_sad,
    "angry": emoji_angry,
    "surprise": emoji_surprise,
    "fear": emoji_fear,
    "disgust": emoji_disgust,
    "neutral": emoji_neutral,
    "contempt": emoji_contempt,
}


def gerar_emoji(expressao: str, tamanho: int = 200) -> np.ndarray:
    """Retorna uma imagem BGRA (com canal alfa) do emoji da expressão dada."""
    func = _GERADORES.get(expressao, emoji_neutral)
    return func(tamanho)


def sobrepor_bgra(fundo_bgr: np.ndarray, emoji_bgra: np.ndarray, x: int, y: int) -> None:
    """Sobrepõe (in-place) a imagem BGRA `emoji_bgra` sobre `fundo_bgr` na posição (x, y)."""
    h, w = emoji_bgra.shape[:2]
    fh, fw = fundo_bgr.shape[:2]

    if x >= fw or y >= fh:
        return
    w = min(w, fw - x)
    h = min(h, fh - y)
    if w <= 0 or h <= 0:
        return

    recorte = emoji_bgra[:h, :w]
    alfa = recorte[:, :, 3:4].astype(float) / 255.0
    regiao = fundo_bgr[y:y + h, x:x + w].astype(float)
    cor = recorte[:, :, :3].astype(float)

    fundo_bgr[y:y + h, x:x + w] = (cor * alfa + regiao * (1 - alfa)).astype(np.uint8)
