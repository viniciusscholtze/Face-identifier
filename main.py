"""Identifica rosto e expressao facial pela webcam e mostra um emoji/meme na tela.

Uso:
    python main.py

Pressione "q" para sair.
"""

import random

import cv2

from emoji_draw import sobrepor_bgra
from emotion_model import ReconhecedorEmocao
from reaction_loader import CarregadorReacoes

# A cada quantos frames a análise de emoção é refeita. Um valor baixo deixa a
# troca de emoji mais sensível/rápida a mudanças de expressão.
INTERVALO_ANALISE = 2

# Tamanho (em pixels) da reação (emoji/meme) exibida no canto da tela.
TAMANHO_REACAO = 160

# Tamanho mínimo (em pixels, na resolução original) para considerar algo um rosto.
TAMANHO_MINIMO_ROSTO = 140

# Fator de redução usado só para a detecção de rosto: processar uma imagem
# menor deixa o Haar Cascade bem mais rápido, sem perder precisão perceptível.
ESCALA_DETECCAO = 0.5

TRADUCAO = {
    "angry": "Raiva",
    "disgust": "Nojo",
    "fear": "Medo",
    "happy": "Felicidade",
    "sad": "Tristeza",
    "surprise": "Surpresa",
    "neutral": "Neutro",
    "contempt": "Desdém",
}


def desenhar_probabilidades(frame, probabilidades: dict):
    """Mostra as probabilidades cruas do modelo (modo depuração, tecla 'd')."""
    y = 30
    for rotulo, prob in sorted(probabilidades.items(), key=lambda item: -item[1]):
        texto = f"{rotulo}: {prob * 100:.0f}%"
        cv2.putText(frame, texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        y += 24


def escolher_modo() -> str:
    print("Escolha o modo de exibição:")
    print("  1 - Emojis")
    print("  2 - Memes")
    escolha = input("Digite 1 ou 2 (padrão: 1): ").strip()
    return "memes" if escolha == "2" else "emojis"


def detectar_rostos(face_cascade, cinza):
    """Detecta rostos numa versão reduzida da imagem (mais rápido) e devolve
    as caixas já reescaladas para a resolução original."""
    cinza_pequeno = cv2.resize(cinza, None, fx=ESCALA_DETECCAO, fy=ESCALA_DETECCAO)
    tamanho_minimo_pequeno = (
        int(TAMANHO_MINIMO_ROSTO * ESCALA_DETECCAO),
        int(TAMANHO_MINIMO_ROSTO * ESCALA_DETECCAO),
    )
    rostos_pequenos = face_cascade.detectMultiScale(
        cinza_pequeno, scaleFactor=1.1, minNeighbors=5, minSize=tamanho_minimo_pequeno
    )
    return [
        (
            int(x / ESCALA_DETECCAO),
            int(y / ESCALA_DETECCAO),
            int(w / ESCALA_DETECCAO),
            int(h / ESCALA_DETECCAO),
        )
        for (x, y, w, h) in rostos_pequenos
    ]


def main():
    modo = escolher_modo()
    print(f"Modo selecionado: {modo}")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    reconhecedor = ReconhecedorEmocao()
    reacoes = CarregadorReacoes(modo)

    captura = cv2.VideoCapture(0)
    if not captura.isOpened():
        raise RuntimeError("Não foi possível acessar a webcam.")

    emocao_atual = "neutral"
    contador_frames = 0
    mostrar_debug = False
    # Variante de imagem sorteada para a expressão atual (ex.: a versão
    # normal ou a "_fun" de um mesmo rosto). Só sorteia de novo quando a
    # expressão detectada muda, pra não ficar trocando de imagem a cada frame.
    variante_atual = random.choice(reacoes.variantes(emocao_atual))

    while True:
        ok, frame = captura.read()
        if not ok:
            print("Não foi possível ler da webcam (desconectada?). Encerrando.")
            break

        frame = cv2.flip(frame, 1)
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostos = detectar_rostos(face_cascade, cinza)

        for (x, y, w, h) in rostos:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 210, 255), 2)

        contador_frames += 1
        if rostos and contador_frames % INTERVALO_ANALISE == 0:
            nova_emocao = reconhecedor.prever(frame, rostos[0])
            if nova_emocao != emocao_atual:
                emocao_atual = nova_emocao
                variante_atual = random.choice(reacoes.variantes(emocao_atual))

        if rostos:
            x, y, w, h = rostos[0]
            texto = TRADUCAO.get(emocao_atual, emocao_atual)
            cv2.putText(frame, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 210, 255), 2, cv2.LINE_AA)

        # Reação (emoji ou meme) fixa no canto superior direito da tela.
        # TODO: no futuro, sobrepor direto no rosto detectado em vez de posição fixa.
        reacao = reacoes.obter(variante_atual, TAMANHO_REACAO)
        margem = 20
        pos_x = frame.shape[1] - TAMANHO_REACAO - margem
        pos_y = margem
        sobrepor_bgra(frame, reacao, pos_x, pos_y)

        if mostrar_debug:
            desenhar_probabilidades(frame, reconhecedor.ultimas_probabilidades)

        cv2.imshow("Identificador de expressoes - 'q' sai, 'd' mostra probabilidades", frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("d"):
            mostrar_debug = not mostrar_debug

    captura.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
