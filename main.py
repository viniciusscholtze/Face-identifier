"""Identifica rosto e expressao facial pela webcam e mostra um emoji na tela.

Uso:
    python main.py

Pressione "q" para sair.
"""

import cv2

from emoji_draw import gerar_emoji, sobrepor_bgra
from emotion_model import ReconhecedorEmocao

# A cada quantos frames a análise de emoção é refeita.
INTERVALO_ANALISE = 5

# Tamanho (em pixels) do emoji exibido no canto da tela.
TAMANHO_EMOJI = 160

TRADUCAO = {
    "angry": "Raiva",
    "disgust": "Nojo",
    "fear": "Medo",
    "happy": "Felicidade",
    "sad": "Tristeza",
    "surprise": "Surpresa",
    "neutral": "Neutro",
}


def main():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    reconhecedor = ReconhecedorEmocao()

    captura = cv2.VideoCapture(0)
    if not captura.isOpened():
        raise RuntimeError("Não foi possível acessar a webcam.")

    emocao_atual = "neutral"
    contador_frames = 0

    while True:
        ok, frame = captura.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostos = face_cascade.detectMultiScale(cinza, scaleFactor=1.1, minNeighbors=5, minSize=(140, 140))

        for (x, y, w, h) in rostos:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 210, 255), 2)

        contador_frames += 1
        if len(rostos) > 0 and contador_frames % INTERVALO_ANALISE == 0:
            emocao_atual = reconhecedor.prever(frame, tuple(rostos[0]))

        if len(rostos) > 0:
            x, y, w, h = rostos[0]
            texto = TRADUCAO.get(emocao_atual, emocao_atual)
            cv2.putText(frame, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 210, 255), 2, cv2.LINE_AA)

        # Emoji fixo no canto superior direito da tela (fácil de conferir/ajustar).
        # TODO: no futuro, sobrepor direto no rosto detectado em vez de posição fixa.
        emoji = gerar_emoji(emocao_atual, tamanho=TAMANHO_EMOJI)
        margem = 20
        pos_x = frame.shape[1] - TAMANHO_EMOJI - margem
        pos_y = margem
        sobrepor_bgra(frame, emoji, pos_x, pos_y)

        cv2.imshow("Identificador de expressoes - pressione 'q' para sair", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    captura.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
