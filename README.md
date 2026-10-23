# Face Identifier

## Resumo

O Face Identifier usa a webcam para detectar um rosto em tempo real e reconhecer sua expressão facial (feliz, triste, raiva, surpresa, medo, nojo ou neutro), exibindo um emoji correspondente na tela. O objetivo futuro é ir além dos emojis e reagir às expressões detectadas com memes.

## Descrição

O app captura vídeo da webcam com OpenCV, detecta rostos usando um classificador Haar Cascade, e classifica a expressão facial dominante com um modelo ONNX leve (`emotion-ferplus`) executado via módulo DNN do OpenCV — sem precisar de TensorFlow/PyTorch. A expressão reconhecida é exibida como um texto sobre o rosto e como um emoji desenhado (sem depender de fontes ou imagens externas de emoji) no canto da tela.

### Funcionalidades atuais

- Detecção de rosto em tempo real pela webcam
- Reconhecimento de expressão facial (7 classes: raiva, nojo, medo, felicidade, tristeza, surpresa, neutro)
- Emoji na tela correspondente à expressão detectada, desenhado proceduralmente com primitivas do OpenCV
- Inferência leve, 100% local/offline — sem chamadas a APIs na nuvem

### Roadmap

- [ ] Trocar/complementar os emojis por imagens de memes de acordo com cada expressão detectada
- [ ] Sobrepor a reação (emoji/meme) diretamente sobre o rosto detectado, em vez de um canto fixo da tela
- [ ] Suportar múltiplos rostos ao mesmo tempo, cada um com sua própria reação
- [ ] Forma simples de personalizar qual meme/imagem corresponde a cada expressão

## Tecnologias

- Python
- OpenCV (detecção de rosto + inferência DNN)
- ONNX (modelo `emotion-ferplus`) para classificação de expressão

## Estrutura do projeto

- `main.py` — loop de captura da webcam, detecção de rosto e sobreposição na tela
- `emotion_model.py` — carrega o modelo ONNX e prevê a expressão dominante de um rosto detectado
- `emoji_draw.py` — desenha proceduralmente o emoji de cada expressão
- `modelos/` — pesos do modelo ONNX
- `requirements.txt` — dependências do Python

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Execução

```bash
python main.py
```

Pressione `q` com a janela da webcam em foco para sair.
