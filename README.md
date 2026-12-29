# Face Identifier

## Resumo

O Face Identifier usa a webcam para detectar um rosto em tempo real e reconhecer sua expressão facial (feliz, triste, raiva, surpresa, medo, nojo, desdém ou neutro), exibindo um emoji ou meme correspondente na tela. Ao abrir, você escolhe o modo: emojis ou memes.

## Descrição

O app captura vídeo da webcam com OpenCV, detecta rostos usando um classificador Haar Cascade (rodando numa versão reduzida do frame para ganhar performance), e classifica a expressão facial dominante com um modelo ONNX leve (`emotion-ferplus`) executado via módulo DNN do OpenCV — sem precisar de TensorFlow/PyTorch. A expressão reconhecida é exibida como um texto sobre o rosto e como uma imagem (emoji ou meme, dependendo do modo escolhido) no canto da tela.

### Funcionalidades atuais

- Detecção de rosto em tempo real pela webcam, otimizada para rodar mais rápido
- Reconhecimento de expressão facial (8 classes: raiva, nojo, medo, felicidade, tristeza, surpresa, desdém e neutro)
- Ajustes de sensibilidade para reduzir o viés do modelo em favor de "neutro"/"feliz": equalização de histograma no recorte do rosto, corte de margem (menos fundo/cabelo) e pesos por classe reforçando as expressões mais sutis
- Tecla `d` (com a janela em foco) mostra as probabilidades cruas de cada expressão, útil para depurar a detecção
- Menu inicial para escolher entre modo **Emojis** (imagens do conjunto Twemoji) ou modo **Memes** (imagens próprias do usuário)
- Cada expressão tem uma variante extra mais engraçada/exagerada (ex.: 🤡 para surpresa), sorteada toda vez que a expressão é detectada de novo
- Fallback automático: se faltar a imagem de uma expressão na pasta de memes, usa um emoji desenhado no lugar
- Inferência leve, 100% local/offline — sem chamadas a APIs na nuvem

### Roadmap

- [ ] Sobrepor a reação (emoji/meme) diretamente sobre o rosto detectado, em vez de um canto fixo da tela
- [ ] Suportar múltiplos rostos ao mesmo tempo, cada um com sua própria reação
- [ ] Menu de seleção de modo dentro da própria janela (sem precisar digitar no terminal)

## Tecnologias

- Python
- OpenCV (detecção de rosto + inferência DNN)
- ONNX (modelo `emotion-ferplus`) para classificação de expressão
- Twemoji (emojis, licença CC-BY 4.0)

## Estrutura do projeto

- `main.py` — loop de captura da webcam, detecção de rosto e sobreposição na tela
- `emotion_model.py` — carrega o modelo ONNX e prevê a expressão dominante de um rosto detectado
- `reaction_loader.py` — carrega e armazena em cache as imagens de emoji/meme por expressão
- `emoji_draw.py` — desenha proceduralmente um emoji de reserva (usado quando falta a imagem de meme)
- `modelos/` — pesos do modelo ONNX (~33MB, baixado uma vez)
- `assets/emojis/` — imagens de emoji usadas no modo "Emojis"
- `memes/` — pasta onde você adiciona suas próprias imagens de meme (veja `memes/README.md`)
- `requirements.txt` — dependências do Python

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

A primeira execução baixa/usa o modelo de reconhecimento de expressão (~33MB) já incluído em `modelos/`.

## Execução

```bash
python main.py
```

Escolha o modo (emojis ou memes) quando solicitado no terminal. Pressione `q` com a janela da webcam em foco para sair.

## Adicionando seus próprios memes

Veja `memes/README.md` para o nome exato dos arquivos esperados por expressão.
