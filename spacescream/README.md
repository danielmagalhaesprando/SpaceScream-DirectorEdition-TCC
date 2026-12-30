<h1 align="center"> SpaceScream </h1>

Aplicação principal do projeto **SpaceScream – Director Edition**, desenvolvida como parte do Trabalho de Conclusão de Curso em Engenharia de Computação na Universidade Tecnológica Federal do Paraná (UTFPR).

O projeto consiste em um jogo digital do gênero *twin-stick shooter*, com uma arquitetura projetada para incorporar um *AI Director* adaptativo e mecanismos de Computação Afetiva. A proposta investiga a utilização de informações extraídas das expressões faciais do jogador para orientar adaptações na experiência de jogo.

Este diretório contém o código-fonte da aplicação, incluindo o jogo, o subsistema de Reconhecimento de Expressões Faciais (*FER* — *Facial Expression Recognition*) e os componentes responsáveis pela integração entre essas partes.

<br>

## 1. Visão geral

O **SpaceScream** pé um jogo de ação no qual o jogador enfrenta *waves* de inimigos em uma arena. A proposta da *Director Edition* é ampliar essa experiência por meio de um sistema capaz de acompanhar informações sobre o desempenho, e também do contexto afetivo estimado do jogador.

A aplicação está organizada em subsistemas com responsabilidades distintas:

- *Game*: execução e gerenciamento das mecânicas do jogo, incluindo jogador, inimigos, combate, armas, *waves*, *spawns* e interface
- *FER*: captura de imagens da câmera, detecção e rastreamento facial, inferência emocional por CNN e estimativa de *Action Units* (*AUs*)
- *EmotionSystem*: processamento temporal das informações provenientes do *FER*, com o objetivo de produzir uma representação da tendência emocional do jogador
- *AI Director*: sistema responsável pela análise do contexto de jogo e tendência emocional e pela tomada de decisões relacionadas à adaptação da experiência
- *Main*: módulo de entrada e orquestração da aplicação, responsável por coordenar a execução e a comunicação entre os subsistemas.

## 2. Arquitetura

A aplicação utiliza uma organização modular, na qual os subsistemas possuem responsabilidades próprias e se comunicam por meio de interfaces e canais de dados. O módulo `main.py` atua como ponto central de inicialização e coordenação da aplicação.

A execução é organizada em duas threads principais:

- *Thread* principal: responsável pelo ciclo de execução do Pygame, processamento das entradas, atualização e renderização do jogo, além da coordenação do AI Director.
- *Thread* emocional: responsável por executar o FERPipeline e coordenar o processamento dos resultados pelo EmotionSystem.

Essa separação busca evitar que operações de captura, detecção e inferência facial prejudiquem a execução do *loop* principal do jogo.

A comunicação entre as threads utiliza canais de dados e filas próprios. Os canais de último valor armazenam informações contínuas, como resultados e prévias do FER e tendências emocionais. As filas são utilizadas para transmitir comandos e eventos discretos, evitando que eventos importantes sejam sobrescritos por atualizações posteriores.

De maneira geral, o fluxo de execução ocorre da seguinte forma:

1. O orquestrador inicializa o jogo, o *AI Director*, e inicia a *thread* emocional e seus componentes
2. A thread emocional executa o pipeline *FER* e o orquestrador encaminha os resultados disponíveis ao *EmotionSystem*
3. O *EmotionSystem* processa temporalmente essas informações e publica tendências emocionais válidas
4. A *thread* principal consulta as tendências disponíveis e obtém o contexto atual do jogo
5. Quando existe uma tendência emocional válida e recente, o *AI Director* utiliza essas informações em conjunto com o contexto de jogo para avaliar possíveis adaptações e tomar uma decisão
6. As adaptações produzidas são encaminhadas ao Game por meio do orquestrador

### 2.1 Módulo GAME

O módulo **GAME** concentra a implementação das mecânicas e dos elementos que compõem a experiência de jogo.

A classe *Game*, definida em `game.py`, é responsável pelo gerenciamento geral da partida. Ela coordena os estados de execução, a atualização das entidades, o processamento das colisões, o gerenciamento das waves, a renderização e a aplicação das adaptações recebidas do AI Director.

Os demais arquivos distribuem funcionalidades específicas entre componentes:

- `player.py`: implementação do jogador, incluindo movimentação, atributos, gerenciamento de armas e execução de ataques
- `enemy.py`: implementação dos inimigos, seus atributos, movimentação, comportamento e recebimento de dano
- `weapon.py`: definição das armas disponíveis e dos parâmetros utilizados na produção de ataques
- `attack.py`: implementação dos tipos de ataque, incluindo projéteis (*Projectiles*) e ataques de curta distância (*Slashes*)
- `spawn.py`: gerenciamento da criação e organização dos grupos de inimigos, incluindo regiões de entrada, formações e escalonamento dos *spawns*
- `wave.py`: representação e gerenciamento das *waves*, incluindo o planejamento de grupos de inimigos e a distribuição de *drops*
- `drop.py`: implementação dos itens disponibilizados durante a partida, incluindo os itens de recuperação de vida

Essa divisão permite que os diferentes aspectos da jogabilidade sejam desenvolvidos e mantidos separadamente, enquanto a classe *Game* permanece como ponto de integração do funcionamento geral do jogo.

O *Game* também disponibiliza interfaces para obtenção de informações do contexto da partida e aplicação das adaptações produzidas pelo *AI Director*, mantendo a lógica de decisão adaptativa separada da implementação das mecânicas.

### 2.2 Módulo FER

O subsistema FER é responsável por obter informações visuais do jogador e produzir resultados relacionados às expressões faciais.

Seu fluxo de processamento é composto pelas seguintes etapas:

- *Camera*: captura frames da webcam utilizando *OpenCV*
- *FaceDetector*: realiza a detecção facial e obtém informações geométricas e blendshapes utilizando *MediaPipe Face Landmarker*
- *FaceTracker*: acompanha temporalmente a face selecionada pelo jogador
- *FacePreprocessor*: realiza o recorte e o pré-processamento da região facial para a inferência
- *EmotionInference*: utiliza uma rede neural convolucional (*CNN*) treinada para estimar as probabilidades das classes emocionais
- *AUEstimator*: estima *Action Units* a partir das informações de *blendshapes* disponibilizadas pelo *MediaPipe*
- *FERPipeline*: coordena as etapas anteriores e publica resultados, eventos e prévias para os demais componentes da aplicação

O pipeline também contempla estados operacionais e mecanismos de gerenciamento da seleção facial, rastreamento, indisponibilidade da câmera e recuperação de conexão.

A inferência emocional e a estimativa de AUs são modalidades complementares. A disponibilidade de uma modalidade não depende necessariamente da outra.

A seleção facial é realizada explicitamente pelo jogador durante a configuração da aplicação. O rastreamento utiliza informações geométricas e temporais para acompanhar a face selecionada, sem realizar identificação biométrica ou reconhecimento de identidade.

### 2.3. EmotionSystem

O *EmotionSystem* tem como objetivo interpretar temporalmente as informações produzidas pelo *FER*.

Em vez de utilizar diretamente uma classificação emocional isolada como representação do estado do jogador, o sistema busca considerar a evolução das informações ao longo do tempo, produzindo uma tendência emocional que possa ser utilizada pelo *AI Director*.

A integração é realizada pela camada de orquestração, que encaminha os resultados do *FER* ao EmotionSystem e disponibiliza as tendências válidas para os demais componentes.

As tendências são consideradas válidas enquanto respeitam os critérios de validade e atualidade definidos pela aplicação. Quando uma tendência expira ou deixa de estar disponível, ela deixa de ser encaminhada ao *AI Director*.

Este subsistema encontra-se em desenvolvimento.

### 2.4. AI Director

O *AI Director* é o agente responsável por tomar decisões relacionadas à adaptação da experiência de jogo. Sua arquitetura prevê a utilização de informações do contexto de jogo e das tendências emocionais estimadas pelo *EmotionSystem*.

O processo considera informações como:

- Pressão exercida pelos inimigos
- Desempenho do jogador
- Condição de sobrevivência do jogador
- Progresso da wave
- Tendência emocional disponibilizada pelo *EmotionSystem*

A partir dessas informações, o *AI Director* avalia se a dificuldade deve ser mantida, aumentada ou reduzida, além de determinar a intensidade da intervenção.

As adaptações podem modificar parâmetros relacionados à composição e à organização dos grupos de inimigos, incluindo quantidade de inimigos, *tiers*, vida, velocidade, intervalos entre grupos e formações. O sistema também contempla intervenções relacionadas ao planejamento de *waves* futuras.

A implementação utiliza mecanismos de avaliação das intervenções e histórico de adaptações para auxiliar na seleção das modificações aplicadas. A proposta do projeto prevê a implementação de uma abordagem adaptativas determinística, com método de *Multi-Armed Bandits*, para etapas posteriores do projeto. 

## 3. Estrutura do projeto

```text
spacescream/
├── AI_DIRECTOR/
│   └── ai_director.py
├── EMOTION_SYSTEM/
├── FER/
│   ├── __init__.py
│   ├── assets/
│   │   └── LICENSE-2.0.txt
│   ├── checkpoints/
│   ├── configs/
│   │   └── fer_config.py
│   ├── models/
│   │   ├── efficientnetv2.py
│   │   ├── mobilenetv3.py
│   │   ├── model_configs.py
│   │   └── model_factory.py
│   ├── preprocessing/
│   │   ├── face_preprocessor.py
│   │   └── transforms.py
│   ├── au_estimator.py
│   ├── camera.py
│   ├── emotion_inference.py
│   ├── face_detector.py
│   ├── face_tracker.py
│   ├── fer_pipeline.py
│   └── model_loader.py
├── GAME/
│   ├── attack.py
│   ├── drop.py
│   ├── enemy.py
│   ├── game.py
│   ├── particle.py
│   ├── player.py
│   ├── spawn.py
│   ├── wave.py
│   └── weapon.py
├── main.py
├── icon.png
├── requirements.txt
└── README.md
```

## 4. Estado atual do desenvolvimento

O projeto encontra-se em desenvolvimento incremental. As funcionalidades implementadas e aquelas ainda em desenvolvimento são apresentadas separadamente.

### 4.1. Implementado:

- Estrutura modular da aplicação
- Execução do jogo e organização de seus componentes
- Captura de frames por webcam utilizando *OpenCV*
- Detecção facial utilizando *MediaPipe Face Landmarker*
- Rastreamento temporal da face selecionada
- Procedimento de seleção facial
- Pré-processamento de imagens faciais
- Inferência emocional por *CNN*
- Estimativa de *Action Units* a partir de *blendshapes*
- Pipeline *FER* com publicação de resultados, prévias e eventos
- Gerenciamento de estados operacionais e recuperação da conexão com a câmera
- Estrutura de orquestração para comunicação entre o processamento *FER* e os demais componentes

### 4.2. Em desenvolvimento

- Implementação e refinamento do processamento temporal do *EmotionSystem*
- Integração completa entre *FER*, *EmotionSystem*, *AI Director* e *Game*
- Utilização das tendências emocionais na adaptação da experiência de jogo
- Refinamento dos mecanismos de adaptação das *waves* e da progressão de habilidades
- Avaliação experimental do comportamento adaptativo do sistema integrado

## 5. Controles

| Entrada | Ação |
|---|---|
| **W** | Movimentar para cima |
| **A** | Movimentar para a esquerda |
| **S** | Movimentar para baixo |
| **D** | Movimentar para a direita |
| **Mouse** | Direcionar o ataque |
| **Botão esquerdo do mouse** | Atacar |
| **Mouse / Enter / Espaço** | Confirmar ações de menu |
| **Esc** | Pausar a partida |
| **F3** | Alternar o modo de depuração |

Durante o procedimento de seleção facial, o botão esquerdo do mouse é utilizado para selecionar a face desejada na prévia da câmera, em vez de executar um ataque.

## 6. Requisitos

A aplicação utiliza Python e as bibliotecas especificadas em `requirements.txt`.

O ambiente local utilizado no desenvolvimento e nos testes inclui:

- Python 3.15.2 (64 bits)
- Pygame CE 2.5.8
- OpenCV 5.1.0.95
- MediaPipe 1.4.0
- PyTorch 2.15.0
- Torchvision 0.29.2
- NumPy 2.5.4
- Pillow 13.0.0

As dependências Python estão especificadas em [`spacescream/requirements.txt`](requirements.txt). Para instalá-las, utilize, a partir da raiz do repositório:

```bash
python -m pip install -r spacescream/requirements.txt
```

As versões indicadas correspondem ao ambiente utilizado durante o desenvolvimento. A compatibilidade com outras versões de Python e sistemas operacionais pode depender da disponibilidade de distribuições compatíveis das bibliotecas, especialmente PyTorch, Torchvision e MediaPipe.

### 6.1. Dependências externas licenciadas de FER

O pipeline *FER* utiliza o modelo *MediaPipe Face Landmarker*, disponibilizado separadamente do código-fonte. O arquivo `face_landmarker.task` deve ser obtido a partir da distribuição oficial:

https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

Após o download, coloque-o em:

```bash
spacescream/FER/assets/face_landmarker.task
```

O SHA-256 esperado é:

```bash
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
```

O modelo possui licença Apache 2.0. Consulte `spacescream/FER/assets/LICENSE-2.0.txt` para os termos de licenciamento correspondentes.

### 6.2. Checkpoint da CNN

A inferência emocional utiliza um checkpoint de uma CNN treinada no ambiente experimental do projeto. Os checkpoints utilizados pela inferência CNN não são distribuídos neste repositório por questões de licenciamento e tamanho.

Os arquivos de checkpoint não são incluídos neste repositório devido ao tamanho e às restrições de redistribuição relacionadas aos conjuntos de dados utilizados no treinamento e aos respectivos pesos derivados.

A obtenção de um checkpoint compatível deve seguir as instruções e condições de uso documentadas no ambiente experimental, disponível em `fer_experiment/README.md`.

Após obter um checkpoint compatível com a configuração selecionada, disponibilize-o no diretório:

```bash
spacescream/FER/checkpoints/
```

O nome e a configuração do arquivo devem corresponder aos parâmetros definidos para o modelo utilizado pela aplicação.

## 7. Execução

Após instalar as dependências especificadas em spacescream/requirements.txt e disponibilizar os recursos externos necessários, execute a aplicação a partir da raiz do repositório:

```bash
python spacescream/main.py
```

A inicialização envolve a configuração do ambiente gráfico, a criação dos componentes do jogo e do AI Director e a inicialização da thread responsável pelo processamento FER e emocional.

Para utilizar o reconhecimento facial, é necessário disponibilizar uma webcam funcional e realizar o procedimento de configuração e seleção facial apresentado pela aplicação.

Durante esse procedimento, o jogador pode visualizar a prévia da câmera e selecionar explicitamente a face que será acompanhada. Caso o rastreamento seja perdido, uma nova seleção pode ser solicitada por meio de F4.

A ausência de câmera ou a indisponibilidade do processamento FER não impede a execução das mecânicas principais do jogo.

## 8. Referências e créditos

Este projeto foi inspirado pelo SpaceScream original desenvolvido por **Daniel Cavalcanti Jeronymo**, disponível em:

https://github.com/prof-danielc/SpaceScream

A Director Edition amplia essa proposta por meio da investigação de mecanismos de adaptação e Computação Afetiva. O repositório original é referenciado como fonte de inspiração para a concepção inicial do projeto.

As bibliotecas, ferramentas, modelos e conjuntos de dados utilizados possuem seus próprios termos de uso e licenciamento, que devem ser respeitados independentemente da licença adotada para o código-fonte deste projeto.

Para informações gerais sobre o TCC e os demais componentes do repositório, consulte [`README.md`](../README.md)