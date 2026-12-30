<h1 align="center"> SpaceScream - Director Edition </h1>

Sistema integrado de jogo digital *twin-stick shooter* com um *AI Director System* para adaptação dinâmica da experiência, baseado sobre uma arquitetura de Computação Afetiva com Reconhecimento de Expressões Faciais (*Facial Expression Recognition* — *FER*).

Projeto acadêmico desenvolvido como Trabalho de Conclusão de Curso em Engenharia de Computação na Universidade Tecnológica Federal do Paraná (UTFPR).

<br>

## Sobre o projeto

O SpaceScream — Director Edition é um projeto que investiga a integração entre jogos digitais, Inteligência Artificial e Computação Afetiva, tendo como aplicação um jogo de ação do gênero *twin-stick shooter*.

O jogador se movimenta por uma arena bidimensional enquanto enfrenta grupos de inimigos organizados em diferentes formações e *waves*. Sobre essa estrutura, o projeto incorpora um *AI Director*, responsável por analisar o contexto da partida e produzir intervenções adaptativas durante a execução do jogo.

Além da adaptação baseada no contexto da partida, o projeto investiga a utilização de informações afetivas do jogador como uma dimensão complementar para a tomada de decisão do *AI Director*. Para isso, é desenvolvido um pipeline de reconhecimento de expressões faciais, responsável por obter informações a partir de imagens capturadas pela câmera do jogador.

A arquitetura contempla também um *EmotionSystem*, destinado à interpretação temporal das informações provenientes do reconhecimento facial e à representação estruturada do estado afetivo do jogador.

O desenvolvimento está organizado em duas frentes complementares:

- *SpaceScream*: aplicação integrada que reúne o jogo, o *AI Director* e os componentes de reconhecimento e processamento de informações afetivas
- *FER Experiment*: ambiente experimental independente utilizado para desenvolver, treinar, comparar e avaliar modelos de reconhecimento de expressões faciais

Os experimentos realizados nessa segunda frente subsidiam a seleção e a utilização de modelos na aplicação integrada.

## Principais características

- Jogo de ação do gênero *twin-stick shooter*
- Arena bidimensional aberta
- Movimentação e direção de ataque independentes
- Sistema de armas, ataques e inimigos
- Organização dos inimigos em grupos, formações e *waves*
- Sistema de recuperação de vida por health drops
- AI Director para adaptação dinâmica da experiência de jogo
- Representação estruturada do contexto da partida
- Pipeline de reconhecimento de expressões faciais baseado em visão computacional e redes neurais convolucionais
- Estimativa de *Action Units* (*AUs*) a partir de características faciais
- Investigação da integração entre informações afetivas e tomada de decisão adaptativa
- Ambiente experimental para treinamento e avaliação de modelos *FER*
- Instrumentação e depuração do *AI Director*

## Demonstração

![Gameplay](screenshots/gameplay-prototipo.png)

## Estado atual do desenvolvimento

### Implementado:

- Jogo base funcional, com movimentação, combate, armas e sistema de *waves*
- Inimigos, sistema de *spawn scheduling*, formações diferentes e *health drops*
- Estados de menu, partida, pausa, *wave rest* e *game over*
- *AI Director* e representação estruturada do contexto da partida
- Sistema de adaptações e aplicação de intervenções ao jogo
- Instrumentação e depuração do *AI Director*
- Componentes fundamentais do pipeline *FER*:
    - Captura de imagens pela câmera do jogador utilizando *OpenCV*
    - Detecção facial utilizando *MediaPipe Face Landmarker*
    - Rastreamento facial da *bounding box*
    - Pré-processamento de regiões faciais
    - Inferência de emoções utilizando a *CNN* treinada
    - Estimativa de *Action Units* (*AUs*) a partir dos *blendshapes*

### Em desenvolvimento:

- *EmotionSystem* para interpretação temporal de informações afetivas
- Integração do *FER* ao ciclo de execução do jogo
- Integração entre *FER*, *EmotionSystem*, *AI Director* e *Game*
- Sistema de progressão baseado em seleção de habilidades durante o *wave rest*
- Avaliação experimental da adaptação baseada em informações afetivas

## Arquitetura do projeto

O projeto está  está organizado em duas partes principais: a aplicação integrada, localizada em `spacescream/`, e o ambiente experimental de reconhecimento de expressões faciais, localizado em `fer_experiment/`.

```text
SpaceScream-DirectorEdition-TCC/
│
├── spacescream/
│   ├── AI_DIRECTOR/
│   ├── EMOTION_SYSTEM/
│   ├── FER/
│   ├── GAME/
│   ├── main.py
│   ├── icon.png
│   ├── requirements.txt
│   └── README.md
│
├── fer_experiment/
│   ├── datasets/
│   ├── results/
│   ├── src/
│   ├── main.py
│   ├── main_cross_dataset.py
│   ├── requirements.txt
│   └── README.md
│
├── .gitignore
├── LICENSE
└── README.md
```

A estrutura apresentada é resumida e destaca os principais diretórios e arquivos do projeto.

## Aplicação SpaceScream

O diretório `spacescream/` contém a implementação do jogo e dos componentes que compõem o sistema integrado.

Inclui a lógica de jogabilidade, o *AI Director* e o pipeline *FER* em tempo real, além da estrutura destinada ao *EmotionSystem*.

Para informações sobre a arquitetura interna, dependências, instalação, execução e obtenção dos recursos externos necessários, consulte: [`spacescream\README.md`](spacescream/README.md)

## Experimentos de reconhecimento de expressões faciais

O diretório `fer_experiment/` contém o ambiente experimental utilizado no desenvolvimento e na avaliação dos modelos de reconhecimento de expressões faciais.

Essa frente contempla:

- Implementações e carregamento dos datasets
- Arquiteturas de redes neurais convolucionais
- Configurações e rotinas de treinamento
- Avaliação de classificação
- Análise de desempenho computacional
- Experimentos de generalização *cross-dataset*
- Comparação entre arquiteturas e configurações experimentais

Os resultados dessa investigação subsidiam a seleção dos modelos utilizados na aplicação *SpaceScream*.

Para informações sobre a metodologia, os datasets, as configurações experimentais, a execução e os resultados, consulte: [`fer_experiment\README.md`](fer_experiment/README.md)

## Dependências

As dependências do sistema de jogo estão especificadas em [`spacescream\requirements.txt`](spacescream/requirements.txt).

O pipeline de treinamento FER possui dependências próprias, especificadas separadamente em [`fer_experiment\requirements.txt`](fer_experiment/requirements.txt).

Consulte os respectivos READMEs para obter instruções de instalação e execução.

## Recursos externos e reprodutibilidade

O projeto utiliza bibliotecas, modelos pré-treinados, datasets e outros recursos externos, que podem possuir condições próprias de acesso, uso e redistribuição.

Arquivos de dados e artefatos de treinamento que não podem ser redistribuídos, incluindo datasets e checkpoints de modelos, não são disponibilizados diretamente neste repositório.

As instruções para obtenção desses recursos, suas respectivas referências, licenças e condições de uso estão documentadas nos READMEs das partes correspondentes do projeto.

O código-fonte, as configurações experimentais e os resultados que podem ser compartilhados são mantidos no repositório para favorecer a transparência e a reprodutibilidade dos procedimentos desenvolvidos.

## Relação com o projeto original

Este projeto foi inspirado pelo SpaceScream original desenvolvido por **Daniel Cavalcanti Jeronymo**, disponível em:

https://github.com/prof-danielc/SpaceScream

A implementação presente neste repositório possui código, organização estrutural e arquitetura próprios. O repositório original é referenciado como fonte de inspiração para a concepção inicial do projeto.

## Licença

Este projeto está licenciado sob a **MIT License**. Consulte o arquivo [`LICENSE`](LICENSE) para obter os termos completos da licença.

Os componentes, modelos e recursos de terceiros utilizados pelo projeto podem possuir licenças próprias, que devem ser observadas independentemente da licença principal do repositório.
