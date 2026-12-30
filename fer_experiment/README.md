<h1 align="center"> FER Experiment </h1>

Ambiente experimental de desenvolvimento, treinamento e avaliação de modelos de Reconhecimento de Expressões Faciais (*Facial Expression Recognition* — *FER*), desenvolvido como parte do projeto **SpaceScream – Director Edition**, Trabalho de Conclusão de Curso em Engenharia de Computação na Universidade Tecnológica Federal do Paraná (UTFPR).

Este diretório contém as implementações dos conjuntos de dados, arquiteturas de redes neurais convolucionais, rotinas de treinamento, avaliação de classificação, análise de desempenho computacional e experimentos de generalização cross-dataset.

O ambiente foi desenvolvido de forma independente da aplicação principal, permitindo investigar e comparar diferentes configurações de modelos antes de selecionar aqueles que poderão ser utilizados no subsistema *FER* do **SpaceScream**.

<br>

## 1. Visão geral

O *FER Experiment* tem como objetivo investigar arquiteturas de redes neurais convolucionais para reconhecimento de expressões faciais, considerando tanto a capacidade de classificação quanto o custo computacional associado à inferência.

A investigação utiliza dois conjuntos de dados (*datasets*):

- *FER+*: conjunto de dados derivado do *FER2013*, com anotações de expressões faciais realizadas por múltiplos avaliadores e oito classes emocionais
- *RAF-DB Basic*: conjunto de dados de expressões faciais com sete classes emocionais, utilizando imagens faciais alinhadas e rótulos categóricos

São investigadas cinco modelos de *CNN*:

- *MobileNetV3-Small*: arquitetura *MobileNetV3* em sua variante *Small*, com menor número de parâmetros e operações
- *MobileNetV3-Large*: arquitetura *MobileNetV3* em sua variante *Large*, com maior capacidade de representação
- *EfficientNetV2-S*: arquitetura *EfficientNetV2* em sua versão *pequena*, com menor número de parâmetros e operações
- *EfficientNetV2-M*: arquitetura *EfficientNetV2* em sua versão *média*, com número equilibrado de parâmetros e operações
- *EfficientNetV2-L*: arquitetura *EfficientNetV2* em sua versão *grande*, com maior número de parâmetros e operações

Os modelos são treinados utilizando *transfer learning*, a partir de pesos pré-treinados no *ImageNet*e adaptando suas camadas classificadoras à tarefa de reconhecimento de expressões faciais.

As arquiteturas são investigadas em diferentes resoluções de entrada, permitindo avaliar o compromisso entre qualidade de classificação, complexidade do modelo e custo de inferência.

Além da avaliação convencional nos respectivos conjuntos de teste, o ambiente contempla experimentos *cross-dataset*, nos quais modelos treinados em um conjunto de dados são avaliados em outro, permitindo investigar sua capacidade de generalização diante de diferenças entre as distribuições de imagens e anotações.

## 2. Datasets

Os experimentos utilizam os conjuntos *FER+* e *RAF-DB Basic*. Ambos possuem carregadores próprios, localizadas em `fer_experiment/src/datasets/`, responsáveis pela leitura das imagens, interpretação das anotações, organização das partições e aplicação das transformações necessárias.

Os arquivos originais dos conjuntos de dados não são distribuídos neste repositório. Sua obtenção deve ser realizada por meio das fontes oficiais ou dos canais de distribuição autorizados, respeitando os respectivos termos de uso e licenciamento.

A licença MIT adotada para o código-fonte deste projeto não se estende automaticamente aos *datasets* ou aos artefatos derivados deles.

### 2.1. FER+

O *FER+* é uma extensão do *FER2013* que disponibiliza anotações realizadas por múltiplos avaliadores para cada imagem.

O conjunto utilizado possui oito classes emocionais:

1. *Neutral*
2. *Happiness*
3. *Surprise*
4. *Sadness*
5. *Anger*
6. *Disgust*
7. *Fear*
8. *Contempt*

As anotações são armazenadas em `fer2013new.csv`, contendo os votos atribuídos pelos avaliadores às diferentes categorias.

Além dessas classes, as anotações incluem as categorias auxiliares *unknown* e *NF* (*Not a Face*), utilizadas para representar, respectivamente, casos de ambiguidade e imagens sem uma face válida, respectivamente.

O carregador implementado em src/datasets/ferplus.py contempla dois modos de processamento dos rótulos:

- *crossentropy*: utiliza os votos dos avaliadores para construir uma distribuição de probabilidades entre as classes emocionais, selecionando até 3 categorias de acordo com o procedimento de processamento dos votos. Esse modo é utilizado durante o treinamento, permitindo que a função de perda considere a distribuição dos votos em vez de somente uma classe predominante.
- *majority*: determina a classe predominante a partir dos votos dos avaliadores. Para que uma categoria seja aceita, ela deve representar mais de 50% dos votos considerados. Esse modo é utilizado na validação e no teste, produzindo rótulos categóricos para a avaliação de classificação.

As categorias *unknown* e *NF* não são utilizadas como classes de saída do modelo. Amostras incompatíveis com o processamento dos votos são rejeitadas pelo carregador.

As imagens são organizadas utilizando as divisões oficiais associadas ao FER2013:

| **Partição** | **Diretório original** | **Utilização** |
|---|---|---|
| train | FER2013Train/ | Treinamento dos modelos |
| valid | FER2013Valid/ | Avaliação do treinamento e seleção do checkpoint |
| test | FER2013Test/ | Avaliação final da classificação com dados não utilizados no treinamento |

O carregador associa essas divisões aos diretórios `FER2013Train/`, `FER2013Valid/` e `FER2013Test/`, utilizando os identificadores das imagens presentes em `fer2013new.csv`.

A implementação correspondente está em `fer_experiment/src/datasets/ferplus.py`.

### 2.2. RAF-DB Basic

O RAF-DB (Real-world Affective Faces Database) é um conjunto de dados desenvolvido para pesquisas em reconhecimento de expressões faciais em condições reais.

O projeto utiliza exclusivamente sua variante Basic, que contempla sete classes emocionais:

1. Surprise
2. Fear
3. Disgust
4. Happiness
5. Sadness
6. Anger
7. Neutral

O conjunto disponibiliza uma divisão oficial entre treinamento e teste. Como não existe uma divisão oficial independente de validação no protocolo utilizado, o projeto reserva uma fração das amostras do conjunto oficial de treinamento para essa finalidade.

A divisão é realizada de maneira estratificada por classe, preservando aproximadamente a proporção das classes nos conjuntos resultantes.

A configuração utilizada é:

| Partição | Origem | Utilização |
|---|---|---|
| Treinamento | 85% das amostras do conjunto oficial de treinamento | Atualização dos parâmetros dos modelos |
| Validação | 15% das amostras do conjunto oficial de treinamento | Acompanhamento do treinamento e seleção do checkpoint |
| Teste | conjunto oficial de teste, preservado integralmente | Avaliação final da classificação |

A divisão de treinamento e validação utiliza a semente aleatória definida na configuração do projeto, permitindo reproduzir a seleção das amostras.

O carregador implementado em `fer_experiment/src/datasets/rafdb.py` utiliza as imagens alinhadas disponibilizadas pelo *dataset* e converte os rótulos originais para índices compatíveis com as classes utilizadas pelo projeto.

### 2.3. Licenciamento e obtenção dos datasets

Os conjuntos de dados utilizados possuem condições próprias de acesso, utilização e redistribuição. A licença MIT adotada para o código-fonte deste projeto não se estende automaticamente aos datasets ou aos artefatos derivados deles.

#### FER+:

O repositório oficial do *FER+* disponibiliza o código-fonte e os arquivos de anotações sob a MIT License, conforme indicado em seu arquivo `LICENSE.md`.

Entretanto, as imagens utilizadas pelo *FER+* são provenientes do *FER2013*, que é distribuído separadamente. A documentação oficial da *Microsoft* informa que as imagens não são hospedadas no repositório *FER+* e orienta sua obtenção pela fonte original.

Fontes oficiais:

- [`Microsoft FER+` — repositório oficial](https://github.com/microsoft/FERPlus)
- [`FER2013` — competição original no Kaggle](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)

Para utilizar o FER+ neste ambiente, é necessário disponibilizar os arquivos de anotações e as imagens correspondentes, organizados conforme a estrutura esperada pelo carregador, dentro da pasta `fer_experiment/datasets/FERPlus/`.

A licença MIT do repositório FER+ não deve ser interpretada como autorização automática para redistribuir as imagens do *FER2013*.

#### RAF-DB:

O RAF-DB é disponibilizado pelos responsáveis pelo dataset para fins de pesquisa não comercial, mediante condições específicas de acesso e utilização.

As condições de uso divulgadas para o conjunto estabelecem restrições à reprodução, cópia, publicação, distribuição e exploração comercial das imagens e de dados derivados.

O acesso ao dataset deve ser solicitado e realizado conforme as condições estabelecidas pelos responsáveis por sua manutenção.

Fonte oficial

- [`RAF-DB — página oficial dos responsáveis`](http://www.whdeng.cn/RAF/model1.html)

As restrições aplicáveis ao dataset permanecem válidas independentemente da licença MIT deste repositório. Os arquivos originais não são incluídos na distribuição pública do projeto.

### 2.4. Checkpoints e artefatos derivados

Os arquivos de checkpoints `.pth` produzidos pelos experimentos não são disponibilizados neste repositório.

Essa decisão considera tanto o tamanho dos arquivos quanto a necessidade de respeitar as condições de utilização dos conjuntos de dados empregados no treinamento.

A disponibilização pública de pesos treinados com esses dados não deve ser considerada automaticamente autorizada pela licença do código-fonte ou pela permissão de acesso aos datasets.

### 2.5. Organização local dos datasets

Os carregadores esperam que os datasets estejam disponíveis no diretório `datasets/`, respeitando a seguinte organização:

```text
fer_experiment/datasets/
├── FERPlus/
│   ├── data/
│   │   ├── FER2013Train/
│   │   │   ├── fer0000000.png
│   │   │   ├── fer0000001.png
│   │   │   ├── fer0000002.png
│   │   │   ├── ...
│   │   │   ├── fer0028637.png
│   │   │   └── label.csv
│   │   ├── FER2013Valid/
│   │   │   ├── fer0028638.png
│   │   │   ├── fer0028639.png
│   │   │   ├── fer0028640.png
│   │   │   ├── ...
│   │   │   ├── fer0032219.png
│   │   │   └── label.csv
│   │   └── FER2013Test/
│   │       ├── fer0032220.png
│   │       ├── fer0032222.png
│   │       ├── fer0032223.png
│   │       ├── ...
│   │       ├── fer0035801.png
│   │       └── label.csv
│   ├── src/
│   │   └── ...
│   └── fer2013new.csv
└── RAFDB_Basic/
    ├── Annotation/
    │   └── ...
    ├── EmoLabel/
    │   └── list_patition_label.txt
    ├── Feature/
    │   └── ...
    └── Image/
        └── aligned/
            ├── train_00001_aligned.jpg
            ├── train_00002_aligned.jpg
            ├── train_00003_aligned.jpg
            ├── ...
            ├── train_12271_aligned.jpg
            ├── test_0001_aligned.jpg
            ├── test_0002_aligned.jpg
            ├── test_0003_aligned.jpg
            ├── ...
            └── test_3068_aligned.jpg
```

A estrutura apresentada é ilustrativa. Os diretórios devem conter todas as imagens e anotações correspondentes às respectivas divisões.

No caso do *FER+*, os nomes das imagens devem manter a correspondência com os identificadores presentes nas anotações fer2013new.csv.

No *RAF-DB Basic*, o carregador utiliza `EmoLabel/list_patition_label.txt` e as imagens da pasta `Image/aligned/`. Os arquivos compactados e os demais recursos originais do dataset não são necessários para a execução dos experimentos quando as imagens alinhadas já estão disponíveis.

Os caminhos dos datasets são definidos em `fer_experiment/src/config/experiment_config.py`.

## 3. Metodologia experimental

### 3.1. Arquiteturas avaliadas

O projeto utiliza arquiteturas disponibilizadas pelo *Torchvision*, inicializadas com pesos pré-treinados no *ImageNet* e adaptadas à classificação de expressões faciais por meio da substituição da camada classificadora final.

O experimento é conduzido em oito configurações distintas de arquiteturas e resoluções, baseadas nas arquiteturas da biblioteca Torchvision:

| **Arquitetura** | **Variante** | **Resoluções investigadas** |
|---|---|---|
| MobileNetV3 | Small | 224 × 224 |
| MobileNetV3 | Large | 224 × 224 |
| EfficientNetV2 | Small | 224 × 224 e 384 × 384 |
| EfficientNetV2 | Medium | 224 × 224 e 480 × 480 |
| EfficientNetV2 | Large | 224 × 224 e 480 × 480 |

A construção dos modelos é centralizada em `fer_experiment/src/models/model_factory.py`, enquanto as configurações específicas das arquiteturas são mantidas em `fer_experiment/src/models/model_configs.py`.

As resoluções são configuradas em `fer_experiment/src/config/experiment_config.py` e podem ser associadas às arquiteturas durante a execução dos experimentos.

O redimensionamento e a normalização utilizam as configurações de pré-processamento associadas aos pesos pré-treinados de cada arquitetura, incluindo médias, desvios-padrão e interpolação.

A seleção de diferentes tamanhos de rede e resoluções permite investigar o compromisso entre capacidade de classificação, complexidade do modelo e custo de inferência.

### 3.2. Pré-processamento e data augmentation

O pré-processamento das imagens é realizado em `fer_experiment/src/datasets/transforms.py`.

Durante o treinamento, são utilizadas transformações de aumento de dados (*data augmentation*) para ampliar a variedade de exemplos apresentados ao modelo:

- Redimensionamento para a resolução selecionada
- Espelhamento horizontal aleatório, com probabilidade de 50%
- Rotação aleatória de até 10 graus em cada direção
- Preenchimento com valor zero nas regiões vazias resultantes da rotação
- Conversão para tensor
- Normalização com as médias e os desvios-padrão associados aos pesos pré-treinados

Nas etapas de validação e teste, são utilizadas transformações determinísticas, sem aumentações aleatórias.

Essa separação permite que as variações artificiais sejam aplicadas exclusivamente durante o treinamento, mantendo a consistência das avaliações.

### 3.3. Estratégia de treinamento

A utilização de pesos pré-treinados caracteriza uma abordagem de *transfer learning*. As representações visuais inicialmente aprendidas no *ImageNet* são adaptadas à tarefa de reconhecimento de expressões faciais.

O treinamento utiliza duas etapas:

#### Fase 1 - Backbone congelado:

Inicialmente, os parâmetros das camadas convolucionais do modelo pré-treinado são mantidos congelados. Nessa etapa, são treinadas as camadas responsáveis pela classificação das expressões faciais.

Essa abordagem permite adaptar a camada classificadora às categorias dos conjuntos de dados sem modificar inicialmente as representações visuais aprendidas durante o pré-treinamento.

#### Fase 2 - Fine-tuning:

Na segunda etapa, os parâmetros do modelo são descongelados para atualização, permitindo que toda a rede neural possa ser treinável. As camadas Batch Normalization permanecem em modo de avaliação durante o fine-tuning, conforme a configuração experimental.

Essa etapa permite adaptar as representações internas da arquitetura às características específicas dos conjuntos de dados de expressões faciais.

A transição para essa etapa utiliza *warmup* linear para aumentar gradualmente a taxa de aprendizado nas primeiras épocas, buscando reduzir instabilidades decorrentes de alterações bruscas nos pesos pré-treinados.

A configuração utiliza o otimizador *AdamW*, com taxas de aprendizado distintas para cada etapa e arquitetura.

O treinamento também utiliza *early stopping*, monitorando a perda de validação. O objetivo é interromper a execução quando não houver melhora durante um número determinado de épocas consecutivas.

O melhor checkpoint é selecionado considerando a evolução dessa métrica, e seus pesos são restaurados ao final do treinamento.

### 3.4. Configurações gerais

As principais configurações experimentais estão centralizadas em `fer_experiment/src/config/experiment_config.py`.

As configurações gerais incluem:

| **Parâmetro** | **Configuração** |
|---|---|
| Semente aleatória | 42 |
| Execução determinística | Habilitada quando suportada |
| Batch size de treinamento | 8 |
| Número de workers | 0 |
| Pin memory | Desabilitado |
| Épocas máximas com backbone congelado | 5 |
| Épocas máximas de fine-tuning | 25 |
| Early stopping patience | 5 |
| Early stopping min delta | 0 |
| Otimizador | AdamW |
| Betas do AdamW | (0.9, 0.999) |
| Epsilon do AdamW | 0.00000001 |
| Weight decay | 0.01 |
| Batch Normalization no fine-tuning | Evaluation |
| Épocas de warmup | 2 |
| Fator inicial do warmup | 0.1 |
| Proporção de validação do RAF-DB | 15% |

As implementações estão distribuídas entre:
- `fer_experiment/src/training/trainer.py`: coordenação do treinamento, validação e controle das etapas
- `fer_experiment/src/training/losses.py`: definição das funções de perda
- `fer_experiment/src/training/metrics.py`: cálculo das métricas utilizadas no acompanhamento
- `fer_experiment/src/training/callbacks.py`: mecanismos auxiliares, incluindo controle de *early stopping*
- `fer_experiment/src/datasets/transforms.py`: transformações e pré-processamento das imagens

Com o warmup, as taxas de aprendizado utilizadas são:

| **Arquitetura** | **Épocas 1 a 5** | **Época 6** | **Época 7** | **Épocas 8 em diante, até no máximo 30** |
|---|---|---|---|---|
|MobileNetV3-Small|0.001|0.00001|0.000055|0.0001|
|MobileNetV3-Large|0.001|0.00001|0.000055|0.0001|
|EfficientNetV2-S|0.001|0.000001|0.0000055|0.00001|
|EfficientNetV2-M|0.001|0.000001|0.0000055|0.00001|
|EfficientNetV2-L|0.001|0.000001|0.0000055|0.00001|

O início do *fine-tuning* corresponde à primeira época de *warmup*, utilizando 10% da taxa de aprendizado final. Na época seguinte, a taxa é elevada para 55%, atingindo seu valor integral após o *warmup*.

As configurações são aplicadas conforme o *dataset*, a arquitetura e a resolução selecionados para cada execução.

## 4. Avaliação das arquiteturas

A avaliação das arquiteturas modelos x *datasets* está organizada em duas dimensões complementares: desempenho de classificação e desempenho computacional.

### 4.1. Avaliação de classificação

O módulo `fer_experiment/src/evaluation/classification.py` realiza a avaliação dos modelos nos conjuntos de teste, comparando as previsões produzidas pela rede neural com os rótulos de referência.

São calculadas as seguintes métricas:

- *Test loss*: perda média calculada no conjunto de teste
- *Accuracy*: proporção de classificações corretas em relação ao total de amostras
- *Precision macro*: média da precisão calculada individualmente para cada classe
- *Recall macro*: média do recall calculado individualmente para cada classe
- *F1-score macro*: média do F1-score das classes (média harmônica entre precisão e recall), atribuindo o mesmo peso a cada classe
- *Confusion Matrix*: matriz que apresenta a distribuição das classificações corretas e incorretas entre as classes

A utilização de métricas macro é particularmente relevante devido ao desequilíbrio na distribuição de amostras disponíveis para cada conjunto de classes, pois atribui o mesmo peso às categorias durante o cálculo das métricas.

### 4.2. Avaliação de desempenho computacional

Além da qualidade da classificação, os modelos são avaliados quanto ao custo computacional associado à inferência. O módulo `fer_experiment/src/evaluation/performance.py` mede o custo computacional associado à utilização de cada arquitetura.

São avaliadas as seguintes propriedades:

- Quantidade total de parâmetros da rede
- Quantidade de parâmetros treináveis
- Tamanho do arquivo de checkpoint (em MiB)
- Quantidade estimada de operações MACs por imagem
- Latência média de inferência (em milissegundos)
- Desvio-padrão da latência medida
- Percentil 50 (P50) da latência
- Percentil 95 (P95) da latência
- *Throughput*, em imagens processadas por segundo
- Pico de memória CUDA alocada, quando aplicável

A avaliação de latência de inferência utiliza lote de tamanho 1, com 20 iterações iniciais de aquecimento descartadas e 200 iterações efetivamente medidas.

As medições são realizadas em modo de avaliação e sem cálculo de gradientes. Quando a inferência é executada em CUDA, são utilizadas sincronizações para que os tempos registrados correspondam à execução efetiva das operações no dispositivo.

O objetivo dessa avaliação é permitir a comparação entre precisão de classificação e custo computacional, considerando também os requisitos de execução em tempo real da aplicação *SpaceScream*.

> **Observação**: os resultados de desempenho dependem do hardware, do dispositivo de execução, das versões das bibliotecas e das condições do ambiente de teste. Comparações devem considerar essas condições, especialmente quando os resultados forem obtidos em máquinas diferentes.

### 4.3. Benchmarks

Os resultados individuais dos experimentos são consolidados em dois arquivos CSV:

- `fer_experiment/results/benchmarks/classification_benchmark.csv`
- `fer_experiment/results/benchmarks/performance_benchmark.csv`

O benchmark de classificação reúne as métricas de cada combinação de *dataset*, arquitetura e resolução.

O benchmark de desempenho reúne as propriedades computacionais correspondentes às mesmas configurações.

Esses arquivos permitem comparar as arquiteturas e identificar compromissos entre desempenho de classificação e custo computacional.

Os benchmarks são atualizados conforme novas execuções são realizadas, preservando os registros de configurações anteriores e atualizando os registros correspondentes quando uma combinação experimental é executada novamente.

### 4.4. Avaliação cross-dataset

Além das avaliações realizadas dentro de cada conjunto de dados, o projeto implementa experimentos de generalização *cross-dataset*.

Estes experimentos investigam a capacidade de generalização dos modelos treinados em um conjunto de dados, diante de imagens provenientes de outro conjunto, sem realizar treinamento adicional no dataset de destino.

São consideradas duas direções:

1. *FER+* → *RAF-DB Basic*: modelo treinado no *FER+* e avaliado no conjunto de teste do *RAF-DB Basic*
2. *RAF-DB Basic* → *FER+*: modelo treinado no *RAF-DB Basic* e avaliado no conjunto de teste do *FER+*

Como os conjuntos possuem quantidades diferentes de classes, a avaliação considera somente as sete categorias emocionais compartilhadas:

- Surprise
- Fear
- Disgust
- Happiness
- Sadness
- Anger
- Neutral

A classe Contempt, presente no *FER+*, é excluída da avaliação cruzada, permitindo estabelecer uma correspondência entre as categorias dos dois conjuntos.

O mapeamento entre as classes e os índices de saída dos modelos é implementado em `fer_experiment/src/evaluation/cross_dataset/label_mapping.py`.

As configurações específicas estão em `fer_experiment/src/evaluation/cross_dataset/cross_dataset_config.py`, enquanto o mapeamento de classes e a execução da avaliação são implementados nos demais módulos desse diretório.

Os resultados são armazenados separadamente para cada direção:

```text
fer_experiment/results/
└── cross_dataset/
    ├── ferplus_to_rafdb_basic/
    └── rafdb_basic_to_ferplus/
```

Essa avaliação permite investigar a capacidade de generalização dos modelos diante de diferenças na distribuição das imagens, nas condições de captura e nas características dos conjuntos de dados.

## 5. Estrutura do projeto

```text
fer_experiment/
├── datasets/
│   ├── FERPlus/
│   │   ├── data/
│   │   │   ├── FER2013Test/
│   │   │   ├── FER2013Train/
│   │   │   └── FER2013Valid/
│   │   ├── src/
│   │   ├── fer2013new.csv
│   │   ├── LICENSE.md
│   │   └── README.md
│   └── RAFDB_Basic/
│       ├── Annotation/
│       ├── EmoLabel/
│       ├── Feature/
│       ├── Image/
│       │   └── aligned/
│       └── README.txt
├── results/
│   ├── benchmarks/
│   ├── checkpoints/
│   │   ├── ferplus/
│   │   └── rafdb_basic/
│   ├── cross_dataset/
│   │   ├── ferplus_to_rafdb_basic/
│   │   └── rafdb_basic_to_ferplus/
│   └── metrics/
│       ├── ferplus/
│       └── rafdb_basic/
├── src/
│   ├── __init__.py
│   ├── config/
│   │   └── experiment_config.py
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── ferplus.py
│   │   ├── loaders.py
│   │   ├── rafdb.py
│   │   └── transforms.py
│   ├── evaluation/
│   │   ├── cross_dataset/
│   │   │   ├── __init__.py
│   │   │   ├── cross_dataset_config.py
│   │   │   ├── cross_dataset_dataset.py
│   │   │   ├── cross_dataset_evaluator.py
│   │   │   ├── label_mapping.py
│   │   │   └── run_cross_dataset.py
│   │   ├── classification.py
│   │   ├── classification_benchmark.py
│   │   ├── performance.py
│   │   └── performance_benchmark.py
│   ├── experiments/
│   │   └── run_experiments.py
│   ├── models/
│   │   ├── efficientnetv2.py
│   │   ├── mobilenetv3.py
│   │   ├── model_configs.py
│   │   ├── model_factory.py
│   │   └── model_utils.py
│   ├── training/
│   │   ├── callbacks.py
│   │   ├── losses.py
│   │   ├── metrics.py
│   │   └── trainer.py
│   └── utils/
│       └── reproducibility.py
├── main.py
├── main_cross_dataset.py
├── requirements.txt
└── README.md
```

Os diretórios `datasets/` e `results/checkpoints/` armazenam recursos que não são distribuídos no repositório. A estrutura apresentada destaca os principais componentes do ambiente experimental.

## 6. Requisitos

O ambiente experimental utiliza *Python* e bibliotecas específicas para treinamento, processamento de imagens, construção das redes neurais e avaliação dos resultados.

As, principais dependências estão especificadas em `requirements.txt`:

- Python 3.15.2 (64 bits)
- PyTorch 2.15.0
- Torchvision 0.29.2
- Scikit-learn 1.9.1
- NumPy 2.5.4
- Pillow 13.0.0
- THOP 0.1.1-2209072238

Para instalar as dependências, execute a partir da raiz do repositório:

```bash
python -m pip install -r fer_experiment/requirements.txt
```

A execução pode utilizar CPU ou GPU compatível com CUDA, conforme a disponibilidade do ambiente e as configurações de execução.

As versões indicadas representam o ambiente de desenvolvimento utilizado no projeto. A instalação em outros ambientes deve considerar a compatibilidade entre Python, PyTorch, Torchvision e as respectivas distribuições disponíveis.

## 7. Execução dos experimentos

Os experimentos podem ser executados individualmente por meio de `main.py` (e `main_cross_dataset`, para a avaliação cruzada), permitindo selecionar o conjunto de dados, a arquitetura e a resolução de entrada, por meio de argumentos de linha de comando.

### 7.1. Treinamento e avaliação individual

A estrutura do comando é:

```bash
python fer_experiment/main.py --dataset DATASET --model MODELO --resolution RESOLUCAO
```

Os argumentos disponíveis são:

| **Argumento** | **Valores aceitos** |
|---|---|
| --dataset | `ferplus`, `rafdb_basic` |
| --model | `mobilenet_v3_small`, `mobilenet_v3_large`, `efficientnet_v2_s`, `efficientnet_v2_m`, `efficientnet_v2_l` |
| --resolution | `224`, `384`, `480` |

Exemplo de execução:

```bash
python fer_experiment/main.py --dataset rafdb_basic --model mobilenet_v3_large --resolution 224
```

A combinação selecionada é encaminhada ao módulo run_experiments.py, que coordena o carregamento dos dados, a construção do modelo, o treinamento, a avaliação de classificação, a avaliação de desempenho e o armazenamento dos resultados.

Para consultar os argumentos disponíveis:

```bash
python fer_experiment/main.py --help
```

### 7.2. Avaliação cross-dataset

A avaliação cross-dataset é executada separadamente por meio do arquivo `main_cross_dataset.py`.

Sua estrutura é:

```bash
python fer_experiment/main_cross_dataset.py --source-dataset DATASET_ORIGEM --target-dataset DATASET_DESTINO --model MODELO --resolution RESOLUCAO
```

Os argumentos disponíveis são:

| **Argumento** | **Valores aceitos** |
|---|---|
| --source-dataset | `ferplus`, `rafdb_basic` |
| --target-dataset | `rafdb_basic`, `ferplus` |
| --model | `mobilenet_v3_small`, `mobilenet_v3_large`, `efficientnet_v2_s`, `efficientnet_v2_m`, `efficientnet_v2_l` |
| --resolution | `224`, `384`, `480` |

Exemplo: modelo treinado no *FER+* e avaliado no *RAF-DB Basic*:

```bash
python fer_experiment/main_cross_dataset.py --source-dataset ferplus --target-dataset rafdb_basic --model mobilenet_v3_large --resolution 224
```

Exemplo: modelo treinado no RAF-DB Basic e avaliado no FER+:

```bash
python fer_experiment/main_cross_dataset.py --source-dataset rafdb_basic --target-dataset ferplus --model efficientnet_v2_s --resolution 384
```

Para consultar as opções disponíveis:

```bash
python fer_experiment/main_cross_dataset.py --help
```

A avaliação utiliza o checkpoint correspondente à arquitetura, resolução e dataset de origem selecionados. Portanto, o treinamento da configuração correspondente deve ter sido realizado previamente.

As combinações de arquiteturas e resoluções consideradas nessa avaliação estão definidas em `fer_experiment/src/evaluation/cross_dataset/cross_dataset_config.py`.

## 8. Resultados e artefatos experimentais

Os resultados são armazenados em `fer_experiment/results/`, organizados de acordo com a finalidade de cada arquivo.

### 8.1. Métricas individuais

Os resultados de cada treinamento e avaliação são armazenados individualmente em arquivos JSON, no diretório `fer_experiment/results/metrics/`:

```text
results/
└── metrics/
    ├── ferplus/
    │   ├── mobilenet_v3_small_224.json
    │   └── ...
    └── rafdb_basic/
        ├── efficientnet_v2_s_224.json
        └── ...
```

Os registros incluem informações sobre:

- Identificação do dataset, arquitetura e resolução
- Configurações utilizadas no treinamento
- Histórico das épocas
- Métricas de classificação
- Métricas de desempenho computacional

Esses arquivos permitem consultar os resultados de uma configuração específica e recuperar informações relevantes sobre as condições em que o experimento foi executado.

### 8.2. Checkpoints

O diretório `fer_experiment/results/checkpoints/` armazena os melhores pesos aprendidos pelos modelos treinados, em arquivos `.pth`:

```text
fer_experiment/results/
└──checkpoints/
    ├── ferplus/
    │   ├── efficientnet_v2_s_224_best.pth
    │   ├── mobilenet_v3_large_224_best.pth
    │   └── ...
    └── rafdb_basic/
        ├── mobilenet_v3_large_224_best.pth
        ├── mobilenet_v3_small_224_best.pth
        └── ...
```

Os arquivos de checkpoint podem ser utilizados para restaurar os modelos treinados e realizar avaliações posteriores, incluindo os experimentos cross-dataset. Além disso, eles são essenciais para realizar posteriormente a integração com a aplicação principal.

### 8.3. Benchmarks consolidados

Os resultados consolidados são armazenados no diretório `fer_experiment/results/benchmarks/` em arquivos `CSV `, contendo os resultados de diferentes configurações experimentais:

```text
fer_experiment/results/
└── benchmarks/
    ├── classification_benchmark.csv
    └── performance_benchmark.csv
```

São produzidos dois benchmarks:

- `classification_benchmark.csv`: reúne as métricas de classificação dos modelos, permitindo comparar sua capacidade de reconhecimento das expressões faciais.
- `performance_benchmark.csv`: reúne as métricas de desempenho computacional, permitindo comparar a complexidade e o custo de inferência das arquiteturas.

Os benchmarks são atualizados conforme novas execuções são realizadas, preservando os registros de configurações anteriores e atualizando os registros correspondentes quando uma combinação experimental é executada novamente.

Os benchmarks permitem comparar sistematicamente as arquiteturas, os datasets e as resoluções utilizadas, identificando sua viabilidade e compromisso entre qualidade de inferência e custo de desempenho.

### 8.4. Resultados cross-dataset

Os resultados das avaliações *cross-dataset* são armazenados em arquivos JSON, organizados por direção de avaliação:

```text
fer_experiment/results/
└── cross_dataset/
    ├── ferplus_to_rafdb_basic/
    └── rafdb_basic_to_ferplus/
```

Os resultados agregados podem ser utilizados para analisar as diferenças entre a avaliação dentro do próprio dataset e a avaliação em um dataset distinto.

## 9. Reprodutibilidade e considerações experimentais

O ambiente experimental contempla mecanismos para controlar fontes de aleatoriedade e tornar os procedimentos reproduzíveis. A reprodutibilidade é considerada desde a configuração dos experimentos até o armazenamento dos resultados.

As configurações incluem:

- Semente aleatória global definida como 42
- Configuração de operações determinísticas, quando suportadas
- Divisão estratificada e reproduzível do conjunto oficial de treinamento do *RAF-DB Basic*
- Configurações centralizadas de arquiteturas, resoluções e hiperparâmetros, para treinamento e avaliação
- Registro das configurações experimentais e dos resultados individuais em arquivos JSON
- Consolidação dos resultados em benchmarks *CSV*

A execução determinística busca reduzir variações entre execuções. Mas, apesar desses mecanismos, pequenas diferenças podem ocorrer entre ambientes de execução devido a diferenças de hardware, versões de bibliotecas, implementações de operações numéricas e disponibilidade de operações determinísticas.

Por esse motivo, a comparação de resultados deve considerar as condições em que cada experimento foi executado.

## 10. Referências e créditos

### FER+

Barsoum, E.; Zhang, C.; Canton F., C.; Zhang, Z. **Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution**. Proceedings of the ACM International Conference on Multimodal Interaction (ICMI), 2016. Disponível em: [https://github.com/microsoft/FERPlus](https://github.com/microsoft/FERPlus)

### FER2013

Goodfellow, I. J. et al. **Challenges in Representation Learning: A Report on Three Machine Learning Contests**. International Conference on Neural Information Processing, 2013. Disponível em: [https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)

### RAF-DB

Li, S.; Deng, W.; Du, J. **Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild**. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017. Disponível em: [http://www.whdeng.cn/RAF/model1.html](http://www.whdeng.cn/RAF/model1.html)

### MobileNet-V3

Howard, A. et al. **Searching for MobileNetV3**. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2019. Disponível em: [https://openaccess.thecvf.com/content_ICCV_2019/papers/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.pdf](https://openaccess.thecvf.com/content_ICCV_2019/papers/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.pdf)

### EfficientNet-V2

Tan, M.; Le, Q. V. **EfficientNetV2: Smaller Models and Faster Training**. Proceedings of the 38th International Conference on Machine Learning (ICML), 2021. Disponível em: [https://proceedings.mlr.press/v139/tan21a/tan21a.pdf](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf)

As arquiteturas são utilizadas por meio das implementações disponibilizadas pelo *Torchvision*, respeitando os respectivos termos de uso.

### 10.1 Relação com o projeto SpaceScream

Este experimento foi feito como parte do projeto *SpaceScream*, que integra os modelos treinados para reconhecimento de expressões faciais em uma aplicação interativa.

Para informações sobre a aplicação integrada e a utilização dos modelos *FER* em tempo real, consulte o [README da aplicação SpaceScream](../spacescream/README.md).

Para informações gerais sobre o projeto, consulte o [README principal](../README.md).