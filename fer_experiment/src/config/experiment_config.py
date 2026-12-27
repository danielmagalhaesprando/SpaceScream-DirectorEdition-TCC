########################################################################################################################################################################
# Configurações gerais do experimento (localizações dos dados, seleção de técnicas e parâmetros específicos dos treinamentos)
########################################################################################################################################################################

# Import utilizado para representar e manipular caminhos de arquivos e diretórios
from pathlib import Path

# Configurações sobre diretórios e caminhos de arquivos utilizados nos experimentos:
########################################################################################################################################################################
# Diretório raiz do projeto, fer_experiment/
PROJECT_ROOT = Path(__file__).resolve().parents[2] # obtido a partir do caminho do arquivo atual

# Diretório onde os datasets originais utilizados no experimento estão armazenados, fer_experiment/datasets/
DATASETS_DIR = PROJECT_ROOT / "datasets"
# Diretório onde os resultados produzidos pelos experimentos serão armazenados, fer_experiment/results/
RESULTS_DIR = PROJECT_ROOT / "results"

# Diretório onde os checkpoints .pth dos modelos treinados serão armazenados, fer_experiment/results/checkpoints/
# Eles armazenam o estado de um modelo em determinado momento do treinamento (salvando os melhores pesos encontrados, considerando a perda de validação)
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
# Diretório onde os resultados medidos .json dos experimentos serão armazenados, fer_experiment/results/metrics/
# Armazenando tanto métricas de acurácia (como precisão, recall e F1-score) quanto métricas de desempenho (como tempo de inferência e uso de memória)
METRICS_DIR = RESULTS_DIR / "metrics"
# Caminho onde os benchmarks .csv de precisão dos experimentos serão armazenados, fer_experiment/results/benchmarks/classification_benchmark.csv
# (armazenando os resultados consolidados de precisão de todos os experimentos realizados, permitindo comparações entre diferentes modelos e datasets)
CLASSIFICATION_BENCHMARK_PATH = RESULTS_DIR / "benchmarks" / "classification_benchmark.csv"
# Caminho onde os benchmarks .csv de desempenho dos experimentos serão armazenados, fer_experiment/results/benchmarks/performance_benchmark.csv
# (armazenando os resultados consolidados de desempenho de todos os experimentos realizados, permitindo comparações entre diferentes modelos e datasets)
PERFORMANCE_BENCHMARK_PATH = RESULTS_DIR / "benchmarks" / "performance_benchmark.csv"

# Configurações dos datasets de expressões faciais utilizados nos experimentos:
########################################################################################################################################################################
DATASET_CONFIGS = {
    # Configurações do dataset FERPlus, que contém 8 classes rotuladas de emoções básicas
    "ferplus": {
        "root_dir": DATASETS_DIR / "FERPlus",
        "num_classes": 8,
    },
    # Configurações do dataset RAF-DB, variante Basic, que contém 7 classes rotuladas de emoções básicas
    "rafdb_basic": {
        "root_dir": DATASETS_DIR,
        "num_classes": 7,
    },
}

# Configurações dos modelos de CNN utilizados nos experimentos:
########################################################################################################################################################################
MODEL_NAMES = (
    "mobilenet_v3_small", # MobileNet v.3, variante Small, projetada para oferecer ótima eficiência computacional com precisão razoavelmente boa
    "mobilenet_v3_large", # MobileNet v.3, variante Large, projetada para oferecer uma precisão maior que a variante Small, mas com custo computacional um pouco maior

    "efficientnet_v2_s", # EfficientNet v.2, variante Small, projetada para oferecer mais precisão que a MobileNet, mas com custo computacional um pouco maior
    "efficientnet_v2_m", # EfficientNet v.2, variante Medium, projetada para oferecer um equilíbrio entre precisão e custo computacional dentro da família EfficientNet
    "efficientnet_v2_l", # EfficientNet v.2, variante Large, projetada para oferecer a máxima precisão entre todos os modelos, mas exigindo o maior custo computacional
)

# Configurações das resoluções de entrada utilizadas nos experimentos:
########################################################################################################################################################################
RESOLUTION_CONFIGS = {
    "224": 224,
    "384": 384,
    "480": 480,
}

# Configurações gerais para garantir a reprodutibilidade dos experimentos:
#########################################################################################################################################################################
RANDOM_SEED = 42 # Semente utilizada para inicializar geradores de números pseudo-aleatórios, para que os resultados possam ser reproduzidos em execuções subsequentes
DETERMINISTIC = True # Configuração para solicitar que as operações de treinamento e inferência sejam determinísticas quando possível, evitando variações nos resultados

# Configurações de carregamento de dados e treinamento dos modelos:
########################################################################################################################################################################
# Tamanho do lote de dados (quantidade de imagens) a ser processado durante o treinamento, antes de atualizar os pesos do modelo
BATCH_SIZE = 8
# Modo de funcionamento das camadas de normalização em lote durante a fase de fine-tuning, para que elas não atualizem suas estatísticas internas
BATCHNORM_FINETUNE_MODE = "eval"
# Número de subprocessos utilizados para carregar os dados em paralelo durante o treinamento (0 significa que o carregamento será feito no processo principal)
NUM_WORKERS = 0
# Configuração para que os dados carregados sejam armazenados em memória RAM (caso suportado pelo Sistema Operacional), para acelerar o acesso durante o treinamento
PIN_MEMORY = False

# Configurações de medição do desempenho de inferência dos modelos:
########################################################################################################################################################################
# Tamanho do lote de dados (quantidade de imagens) a ser processado durante produção das inferências, antes de medir o desempenho do modelo
INFERENCE_BATCH_SIZE = 1 # (utilizando 1 batch por inferência, para que o tempo e a latência possam ser medidos diretamente, sem influência do tamanho do lote)
# Número de iterações iniciais de aquecimento, que serão descartadas ao medir o desempenho do modelo
PERFORMANCE_WARMUP_ITERATIONS = 20 # (para impedir que as operações de inicialização afetem a medição do desempenho do modelo)
# Número de iterações de inferência que serão efetivamente utilizadas para medir o desempenho do modelo, após as iterações de aquecimento
PERFORMANCE_MEASURE_ITERATIONS = 200

# Configurações de treinamento dos modelos e transfer learning:
########################################################################################################################################################################
# Número de épocas de treinamento com as camadas convolucionais do modelo congeladas (pesos não atualizados), para treinar apenas as camadas de classificação do modelo
FROZEN_EPOCHS = 5 # (isso é feito para aproveitar o pré-treinamento feito com ImageNet, e evitar que ela esqueça (catastrophic forgetting) o que já aprendeu lá)
# Número de épocas de treinamento com todas as camadas do modelo treináveis (pesos atualizáveis), para realizar o fine-tuning do modelo
FINETUNE_EPOCHS = 25 # (dessa forma, adaptando as características visuais aprendidas no ImageNet às características específicas das expressões faciais)

# Entretanto, não necessariamente todas execuções chegarão a 30 épocas: Elas podem ser interrompidas antes, para evitar overfitting (sobreajuste)
# Número de épocas consecutivas aceitáveis sem melhoria nas medidas de aprendizado do modelo, antes de interromper o treinamento antecipadamente (early stopping)
EARLY_STOPPING_PATIENCE = 5 # (neste caso, a medido sendo avaliada se está melhorando ou não é a diminuição do erro (validation loss) cometido pelo modelo)
# Valor mínimo de melhoria na medida de aprendizado do modelo para considerar que houve progresso, evitando interrupções prematuras do treinamento
EARLY_STOPPING_MIN_DELTA = 0.0 # (com delta mínimo de 0, qualquer redução na validation loss é considerada uma melhora no processo de aprendizado)
# (Obs.: o contador de early stopping é resetado entre as etapas de congelamento e fine-tuning)

# Otimizador: algoritmo responsável por atualizar os pesos da rede neural durante o treinamento
# AdamW é uma variante do algoritmo Adam, com desacoplamento do weight decay da atualização adaptativa dos gradientes
OPTIMIZER_NAME = "AdamW" # Ele ajusta os filtros para reconhecer melhor a imagem; e só depois ele "encolhe" levemente os pesos, para evitar que a rede decore os dados
# Para fine-tuning, o AdamW converge relativamente bem rápido, e protege os pesos pré-treinados contra alterações bruscas (catastrophic forgetting)

# Parâmetros beta utilizados pelo AdamW, controlando a taxa de decaimento das médias móveis dos gradientes e das suas variâncias
ADAM_BETAS = (0.9, 0.999) # influenciando a estabilidade e a velocidade da convergência do treinamento
# Pequeno valor epsilon adicionado ao denominador do cálculo da atualização do AdamW
ADAM_EPS = 1e-8 # para previnir divisão por zero ao normalizar os gradientes, garantindo estabilidade numérica durante o treinamento

# Regularização: conjunto de técnicas utilizadas pelo AdamW para ajusatr os pesos do modelo durante o treinamento
WEIGHT_DECAY = 1e-2 # ele penaliza valores muito elevados dos pesos, para evitar overfitting e melhorar a generalização do modelo

# Taxa de aprendizado (tamanho do passo) durante o treinamento com as camadas convolucionais do modelo congeladas, para treinar apenas as camadas finais do modelo
FROZEN_LEARNING_RATE = 1e-3
# Taxas de aprendizado específicas para cada arquitetura durante a etapa com todas as camadas do modelo atualizáveis, para realizar o fine-tuning do modelo
FINETUNE_LEARNING_RATES = {
    "mobilenet_v3_small": 1e-4,
    "mobilenet_v3_large": 1e-4,
    # Os modelos EfficientNet possuem learning rate menor no fine-tuning pois são mais sensíveis a mudanças bruscas nos pesos, devido à sua complexidade e profundidade
    "efficientnet_v2_s": 1e-5,
    "efficientnet_v2_m": 1e-5,
    "efficientnet_v2_l": 1e-5,
}# (Obs.: a taxa de aprendizado é menor na etapa de fine-tuning para evitar destruir rapidamente o conhecimento adquirido anteriormente na etapa congelada)

# Configurações do warmup aplicado durante a transição para a etapa de fine-tuning, de modo a evitar instabilidades no treinamento
# O warmup aumenta gradualmente a taxa de aprendizado durante as primeiras épocas do fine-tuning antes de atingir seu valor integral
WARMUP_EPOCHS = 2
WARMUP_START_FACTOR = 0.1

# Configurações de data augmentation (aumento artificial da variedade dos dados) por meio de transformações nas imagens
# Para melhorar a capacidade de generalização dos modelos e evitar overfitting (sobreajuste) às imagens de treino
########################################################################################################################################################################
# Probabilidade de aplicar a flip horizontal (espelhamento) nas imagens, para simular variações na orientação facial
HORIZONTAL_FLIP_PROBABILITY = 0.5 # para evitar que o modelo dependa excessivamente de características posicionais específicas, como erguer sempre a sobrancelha direita
# Graus de rotação aleatória aplicados às imagens, para simular variações na orientação da cabeça 
ROTATION_DEGREES = 10
# Valor de preenchimento utilizado para preencher os pixels vazios nos cantos, resultantes da rotação das imagens, evitando deixar regiões indefinidas após a rotação
ROTATION_FILL = 0 # com fill = 0, as áreas vazias são preenchidas com preto antes da conversão e normalização da imagem

# Outras configurações de pré-processamento do treinamento dos datasets:
#########################################################################################################################################################################
# Proporção dos dados de treinamento que será utilizada para validação durante o treinamento, para avaliar o desempenho do modelo em dados não vistos
# A divisão é feita de maneira estratificada por classe, garantindo que a proporção de cada classe seja mantida tanto no conjunto de treinamento quanto no de validação
RAFDB_VALIDATION_SIZE = 0.15 # (utilizada especificamente para o dataset RAF-DB, que não possui um conjunto de validação separado do conjunto de treinamento e teste)