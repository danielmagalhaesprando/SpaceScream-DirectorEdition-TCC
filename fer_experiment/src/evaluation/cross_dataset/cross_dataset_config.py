########################################################################################################################################################################
# Configurações específicas para a avaliação cross-dataset dos modelos de reconhecimento de expressões faciais
########################################################################################################################################################################

# Importa configurações gerais do experimento
from src.config.experiment_config import (
    MODEL_NAMES, # Modelos utilizados (MobileNetv.3-Small, MobileNetv.3-Large, EfficientNetv.2-S, EfficientNetv.2-M e EfficientNetv.2-L)
    RESULTS_DIR, # Diretório onde os resultados da avaliação cross-dataset serão armazenados
    BATCH_SIZE, # Quantidade de imagens por lote de avaliação
    NUM_WORKERS, # Quantidade de subprocessos utilizados para carregar os dados durante a avaliação
    PIN_MEMORY, # Indica se a memória será fixada para transferências à GPU, quando disponível
)

# Configurações de diretórios de armazenamento utilizados na avaliação cross-dataset
########################################################################################################################################################################
# Diretório onde os resultados da avaliação cross-dataset serão armazenados
CROSS_DATASET_RESULTS_DIR = RESULTS_DIR / "cross_dataset"

# Configurações dos datasets utilizados na avaliação cross-dataset
########################################################################################################################################################################
# Identifica as duas direções de avaliação:
CROSS_DATASET_PAIRS = (
    ("ferplus", "rafdb_basic"), # Modelo treinado no FER+ e avaliado no RAF-DB Basic
    ("rafdb_basic", "ferplus")  # Modelo treinado no RAF-DB Basic e avaliado no FER+
)

# Quantidade de classes consideradas durante a avaliação
CROSS_DATASET_NUM_CLASSES = 7
# (Obs.: o dataset FER+ possui uma 8ª classe, Contempt, que será desconsiderada para propósito de mapeamento cruzado compatível entre as classes dos dois datasets)

# Conjunto de amostras utilizado como destino da avaliação
CROSS_DATASET_SPLIT = "test"
# (O conjunto de teste do FER+ é usado na avaliação do RAF-DB e o conjunto de teste do RAF-DB é usado na avaliação do FER+)

# Configurações dos modelos e resoluções utilizados na avaliação cross-dataset
########################################################################################################################################################################
# Modelos considerados na avaliação cross-dataset (MobileNetv.3-Small, MobileNetv.3-Large, EfficientNetv.2-S, EfficientNetv.2-M e EfficientNetv.2-L)
CROSS_DATASET_MODEL_NAMES = MODEL_NAMES

# Resoluções efetivamente utilizadas em cada arquitetura
CROSS_DATASET_MODEL_RESOLUTIONS = {
    "mobilenet_v3_small": ("224",),       # MobileNetv.3-Small 224x224
    "mobilenet_v3_large": ("224",),       # MobileNetv.3-Large 224x224

    "efficientnet_v2_s": ("224", "384"), # EfficientNetv.2-S 224x224 ou EfficientNetv.2-S 384x384
    "efficientnet_v2_m": ("224", "480"), # EfficientNetv.2-M 224x224 ou EfficientNetv.2-M 480x480
    "efficientnet_v2_l": ("224", "480")  # EfficientNetv.2-L 224x224 ou EfficientNetv.2-L 480x480
}

# Configurações de carregamento dos dados durante a avaliação
########################################################################################################################################################################
# Tamanho dos lotes utilizados na avaliação de classificação
CROSS_DATASET_BATCH_SIZE = BATCH_SIZE
# Quantidade de processos auxiliares para carregamento dos dados
CROSS_DATASET_NUM_WORKERS = NUM_WORKERS
# Utilização de memória fixada para transferências à GPU, quando disponível
CROSS_DATASET_PIN_MEMORY = PIN_MEMORY
