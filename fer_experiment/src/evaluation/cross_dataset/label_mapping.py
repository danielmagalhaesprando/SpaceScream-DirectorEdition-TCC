########################################################################################################################################################################
# Mapeamento das 7 classes comuns entre os datasets FER+ e RAF-DB Basic para avaliação cross-dataset, padronizando os rótulos e as saídas dos modelos
########################################################################################################################################################################

# Importa o PyTorch para manipulação de tensores
import torch

# Importa os datasets FER+ e RAF-DB para acessar suas classes originais e construir os mapeamentos
from src.datasets.ferplus import FERPlusDataset
from src.datasets.rafdb import RAFDBDataset

# Define a ordem canônica das 7 classes comuns
########################################################################################################################################################################
COMMON_CLASSES = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral",
]

# Obtém as classes originais dos datasets e normaliza os nomes para minúsculas
########################################################################################################################################################################
FERPLUS_CLASSES = [
    emotion.lower()
    for emotion in FERPlusDataset.EMOTION_COLUMNS
]
RAFDB_CLASSES = [
    emotion.lower()
    for emotion in RAFDBDataset.BASIC_CLASSES
]

# Mapeia os índices das classes dos datasets para os índices das classes comuns
########################################################################################################################################################################
FERPLUS_TO_COMMON = {
    source_index: (
        COMMON_CLASSES.index(class_name)
        if class_name in COMMON_CLASSES
        else None
    )
    for source_index, class_name in enumerate(FERPLUS_CLASSES)
}
RAFDB_TO_COMMON = {
    source_index: COMMON_CLASSES.index(class_name)
    for source_index, class_name in enumerate(RAFDB_CLASSES)
}


# Função que identifica o dataset e retorna o mapeamento correspondente para as sete classes comuns
########################################################################################################################################################################
def get_label_mapping(dataset_name):
    dataset_name = dataset_name.lower()

    # Retorna o mapeamento correspondente do dataset FER+:
    if dataset_name == "ferplus":
        return FERPLUS_TO_COMMON.copy()
        # 0: 6,     (neutral)
        # 1: 3,     (happiness)
        # 2: 0,     (surprise)
        # 3: 4,     (sadness)
        # 4: 5,     (anger)
        # 5: 2,     (disgust)
        # 6: 1,     (fear)
        # 7: None   (contempt não é comum aos dois datasets)

    # Retorna o mapeamento correspondente do dataset RAF-DB:
    elif dataset_name == "rafdb_basic":
        return RAFDB_TO_COMMON.copy()
        # 0: 0,     (surprise),
        # 1: 1,     (fear),
        # 2: 2,     (disgust),
        # 3: 3,     (happiness),
        # 4: 4,     (sadness),
        # 5: 5,     (anger),
        # 6: 6,     (neutral)

    else:
        raise ValueError(
            f"Dataset não suportado: {dataset_name}. Utilize 'ferplus' ou 'rafdb_basic'."
        )


# Função que converte os rótulos originais de um dataset para os índices comuns de COMMON_CLASSES
########################################################################################################################################################################
def map_labels(labels, dataset_name):
    mapping = get_label_mapping(dataset_name)

    # Converte os rótulos, fornecidos como um tensor do PyTorch, para uma lista de inteiros (para representar None para os rótulos contempt)
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().tolist()

    # Lista para armazenar os rótulos mapeados
    mapped_labels = []

    # Aplica o mapeamento sobre os rótulos originais para os índices comuns
    for label in labels:
        if label not in mapping:
            raise ValueError(
                f"Rótulo inválido para o dataset "
                f"'{dataset_name}': {label}"
            )

        mapped_labels.append(mapping[label])

    return mapped_labels

# Função que retorna os índices das saídas do modelo que correspondem às classes comuns,
# (mas ainda na ordem original em que essas classes aparecem na saída original de cada dataset
########################################################################################################################################################################
def get_common_output_indices(dataset_name):
    mapping = get_label_mapping(dataset_name)

    # Para FER+:    ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"]
    # Para RAF-DB:  ["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"]
    return [
        source_index
        for source_index, common_index in mapping.items()
        if common_index is not None
    ]

# Função que transforma as saídas do modelo em predições pertencentes ao conjunto de classes comuns (COMMON_CLASSES)
########################################################################################################################################################################
def map_predictions(logits, dataset_name):
    # Obtém o mapeamento de rótulos do dataset para as classes comuns
    mapping = get_label_mapping(dataset_name)

    # Identifica os índices das saídas do modelo que correspondem às classes comuns, mantendo a ordem original das saídas do modelo
    common_output_indices = [
        source_index
        for common_index in range(len(COMMON_CLASSES))
        for source_index, mapped_index in mapping.items()
        if mapped_index == common_index
    ]

    # Seleciona apenas as saídas do modelo correspondentes às classes comuns e reorganiza os logits
    common_logits = logits[:, common_output_indices]
    # Então, aplica a função argmax para obter as predições finais, que são os índices das classes comuns
    predictions = torch.argmax(common_logits, dim=1)

    return predictions.detach().cpu().tolist()