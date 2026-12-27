########################################################################################################################################################################
# Carregamento do conjunto de teste do dataset de destino para avaliação cross-dataset, reutiliza as classes e as transformações do experimento original
########################################################################################################################################################################

# Importa DataLoader para organizar o carregamento das imagens em batches
from torch.utils.data import DataLoader

# Importa configurações gerais do experimento, definidas em experiment_config.py
from src.config.experiment_config import (
    DATASET_CONFIGS, # Datasets e suas configurações utilizados no experimento
    MODEL_NAMES, # Modelos reconhecidos pelo experimento
    RESOLUTION_CONFIGS, # Configurações das resoluções utilizados no experimento
)

# Importa as configurações específicas da avaliação cross-dataset
from src.evaluation.cross_dataset.cross_dataset_config import (
    CROSS_DATASET_SPLIT, # Conjunto de imagens de teste, utilizado no dataset-alvo da avaliação
    CROSS_DATASET_BATCH_SIZE, # Quantidade de imagens por lote na avaliação de classificação
    CROSS_DATASET_NUM_WORKERS, # Quantidade de subprocessos utilizados para carregar os dados durante a avaliação
    CROSS_DATASET_PIN_MEMORY, # Indica se a memória será fixada para transferências à GPU, quando disponível
)

# Importa as classes responsáveis pelo carregamento dos datasets
from src.datasets.ferplus import FERPlusDataset
from src.datasets.rafdb import RAFDBDataset
# Importa a função de preparação das transformações das imagens
from src.datasets.transforms import get_transforms
# Importa as configurações das arquiteturas utilizadas no experimento
from src.models.model_configs import MODEL_CONFIGS

# Função responsável por preparar o DataLoader do conjunto de teste do dataset de destino
########################################################################################################################################################################
def create_cross_dataset_loader(
    target_dataset, # Dataset no qual o modelo será avaliado
    model_name, # Arquitetura do modelo treinado no dataset de origem
    resolution_name, # Resolução utilizada no treinamento desse modelo
    batch_size=CROSS_DATASET_BATCH_SIZE, # Quantidade de imagens por lote
    num_workers=CROSS_DATASET_NUM_WORKERS, # Quantidade de processos auxiliares do carregamento
    pin_memory=CROSS_DATASET_PIN_MEMORY, # Configuração de memória fixada para transferência de dados
):
    # Normaliza a representação dos parâmetros recebidos
    target_dataset = target_dataset.lower()
    model_name = model_name.lower()
    resolution_name = str(resolution_name)

    # Verifica se o dataset de destino é suportado
    if target_dataset not in DATASET_CONFIGS:
        raise ValueError(
            f"Dataset de destino inválido: {target_dataset}. Datasets disponíveis: {list(DATASET_CONFIGS.keys())}"
        )
    # Verifica se a arquitetura informada existe nas configurações do projeto
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Modelo inválido: {model_name}. Modelos disponíveis: {MODEL_NAMES}"
        )
    # Verifica se a resolução informada está disponível
    if resolution_name not in RESOLUTION_CONFIGS:
        raise ValueError(
            f"Resolução inválida: {resolution_name}. Resoluções disponíveis: {list(RESOLUTION_CONFIGS.keys())}"
        )
    # Verifica os parâmetros de carregamento dos dados
    if batch_size < 1:
        raise ValueError("batch_size deve ser maior que zero.") # O tamanho do lote precisa ser pelo menos 1
    if num_workers < 0:
        raise ValueError("num_workers não pode ser negativo.") # A quantidade de processos auxiliares não pode ser negativa

    # Obtém as configurações do dataset-alvo
    dataset_config = DATASET_CONFIGS[target_dataset]
    root_dir = dataset_config["root_dir"]
    # Obtém as configurações do modelo selecionado
    model_config = MODEL_CONFIGS[model_name]
    # Recupera as configurações de pré-processamento associadas aos pesos da arquitetura
    preprocessing = model_config["weights"].transforms()
    # Obtém a resolução de entrada selecionada
    image_size = RESOLUTION_CONFIGS[resolution_name]

    # Prepara as transformações de imagem (para avaliação, utiliza somente "eval", sem data augmentation)
    transforms = get_transforms(
        image_size=image_size, # resolução das imagens
        mean=preprocessing.mean, # médias utilizadas na normalização
        std=preprocessing.std, # desvios-padrão utilizados na normalização
        resize_interpolation=preprocessing.interpolation, # método de interpolação do redimensionamento
    )

    # Carrega exclusivamente o conjunto de teste do FER+ como dataset-alvo
    if target_dataset == "ferplus":
        test_dataset = FERPlusDataset(
            root_dir=root_dir,
            split=CROSS_DATASET_SPLIT,
            transform=transforms["eval"],
            label_mode="majority",
        )
    # Carrega exclusivamente o conjunto de teste do RAF-DB Basic como dataset-alvo
    elif target_dataset == "rafdb_basic":
        test_dataset = RAFDBDataset(
            root_dir=root_dir,
            dataset=target_dataset,
            split=CROSS_DATASET_SPLIT,
            transform=transforms["eval"],
        )

    else:
        raise ValueError(
            f"Dataset-alvo não suportado para avaliação cross-dataset: {target_dataset}"
        )

    # Cria o DataLoader do conjunto de teste do dataset já construído
    test_loader = DataLoader(
        test_dataset, # Dataset a ser carregado
        batch_size=batch_size, # Quantidade de imagens por lote
        shuffle=False, # Não embaralha os exemplos (Não é necessário, pois a avaliação não envolve atualização dos pesos)
        drop_last=False, # Não descarta o último lote incompleto
        num_workers=num_workers, # Processos auxiliares de carregamento
        pin_memory=pin_memory, # Utiliza memória fixada, quando habilitado
    )

    return test_loader
