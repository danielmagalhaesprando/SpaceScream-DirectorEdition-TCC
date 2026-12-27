########################################################################################################################################################################
# Montagem dos conjuntos de dados e preparação os DataLoaders, aplicando as transformações de pré-processamento e configurando geradores de números aleatórios
########################################################################################################################################################################

# Importa DataLoader, classe do PyTorch que organiza o carregamento de amostras em lotes (batches)
########################################################################################################################################################################
from torch.utils.data import DataLoader

# Importa as configurações gerais definidas em experiment_config.py:
from src.config.experiment_config import (
    BATCH_SIZE, # Quantidade de imagens por lote
    NUM_WORKERS, # Quantidade de processos auxiliares para carregar os dados
    PIN_MEMORY, # Controla o uso de memória fixada para transferências à GPU
    RANDOM_SEED, # Semente fixa para operações pseudo-aleatórias
    RAFDB_VALIDATION_SIZE, # Proporção das imagens do conjunto de treino do RAF-DB reservada para validação
    RESOLUTION_CONFIGS, # Resoluções de entrada a serem usadas pelo treinamento do modelo
)

# Import utilizado para carregar as imagens e anotações do FER+
from src.datasets.ferplus import FERPlusDataset
# Import utilizado para carregar as imagens e anotações do RAF-DB
from src.datasets.rafdb import RAFDBDataset
#Importa a função que prepara as transformações das imagens, utilizadas durante o treino, e na validação e teste
from src.datasets.transforms import get_transforms
# Importa as configurações específicas de cada arquitetura (resolução, média, desvio padrão e método de interpolação definidos para cada modelo)
from src.models.model_configs import MODEL_CONFIGS
# Import relacionado à reprodutibilidade: inicializar as sementes aleatórias dos processos auxiliares e criar um gerador aleatório do PyTorch com a semente definida
from src.utils.reproducibility import create_generator, seed_worker

# Função que cria os DataLoaders dos conjuntos de treino, validação e teste, aplica as transformações de pré-processamento e configura geradores de números aleatórios
########################################################################################################################################################################
def create_dataloaders(
    dataset_name, # Dataset que será carregado: FER+ ou RAF-DB Basic
    root_dir, # Diretório onde estão armazenados os dados
    model_name, # Modelo que será utilizado: MobileNet v.3 Small, MobileNet v.3 Large, EfficientNet v.2 Small, EfficientNet v.2 Medium ou EfficientNet v.2 Large
    resolution_name, # Resolução de entrada do modelo, definida para o treinamento atual: 224x224, 384x384 ou 480x480
    batch_size=BATCH_SIZE, # Quantidade de imagens por lote, definida em experiment_config.py
    num_workers=NUM_WORKERS, # Quantidade de processos auxiliares para carregar os dados, definida em experiment_config.py
    validation_size=RAFDB_VALIDATION_SIZE, # Proporção das imagens do conjunto de treino do RAF-DB reservada para validação, definida em experiment_config.py
    random_state=RANDOM_SEED, # Semente aleatória fixa, definida em experiment_config.py
    pin_memory=PIN_MEMORY # Uso de memória fixada para transferências à GPU (quando possível), definida em experiment_config.py
):
    # Verificação dos parâmetros para impedir valores inválidos:
    if batch_size < 1: # batch_size precisa ser pelo menos 1, pois não faz sentido carregar lotes vazios
        raise ValueError("batch_size deve ser maior que zero.")
    if num_workers < 0: # num_workers não pode ser negativo, pois representa uma quantidade de processos auxiliares
        raise ValueError("num_workers não pode ser negativo.")

    # Normaliza as letras do nome do dataset para minúsculas (apenas para evitar que diferenças entre letras maiúsculas e minúsculas causem erros na identificação)
    dataset_name = dataset_name.lower()
    # Normaliza as letras do nome do modelo para minúsculas (apenas para evitar que diferenças entre letras maiúsculas e minúsculas causem erros na identificação)
    model_name = model_name.lower()
    # Normaliza a resolução para string (apenas para evitar que diferenças entre tipos causem erros na identificação) 
    resolution_name = str(resolution_name)

    # Verificação se o nome informado do modelo existe no dicionário MODEL_CONFIGS
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Modelo inválido: {model_name}. "
            f"Modelos disponíveis: {list(MODEL_CONFIGS.keys())}"
        )

    # Verificação se a resolução informada consta entre as definidas para o experimento
    if resolution_name not in RESOLUTION_CONFIGS:
        raise ValueError(
            f"Resolução inválida: {resolution_name}. "
            f"Resoluções disponíveis: {list(RESOLUTION_CONFIGS.keys())}"
        )

    # Acessa as propriedades do modelo: image_size, mean, std, interpolation
    model_config = MODEL_CONFIGS[model_name]

    # Obtém as configurações oficiais de pré-processamento dos pesos
    preprocessing = model_config["weights"].transforms()

    # Obtém a dimensão de entrada selecionada para o experimento
    image_size = RESOLUTION_CONFIGS[resolution_name]

    # Preparação das transformações, utilizadas as configurações selecionadas para ele
    transforms = get_transforms(
        image_size=image_size,
        mean=preprocessing.mean,
        std=preprocessing.std,
        resize_interpolation=preprocessing.interpolation,
    )

    # Carregamento caso o dataset seja o FER+, criando 3 instâncias da classe FERPlusDataset
    if dataset_name == "ferplus":
        # Conjunto de imagens da etapa de treino do FER+
        train_dataset = FERPlusDataset(
            root_dir=root_dir, # diretório raiz do FER+
            split="train", # seleciona as imagens destinadas ao treino
            transform=transforms["train"], # aplica as transformações de treino, incluindo aumento de dados
            label_mode="crossentropy" # utiliza o processamento dos votos dos múltiplos avaliadores do FER+ para produzir distribuições de probabilidades das emoções
        )
        # Conjunto de imagens da etapa de validação do FER+
        valid_dataset = FERPlusDataset(
            root_dir=root_dir, # diretório raiz do FER+
            split="valid", # seleciona as imagens destinadas a validação
            transform=transforms["eval"], # aplica as transformações de teste, sem aumento aleatório
            label_mode="majority" # utiliza o processamento de maioria para definir a classe de cada imagem
        )
        # Conjunto de imagens da etapa de teste do FER+
        test_dataset = FERPlusDataset(
            root_dir=root_dir, # diretório raiz do FER+
            split="test", # seleciona as imagens destinadas a teste
            transform=transforms["eval"], # aplica as transformações de teste, sem aumento aleatório
            label_mode="majority" # utiliza o processamento de maioria para definir a classe de cada imagem
        )

    # Carregamento caso o dataset seja o RAF-DB, variante Basic, criando 3 instâncias da classe RAFDBDataset
    elif dataset_name == "rafdb_basic":
        # Conjunto de imagens da etapa de treino do RAF-DB
        train_dataset = RAFDBDataset(
            root_dir=root_dir, # diretório raiz do RAF-DB
            dataset=dataset_name, # determina qual das duas variantes do RAF-DB será utilizada
            split="train", # seleciona as imagens destinadas a treino
            transform=transforms["train"], # aplica as transformações de treino, incluindo aumento de dados
            validation_size=validation_size, # determina a proporção do conjunto oficial de treino que será reservada para validação
            random_state=random_state # controla a aleatoriedade da divisão do conjunto de treino para validação
        )
        # Conjunto de imagens da etapa de validação do RAF-DB
        valid_dataset = RAFDBDataset(
            root_dir=root_dir, # diretório raiz do RAF-DB
            dataset=dataset_name, # determina qual das duas variantes do RAF-DB será utilizada
            split="valid", # seleciona as imagens de validação (obtidas de parte fração estratificada do conjunto de treino, por falta de um conjunto valid oficial)
            transform=transforms["eval"], # aplica as transformações de validação, sem aumento aleatório
            validation_size=validation_size, # determina a proporção do conjunto oficial de treino que será reservada para validação
            random_state=random_state # controla a aleatoriedade da divisão do conjunto de treino para validação
        )
        # Conjunto de imagens da etapa de teste do RAF-DB
        test_dataset = RAFDBDataset(
            root_dir=root_dir, # diretório raiz do RAF-DB
            dataset=dataset_name, # determina qual das duas variantes do RAF-DB será utilizada
            split="test", # seleciona as imagens destinadas a teste
            transform=transforms["eval"], # aplica as transformações de teste, sem aumento aleatório
        )
    
    # validação adicional para evitar que a função prossiga com um dataset não reconhecido
    else:
        raise ValueError(
            "dataset_name deve ser 'ferplus' ou 'rafdb_basic'"
        )

    # Criação de três geradores de números aleatórios, cada um com uma semente diferente, derivada da seed fixa original:
    train_generator = create_generator(random_state) # gerador utilizado para operações aleatórias no conjunto de treino
    valid_generator = create_generator(random_state + 1) # gerador independente utilizado para o carregador de validação
    test_generator = create_generator(random_state + 2) # gerador independente utilizado para o carregador de teste

    # Configurações compartilhadas que serão utilizadas pelos três DataLoaders:
    loader_kwargs = {
        "batch_size": batch_size, # Quantidade de amostras por lote
        "num_workers": num_workers, # Quantidade de processos auxiliares para carregamento
        "drop_last": False, # Define que se o último lote tiver menor que batch_size, ele ainda assim será utilizadao (evitando descartar amostras desnecessariamente)
        "pin_memory": pin_memory, # Controla a utilização de memória fixada
        "worker_init_fn": seed_worker # Função executada para inicializar os processos auxiliares (ajuda a inicializar as sementes aleatórias de cada worker)
    }

    # Criação dos DataLoaders proprimanete ditos:
    # DataLoader utilizado para carregar os batches de imagens de treino
    train_loader = DataLoader(
        train_dataset, # dataset que será efetivamente carregado
        shuffle=True, # determina que as amostras sejam embaralhadas a cada época (evitando que o modelo receba sempre as imagens na mesma ordem)
        generator=train_generator, # fornece o gerador pseudo-aleatório criado para treino
        **loader_kwargs # passa os argumentos comuns dos conjuntos para o DataLoader
    )
    # DataLoader utilizado para carregar os batches de imagens de validação
    valid_loader = DataLoader(
        valid_dataset, # dataset que será efetivamente carregado
        shuffle=False, # Não embaralha as imagens durante a validação, pois os pesos do modelo não estão sendo atualizados
        generator=valid_generator, # fornece o gerador pseudo-aleatório criado para validação
        **loader_kwargs # passa os argumentos comuns dos conjuntos para o DataLoader
    )
    # DataLoader utilizado para carregar os batches de imagens de teste
    test_loader = DataLoader(
        test_dataset, # dataset que será efetivamente carregado
        shuffle=False, # Não embaralha as imagens durante a validação, pois os pesos do modelo não estão sendo atualizados
        generator=test_generator, # fornece o gerador pseudo-aleatório criado para teste
        **loader_kwargs # passa os argumentos comuns dos conjuntos para o DataLoader
    )

    # Por fim, a função retorna um dicionário com os três DataLoaders do dataset
    return {
        "train": train_loader,
        "valid": valid_loader,
        "test": test_loader
    }
