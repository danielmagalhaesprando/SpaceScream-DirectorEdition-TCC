########################################################################################################################################################################
# Inicialização e configuração das sementes aleatórias e os geradores de aleatoriedade, para garantir a reprodutibilidade dos experimento
########################################################################################################################################################################

# Importa o módulo random do Python, utilizado para controlar operações aleatórias
import random
# Importa a biblioteca NumPy, que possui seu próprio gerador de números aleatórios, independente do gerador do Python
import numpy as np
# Import da biblioteca PyTorch, que possui geradores aleatórios próprios, utilizados na inicialização dos pesos dos modelos, em operações aleatórias do treinamento, etc
import torch

# Função principal, responsável por configurar as sementes globais e o comportamento determinístico das operações do PyTorch
# Deve ser chamada uma vez no início de cada experimento, antes da criação do modelo e dos DataLoaders
########################################################################################################################################################################
def set_seed(seed: int, deterministic: bool = True) -> None:
    # Configura o gerador aleatório do módulo random, garante que suas operações sigam a mesma sequência de resultados quando executadas com a mesma seed
    random.seed(seed)
    # Configura o gerador aleatório global do NumPy, necessário pois transformações, cálculos ou outras operações podem utilizar funções aleatórias dessa biblioteca
    np.random.seed(seed)
    # Configura a semente dos geradores aleatórios do PyTorch. Fundamental para o treinamento dos modelos
    torch.manual_seed(seed) # Ela influencia a inicialização dos pesos das redes neurais, as operações aleatórias realizadas durante o treinamento, entre outros

    # Configuração para buscar resultados determinísticos:
    if deterministic:
        torch.backends.cudnn.deterministic = True # Solicita que o cuDNN utilize algoritmos determinísticos para operações compatíveis
        torch.backends.cudnn.benchmark = False # Desativa o mecanismo de benchmark automático para seleção dinâmica de algoritmos do cuDNN
        torch.use_deterministic_algorithms(True) # Solicita que o PyTorch utilize algoritmos determinísticos sempre que possível, não se limitando às operações do cuDNN
    else:
        torch.backends.cudnn.deterministic = False # Permite que o cuDNN utilize algoritmos não determinísticos
        torch.backends.cudnn.benchmark = True # Permite que o cuDNN teste algoritmos e escolha aqueles com melhor desempenho para as operações
        torch.use_deterministic_algorithms(False) # Permite que o PyTorch utilize operações não determinísticas sem lançar erros por esse motivo

# Função responsável por configurar as sementes dos processos auxiliares (workers) utilizados pelo DataLoader
# Permite que operações aleatórias executadas nos workers, como transformações de imagens, sejam reproduzíveis
########################################################################################################################################################################
def seed_worker(worker_id: int) -> None:
    # O PyTorch configura automaticamente uma semente para cada worker do DataLoader, derivada do gerador utilizado pelo próprio DataLoader
    # Retornando a semente associada ao processo atual, limitando o valor ao intervalo 0 < worker_seed < 2^32 bits sem sinal (intervalo aceito pelo NumPy)
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# Função responsável por criar um gerador aleatório independente do gerador global do PyTorch
# Utilizado para controlar a aleatoriedade do DataLoader, especialmente o embaralhamento dos dados
########################################################################################################################################################################
def create_generator(seed: int) -> torch.Generator:
    generator = torch.Generator() # Diferentemente de torch.manual_seed(), que configura o gerador global do PyTorch, essa instância possui seu próprio estado aleatório
    generator.manual_seed(seed) # Define a semente do gerador recém-criado. Ele produzirá a mesma sequência de resultados quando inicializado com a mesma semente

    return generator
