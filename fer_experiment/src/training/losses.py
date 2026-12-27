########################################################################################################################################################################
# Definição da função de perda (loss function) utilizada para treinar e avaliar os modelos
########################################################################################################################################################################

# Importa o módulo de redes neurais do PyTorch, utilizado para implementar a função de perda Cross-Entropy
import torch.nn as nn

# Define o conjunto de datasets para os quais a função de perda pode ser utilizada
SUPPORTED_DATASETS = {
    "ferplus",
    "rafdb_basic",
}

# Função que recebe o nome do dataset e retorna a função de perda Cross-Entropy
########################################################################################################################################################################
def get_loss(dataset_name):
    # Converte o nome recebido para letras minúsculas (evitando que diferenças entre letras maiúsculas e minúsculas causem erros na validação)
    dataset_name = dataset_name.lower()
    # Verifica se o nome recebido está presente em SUPPORTED_DATASETS
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Dataset não suportado: {dataset_name}"
        )
    # Cria e retorna uma instância de CrossEntropyLoss, a função de perda utilizada nos treinamentos
    # Ela mede a diferença entre as previsões produzidas pelo modelo e os rótulos esperados, considerando as pontuações atribuídas para cada classe (logits)
    # Então a função aplica uma transformação equivalente ao Softmax, convertendo os logits em probabilidades
    return nn.CrossEntropyLoss() # e calcula a penalização associada à diferença entre essas probabilidades e os rótulos esperados
    # (Obs.: durante o treinamento, o objetivo é minimizar esse valor, ajustando os parâmetros da rede por meio da backpropagation