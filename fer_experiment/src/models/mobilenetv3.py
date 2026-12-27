########################################################################################################################################################################
# Construção das arquiteturas MobileNet-V3 Small e MobileNet-V3 Large
########################################################################################################################################################################

# Import que disponibiliza componentes utilizados para construir redes neurais
import torch.nn as nn

# Importa as funções responsáveis por construir as duas arquiteturas MobileNetV3 disponibilizadas pelo Torchvision
from torchvision.models import (
    mobilenet_v3_small,
    mobilenet_v3_large,
)
# Importa as configurações das arquitetura de rede neural MobileNet-V3 a serem utilizadas
from src.models.model_configs import MODEL_CONFIGS

# Função Responsável por construir uma das duas variantes da MobileNet-V3 e adaptá-la à tarefa de classificação de expressões faciais
########################################################################################################################################################################
def create_mobilenet_v3(
    model_name,
    num_classes,
    pretrained=True,
):
    # Normaliza as letras do nome do modelo para minúsculas (apenas para evitar que diferenças entre letras maiúsculas e minúsculas provoquem erros na identificação)
    model_name = model_name.lower()

    # Catálogo de construtores que associa o nome de cada arquitetura à função que a constrói
    builders = {
        "mobilenet_v3_small": mobilenet_v3_small,
        "mobilenet_v3_large": mobilenet_v3_large,
    }

    # Verificação caso o nome informado não corresponda a uma das duas arquiteturas específicas
    if model_name not in builders:
        raise ValueError(
            f"Arquitetura MobileNetV3 inválida: {model_name}"
        )
    # Verifica se a quantidade de classes é válida (Uma rede de classificação precisa ter pelo menos uma saída)
    if num_classes < 1:
        raise ValueError("num_classes deve ser maior que zero.")

    # Expressão condicional que seleciona os pesos pré-treinados com ImageNet
    weights = (
        MODEL_CONFIGS[model_name]["weights"]
        if pretrained
        else None
    )

    # Construção efetivamente da rede neural (com seus pesos específicos)
    model = builders[model_name](weights=weights) # Resulta em um modelo PyTorch completo, contendo todas as camadas da arquitetura
    # Acessa a última camada da parte classificadora (classification head)
    classifier = model.classifier[-1]
    # Verifica se a camada encontrada é realmente uma camada totalmente conectada (nn.Linear) (todos os neurônios de entrada se conectam a todos os neurônios de saída)
    if not isinstance(classifier, nn.Linear):
        raise TypeError(
            "A última camada classificadora deve ser nn.Linear."
        )
    # Acessa o número de neurônios de entrada da última camada classificadora (nn.Linear) da rede neural
    in_features = classifier.in_features
    # Substitui a camada classificadora original por uma nova camada linear
    model.classifier[-1] = nn.Linear(
        in_features,  # Não altera a quantidade de entradas, antes da camada final
        num_classes # Apenas altera a quantidade de saídas para a quantidade de classes do dataset 
    ) # Assim, a MobileNetV3 deixa de produzir previsões para as 1.000 categorias do ImageNet e passa a produzir previsões para classes de emoções do dataset
    # (Obs.: a nova camada é inicializada com parâmetros novos. As camadas anteriores continuam com os pesos pré-treinados. Assim, permitindo utilizar transfer learning)
    
    return model # Por fim, retorna o modelo construído e adaptado para a nova tarefa