########################################################################################################################################################################
# Construção das arquiteturas EfficientNet-V2 Small, EfficientNet-V2 Medium e EfficientNet-V2 Large
########################################################################################################################################################################

# Import que disponibiliza componentes utilizados para construir redes neurais
import torch.nn as nn

# Importa as funções responsáveis por construir as três arquiteturas EfficientNetV2 disponibilizadas pelo Torchvision
from torchvision.models import (
    efficientnet_v2_s,
    efficientnet_v2_m,
    efficientnet_v2_l,
)
# Importa as configurações das arquitetura de rede neural Efficient-V2 a serem utilizadas
from src.models.model_configs import MODEL_CONFIGS

# Função Responsável por construir uma das três variantes da EfficientNet-V2 e adaptá-la à tarefa de classificação de expressões faciais
########################################################################################################################################################################
def create_efficientnet_v2(
    model_name,
    num_classes,
    pretrained=True,
):
    # Normaliza as letras do nome do modelo para minúsculas (apenas para evitar que diferenças entre letras maiúsculas e minúsculas provoquem erros na identificação)
    model_name = model_name.lower()

    # Catálogo de construtores que associa o nome de cada arquitetura à função que a constrói
    builders = {
        "efficientnet_v2_s": efficientnet_v2_s,
        "efficientnet_v2_m": efficientnet_v2_m,
        "efficientnet_v2_l": efficientnet_v2_l,
    }

    # Verificação caso o nome informado não corresponda a uma das duas arquiteturas específicas
    if model_name not in builders:
        raise ValueError(
            f"Arquitetura EfficientNetV2 inválida: {model_name}"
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
        in_features, # Não altera a quantidade de entradas, antes da camada final
        num_classes # Apenas altera a quantidade de saídas para a quantidade de classes do dataset 
    ) # Assim, a EfficientNetV2 deixa de produzir previsões para as 1.000 categorias do ImageNet e passa a produzir previsões para classes de emoções do dataset
    # (Obs.: a nova camada é inicializada com parâmetros novos. As camadas anteriores continuam com os pesos pré-treinados. Assim, permitindo utilizar transfer learning)

    return model # Por fim, retorna o modelo construído e adaptado para a nova tarefa