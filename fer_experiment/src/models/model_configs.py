########################################################################################################################################################################
# Armazenamento e organização das configurações específicas de cada arquitetura de rede neural a ser utilizada
########################################################################################################################################################################

# Import dos cinco conjuntos de configurações de pesos disponibilizados pelo Torchvision
from torchvision.models import ( # importando o módulo que disponibiliza as arquiteturas de redes neurais utilizadas em visão computacional
    MobileNet_V3_Small_Weights,
    MobileNet_V3_Large_Weights,
    EfficientNet_V2_S_Weights,
    EfficientNet_V2_M_Weights,
    EfficientNet_V2_L_Weights,
) # (conjuntos de pesos correspondentes às cinco arquiteturas a serem comparadas no experimento)

# Import utilizado para calcular os valores dos pixels de uma imagem quando ela é redimensionada ou transformada geometricamente
from torchvision.transforms import InterpolationMode # importa a enumeração que permite definir o método de interpolação utilizado por cada modelo

# Conjunto de configurações específicas de cada modelo de rede neural a ser utilizada
MODEL_CONFIGS = {
    # Arquitetura MobileNet v.3, variante Small, projetada para oferecer ótima eficiência computacional com precisão razoavelmente boa
    "mobilenet_v3_small": {
        "weights": MobileNet_V3_Small_Weights.IMAGENET1K_V1, # Versão específica dos pesos, pré-treinados com o ImageNet-1K v.1, que serão utilizados
    },
    # MobileNet v.3, variante Large, projetada para oferecer uma precisão maior que a variante Small, mas com custo computacional um pouco maior
    "mobilenet_v3_large": {
        "weights": MobileNet_V3_Large_Weights.IMAGENET1K_V2, # Versão específica dos pesos, pré-treinados com o ImageNet-1K v.2, que serão utilizados
    },
    # EfficientNet v.2, variante Small, projetada para oferecer mais precisão que a MobileNet, mas com custo computacional um pouco maior
    "efficientnet_v2_s": {
        "weights": EfficientNet_V2_S_Weights.IMAGENET1K_V1, # Versão específica dos pesos, pré-treinados com o ImageNet-1K v.1, que serão utilizados
    },
    # EfficientNet v.2, variante Medium, projetada para oferecer um equilíbrio entre precisão e custo computacional dentro da família EfficientNet
    "efficientnet_v2_m": {
        "weights": EfficientNet_V2_M_Weights.IMAGENET1K_V1, # Versão específica dos pesos, pré-treinados com o ImageNet-1K v.1, que serão utilizados
    },
    # EfficientNet v.2, variante Large, projetada para oferecer a máxima precisão entre todos os modelos, mas exigindo o maior custo computacional
    "efficientnet_v2_l": {
        "weights": EfficientNet_V2_L_Weights.IMAGENET1K_V1, # Versão específica dos pesos, pré-treinados com o ImageNet-1K v.1, que serão utilizados
    },
}
