########################################################################################################################################################################
# Fábrica de modelos para criação dinâmica das arquiteturas de redes neurais
########################################################################################################################################################################

# Import responsável por construir as arquiteturas MobileNet-V3 Small e MobileNet-V3 Large
from src.models.mobilenetv3 import create_mobilenet_v3
# Import responsável por construir as arquiteturas EfficientNet-V2 S, EfficientNet-V2 M e EfficientNet-V2 L
from src.models.efficientnetv2 import create_efficientnet_v2

# Função Responsável por criar o modelo solicitado, com base no nome da arquitetura, quantidade de classes da rede neural e pesos pré-treinados
########################################################################################################################################################################
def create_model(
    model_name,
    num_classes,
    pretrained=True,
):
    # Normaliza as letras do nome do modelo para minúsculas (apenas para evitar que diferenças entre letras maiúsculas e minúsculas causem erros de entrada)
    model_name = model_name.lower()

    # Fabricador das variantes da arquitetura MobileNet-V3 Small e MobileNet-V3 Large
    if model_name in (
        "mobilenet_v3_small",
        "mobilenet_v3_large",
    ):
        # Delegando a tarefa para o construtor da arquitetura create_mobilenet em mobilenetv3.py
        return create_mobilenet_v3(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    # Fabricador das variantes da arquitetura EfficientNet-V2 Small, EfficientNet-V2 Medium e EfficientNet-V2 Large
    elif model_name in (
        "efficientnet_v2_s",
        "efficientnet_v2_m",
        "efficientnet_v2_l",
    ):
        # Delegando a tarefa para o construtor da arquitetura create_efficientnet em efficientnetv2.py
        return create_efficientnet_v2(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    # Tratamento de modelos não suportados
    else:
        raise ValueError(
            f"Modelo não suportado: {model_name}"
        )