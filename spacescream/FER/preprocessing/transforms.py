########################################################################################################################################################################
# Pré-processamento das imagens faciais para inferência no módulo FER
########################################################################################################################################################################

# Import utilizado para aplicar transformações nas imagens
from torchvision import transforms as T

# Importa as configurações centrais do módulo FER
from ..configs.fer_config import (
    MODEL_NAME,
    IMAGE_SIZE,
)

# Importa as configurações das arquiteturas e seus respectivos pesos
from ..models.model_configs import MODEL_CONFIGS

# Função responsável por preparar a transformação de avaliação/inferência
########################################################################################################################################################################
def build_eval_transform(
    model_name=MODEL_NAME,
    image_size=IMAGE_SIZE,
):
    # Normaliza o nome da arquitetura
    model_name = model_name.lower()

    # Verifica se a arquitetura informada está disponível
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Modelo não encontrado: {model_name}. Modelos disponíveis: {list(MODEL_CONFIGS.keys())}"
        )
    # Verifica se a resolução informada é válida
    if image_size < 1:
        raise ValueError(
            "image_size deve ser maior que zero."
        )

    # Recupera os pesos associados à arquitetura selecionada
    weights = MODEL_CONFIGS[model_name]["weights"]

    # Obtém as configurações oficiais de pré-processamento da arquitetura
    preprocessing = weights.transforms()

    # Recupera os parâmetros de normalização definidos
    mean = preprocessing.mean
    std = preprocessing.std

    # Recupera o método de interpolação definido
    interpolation = preprocessing.interpolation

    # Define a sequência de transformações para inferência
    eval_transform = T.Compose([
        # Redimensiona a imagem facial para a resolução esperada pelo modelo
        T.Resize(
            (image_size, image_size),
            interpolation=interpolation,
        ),

        # Converte a imagem PIL em tensor PyTorch
        # Também converte os valores dos pixels para o intervalo [0, 1] e reorganiza os canais para o formato CHW
        T.ToTensor(),
        # Normaliza os canais RGB utilizando os parâmetros associados aos pesos
        T.Normalize(
            mean=mean,
            std=std,
        ),
    ])

    # Retorna a transformação pronta para inferência
    return eval_transform
