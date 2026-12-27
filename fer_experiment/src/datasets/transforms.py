########################################################################################################################################################################
# Definições de pré-processamento, sobre como são aplicadas as transformações durante o treinamento (redimensionamento, data augmentation e normalização)
########################################################################################################################################################################

# Import utilizado para complementar o PyTorch com ferramentas para trabalhar com imagens e modelos de visão computacional
from torchvision import transforms as T # oferecendo operações como redimensionamento, rotação, espelhamento, conversão para tensor e normalização)
# Import utilizado para calcular os valores dos pixels de uma imagem quando ela é redimensionada ou transformada geometricamente
from torchvision.transforms import InterpolationMode # importa a enumeração que permite escolher o método utilizado nas operações de interpolação

# Importa 3 configurações definidas em experiment_config.py: 
from src.config.experiment_config import(
    HORIZONTAL_FLIP_PROBABILITY, # probabilidade de aplicar espelhamento horizontal
    ROTATION_DEGREES, # grau máximo da rotação aleatória
    ROTATION_FILL # valor usado para preencher as regiões vazias criadas pela rotação
)

# Função que reúne as operações de pré-processamento e retorna duas sequências de transformações: uma para treino, e outra para teste e validação
########################################################################################################################################################################
def get_transforms(
    image_size, # Resolução final da imagem, a ser definida pelo treinamento atual em execução
    mean, # Define as médias utilizadas na normalização dos canais RGB como os mesmos do ImageNet
    std, # Define os desvios-padrão utilizados na normalização dos canais RGB como os mesmos do ImageNet
    resize_interpolation, # Define o método de interpolação das transformações como Bilinear (a partir da média ponderada dos 4 pixels vizinhos)
    horizontal_flip_probability=HORIZONTAL_FLIP_PROBABILITY, # Define a probabilidade de espelhamento horizontal
    rotation_degrees=ROTATION_DEGREES, # Define o grau máximo da rotação aleatória
    rotation_fill=ROTATION_FILL, # Define o valor usado para preencher os pixels sem conteúdo após a rotação
):
    # Realiza todas as transformações de pré-processamento para o conjunto de treino
    train_transform = T.Compose([
        # Redimensionamento de todas as imagens para 224 × 224 pixels, com método de interpolação bilinear
        T.Resize(
            (image_size, image_size),
            interpolation=resize_interpolation,
        ),
        # Espelhamento horizontal aleatório com 50% de probabilidade, nas imagens de treinamento
        T.RandomHorizontalFlip( 
            p=horizontal_flip_probability,
        ),
        # Rotação aleatória à imagem, de um valor aleatório entre +10° e -10°, e preenchendo as partes vazias com preto
        T.RandomRotation(
            degrees=rotation_degrees,
            interpolation=InterpolationMode.BILINEAR,
            fill=rotation_fill,
        ),
        # Por fim, converte a imagem em uma estrutura de dados Tensor do Pytorch, traduzindo as imagens para o formato CHW (canais × altura × largura)
        T.ToTensor(),
        # Aplica a normalização nos dados, mantendo o padrão esperado pelos pesos pré-treinados no ImageNet
        T.Normalize(mean=mean, std=std),
    ])

    # Realiza todas as transformações de pré-processamento para os conjuntos de teste e validação
    eval_transform = T.Compose([
        # Redimensionamento de todas as imagens para 224 × 224 pixels, com método de interpolação bilinear
        T.Resize(
            (image_size, image_size),
            interpolation=resize_interpolation,
        ),
        # Por fim, converte a imagem em uma estrutura de dados Tensor do Pytorch, traduzindo as imagens para o formato CHW (canais × altura × largura)
        T.ToTensor(),
        # Aplica a normalização nos dados, mantendo o padrão esperado pelos pesos pré-treinados no ImageNet
        T.Normalize(mean=mean, std=std),
    ])
    # Obs.: as imagens de validação e teste são processadas sem introduzir variações aleatórias, para que possa ser feita a comparação dos resultados

    # A função retorna um dicionário com as duas sequências de transformações, de treinamento, e de teste e validação
    return {
        "train": train_transform,
        "eval": eval_transform,
    }