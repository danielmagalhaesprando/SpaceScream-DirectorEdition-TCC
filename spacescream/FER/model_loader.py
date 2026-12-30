########################################################################################################################################################################
# Carregamento dos modelos de reconhecimento de expressões faciais
########################################################################################################################################################################

# Import utilizado para manipulação de caminhos de arquivos e diretórios
from pathlib import Path
# Importa a biblioteca PyTorch para manipulação de tensores e execução de modelos de aprendizado profundo
import torch
# Import utilizado para criar a arquitetura do modelo de reconhecimento de expressões faciais
from .models.model_factory import create_model

# Seleção automática do dispositivo de processamento utilizado para executar o modelo
########################################################################################################################################################################
def get_device(device=None):
    # Se o dispositivo for explicitamente informado
    if device is not None:
        return torch.device(device)
    # CUDA, caso esteja disponível
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Senão, CPU
    return torch.device("cpu")

# Carregamento da arquitetura e dos pesos treinados
########################################################################################################################################################################
def load_fer_model(
    model_name, # Modelo a ser utilizado (MobileNet-V3 Small, MobileNet-V3 Large, EfficientNet-V2 S, EfficientNet-V2 M ou EfficientNet-V2 L)
    checkpoint_path, # Caminho do arquivo checkpoint .pth com os pesos do modelo treinado
    num_classes, # Quantidade de classes de saída
    device=None, #  Dispositivo de execução (Ex.: cpu, cuda)
):
    # Normaliza o nome da arquitetura
    model_name = model_name.lower()
    # Seleciona o dispositivo
    device = get_device(device)
    # Converte o caminho para Path
    checkpoint_path = Path(checkpoint_path)

    # Verifica a existência do checkpoint
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint não encontrado: {checkpoint_path}"
        )

    # Verifica a quantidade de classes
    if num_classes < 1:
        raise ValueError(
            "num_classes deve ser maior que zero."
        )

    # Constrói a arquitetura (sem baixar pesos pré-treinados no ImageNet, mas utilizando os parâmetros aprendidos no treinamento)
    model = create_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
    )

    # Carrega os pesos no dispositivo selecionado (inclusive quando o checkpoint foi salvo em uma máquina com GPU e será utilizado em outra com CPU)
    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True, # Utiliza o carregamento restrito do PyTorch para checkpoints contendo tensores e estruturas simples
    )

    # Aceita tanto state_dict direto quanto checkpoints, que armazenem os pesos em uma chave específica
    if isinstance(state_dict, dict):
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

    # Carrega os parâmetros na arquitetura reconstruída
    model.load_state_dict(
        state_dict,
        strict=True,
    )
    # Transfere o modelo para o dispositivo selecionado
    model = model.to(device)
    # Configura o modelo para avaliação/inferência (Desativando o comportamento de treinamento de camadas como Dropout e BatchNorm)
    model.eval()

    # Confirma a dimensão da camada classificadora
    output_classes = model.classifier[-1].out_features

    # Exige correspondência entre os parâmetros do checkpoint e os da arquitetura construída
    if output_classes != num_classes:
        raise RuntimeError(
            f"Quantidade de saídas incompatível: esperado {num_classes}, recebido {output_classes}."
        )

    print(f"-----------------------------------------------------------------------")
    print("--- Modelo FER carregado com sucesso                                ---")
    print(f"-----------------------------------------------------------------------")
    print(f"Arquitetura: {model_name}")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Classes de saída: {num_classes}")
    print(f"Dispositivo: {device}")
    print(f"-----------------------------------------------------------------------")

    # Por fim, retorna o modelo carregado e configurado para inferência, e o dispositivo utilizado
    return model, device
