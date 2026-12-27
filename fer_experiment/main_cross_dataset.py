########################################################################################################################################################################
# Ponto de entrada para execução de uma avaliação cross-dataset. Permite a seleção do dataset de origem, o dataset de destino, modelo e resolução através de argumentos
########################################################################################################################################################################

# Importa a biblioteca padrão argparse, utilizada para interpretar argumentos passados pela linha de comando e executar o projeto com parâmetros próprios
import argparse

# Importa as configurações específicas da avaliação cross-dataset:
from src.evaluation.cross_dataset.cross_dataset_config import (
    CROSS_DATASET_PAIRS, # Pares (direções) de datasets que podem ser utilizados na avaliação
    CROSS_DATASET_MODEL_NAMES, # Modelos considerados na avaliação cross-dataset
    CROSS_DATASET_MODEL_RESOLUTIONS, # Resoluções utilizadas em cada arquitetura
)

# Importa a função que efetivamente executa a avaliação cross-dataset
from src.evaluation.cross_dataset.run_cross_dataset import run_cross_dataset

# Função que configura e interpreta os argumentos recebidos pela linha de comando
########################################################################################################################################################################
def parse_args():
    # Cria um objeto ArgumentParser, responsável por definir quais parâmetros o programa aceita
    parser = argparse.ArgumentParser(
        # descrição exibida quando o usuário solicita ajuda: python main.py --help
        description="Executa uma avaliação cross-dataset de reconhecimento de expressões faciais."
    )

    # Datasets que podem participar das avaliações cross-dataset
    available_datasets = sorted({
        dataset
        for pair in CROSS_DATASET_PAIRS
        for dataset in pair
    })
    # Resoluções disponíveis para pelo menos um modelo
    available_resolutions = sorted({
        resolution
        for resolutions in CROSS_DATASET_MODEL_RESOLUTIONS.values()
        for resolution in resolutions
    })

    # Argumento --source-dataset utilizado para informar o dataset utilizado no treinamento do modelo:
    # FER+ e RAF-DB
    parser.add_argument(
        "--source-dataset",
        type=str,
        choices=available_datasets,
        required=True,
        help="Dataset utilizado no treinamento do modelo.",
    )
    # Argumento --target-dataset utilizado para informar o dataset cujo conjunto de teste será utilizado na avaliação:
    # RAF-DB e FER+
    parser.add_argument(
        "--target-dataset",
        type=str,
        choices=available_datasets,
        required=True,
        help="Dataset utilizado como destino da avaliação.",
    )
    # Argumento --model utilizado para informar o modelo a ser avaliado
    # MobileNetv3-Small, MobileNetv3-Large, EfficientNetv2-S, EfficientNetv2-M e EfficientNetv2-L
    parser.add_argument(
        "--model",
        type=str,
        choices=CROSS_DATASET_MODEL_NAMES,
        required=True,
        help="Arquitetura do modelo treinado.",
    )
    # Argumento --resolution utilizado para informar a resolução de entrada do modelo:
    # 224x224, 384x384 e 480x480
    parser.add_argument(
        "--resolution",
        type=str,
        choices=available_resolutions,
        required=True,
        help="Resolução de entrada do modelo.",
    )

    return parser.parse_args()

# Função principal da avaliação, que conecta a interface de linha de comando à execução da avaliação cross-dataset
########################################################################################################################################################################
def main():
    # Chama a função de parsing e armazena os argumentos recebidos
    args = parse_args()

    # Encaminha os parâmetros para a função responsável pela execução da avaliação
    run_cross_dataset(
        source_dataset=args.source_dataset,
        target_dataset=args.target_dataset,
        model_name=args.model,
        resolution_name=args.resolution,
    )


if __name__ == "__main__":
    main()
