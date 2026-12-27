########################################################################################################################################################################
# Ponto de entrada principal do projeto para execução dos experimentos. Permite a seleção do dataset, modelo e resolução através de argumentos
########################################################################################################################################################################

# Importa a biblioteca padrão argparse, utilizada para interpretar argumentos passados pela linha de comando e executar o projeto com parâmetros próprios
import argparse

# Importa as configurações gerais dos argumentos, definidas em experiment_config.py:
from src.config.experiment_config import (
    DATASET_CONFIGS, # Fornece os datasets usáveis pelo projeto
    MODEL_NAMES, # Fornece os modelos treináveis pelo projeto
    RESOLUTION_CONFIGS # Fornece as resoluções disponíveis para o projeto
)

# Importa a função que efetivamente executa os experimentos do projeto
from src.experiments.run_experiments import run_experiments

# Função que configura e interpreta os argumentos recebidos pela linha de comando
########################################################################################################################################################################
def parse_args():
    # Cria um objeto ArgumentParser, responsável por definir quais parâmetros o programa aceita
    parser = argparse.ArgumentParser(
        # descrição exibida quando o usuário solicita ajuda: python main.py --help
        description="Executa um experimento de classificação de expressões faciais."
    )

    # Argumento --dataset utilizado para informar o dataset a ser utilizado:
    # FER+ e RAF-DB
    parser.add_argument(
        "--dataset",
        type=str,
        choices=DATASET_CONFIGS.keys(),
        required=True,
        help="Dataset utilizado no experimento.",
    )
    # Argumento --model utilizado para informar o modelo a ser utilizado
    # MobileNetv3-Small, MobileNetv3-Large, EfficientNetv2-S, EfficientNetv2-M e EfficientNetv2-L
    parser.add_argument(
        "--model",
        type=str,
        choices=MODEL_NAMES,
        required=True,
        help="Modelo utilizado no experimento.",
    )
    # Argumento --resolution utilizado para informar a resolução a ser utilizada:
    # 224x224, 384x384 e 480x480
    parser.add_argument(
        "--resolution",
        type=str,
        choices=RESOLUTION_CONFIGS,
        required=True,
        help="Resolução utilizada no experimento.",
    )

    # Depois de registrar os argumentos, interpreta os valores fornecidos pelo usuário. O resultado é um objeto com atributos correspondentes aos argumentos
    return parser.parse_args()

# Função principal do experimento, que conecta a interface de linha de comando ao fluxo experimental
########################################################################################################################################################################
def main():
    # Chama a função de parsing e armazena os argumentos recebidos
    args = parse_args()

    # Encaminha os parâmetros para a função responsável pela execução dos experimentos
    run_experiments(
        datasets=[args.dataset],
        models=[args.model],
        resolutions=[args.resolution]
    )


if __name__ == "__main__":
    main()
