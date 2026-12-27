########################################################################################################################################################################
# Execução da avaliação cross-dataset de modelo de reconhecimento de expressões faciais. Registro dos resultados e apresentação das métricas
########################################################################################################################################################################

# Importa o módulo json, utilizada para salvar os resultados de cada avaliação em arquivos JSON
import json

# Importa as configurações específicas da avaliação cross-dataset, definidas em cross_dataset_config.py:
from src.evaluation.cross_dataset.cross_dataset_config import (
    CROSS_DATASET_RESULTS_DIR, # Diretório principal onde os resultados serão armazenados
    CROSS_DATASET_BATCH_SIZE, # Tamanho padrão dos lotes
    CROSS_DATASET_NUM_WORKERS, # Quantidade padrão de processos auxiliares
    CROSS_DATASET_PIN_MEMORY, # Configuração padrão de memória fixada
)

# Importa a função que efetivamente realiza a avaliação técnica
from src.evaluation.cross_dataset.cross_dataset_evaluator import (
    evaluate_cross_dataset,
)

# Função principal, que recebe os parâmetros e executa uma avaliação cross-dataset individual
########################################################################################################################################################################
def run_cross_dataset(
    source_dataset, # Dataset utilizado no treinamento
    target_dataset, # Dataset utilizado na avaliação
    model_name, # Arquitetura selecionada
    resolution_name, # Resolução utilizada no treinamento
    batch_size=CROSS_DATASET_BATCH_SIZE, # Determina quantas imagens serão processadas em cada lote
    num_workers=CROSS_DATASET_NUM_WORKERS, # Determina quantos processos auxiliares serão utilizados para carregar as imagens
    pin_memory=CROSS_DATASET_PIN_MEMORY, # Controla o uso de memória fixada
    device=None, # Permite definir o dispositivo de execução
    checkpoint_path=None, # Permite informar explicitamente o caminho do checkpoint
):
    # Normaliza os identificadores
    source_dataset = source_dataset.lower()
    target_dataset = target_dataset.lower()
    model_name = model_name.lower()
    resolution_name = str(resolution_name)

    # Identifica a configuração da avaliação a ser realizada
    print(f"-----------------------------------------------------------------------")
    print("--- Avaliação Cross-Dataset                                         ---")
    print(f"-----------------------------------------------------------------------")
    print(f"Origem:      {source_dataset}")
    print(f"Destino:     {target_dataset}")
    print(f"Modelo:      {model_name}")
    print(f"Resolução:   {resolution_name}x{resolution_name}")

    # Executa a avaliação cross-dataset
    results = evaluate_cross_dataset(
        source_dataset=source_dataset,
        target_dataset=target_dataset,
        model_name=model_name,
        resolution_name=resolution_name,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        device=device,
        checkpoint_path=checkpoint_path,
    )

    # Registra as configurações utilizadas na avaliação
    saved_results = {
        **results,
        "evaluation_config": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        },
    }

    # Define o diretório específico da direção de avaliação
    results_dir = (
        CROSS_DATASET_RESULTS_DIR
        / f"{source_dataset}_to_{target_dataset}"
    )

    # Cria o diretório caso ainda não exista
    results_dir.mkdir(parents=True, exist_ok=True)

    # Define o caminho do arquivo JSON
    results_path = results_dir / (
        f"{model_name}_{resolution_name}.json"
    )

    # Salva os resultados em um arquivo JSON, sobrescrevendo conteúdo existente
    with results_path.open("w", encoding="utf-8") as file:
        json.dump(
            saved_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Apresenta as quantidades de amostras utilizadas
    print("\nAMOSTRAS")
    print(f"Total:     {results['total_samples']}") # total de imagens carregadas do teste de destino
    print(f"Avaliadas: {results['evaluated_samples']}") # imagens que efetivamente entraram nas métricas
    print(f"Excluídas: {results['excluded_samples']}") # imagens removidas da avaliação por não pertencerem ao conjunto de classes compartilhadas

    # Apresenta as métricas de classificação
    print("\nMÉTRICAS DE CLASSIFICAÇÃO")
    classification = results["classification"]

    for metric, value in classification.items():
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")
        elif metric == "confusion_matrix":
            print(f"\n{metric}:")
            for row in value:
                print(row)

    print(f"\nResultados salvos em: {results_path}")

    return saved_results