########################################################################################################################################################################
# Consolidação dos resultados de classificação de diferentes experimentos em um arquivo CSV, permitindo a comparação entre diferentes modelos, datasets e resoluções
########################################################################################################################################################################

# Import utilizado para leitura e escrita dos arquivos CSV
import csv
# Import utilizado para validação de valores numéricos finitos, evitando NaN e infinitos
import math
# Import utilizado para manipulação de caminhos e criação de diretórios
from pathlib import Path

# Definição das métricas do benchmark de classificação:
METRIC_COLUMNS = [
    "test_loss", # Valor médio da função de perda no conjunto de teste
    "accuracy", # Proporção de classificações corretas em relação ao total de amostras avaliadas
    "precision_macro", # Média aritmética simples sda precisão entre as classes, atribuindo o mesmo peso a cada classe
    "recall_macro", # Média aritmética simples do recall entre as classes, atribuindo o mesmo peso a cada classe
    "f1_macro", # Média aritmética simples do F1-score entre as classes, atribuindo o mesmo peso a cada classe
]

# Função de construção do benchmark de classificação, por dataset, F1-score macro, arquitetura e resolução
########################################################################################################################################################################
def build_classification_benchmark(results):
    if not isinstance(results, dict) or not results:
        raise ValueError("É necessário fornecer resultados.")

    # Lista que receberá uma linha para armazenar cada um dos registros
    benchmark = []

    # Loop que percorre cada um dos datasets e suas arquiteturas
    for dataset_name, architectures in results.items():
        # Verificação se existe um dicionário de arquiteturas e se ele não está vazio
        if not isinstance(architectures, dict) or not architectures:
            raise ValueError(
                f"Nenhuma arquitetura encontrada para {dataset_name}."
            )
        
        # Loop que percorre cada uma das arquiteturas dentro de cada dataset
        for model_name, resolutions in architectures.items():
            # Verificação se existe um dicionário de resoluções e se ele não está vazio
            if not isinstance(resolutions, dict) or not resolutions:
                raise ValueError(
                    f"Nenhuma resolução encontrada para {model_name}."
                )

            # Loop que percorre cada uma das resoluções combinadas com datasets e modelos
            for resolution_name, metrics in resolutions.items():
                # Verificações se metrics é um dicionário, e se contém todas as métricas de classificação calculadas por evaluate_classification()
                if not isinstance(metrics, dict):
                    raise ValueError(
                        f"Resultados inválidos para {model_name} "
                        f"na resolução {resolution_name}."
                    )
                missing_metrics = [
                    metric for metric in METRIC_COLUMNS
                    if metric not in metrics
                ]
                if missing_metrics:
                    raise ValueError(
                        f"Métricas ausentes em {model_name} "
                        f"na resolução {resolution_name}: "
                        f"{missing_metrics}"
                    )

                # Criação da identificação do experimento, para a persistência e para a análise posterior
                row = {
                    "dataset": dataset_name,
                    "model": model_name,
                    "resolution": resolution_name,
                }

                # A função percorre as métricas obrigatórias, uma a uma
                for metric in METRIC_COLUMNS:
                    value = metrics[metric]
                    # Vericações de valores inválidas, e se o valor é finito
                    if not isinstance(value, (int, float)):
                        raise ValueError(
                            f"Métrica {metric} inválida em {model_name} na resolução {resolution_name}."
                        )

                    if not math.isfinite(value):
                        raise ValueError(
                            f"Métrica {metric} não finita em {model_name} na resolução {resolution_name}."
                        )

                    # Então, o valor é inserido na linha correspondente de combinação experimental
                    row[metric] = value
                # E quando todas as métricas da configuração foram verificadas, a linha é adicionada à lista
                benchmark.append(row)

    # Por fim, ordena os registros por: 1. Dataset; 2. Modelo; 3. Resolução. Facilitando a leitura do CSV e tornando a saída mais previsível
    benchmark.sort(
        key=lambda row: (
            row["dataset"],
            -row["f1_macro"],
            row["model"],
            row["resolution"],
        )
    )

    return benchmark

# Função que cuida do armazenamento incremental dos benchmarks, de forma que cada execução possa adicionar novos resultados ou atualizar configurações já registradas
# A combinação dataset/model/resolution identifica cada registro. Registros anteriores são preservados
########################################################################################################################################################################
def save_classification_benchmark_csv(benchmark, filepath):
    # Verificação que impede que um benchmark vazio seja salvo
    if not benchmark:
        raise ValueError("Não existem resultados para salvar.")

    # Converte o caminho para Path e cria o diretório pai, caso ele ainda não exista
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Definição da estrutura do arquivo CSV a ser salvo
    fieldnames = ["dataset", "model", "resolution"] + METRIC_COLUMNS

    # Inicialização dos resultados já existentes no CSV
    existing_results = {}
    # (Se o arquivo ainda não existe, não há resultados anteriores para carregar)
    if filepath.exists():
        # Se o arquivo existe, o código inicia sua leitura, interpretando cada linha como um dicionário, usando o cabeçalho para identificar as colunas
        with filepath.open(
            "r",
            newline="", # recomendação da biblioteca csv para evitar problemas com quebras de linha
            encoding="utf-8-sig", # permite ler arquivos UTF-8 que possuem BOM (Byte Order Mark), comum em CSVs gerados ou manipulados por planilhas
        ) as file:
            reader = csv.DictReader(file)

            # Verificação do esquema do CSV, comparando o cabeçalho existente com o esquema atual (considera tanto os nomes quanto a ordem das colunas)
            if reader.fieldnames != fieldnames:
                raise ValueError(
                    "O CSV existente possui colunas incompatíveis com o novo benchmark de classificação. Arquive o arquivo antigo antes de continuar."
                )

            # Leitura das linhas existentes
            for row in reader:
                # Monta a chave composta e insere a linha no dicionário de resultados existentes
                key = (
                    row["dataset"],
                    row["model"],
                    row["resolution"],
                )

                existing_results[key] = {
                    "dataset": row["dataset"],
                    "model": row["model"],
                    "resolution": row["resolution"],
                    **{
                        metric: float(row[metric])
                        for metric in METRIC_COLUMNS
                    },
                }

    # Persistência incremental: Para cada resultado novo:
    # Monta a chave composta; Insere a linha no dicionário; Se a chave já existir, substitui o registro anterior
    for row in benchmark:
        key = (
            row["dataset"],
            row["model"],
            row["resolution"],
        )

        existing_results[key] = {
            "dataset": row["dataset"],
            "model": row["model"],
            "resolution": row["resolution"],
            **{
                metric: row[metric]
                for metric in METRIC_COLUMNS
            },
        }

    # Ordena todos os registros consolidados, por dataset, F1-score macro, modelo e resolução
    merged_benchmark = sorted(
        existing_results.values(),
        key=lambda row: (
            row["dataset"],
            -row["f1_macro"],
            row["model"],
            row["resolution"],
        )
    )

    # Por fim, o arquivo é aberto em modo de escrita, o cabeçalho é criado e todas as linhas consolidadas são regravadas
    with filepath.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(merged_benchmark)
