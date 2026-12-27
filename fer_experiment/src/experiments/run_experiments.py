########################################################################################################################################################################
# Execução de experimentos, incluindo treinamento, avaliação e teste. Registro dos resultados e construção dos dois benchmarks, de classificação e desempenho
########################################################################################################################################################################

# Importa o módulo json, que permite serializar os resultados de cada experimento individual (incluindo histórico de treinamento) em arquivos JSON
import json

# Importa as configurações gerais definidas em experiment_config.py:
from src.config.experiment_config import (
    DATASET_CONFIGS, # Diretórios e quantidade de classes dos datasets (FER+ e RAF-DB)
    MODEL_NAMES, # Modelos utilizados (MobileNetv.3-Small, MobileNetv.3-Large, EfficientNetv.2-S, EfficientNetv.2-M e EfficientNetv.2-L)
    RESOLUTION_CONFIGS, # Resoluções de entrada disponíveis (224x224, 384x384 e 480x480)
    BATCH_SIZE, # Quantidade de imagens por lote de treinamento
    NUM_WORKERS, # Quantidade de subprocessos utilizados para carregar os dados em paralelo durante o treinamento
    RAFDB_VALIDATION_SIZE, # Proporção dos dados de treinamento que será usada na divisão para validação do RAF-DB
    RANDOM_SEED, # Semente utilizada para operações pseudo-aleatórios, para que os resultados possam ser reproduzíveis
    DETERMINISTIC, # Configuração para solicitar que as operações sejam determinísticas quando possível, evitando variações nos resultados
    FROZEN_EPOCHS, # Número de épocas de treinamento com as camadas de backbone do modelo congeladas (pesos não atualizados), para evitar catastrophic forgetting
    FINETUNE_EPOCHS, # Número de épocas de treinamento com todas as camadas do modelo treináveis (pesos atualizáveis), para realizar o fine-tuning
    FROZEN_LEARNING_RATE, # Taxa de aprendizado durante o treinamento com as camadas de backbone do modelo congeladas, para treinar apenas a parte classificadora
    FINETUNE_LEARNING_RATES, # Taxas de aprendizado de cada modelo durante o treinamento com todas as camadas do modelo atualizáveis, para realizar o fine-tuning
    WARMUP_EPOCHS, # Número de épocas de aumento gradual da taxa de aprendizado, durante a transição entre a fase congelada e fine-tuning, até atingir o valor integral
    WARMUP_START_FACTOR, # Fator inicial da taxa de aprendizado durante o warmup, a ser multiplicado pelo valor integral do modelo para definir o valor inicial
    EARLY_STOPPING_PATIENCE, # Número de épocas consecutivas toleradas sem melhoria nas medidas de aprendizado, antes de interromper o treinamento (early stopping)
    CHECKPOINTS_DIR, # Diretório onde os checkpoints .pth dos pesos treinados do modelo serão armazenados
    METRICS_DIR, # Diretório onde os resultados individuais medidos .json dos experimentos serão armazenados
    CLASSIFICATION_BENCHMARK_PATH, # Caminho onde os benchmarks .csv de métricas de aprendizado dos experimentos serão armazenados
    PERFORMANCE_BENCHMARK_PATH, # Caminho onde os benchmarks .csv de desempenho dos experimentos serão armazenados
)

# Import do DataLoaders, utilizados para preparação e carregamento dos dados
from src.datasets.loaders import create_dataloaders
# Import utilizado para instanciação da arquitetura a ser treinada
from src.models.model_factory import create_model
# Import do sistema de treinamento do modelo (treino, validação e teste)
from src.training.trainer import Trainer
# Import utilizado para controle da aleatoriedade, e reprodutibilidade dos resultados
from src.utils.reproducibility import set_seed

# Import utilizado para avaliação da classificação do modelo
from src.evaluation.classification import evaluate_classification
# Import utilizado para consolidação da classificação avaliada do modelo
from src.evaluation.classification_benchmark import (
    build_classification_benchmark,
    save_classification_benchmark_csv,
)
# Import utilizado para avaliação do desempenho do modelo
from src.evaluation.performance import evaluate_performance
# Import utilizado para consolidação do desempenho avaliado do modelo
from src.evaluation.performance_benchmark import (
    build_performance_benchmark,
    save_performance_benchmark_csv,
)

# Função central que executa um experimento individual, definido por um dataset, um modelo e uma resolução
########################################################################################################################################################################
def run_experiment(
    dataset_name,
    model_name,
    resolution_name,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    validation_size=RAFDB_VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    frozen_epochs=FROZEN_EPOCHS,
    finetune_epochs=FINETUNE_EPOCHS,
):
    # Normalização e validação do dataset, modelo e resolução (para evitar diferenças desnecessárias de representação)
    dataset_name = dataset_name.lower()
    model_name = model_name.lower()
    resolution_name = str(resolution_name)

    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset inválido: {dataset_name}")
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Modelo inválido: {model_name}")
    if resolution_name not in RESOLUTION_CONFIGS:
        raise ValueError(f"Resolução inválida: {resolution_name}")

    # O treinamento de redes neurais envolve aleatoriedade em diversos pontos, como inicialização de pesos, amostragem dos lotes, data augmentation, etc
    # Então, para evitar que diferenças de resultados entre execuções sejam atribuídas a variações aleatórias,
    # é necessário controlar a aleatoriedade e tornar os resultados reproduzíveis
    set_seed(
        seed=random_state, # A semente controla as fontes de aleatoriedade que o set_seed() implementa
        deterministic=DETERMINISTIC, # A configuração determinística busca tornar os resultados reproduzíveis, reduzindo variações entre execuções
    )

    # Obtenção da configuração do dataset (nome e quantidade de classes) a ser utilizado para o treinamento
    dataset_config = DATASET_CONFIGS[dataset_name]
    num_classes = dataset_config["num_classes"]

    # Identificação do experimento e da configuração que está sendo executada 
    print(f"-----------------------------------------------------------------------")
    print(f"Dataset: {dataset_name}")
    print(f"Modelo: {model_name}")
    print(f"Resolução: {resolution_name}x{resolution_name}")

    # Preparar os DataLoaders, responsáveis por carregar os dados de treino, validação e teste em lotes (batches) para o modelo
    dataloaders = create_dataloaders(
        dataset_name=dataset_name,
        root_dir=dataset_config["root_dir"],
        model_name=model_name,
        batch_size=batch_size,
        num_workers=num_workers,
        resolution_name=resolution_name,
        validation_size=validation_size,
        random_state=random_state,
    )

    # Criação do modelo a ser utilizado para treinamento com o dataset escolhido
    model = create_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True, # O modelo começa a partir de pesos previamente treinados no ImageNet original (Transfer Learning)
        # Aproveitando características visuais que a rede já aprendeu anteriormente e ajustando-o (Fine-Tuning) para a nova tarefa de classificação de expressões faciais
    )

    # Definir o caminho para salvar os checkpoints (arquivo que armazena o estado do modelo em determinado momento do treinamento) 
    # Utilizado para preservar os pesos da melhor versão encontrada durante o treinamento, segundo o critério de seleção implementado
    checkpoint_dir = CHECKPOINTS_DIR / dataset_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / (
        f"{model_name}_{resolution_name}_best.pth"
    )

    # Treinamento do modelo com o dataset selecionado, salvando os pesos no checkpoint
    trainer = Trainer(
        model=model,
        model_name=model_name,
        dataset_name=dataset_name,
        num_classes=num_classes,
        checkpoint_path=checkpoint_path,
        patience=EARLY_STOPPING_PATIENCE,
    ) # O treinamento utiliza Early Stopping para, se detectar que não estiver havendo melhorias no aprendizado por um determinado número de épocas (patience),
    # interromper a execução, visando prevenir contra sobreajuste (overfitting). Posteriormente, o melhor checkpoint é restaurado

    # O treinamento é feito em 2 etapas:
    # Fase com o backbone congelado, para treinar apenas as camadas de classificação, e aproveitar o pré-treinamento realizado no ImageNet;
    # e fase de fine-tuning, com o backbone descongelado e todas as camadas atualizáveis, para adaptar ao novo dataset para reconhecimento de expressões faciais
    history = trainer.fit(
        train_loader=dataloaders["train"], # Carregador do conjunto de dados de treino do dataset
        val_loader=dataloaders["valid"], # Carregador do conjunto de dados de validação do dataset
        frozen_epochs=frozen_epochs,
        finetune_epochs=finetune_epochs,
    )

    # Então, modelo é avaliado no conjunto de teste, executando inferência, comparando as previsões com os rótulos verdadeiros e calculando as métricas de classificação
    results = evaluate_classification(
        model=model,
        test_loader=dataloaders["test"], # Carregador do conjunto de dados de teste do dataset
        dataset_name=dataset_name,
        num_classes=num_classes,
        device=trainer.device,
    ) # As métricas de classificação incluem: Accuracy, Precision-Macro, Recall-Macro, F1-Macro, etc

    # Então, modelo é avaliado quanto ao seu desempenho computacional
    performance_results = evaluate_performance(
        model=model,
        model_name=model_name,
        resolution_name=resolution_name,
        checkpoint_path=checkpoint_path,
        device=trainer.device,
    ) # As métricas de desempenho incluem: Latency Mean (ms), Latency p50 (ms), Latency p95 (ms), MACS/image, Throughput, etc

    # Registrar os resultados de cada experimento em um arquivo JSON
    metrics_dir = METRICS_DIR / dataset_name
    metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = metrics_dir / (
        f"{model_name}_{resolution_name}.json"
    )
    # O arquivo JSON armazena seis grupos de informações:
    saved_results = {
        "dataset": dataset_name, # Identificação do dataset
        "model": model_name, # Identificação do modelo
        "resolution": resolution_name, # Resolução utilizada
        # Configurações do treinamento de cada arquitetura
        "training_config": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "frozen_epochs": frozen_epochs,
            "finetune_epochs": finetune_epochs,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "frozen_learning_rate": FROZEN_LEARNING_RATE,
            "finetune_learning_rate": FINETUNE_LEARNING_RATES[model_name],
            "warmup_epochs": WARMUP_EPOCHS,
            "warmup_start_factor": WARMUP_START_FACTOR,
            "random_seed": random_state,
            "deterministic": DETERMINISTIC,
        },
        "history": history, # Histórico de treinamento
        "classification": { # Resultados das métricas de classificação
            key: (
                value.tolist()
                if hasattr(value, "tolist")
                else value
            )
            for key, value in results.items()
        },
        "performance": performance_results, # Resultados das métricas de desempenho computacional
    }
    # O conteúdo é então gravado no arquivo JSON, formatado e legível, e preservando caracteres não ASCII (como acentos)
    with metrics_path.open("w", encoding="utf-8") as file: # (obs.: o arquivo é sobrescrito caso ele já exista)
        json.dump(
            saved_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nResultados no conjunto de teste:")
    for metric, value in results.items():
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Métricas: {metrics_path}")

    return {
        "classification": results,
        "performance": performance_results,
    }

# Função principal que coordena vários experimentos individuais, de combinações selecionadas de datasets, modelos e resoluções, e consolida os resultados em benchmarks
########################################################################################################################################################################
def run_experiments(
    datasets,
    models,
    resolutions=None,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    validation_size=RAFDB_VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    frozen_epochs=FROZEN_EPOCHS,
    finetune_epochs=FINETUNE_EPOCHS,
):
    # Verificações de tipos e compatibilidade
    if isinstance(datasets, str) or isinstance(models, str):
        raise TypeError(
            "datasets e models devem ser sequências de identificadores."
        )
    if resolutions is not None and isinstance(resolutions, str):
        raise TypeError(
            "resolutions deve ser uma sequência de identificadores."
        )
    if not datasets or not models:
        raise ValueError("Selecione pelo menos um dataset e um modelo.")

    # Se nenhuma resolução for especificada, todas as disponíveis serão utilizadas (a execução padrão cobre as três resoluções definidas no projeto)
    if resolutions is None:
        resolutions = tuple(RESOLUTION_CONFIGS)

    if not resolutions:
        raise ValueError("Selecione pelo menos uma resolução.")

    # Normalizar os identificadores e transformar as sequências em tuplas antes da validação
    datasets = tuple(name.lower() for name in datasets)
    models = tuple(name.lower() for name in models)
    resolutions = tuple(str(name) for name in resolutions)

    # Validação dos datasets, modelos e resoluções, para identifica opções não reconhecidas
    invalid_datasets = set(datasets) - set(DATASET_CONFIGS)
    invalid_models = set(models) - set(MODEL_NAMES)
    invalid_resolutions = set(resolutions) - set(RESOLUTION_CONFIGS)
    if invalid_datasets:
        raise ValueError(f"Datasets inválidos: {invalid_datasets}")
    if invalid_models:
        raise ValueError(f"Modelos inválidos: {invalid_models}")
    if invalid_resolutions:
        raise ValueError(f"Resoluções inválidas: {invalid_resolutions}")

    results = {} # Dicionário para armazenar os resultados consolidados de todos os experimentos individuais, organizados por dataset, modelo e resolução 
    
    # Laço principal, percorrendo cada combinação de dataset x modelo x resolução, e aplicando a(s) selecionada(s)
    for dataset_name in datasets:
        results[dataset_name] = {}

        for model_name in models:
            results[dataset_name][model_name] = {}

            for resolution_name in resolutions:
                # Mantendo o estado experimental de cada combinação e executando o seu experimento
                experiment_results = run_experiment(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    resolution_name=resolution_name,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    validation_size=validation_size,
                    random_state=random_state,
                    frozen_epochs=frozen_epochs,
                    finetune_epochs=finetune_epochs,
                )
                # Retornando os resultados de classificação e desempenho daquela configuração
                results[dataset_name][model_name][resolution_name] = (
                    experiment_results
                )
    # Obs.: Separar os experimentos permite comparar os resultados sem misturar os estados dos modelos

    # Então, organizar os resultados de classificação medidos dos experimentos
    classification_results = {
        dataset_name: {
            model_name: {
                # Separando as métricas das respectivas avaliações de classificação
                resolution_name: experiment["classification"]
                for resolution_name, experiment in resolutions_results.items()
            }
            for model_name, resolutions_results in models_results.items()
        }
        for dataset_name, models_results in results.items()
    }

    # Então, organizar os resultados de desempenho medidos dos experimentos
    performance_results = {
        dataset_name: {
            model_name: {
                # Separando as métricas das respectivas avaliações de desempenho
                resolution_name: experiment["performance"]
                for resolution_name, experiment in resolutions_results.items()
            }
            for model_name, resolutions_results in models_results.items()
        }
        for dataset_name, models_results in results.items()
    }

    # Construir o benchmark de classificação, transformando-os em uma lista de registros, cada um representando uma configuração experimental
    benchmark = build_classification_benchmark(classification_results)
    # Depois, criando (se não existir) e salvando o benchmark de classificação
    CLASSIFICATION_BENCHMARK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    save_classification_benchmark_csv(
        benchmark,
        CLASSIFICATION_BENCHMARK_PATH,
    )
    # Consolidando os resultados da bateria em um único arquivo CSV respectivo a cada treinamento

    # Exibir resultados do benchmark para análise
    print(f"-----------------------------------------------------------------------")
    print("--- Benchmark de Classificação                                      ---")
    print(f"-----------------------------------------------------------------------")
    for row in benchmark:
        print(
            f"{row['dataset']} | "
            f"{row['model']} | "
            f"{row['resolution']} | "
            f"F1 macro: {row['f1_macro']:.4f}"
        )
    print(f"\nBenchmark salvo em: {CLASSIFICATION_BENCHMARK_PATH}")

    # Construir o benchmark de desempenho, transformando-os em uma lista de registros, cada um representando uma configuração experimental
    performance_benchmark = build_performance_benchmark(
        performance_results
    )
    # Depois, criando (se não existir) e salvando o benchmark de classificação
    PERFORMANCE_BENCHMARK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    save_performance_benchmark_csv(
        performance_benchmark,
        PERFORMANCE_BENCHMARK_PATH,
    )

    # Exibir resultados do benchmark para análise
    print(f"-----------------------------------------------------------------------")
    print("--- Benchmark de Desempenho                                         ---")
    print(f"-----------------------------------------------------------------------")
    for row in performance_benchmark:
        print(
            f"{row['dataset']} | "
            f"{row['model']} | "
            f"{row['resolution']} | "
            f"Parâmetros: {row['parameters_total']:,} | "
            f"MACs/imagem: {row['macs_per_image']:,.0f} | "
            f"Latência média: {row['latency_mean_ms']:.2f} ms | "
            f"P95: {row['latency_p95_ms']:.2f} ms | "
            f"Throughput: "
            f"{row['throughput_images_per_second']:.2f} imagens/s"
        )

    return {
        "classification": classification_results,
        "performance": performance_results,
    }

