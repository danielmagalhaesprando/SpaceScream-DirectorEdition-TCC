########################################################################################################################################################################
# Avaliação cross-dataset de modelos treinados entre dois datasets de reconhecimento de expressões faciais
########################################################################################################################################################################

# Importa a biblioteca PyTorch, utilizada para carregar os checkpoints e executar a inferência
import torch

# Importa Path para manipular caminhos de arquivos e diretórios de maneira independente do sistema operacional
from pathlib import Path

# Importa as configurações gerais dos experimentos
from src.config.experiment_config import (
    DATASET_CONFIGS, # Informa os datasets e as suas configurações, incluindo quantidade de classes e diretórios
    MODEL_NAMES, # Lista as arquiteturas disponíveis no projeto
    RESOLUTION_CONFIGS, # Resoluções configuradas no experimento
    CHECKPOINTS_DIR, # Define o diretório principal dos checkpoints
)

# Importa as configurações específicas da avaliação cross-dataset
from src.evaluation.cross_dataset.cross_dataset_config import (
    CROSS_DATASET_PAIRS, # Define os pares de datasets permitidos
    CROSS_DATASET_NUM_CLASSES, # Define a quantidade de classes compartilhadas: 7
    CROSS_DATASET_MODEL_NAMES, # Define os modelos habilitados para essa avaliação
    CROSS_DATASET_MODEL_RESOLUTIONS, # Define as resoluções permitidas para cada arquitetura
    CROSS_DATASET_BATCH_SIZE, # Define o tamanho padrão dos batches
    CROSS_DATASET_NUM_WORKERS, # Define os processos auxiliares de carregamento
    CROSS_DATASET_PIN_MEMORY, # Define a utilização de memória fixada para transferência de dados
)

# Importa a função responsável por criar as arquiteturas neurais dos modelos
from src.models.model_factory import create_model

# Importa a função responsável por preparar o DataLoader do dataset de destino
from src.evaluation.cross_dataset.cross_dataset_dataset import (
    create_cross_dataset_loader,
)

# Importa as funções de mapeamento das classes e das predições (uma vez que os datasets possuem quantidades e índices distintos de classes)
from src.evaluation.cross_dataset.label_mapping import (
    COMMON_CLASSES,
    map_labels,
    map_predictions,
)

# Importa a função responsável pelo cálculo das métricas de classificação:
# Accuracy; Precision-Macro; Recall-Macro; F1-Macro; Matriz de Confusão
from src.training.metrics import calculate_metrics

# Função principal de avaliação cross-dataset: fluxo de um modelo treinado em um dataset e avaliado em outro dataset,
# incluindo validação dos parâmetros, carregamento do modelo, preparação do DataLoader, execução da inferência e cálculo das métricas
########################################################################################################################################################################
def evaluate_cross_dataset(
    source_dataset, # Dataset que foi utilizado no treinamento
    target_dataset, # Dataset a ser utilizado na avaliação
    model_name, # Modelo treinado selecionado
    resolution_name, # Resolução de entrada do modelo
    batch_size=CROSS_DATASET_BATCH_SIZE, # Quantidade de imagens processadas por batch
    num_workers=CROSS_DATASET_NUM_WORKERS, # Processos auxiliares para carregamento
    pin_memory=CROSS_DATASET_PIN_MEMORY, # Utilização de memória fixada
    device=None, # Dispositivo de processamento
    checkpoint_path=None, # Caminho opcional para o checkpoint
):
    # Normaliza os identificadores recebidos
    source_dataset = source_dataset.lower()
    target_dataset = target_dataset.lower()
    model_name = model_name.lower()
    resolution_name = str(resolution_name)

    # Verifica se os datasets informados existem
    if source_dataset not in DATASET_CONFIGS:
        raise ValueError(
            f"Dataset de origem inválido: {source_dataset}"
        )
    if target_dataset not in DATASET_CONFIGS:
        raise ValueError(
            f"Dataset de destino inválido: {target_dataset}"
        )
    # Verifica se a combinação de origem e destino é permitida
    if (source_dataset, target_dataset) not in CROSS_DATASET_PAIRS:
        raise ValueError(
            f"Par de datasets não suportado: {source_dataset} -> {target_dataset}"
        )
    # Verifica se o modelo é suportado
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modelo inválido: {model_name}. Modelos disponíveis: {MODEL_NAMES}"
        )
    if model_name not in CROSS_DATASET_MODEL_NAMES:
        raise ValueError(
            f"Modelo não habilitado para avaliação cross-dataset: {model_name}"
        )
    # Verifica se a resolução existe
    if resolution_name not in RESOLUTION_CONFIGS:
        raise ValueError(
            f"Resolução inválida: {resolution_name}. Resoluções disponíveis: {list(RESOLUTION_CONFIGS.keys())}"
        )
    # Verifica se a resolução está habilitada para a arquitetura selecionada
    if resolution_name not in CROSS_DATASET_MODEL_RESOLUTIONS[model_name]:
        raise ValueError(
            f"A resolução {resolution_name} não está habilitada para o modelo {model_name}"
        )
    # Verifica os parâmetros de carregamento
    if batch_size < 1:
        raise ValueError("batch_size deve ser maior que zero.")
    if num_workers < 0:
        raise ValueError("num_workers não pode ser negativo.")

    # Identificação da quantidade de classes do modelo de origem
    # (O modelo deve ser reconstruído com a mesma quantidade de saídas utilizada durante seu treinamento original)
    source_num_classes = DATASET_CONFIGS[source_dataset]["num_classes"]

    # Identificação do dispositivo de processamento
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    # Localização do arquivo de checkpoint com os pesos do modelo treinado
    # (Ex.: checkpoints/ferplus/mobilenet_v3_small_224_best.pth ou checkpoints/ferplus/efficientnet_v2_m_480_best.pth)
    if checkpoint_path is None:
        checkpoint_path = (
            CHECKPOINTS_DIR
            / source_dataset
            / f"{model_name}_{resolution_name}_best.pth"
        )
    else:
        checkpoint_path = Path(checkpoint_path)
    # Verifica se o checkpoint existe
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint não encontrado: {checkpoint_path}"
        )

    # Reconstrução da arquitetura com a quantidade original de classes do dataset de origem
    model = create_model(
        model_name=model_name,
        num_classes=source_num_classes,
        pretrained=False, # (não carrega novamente os pesos pré-treinados do ImageNet, mas os pesos treinados do experimento, recuperados do checkpoint)
    )
    # Carrega os pesos do checkpoint do modelo treinadopara o dispositivo selecionado
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True, # (restringe o carregamento ao conteúdo de pesos permitido pelo PyTorch, evitando a desserialização geral de objetos Python)
    )
    # Transfere os pesos carregados para a arquitetura reconstruída
    model.load_state_dict(checkpoint) # (por padrão, exige compatibilidade entre as chaves e dimensões dos parâmetros)
    # Transfere o modelo para o dispositivo e ativa o modo de avaliação
    model = model.to(device)
    model.eval()

    # Preparação do DataLoader com o conjunto de imagens de teste do dataset de destino
    test_loader = create_cross_dataset_loader(
        target_dataset=target_dataset,
        model_name=model_name,
        resolution_name=resolution_name,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # Inicialização dos acumuladores da avaliação ao longo dos batches:
    all_targets = [] # Rótulos verdadeiros convertidos para as classes compartilhadas
    all_predictions = [] # Predições convertidas para as classes compartilhadas
    total_samples = 0 # Quantidade total de imagens recebidas
    evaluated_samples = 0 # Quantidade de imagens efetivamente avaliadas nas métricas
    excluded_sample_ids = [] # Identificadores das amostras excluídas

    # Execução principal da inferência:
    # (inference_mode desativa o cálculo de gradientes e outras operações desnecessárias durante a avaliação, evitando qualquer atualização dos pesos)
    with torch.inference_mode():
        for batch in test_loader:
            # Recupera as imagens e os rótulos verdadeiros do batch, transferindo para o dispositivo selecionado
            images = batch["image"].to(device)
            targets = batch["target"]
            # recupera a quantidade de imagens presentes no batch atual, a ser acumulada em total_samples
            # (o último batch restante pode conter menos imagens do que o tamanho configurado)
            batch_size_actual = images.size(0)
            total_samples += batch_size_actual

            # Executa a propagação direta das imagens pela rede neural. O resultado são os logits, produzidos pela camada de saída do modelo
            logits = model(images)

            # Verifica se a quantidade de saídas corresponde ao dataset de origem
            if logits.ndim != 2 or logits.shape[1] != source_num_classes:
                raise ValueError(
                    "Dimensão de saída incompatível com o modelo treinado. Esperado: {source_num_classes} classes; recebido: {tuple(logits.shape)}"
                )

            # Mapeamento dos rótulos verdadeiros do dataset de destino
            # (Enquanto FER+ possui 8 classes de emoções, RAF-DB possui apenas 7. Por isso a necessidade de mapeamento)
            mapped_targets = map_labels(
                labels=targets,
                dataset_name=target_dataset,
            )
            # Mapeamento das predições do modelo, treinado no dataset de origem,
            # Reorganizando essas saídas na ordem canônica e aplicar argmax
            mapped_predictions = map_predictions(
                logits=logits,
                dataset_name=source_dataset,
            )

            # Exclusão das amostras sem correspondência entre as classes:
            # Identifica somente as amostras cujo rótulo verdadeiro possui correspondência entre os dois datasets
            # ("surprise", "fear", "disgust", "happiness", "sadness", "anger" e "neutral")
            valid_indices = [
                index
                for index, label in enumerate(mapped_targets)
                if label is not None
            ]
            # Recupera os índices das amostras excluídas ("contempt" (None))
            excluded_indices = [
                index
                for index, label in enumerate(mapped_targets)
                if label is None
            ]
            # Registra os identificadores das amostras excluídas, quando disponíveis (útil para rastreabilidade)
            if excluded_indices and "sample_id" in batch:
                sample_ids = batch["sample_id"]
                excluded_sample_ids.extend(
                    sample_ids[index]
                    for index in excluded_indices
                )

            # Filtra somente os rótulos e as predições das amostras válidas
            valid_targets = [
                mapped_targets[index]
                for index in valid_indices
            ]
            valid_predictions = [
                mapped_predictions[index]
                for index in valid_indices
            ]

            # Acumula os resultados de todos os batches, adicionando-os às listas gerais
            all_targets.extend(valid_targets)
            all_predictions.extend(valid_predictions)
            evaluated_samples += len(valid_indices)

    # Verificação da quantidade de amostras avaliadas
    if total_samples == 0:
        raise ValueError(
            "O conjunto de teste do dataset de destino está vazio."
        )
    if evaluated_samples == 0:
        raise ValueError(
            "Nenhuma amostra válida foi encontrada para avaliação."
        )

    # Cálculo das métricas de classificação
    metrics = calculate_metrics(
        y_true=all_targets, # rótulos verdadeiros do dataset de destino
        y_pred=all_predictions, # predições do modelo treinado no dataset de origem
        num_classes=CROSS_DATASET_NUM_CLASSES, # garante que a avaliação considere as sete categorias
    )

    # Organização e retorno dos resultados
    results = {
        "source_dataset": source_dataset, # Identifica o dataset de treinamento
        "target_dataset": target_dataset, # Identifica o dataset de cross-dataset evaluation
        "model": model_name, # Identifica o modelo treinado sendo avaliado
        "resolution": resolution_name, # Identifica a resolução utilizada

        "checkpoint": str(checkpoint_path), # Identifica os pesos utilizados do checkpoint do modelo treinado

        "device": str(device), # Identifica o dispositivo

        "num_classes": CROSS_DATASET_NUM_CLASSES, # Quantidade de classes avaliadas
        "classes": COMMON_CLASSES, # Ordem das classes compartilhadas

        "total_samples": total_samples, # Total de amostras do teste
        "evaluated_samples": evaluated_samples, # Amostras incluídas nas métricas
        "excluded_samples": total_samples - evaluated_samples, # Amostras excluídas da avaliação
        "excluded_sample_ids": excluded_sample_ids, # Identificadores das amostras excluídas

        # Métricas calculadas
        "classification": {
            key: (
                value.tolist()
                if hasattr(value, "tolist")
                else value
            )
            for key, value in metrics.items()
        },
    }

    return results
