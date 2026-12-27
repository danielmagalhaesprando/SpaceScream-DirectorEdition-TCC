########################################################################################################################################################################
# Avaliação do desempenho de um modelo treinado, incluindo contagem de parâmetros, tamanho do checkpoint, quantidade de MACs por inferência, latência e throughput
########################################################################################################################################################################

# Import utilizado para medir intervalos de tempo com boa resolução
import time
# Import utilizado para verificar se as métricas são números finitos
import math
# Import utilizado para realizar a verificação e leitura das propriedades do arquivo de checkpoint
from pathlib import Path
# Import utilizado para fornecer dicas de tipo para funções e variáveis
from typing import cast, Optional

# Importa a biblioteca Numpy, utilizada para calcular a média, o desvio-padrão e percentis das latências
import numpy as np
# Importa o Pytorch, utilizado para executar o modelo, criar o tensor de entrada e medir memória CUDA
import torch
# Importa a biblioteca THOP, utilizada para contar a quantidade de MACs realizadas pelo modelo durante uma passagem forward
from thop import profile

# Importa as configurações definidas em experiment_config.py:
from src.config.experiment_config import (
    INFERENCE_BATCH_SIZE, # Quantidade de imagens processadas em cada inferência (batch size)
    PERFORMANCE_WARMUP_ITERATIONS, # Quantidade de execuções de aquecimento, descartadas das medições
    PERFORMANCE_MEASURE_ITERATIONS, # Quantidade de execuções efetivamente medidas
    RESOLUTION_CONFIGS, # Mapeia o identificador da resolução para suas dimensões
)
# Importa as configurações dos modelos para identificar as arquiteturas permitidas no experimento
from src.models.model_configs import MODEL_CONFIGS

# Função que mede a quantidade de parâmetros total e quantidade de parâmetros treináveis de cada tensor. Isso é relevante pois o treinamento tem duas fases:
# Na fase congelada, o backbone tem seus parâmetros congelados. Na fase de fine-tuning, o backbone é descongelado e seus parâmetros voltam a ser treináveis
########################################################################################################################################################################
def count_parameters(model):
    # percorre os tensores de parâmetros registrados no modelo e retorna a quantidade de elementos de cada um
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    # considera somente os parâmetros com requires_grad=True
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "parameters_total": total_parameters,
        "parameters_trainable": trainable_parameters,
    }

# Função que mede o tamanho do arquivo de checkpoint salvo em disco, em MiB (mebibytes)
########################################################################################################################################################################
def get_checkpoint_size(checkpoint_path):
    # Converte o caminho recebido para objeto Path
    checkpoint_path = Path(checkpoint_path)
    # Verificação se o caminho corresponde a um arquivo existente
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint não encontrado: {checkpoint_path}"
        )
    # Obtém o tamanho, em bytes, do arquivo
    size_bytes = checkpoint_path.stat().st_size
    # Converte o valor para MiB: Mib = bytes/1024^2
    return size_bytes / (1024 ** 2)

# Função que estima a quantidade de operações de multiplicação e acumulação (MACs - Multiply-Accumulate Operations) realizadas pelo modelo durante uma passagem forward
########################################################################################################################################################################
def count_macs(model, input_tensor):
    # Garante que o modelo esteja em modo de avaliação antes da passagem forward usada pela ferramenta
    model.eval()
    # Executa uma passagem pelo modelo com o tensor informado e utiliza hooks para estimar as operações das camadas que consegue contabilizar
    macs, _ = cast(
        tuple[float, dict[str, int]],
        profile(model, inputs=(input_tensor,), verbose=False),
    )
    # O valor retornado representa o batch inteiro.
    macs_per_image = macs / input_tensor.size(0)

    return macs_per_image

# Função que mede a latência e throughput (vazão) durante a inferência
########################################################################################################################################################################
def measure_inference(
    model,
    input_tensor,
    device,
):
    # (Obs.: o aquecimento não é contabilizado nas medições)
    warmup_iterations = PERFORMANCE_WARMUP_ITERATIONS
    measure_iterations = PERFORMANCE_MEASURE_ITERATIONS
    # Verificações lógicas (o aquecimento não pode ter quantidade negativa de iterações e as medições precisam ter pelo menos 2 iterações para calcular o desvio-padrão)
    if warmup_iterations < 0:
        raise ValueError(
            "PERFORMANCE_WARMUP_ITERATIONS não pode ser negativo."
        )
    if measure_iterations < 2:
        raise ValueError(
            "PERFORMANCE_MEASURE_ITERATIONS deve ser >= 2."
        )

    # Coloca o modelo em modo de avaliação para que as camadas Dropout e BatchNorm não apresentem comportamento de treinamento durante as medições
    model.eval()

    # O warmup executa o modelo, mas não registra os tempos dessas execuções. Isso é importante pois as primeiras inferências podem apresentar custos adicionais, como:
    # inicialização de mecanismos internos da biblioteca, alocação inicial de memória, inicialização de kernels CUDA, etc
    with torch.inference_mode():
        for _ in range(warmup_iterations):
            model(input_tensor)
    # Quando o modelo está na GPU, executa a sincronização do código com o dispositivo e reinicia os contadores de pico de memória para a região que será medida
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # Lista que armazenará os tempos de execução de cada inferência, em milissegundos, para calcular a média, desvio-padrão e percentis das latências
    latencies = []

    # Então, a função realiza as medições de latência, registrando o tempo de execução de cada inferência
    with torch.inference_mode():
        for _ in range(measure_iterations):
            # Se estiver usando CUDA, aguarda a conclusão das operações anteriores
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            
            # Registra o instante inicial da contagem
            start_time = time.perf_counter()
            
            # Executa o modelo a ser avaliado
            model(input_tensor)
            
            # Se estiver usando CUDA, aguarda a conclusão da inferência
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            # (A sincronização com o dispositivo é feita antes e depois da execução do modelo para garantir que o tempo medido seja apenas da inferência)
            
            # Registra o instante final
            elapsed_time = time.perf_counter() - start_time

            # Converte o tempo de segundos para milissegundos e armazena a latência
            latencies.append(elapsed_time * 1000)

    # A lista de latências é convertida em um array NumPy para facilitar o cálculo das estatísticas
    latencies = np.asarray(latencies)

    # Latência média das inferências
    mean_latency = float(np.mean(latencies))
    # Desvio-padrão amostral das latências
    std_latency = float(np.std(latencies, ddof=1))
    # Percentil 50: metade das medições ficou abaixo ou igual a esse valor, aproximadamente
    p50_latency = float(np.percentile(latencies, 50))
    # Percentil 95: 95% das medições ficaram abaixo ou igual a esse valor, aproximadamente
    p95_latency = float(np.percentile(latencies, 95))

    # O throughput representa a quantidade de imagens processadas por segundo:
    # Total de imagens processadas / Tempo total de processamento em segundos
    total_images = (
        measure_iterations * input_tensor.size(0)
    )
    total_time_seconds = np.sum(latencies) / 1000
    throughput = total_images / total_time_seconds

    results: dict[str, Optional[float]] = {
        "latency_mean_ms": mean_latency,
        "latency_std_ms": std_latency,
        "latency_p50_ms": p50_latency,
        "latency_p95_ms": p95_latency,
        "throughput_images_per_second": float(throughput),
        "cuda_peak_memory_mib": None,
    }

    # Quando o dispositivo é CUDA, o pico de memória alocada é obtido e convertido para MiB
    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device)
        results["cuda_peak_memory_mib"] = (
            peak_memory / (1024 ** 2)
        )

    return results

# Função principal do arquivo, que reúne a avaliação de todas as métricas de desempenho computacional do modelo
########################################################################################################################################################################
def evaluate_performance(
    model,
    model_name,
    resolution_name,
    checkpoint_path,
    device=None,
):
    # Verificações das configurações reconhecidas pelo projeto, e 
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Modelo não encontrado em MODEL_CONFIGS: {model_name}"
        )
    if resolution_name not in RESOLUTION_CONFIGS:
        raise ValueError(
            f"Resolução não encontrada em RESOLUTION_CONFIGS: {resolution_name}"
        )
    # Verificação para impedir a criação de um tensor de entrada com batch vazio
    if INFERENCE_BATCH_SIZE < 1:
        raise ValueError(
            "INFERENCE_BATCH_SIZE deve ser maior que zero."
        )

    # Se nenhum dispositivo for informado, seleciona CUDA quando disponível e CPU caso contrário
    if device is None:
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    device = torch.device(device)
    # Verificação que impede que CUDA seja solicitado quando não está disponível
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA foi selecionado, mas não está disponível."
        )

    # Transfere o modelo para o dispositivo escolhido e o coloca em modo de avaliação. Isso garante que a medição seja realizada no estado esperado para inferência
    model = model.to(device)
    model.eval()

    # Recupera a dimensão associada ao identificador da resolução
    image_size = RESOLUTION_CONFIGS[resolution_name]

    # Cria um tensor com [BATCH_SIZE, CANAIS RGB, ALTURA, LARGURA]
    input_tensor = torch.randn(
        INFERENCE_BATCH_SIZE,
        3,
        image_size,
        image_size,
        device=device,
    )

    # Conta os parâmetros, mede o tamanho do checkpoint, estima os MACs por imagem, e mede latência, throughput e memória CUDA
    parameter_results = count_parameters(model)
    checkpoint_size_mib = get_checkpoint_size(
        checkpoint_path
    )
    macs_per_image = count_macs(
        model,
        input_tensor,
    )
    inference_results = measure_inference(
        model=model,
        input_tensor=input_tensor,
        device=device,
    )

    results = {
        **parameter_results,
        "checkpoint_size_mib": checkpoint_size_mib,
        "macs_per_image": float(macs_per_image),
        **inference_results,
    }

    for metric_name, value in results.items():
        if value is None:
            continue
        if not math.isfinite(value):
            raise ValueError(
                f"Métrica não finita: {metric_name}."
            )

    return results
