########################################################################################################################################################################
# Execução da inferência no conjunto de teste de um modelo treinado, cálculo da perda média e das métricas de classificação
########################################################################################################################################################################

# Importa o PyTorch, que fornece as operações necessárias para executar o modelo, selecionar o dispositivo e desativar o cálculo de gradientes durante a avaliação
import torch

# Import que recupera a função de perda correspondente ao dataset
from src.training.losses import get_loss
# Import utilizado para calcular as métricas de classificação usando as previsões e os rótulos verdadeiros
from src.training.metrics import calculate_metrics

# Função principal, que avalia o modelo treinado utilizando o conjunto de teste, calcula a perda média e as métricas de classificação, e retorna os resultados
########################################################################################################################################################################
def evaluate_classification(model, test_loader, dataset_name, num_classes, device=None):
    # Verificação que impede que a função seja executada com uma quantidade inválida de classes
    if num_classes < 1:
        raise ValueError("num_classes deve ser maior que zero.")
    
    # Define onde o modelo e os dados serão processados: Se nenhum dispositivo for informado, utiliza CUDA quando disponível; caso contrário, utiliza CPU
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    # Se um dispositivo for informado, converte o valor para um objeto torch.device
    else:
        device = torch.device(device)
    # Transfere o modelo para o dispositivo escolhido
    model = model.to(device)
    # Coloca o modelo em modo de avaliação (alterando o comportamento de camadas como Dropout e BatchNorm)
    model.eval()

    # Recupera a função de perda a ser utilizada de acordo com o dataset
    criterion = get_loss(dataset_name)

    # Inicialização dos acumuladores, que armazenam os resultados acumulados durante a passagem pelo conjunto de teste:
    total_loss = 0.0 # soma das perdas dos batches, ponderadas pelo tamanho de cada batch
    total_samples = 0 # quantidade total de amostras processadas
    all_targets = [] # rótulos verdadeiros de todas as imagens
    all_predictions = [] # classes previstas pelo modelo para todas as imagens

    # Inferência, desativando o controle de gradientes e outras operações necessárias ao treinamento, reduzindo o custo computacional
    with torch.inference_mode():
        for batch in test_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)
            
            # Executa o forward pass (propagação direta) das imagens pelas camadas do modelo
            outputs = model(images)
            # Calcula a perda média das amostras do batch com o CrossEntropyLoss
            loss = criterion(outputs, targets)

            # Acumula a perda ponderada pelo tamanho do batch
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # Seleciona, para cada imagem, o índice da classe com maior logit
            predictions = torch.argmax(outputs, dim=1)

            # Os tensores são transferidos para CPU e convertidos para listas, permitindo reunir os resultados de todos os batches em uma única sequência,
            # que será utilizada para calcular as métricas de classificação do modelo
            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    # Verificação de conjunto vazio (para evitar divisão por zero se o DataLoader não retornar nenhum batch)
    if total_samples == 0:
        raise ValueError("O conjunto de teste não possui amostras.")

    # Calcula a perda média do modelo por amostras do conjunto de teste
    test_loss = total_loss / total_samples

    # Encaminha os rótulos verdadeiros e as previsões para o módulo metrics.py, calculando acurácia, precisão-macro, recall-macro, f1-macro e matriz de confusão
    metrics = calculate_metrics(
        y_true=all_targets,
        y_pred=all_predictions,
        num_classes=num_classes,
    )

    results = {
        "test_loss": test_loss,
        **metrics,
    }

    return results
