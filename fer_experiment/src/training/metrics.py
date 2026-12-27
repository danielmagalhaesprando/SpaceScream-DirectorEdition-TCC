########################################################################################################################################################################
# Cálculo das métricas de avaliação de classificação no treinamento dos modelos, como acurácia, precisão, recall, F1-score e matriz de confusão
########################################################################################################################################################################

# Import utilizado para identificar se os dados recebidos são tensores do PyTorch e, se forem, convertê-los para NumPy
import torch
# Importa a biblioteca NumPy, utilizada para padronizar os dados para as funções do Scikit-learn, e para manipular os arrays antes do cálculo das métricas
import numpy as np
# Import que disponibiliza as funções utilizadas para calcular as métricas de classificação
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Função principal do cálculo das métricas da classificação no treinamento do modelo
########################################################################################################################################################################
def calculate_metrics(y_true, y_pred, num_classes): # Ela recebe: rótulos (respostas certas) das imagens, classes previstas pelo modelo, e quantidade total de classes
    # Verifica se a quantidade de classes é maior que zero (impedindo a utilização de um problema sem classes)
    if num_classes < 1:
        raise ValueError("num_classes deve ser maior que zero.")

    # Converte tensores do Pytorch para arrays do NumPy, de forma que o Scikit-learn consiga processar os dados:
    # Desconecta o tensor do grafo de operações utilizado pelo autograd, move o tensor para a CPU (onde o NumPy consegue trabalhar), e converte o tensor para array
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    # Converte listas ou outros formatos compatíveis para arrays, permitindo que a função aceite diferentes formatos de entrada, como listas, arrays e tensores
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    # (Obs.: reshape(-1) transforma os arrays em vetores unidimensionais, pois as funções do Scikit-learn esperam uma sequência de rótulos)

    # Verificação da quantidade de amostras e compatibilidade com a quantidade de previsões
    if len(y_true) == 0:
        raise ValueError("Não existem amostras para avaliação.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true e y_pred devem possuir o mesmo tamanho."
        )

    # Cria uma lista contendo os índices de todas as classes (de 0 a 6 (7 classes) para o RAF-DB, e de 0 a 7 (8 classes) para o FER+)
    labels = list(range(num_classes)) # Essa lista será utilizada nas métricas para garantir que todas as classes sejam consideradas

    # Verifica se todos os rótulos verdadeiros e previsões estão dentro do intervalo esperado
    if not all(0 <= value < num_classes for value in y_true):
        raise ValueError("Existem rótulos verdadeiros inválidos.")
    if not all(0 <= value < num_classes for value in y_pred):
        raise ValueError("Existem previsões inválidas.")

    # Então, realiza o cálculo das métricas:
    metrics = {
        # A acurácia representa a proporção de classificações corretas em relação ao total de amostras avaliadas
        "accuracy": accuracy_score(
                y_true,
                y_pred
        ),

        # Fórmula: Accuracy = Somatório_de_previsões_corretas / Quantidade_de_amostras
        #
        #                          C
        #                        -----
        #                    1   \
        #    Accuracy    =  --- * >    TP_i
        #                    N   /
        #                        -----
        #                         i=1
        #
        # Onde:
        #    TP_i    = Total de positivos verdadeiros (True Positives) na classe i
        #    C       = Quantidade total de classes
        #    N       = Número total de amostras

        # Obs.: A acurácia é uma métrica simples e útil, mas pode ser insuficiente quando existe desbalanceamento entre as classes
        
        #################################################################################################################################################################
        
        # A precisão mede, para cada classe, a proporção de previsões daquela classe que realmente estavam corretas
        # A precisão macro calcula a média aritmética simples das precisões de todas as classes
        "precision_macro": precision_score(
                    y_true,
                    y_pred,
                    labels=labels,
                    average="macro",
                    zero_division=0,
        ),
        
        # Fórmula: Precision Macro = Somatório_de_todas_as_precisões / Quantidade_de_classes
        #
        #                              C                                    C
        #                            -----                                -----
        #                        1   \                                1   \         TP_i
        #    Precision_Macro =  --- * >    P_i           =           --- * >    -------------
        #                        C   /                                C   /      TP_i + FP_i
        #                            -----                                -----
        #                             i=1                                  i=1
        #
        # Onde:
        #    P_i     = Precisão da classe i
        #    C       = Quantidade total de classes
        #    TP_i    = Total de positivos verdadeiros (True Positives) na classe i
        #    FP_i    = Total de positivos falsos (False Positives) na classe i

        # A precisão macro é importante para que uma classe de emoções muito frequente não esconda o resultado ruim em expressões menos representadas

        #################################################################################################################################################################

        # A revocação (recall) mede, para cada classe, a proporção de amostras de determinada classe que foram corretamente identificadas
        # O recall macro calcula a média aritmética simples das revocações de todas as classes
        "recall_macro": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),

        # Fórmula: Recall_Macro = Somatório_de_todos_os_recalls / Quantidade_de_classes
        #
        #                              C                                    C
        #                            -----                                -----
        #                        1   \                                1   \         TP_i
        #    Recall_Macro =     --- * >    R_i           =           --- * >    -------------
        #                        C   /                                C   /      TP_i + FN_i
        #                            -----                                -----
        #                             i=1                                  i=1
        #
        # Onde:
        #    R_i     = Recall da classe i
        #    C       = Quantidade total de classes
        #    TP_i    = Total de positivos verdadeiros (True Positives) na classe i
        #    FN_i    = Total de negativos falsos (False Negatives) na classe i

        # O recall macro é importante para que uma classe de emoções muito frequente não esconda o resultado ruim em expressões menos representadas

        #################################################################################################################################################################

        # O F1-score combina precisão e revocação em uma única métrica, utilizando a média harmônica entre elas
        # O macro-F1 calcula o F1 individual de cada classe e depois faz a média aritmética simples
        "f1_macro": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),

        # Fórmula: F1_Macro = Somatório_de_todos_os_F1s / Quantidade_de_classes
        #
        #                              C                                     C                                               C
        #                            -----                                 -----                                           -----
        #                        1   \                                 1   \           P_i * R_i                       1   \             2 * TP_i
        #    F1_Macro =         --- * >    F1_i           =           --- * >    2 * -------------        =           --- * >    ------------------------
        #                        C   /                                 C   /           P_i + R_i                       C   /      2 * TP_i + FP_i + FN_i
        #                            -----                                 -----                                           -----
        #                             i=1                                   i=1                                             i=1
        #
        # Onde:
        #    F1_i    = F1 da classe i
        #    C       = quantidade_de_classes
        #    P_i     = Precisão da classe i
        #    R_i     = Recall da classe i
        #    TP_i    = Total de positivos verdadeiros (True Positives) na classe i
        #    FP_i    = Total de positivos falsos (False Positives) na classe i
        #    FN_i    = Total de negativos falsos (False Negatives) na classe i

        # O macro-F1 é essencial pois permite avaliar o equilíbrio entre precisão e revocação das diferentes classes, atribuindo o mesmo peso a cada uma delas
        # Sendo especialmente importante para análise em conjuntos com quantidades de classes desbalanceadas

        #################################################################################################################################################################

        # A matriz de confusão apresenta a quantidade de amostras de cada classe que foram classificadas corretamente ou confundidas com outras classes
        # Nela, as linhas representam as classes verdadeiras, e as colunas representam as classes previstas
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        ),
        # Essa matriz é muito útil para analisar quais expressões faciais o modelo tende a confundir, e pode ajudar a compreender limitações arquiteturais
    }

    # Por fim, retorna todas as métricas calculadas, a serem utilizadas para atualizar o histórico de treinamento
    return metrics