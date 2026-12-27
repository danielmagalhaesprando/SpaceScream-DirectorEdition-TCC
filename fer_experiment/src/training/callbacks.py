########################################################################################################################################################################
# Callbacks para controle do treinamento: EarlyStopping e ModelCheckpoint
########################################################################################################################################################################

# Import utilizado para definir onde o checkpoint será salvo (e criar o diretório necessário)
from pathlib import Path
# Import que disponibiliza funções matemáticas, utilizado aqui para verificar se a perda é um valor finito
import math
# Importa o PyTorch, utilizado aqui para salvar os parâmetros do modelo
import torch

# Importa as configurações definidas em experiment_config.py
from src.config.experiment_config import (
    EARLY_STOPPING_PATIENCE, # Número de épocas consecutivas sem melhoria suficiente na perda de validação, após o qual o treinamento será interrompido
    EARLY_STOPPING_MIN_DELTA # edução mínima exigida na perda de validação para considerar que houve houve progresso, evitando interrupções prematuras
)

# Classe principal que implementa o mecanismo de early stopping: Durante o treinamento, o modelo é avaliado ao final de cada época utilizando o conjunto de validação
# Se a perda de validação parar de melhorar por um número determinado de épocas, o treinamento é interrompido
# (Isso evita consumir tempo e processamento sem trazer ganhos relevantes, além de ajudar a prevenir overfitting (sobreajuste))
class EarlyStopping:
    def __init__(self, patience=EARLY_STOPPING_PATIENCE, min_delta=EARLY_STOPPING_MIN_DELTA):
        # Verificações do valor de patience e min delta (o número de épocas deve ser inteiro e maior que 0; e não faz sentido exigir uma melhora mínima negativa)
        if not isinstance(patience, int) or isinstance(patience, bool):
            raise TypeError("patience deve ser um inteiro.")
        if patience < 1:
            raise ValueError("patience deve ser maior ou igual a 1.")
        if min_delta < 0:
            raise ValueError("min_delta não pode ser negativo.")

        # Armazena os valores recebidos como atributos da instância
        self.patience = patience
        self.min_delta = min_delta

        # Esses atributos controlam o funcionamento do mecanismo:
        # Armazena a menor perda de validação que foi considerada uma melhora suficiente
        self.best_loss = float("inf") #(Inicialmente, recebe infinito positivo, para que a primeira perda válida seja considerada uma melhora)
        # Contabiliza quantas épocas consecutivas passaram sem uma melhora suficiente
        self.counter = 0 # (Inicializa em zero, contabiliza as épocas consecutivas sem melhora suficiente, podendo atingir o limite de patience)
        # Indica se o treinamento deve ser interrompido (early stopping)
        self.early_stop = False

    # Método que permite utilizar a própria instância da classe como se fosse uma função
    def __call__(self, val_loss):
        if not math.isfinite(val_loss):
            raise ValueError("val_loss deve ser um valor finito.")

        # A classe verifica se a perda atual é suficientemente menor que a melhor perda registrada
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss # Se for, ela atualiza best_loss atual (a ser comparada)
            self.counter = 0 # e zera o contador de épocas sem melhora, para recomeçar a contar para propósito de early stopping
        # Caso contrário, a perda não apresentar uma melhora suficiente
        else:
            self.counter += 1 # o contador é incrementado, podendo chegar até patience
            # Se o contador alcançar o valor de patience, o atributo early_stop passa a ser True
            if self.counter >= self.patience:
                self.early_stop = True
            # E a execução do treinamento será então interrompida

        return self.early_stop

# Classe principal que implementa o mecanismo de Checkpoint do Modelo, responsável por preservar os pesos do melhor estado do modelo encontrado durante o treinamento
# (Isso é importante pois a última época não necessariamente corresponde à melhor versão do modelo)
####################################################################################################################################################################
class ModelCheckpoint:
    # Define o caminho onde o checkpoint de melhores pesos do modelo será armazenado
    def __init__(self, filepath):
        self.filepath = Path(filepath) # Converte o caminho recebido para um objeto Path do pathlib
        self.best_loss = float("inf") # Armazena a menor perda de validação encontrada até então (inicialmente infinita, para garantir que o primeiro modelo seja salvo)
        self.has_saved = False # Indica se algum checkpoint já foi efetivamente salvo

        # Garante que o diretório de destino exista
        self.filepath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    # Método que permite utilizar a própria instância da classe como se fosse uma função
    ####################################################################################################################################################################
    def __call__(self, model, val_loss):
        if not math.isfinite(val_loss):
            raise ValueError("val_loss deve ser um valor finito.")

        # Verifica se a perda atual é menor que a melhor perda registrada (aqui, qualquer perda é suficiente para salvar um novo checkpoint)
        if val_loss < self.best_loss:
            # Salva os melhores parâmetros aprendidos pelo modelo no arquivo de checkpoint
            torch.save(
                model.state_dict(),
                self.filepath,
            )
            # Depois do salvamento, atualiza a melhor perda registrada, e indica que existe um checkpoint salvo
            self.best_loss = val_loss
            self.has_saved = True
            # E por fim, sinaliza que houve um novo salvamento
            return True
        # Caso a perda atual não seja menor que a anterior, nenhum arquivo é atualizado
        return False
