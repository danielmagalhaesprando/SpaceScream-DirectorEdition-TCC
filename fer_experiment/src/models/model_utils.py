########################################################################################################################################################################
# Utilitários para manipulação dos modelos de deep learning durante o treinamento
########################################################################################################################################################################

# Import que disponibiliza componentes utilizados para identificar as camadas Batch Normalization em redes neurais
import torch.nn as nn

# Função que congela os parâmetros do backbone da rede (mantendo apenas a parte classificadora atualizável)
########################################################################################################################################################################
def freeze_backbone(model):
    # Congela todos os parâmetros de treinamento
    for param in model.parameters():
        param.requires_grad = False # impedindo que esses parâmetros recebam atualizações pelo cálculo de gradientes

    # Libera apenas os parâmetros do classificador
    for param in model.classifier.parameters():
        param.requires_grad = True # Permitindo que somente esses parâmetros sejam atualizados

# Função que descongela os parâmetros do backbone da rede (assim, permitindo à rede pré-treinada se adaptar)
########################################################################################################################################################################
def unfreeze_backbone(model):
    # Assim, fazendo a rede se adapte às características dos datasets
    for param in model.parameters():
        param.requires_grad = True
# Isso corresponde à etapa de fine-tuning do treinamento

# Função que coloca todas as camadas de Batch Normalization em modo de avaliação
########################################################################################################################################################################
def set_batchnorm_eval(model):
    for module in model.modules():
        if isinstance( # Verifica se o módulo é uma camada de Batch Normalization
            module,
            nn.modules.batchnorm._BatchNorm
        ):
            module.eval() # Coloca as camadas em modo "eval", mantendo suas estatísticas acumuladas