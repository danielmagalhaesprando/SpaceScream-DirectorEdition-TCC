########################################################################################################################################################################
# Gerenciamento principal do processo de treinamento dos modelos, incluindo congelamento do backbone, fine-tuning, cálculo de métricas e salvamento de checkpoints
########################################################################################################################################################################

# Import o Pytorch, utilizado aqui para:
# Selecionar o tipo de processador (CPU/GPU), criar o otimizador, desabilitar o cálculo de gradientes durante a validação e carregar os pesos salvos no checkpoint
import torch

# Importa as configurações definidas em experiment_config.py
from src.config.experiment_config import (
    OPTIMIZER_NAME, # Otimizador AdamW responsável por atualizar os pesos da rede neural durante o treinamento
    FROZEN_LEARNING_RATE, # Taxa de aprendizado durante o treinamento com as camadas de backbone do modelo congeladas, para treinar apenas a parte classificadora
    FINETUNE_LEARNING_RATES, # Taxas de aprendizado de cada modelo durante o treinamento com todas as camadas do modelo atualizáveis, para realizar o fine-tuning
    WARMUP_EPOCHS, # Número de épocas de aumento gradual da taxa de aprendizado, durante a transição entre a fase congelada e fine-tuning, até atingir o valor integral
    WARMUP_START_FACTOR, # Fator inicial da taxa de aprendizado durante o warmup, a ser multiplicado pelo valor integral do modelo para definir o valor inicial
    WEIGHT_DECAY, # Regularização utilizada pelo AdamW para ajusatr os pesos durante o treinamento (penalizando valores muito elevados para evitar overfitting)
    ADAM_BETAS, # Parâmetros beta utilizados pelo AdamW, controlando a taxa de decaimento das médias móveis dos gradientes e das suas variâncias
    ADAM_EPS, # Valor epsilon adicionado ao denominador do cálculo da atualização do AdamW, para previnir divisão por zero
    EARLY_STOPPING_PATIENCE, # Número de épocas consecutivas aceitáveis sem melhoria nas medidas de aprendizado, antes de interromper o treinamento (early stopping)
    EARLY_STOPPING_MIN_DELTA, # Valor mínimo de melhoria na medida de aprendizado do modelo para considerar que houve progresso, evitando interrupções prematuras
    BATCHNORM_FINETUNE_MODE, # Modo de funcionamento das camadas de normalização em lote durante a fase de fine-tuning, para que elas não atualizem suas estatísticas
    FROZEN_EPOCHS, # Número de épocas com as camadas de backbone do modelo congeladas (pesos não atualizados), para treinar apenas as camadas de classificação
    FINETUNE_EPOCHS, # Número de épocas de treinamento com todas as camadas do modelo treináveis (pesos atualizáveis), para realizar o fine-tuning do modelo
)
# Importa funções auxiliares comuns ao treinamento e fine-tuning dos modelos
from src.models.model_utils import (
    freeze_backbone,
    unfreeze_backbone,
    set_batchnorm_eval,
)

# Import utilizado para cálculo das métricas de classificação
from src.training.metrics import calculate_metrics
# Import utilizado para seleção da função de perda
from src.training.losses import get_loss
# Import utilizado para early stopping e salvamento de checkpoints
from src.training.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)

# Classe principal que reúne as informações e operações necessárias para treinar um modelo
########################################################################################################################################################################
class Trainer:
    def __init__(
        self,
        model, # CNN que será treinada (MobileNet v.3 Small, MobileNet v.3 Large, EfficientNet v.2 Small, EfficientNet v.2 Medium ou EfficientNet v.2 Large)
        model_name, # Nome do modelo a ser utilizado, de forma a definir as configurações específicas para ele
        dataset_name, # Dataset que será utilizado para o treinamento (FER+ ou RAF-DB Basic)
        num_classes, # Quantidade de classes de saída da rede neural
        checkpoint_path, # Caminho onde serão salvos os melhores pesos aprendidos
        patience=EARLY_STOPPING_PATIENCE, # Número de épocas sem melhora antes do early stopping
        device=None, # Dispositivo de execução (CPU ou GPU)
        batchnorm_finetune_mode=BATCHNORM_FINETUNE_MODE, # Define se BatchNorm ficará em modo train ou eval durante o fine-tuning
    ):
        # Verifica se a quantidade de classes é válida (Uma rede de classificação precisa ter pelo menos uma saída)
        if num_classes < 1:
            raise ValueError(
                "num_classes deve ser maior que zero."
            )
        # Verifica se o modo de funcionamento das camadas de BatchNorm durante o fine-tuning é válido (train ou eval)
        if batchnorm_finetune_mode not in ("train", "eval"):
            raise ValueError(
                "batchnorm_finetune_mode deve ser 'train' ou 'eval'."
            )

        # Armazenamento dos parâmetros:
        self.batchnorm_finetune_mode = batchnorm_finetune_mode # Modo de Batch Normalization
        self.model = model # Modelo de CNN a ser treinado
        self.model_name = model_name.lower() # Nome do modelo a ser treinado para determinar suas definições específicas
        self.dataset_name = dataset_name.lower() # Dataset de Reconhecimento de Expressões Faciais a ser utilizado
        self.num_classes = num_classes # Quantidade de classes de saída do dataset
        self.patience = patience # Número de épocas aceitáveis sem melhora antes do early stopping

        # Configuração do dispositivo: verifica se existe uma GPU CUDA disponível; caso não esteja presente, utiliza a CPU para processamento
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        # transforma a identificação de processador em um objeto de dispositivo do PyTorch
        self.device = torch.device(device)
        # transfere os parâmetros do modelo para esse dispositivo
        self.model.to(self.device)

        # Seleciona a função de perda, de acordo com o dataset (pois FERPlus e o RAF-DB Basic não utilizam o mesmo formato de rótulo durante o treinamento)
        self.criterion = get_loss(self.dataset_name)
        # Otimizador, a ser configurado posteriormente, de acordo com a fase de treinamento
        self.optimizer = None # (as duas fases utilizam taxas de aprendizado diferentes e conjuntos diferentes de parâmetros treináveis)
        # Scheduler responsável pelo warmup linear durante o fine-tuning
        self.scheduler = None # (o scheduler começa como None porque não será utilizado durante a fase de backbone congelado)

        # Ferramenta auxiliar para Callbacks (interromper prematuramente a fase de treinamento (early stopping) quando a métrica de aprendizado deixa de melhorar)
        self.early_stopping = self._create_early_stopping()
        # Durante o treinamento, salva os pesos aprendidos pelo modelo quando estes superam o melhor resultado conhecido 
        self.checkpoint = ModelCheckpoint(
            filepath=checkpoint_path,
        )

        # Armazena os resultados obtidos em cada época:
        self.history = {
            "train_loss": [], # valor da função de perda calculada durante a fase de treino
            "val_loss": [], # valor da função de perda calculada durante a fase de validação
            "accuracy": [], # accuracy: proporção total de classificações corretas dentre todas as previsões
            "precision_macro": [], # precision: proporção de previsões positivas que realmente são positivas, considerando média aritmética das classes
            "recall_macro": [], # recall: proporção de casos realmente positivos que o modelo conseguiu prever, considerando média aritmética das classes
            "f1_macro": [], # média do F1-score (média harmônica entre precisão e recall) das classes (essencial para classes com quantidade de amostras desbalanceada)
        }

    # Método que cria uma instância do callback de early stopping, quando não há melhora durante uma dada quantidade de épocas
    ####################################################################################################################################################################
    def _create_early_stopping(self):
        return EarlyStopping(
            patience=self.patience,
            min_delta=EARLY_STOPPING_MIN_DELTA,
        )

    # Método de configuração do otimizador AdamW para atualização dos pesos do modelo em treinamento
    ####################################################################################################################################################################
    def configure_optimizer(self, learning_rate):
        optimizer_name = OPTIMIZER_NAME.lower()

        if optimizer_name != "adamw":
            raise ValueError(
                f"Otimizador não suportado: {OPTIMIZER_NAME}."
            )

        # Seleciona somente os parâmetros que estão habilitados para receber gradientes
        trainable_parameters = filter( # (Durante a fase congelada, apenas o classificador recebe atualizações. Durante o fine-tuning, todos os parâmetros podem receber)
            lambda parameter: parameter.requires_grad,
            self.model.parameters(),
        )

        # AdamW é então configurado utilizando os hiperparâmetros definidos em experiment_config.py
        self.optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=WEIGHT_DECAY,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
        ) # Obs.: na transição entre as fases de treinamento, os estados internos do otimizador AdamW são reiniciados, para separação entre as duas etapas

    # Método que congela o backbone (mantendo o classificador treinável)
    ####################################################################################################################################################################
    def freeze(self):
        freeze_backbone(self.model)

        self.configure_optimizer(
            learning_rate=FROZEN_LEARNING_RATE, # Configura o otimizador com a taxa de aprendizado da fase congelada
        )
    
    # Método que descongela o backbone (tornando todos os parâmetros treináveis) e realizando o warmup
    ####################################################################################################################################################################
    def unfreeze(self):
        unfreeze_backbone(self.model)

        # Obtém a taxa de aprendizado específica da arquitetura
        finetune_learning_rate = FINETUNE_LEARNING_RATES[self.model_name]

        # Configura o otimizador com a taxa de aprendizado da fase de fine-tuning
        self.configure_optimizer(
            learning_rate=finetune_learning_rate,
        )

        if self.optimizer is None:
            raise RuntimeError(
                "O otimizador não foi configurado para o fine-tuning."
            )

        # Configura o warmup linear para aumentar gradualmente a taxa de aprendizado no fine-tuning:
        # Etapa 0           - início do fine-tuning:                LR = 0.1 + 0.45*(0) = 0.1    = 10% da taxa de aprendizado final
        # Etapa 1           - primeira atualização do scheduler:    LR = 0.1 + 0.45*(1) = 0.55   = 55% da taxa de aprendizado final
        # Etapa 2 em diante - segunda atualização em diante:        LR = 0.1 + 0.45*(2) = 1.0    = 100% da taxa de aprendizado final
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=WARMUP_START_FACTOR,
            end_factor=1.0,
            total_iters=WARMUP_EPOCHS,
        )

    # Método principal de treinamento do modelo em uma época
    ####################################################################################################################################################################
    def train_epoch(self, train_loader):
        if self.optimizer is None:
            raise RuntimeError(
                "O otimizador não foi configurado. Execute freeze() ou unfreeze() antes do treinamento."
            )

        # Coloca o modelo em comportamento de treinamento
        self.model.train()

        # Durante a fase de backbone congelado, mantém as estatísticas da BatchNorm congeladas
        if not any(
            parameter.requires_grad
            for parameter in self.model.features.parameters()
        ):
            # BatchNorm é colocada em modo de avaliação
            set_batchnorm_eval(self.model)

        # Durante a fase de fine-tuning, o comportamento depende da configuração global
        elif self.batchnorm_finetune_mode == "eval":
            set_batchnorm_eval(self.model)

        total_loss = 0.0 # Acumula a perda ponderada pela quantidade de amostras
        total_samples = 0 # Acumula a quantidade de amostras processadas

        # Percorre os lotes fornecidos pelo DataLoader (com as imagens utilizadas como entrada da rede, e os rótulos correspondentes às imagens)
        for batch in train_loader:
            images = batch["image"].to(self.device)
            targets = batch["target"].to(self.device)

            # Primeiramente, zera os gradientes acumulados anteriormente
            self.optimizer.zero_grad(set_to_none=True)
            # Forward pass: encaminha as imagens pela rede neural, resultando nos logits (scores numéricos produzidos pela camada classificadora para cada classe)
            outputs = self.model(images)
            
            # Calcula a função de perda (diferença entre as previsões da rede e os rótulos esperados)
            loss = self.criterion(outputs, targets)
            # Backpropagation: calcula os gradientes dos parâmetros treináveis
            loss.backward()
            # Atualiza os parâmetros utilizando esses gradientes
            self.optimizer.step()

            # Acumula a perda ponderada pela quantidade de amostras do lote
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError(
                "O train_loader não possui amostras."
            )

        # Retorna a perda média da época
        return total_loss / total_samples

    # Método principal de avaliação do modelo em uma época
    ####################################################################################################################################################################
    def validate_epoch(self, val_loader):
        # Coloca todas as camadas do modelo em comportamento de avaliação
        self.model.eval()

        total_loss = 0.0 # Acumula a perda ponderada pela quantidade de amostras
        total_samples = 0 # Acumula a quantidade de amostras processadas

        all_predictions = [] # Acumula todas as classes previstas pelo modelo durante a época
        all_targets = [] # Acumula todos os rótulos verdadeiros das amostras processadas durante a época

        # Durante a validação, não é necessário calcular gradientes pois os parâmetros da rede não são atualizados
        with torch.no_grad(): # (reduz o consumo de memória e o custo computacional dessa etapa)
            # Percorre os lotes fornecidos pelo DataLoader (com as imagens utilizadas como entrada da rede, e os rótulos correspondentes às imagens)
            for batch in val_loader:
                images = batch["image"].to(self.device)
                targets = batch["target"].to(self.device)

                # Forward pass: encaminha as imagens pela rede neural, resultando nos logits (scores numéricos produzidos pela camada classificadora para cada classe)
                outputs = self.model(images)

                # Calcula a função de perda (diferença entre as previsões da rede e os rótulos esperados)
                loss = self.criterion(outputs, targets)
                # Seleciona, para cada imagem, a classe prevista que recebeu o maior logit
                predictions = outputs.argmax(dim=1)
                
                # Acumula a perda ponderada pela quantidade de amostras do lote
                batch_size = images.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                # Acumula previsões e rótulos verdadeiros, e transfere para a CPU (para calcular as métricas considerando todas as amostras da validação)
                all_predictions.extend(
                    predictions.cpu().tolist()
                )
                all_targets.extend(
                    targets.cpu().tolist()
                )

        if total_samples == 0:
            raise ValueError(
                "O val_loader não possui amostras."
            )

        # Calcula a perda média da época
        val_loss = total_loss / total_samples
        # Calcula as métricas de classificação da época
        metrics = calculate_metrics(
            y_true=all_targets,
            y_pred=all_predictions,
            num_classes=self.num_classes,
        )

        # Retorna a perda e as métricas de classificação calculadas
        return {
            "val_loss": val_loss,
            **metrics,
        }

    # Método principal que executa todas as etapas do treinamento completo
    ####################################################################################################################################################################
    def fit(
        self,
        train_loader,
        val_loader,
        frozen_epochs=FROZEN_EPOCHS,
        finetune_epochs=FINETUNE_EPOCHS,
    ):
        # Validação da quantidade de épocas a serem executadas, e no salvamento de checkpoints
        if (
            not isinstance(frozen_epochs, int)
            or isinstance(frozen_epochs, bool)
            or not isinstance(finetune_epochs, int)
            or isinstance(finetune_epochs, bool)
        ):
            raise TypeError(
                "O número de épocas deve ser um inteiro."
            )
        if frozen_epochs < 0 or finetune_epochs < 0:
            raise ValueError(
                "O número de épocas não pode ser negativo."
            )
        if frozen_epochs + finetune_epochs == 0:
            raise ValueError(
                "É necessário executar pelo menos uma época."
            )
        if self.checkpoint.has_saved:
            raise RuntimeError(
                "Este Trainer já executou um treinamento. "
                "Crie uma nova instância para outro experimento."
            )

        # função interna que executa uma fase do treinamento
        def run_phase(phase_name, num_epochs): # considerando a indentificação da fase e a quantidade de épocas daquela fase
            for epoch in range(num_epochs):
                train_loss = self.train_epoch(train_loader)

                # Atualiza a taxa de aprendizado ao final de cada época de fine-tuning
                if phase_name == "Fine-tuning" and self.scheduler is not None:
                    self.scheduler.step()

                val_results = self.validate_epoch(val_loader)
                val_loss = val_results["val_loss"]

                # O callback verifica se a perda de validação melhorou e, caso tenha melhorado, atualiza os pesos do melhor checkpoint global
                saved = self.checkpoint(
                    self.model,
                    val_loss,
                )

                # Armazena os resultados histórico da época
                self.history["train_loss"].append(train_loss)
                self.history["val_loss"].append(val_loss)
                self.history["accuracy"].append(
                    val_results["accuracy"]
                )
                self.history["precision_macro"].append(
                    val_results["precision_macro"]
                )
                self.history["recall_macro"].append(
                    val_results["recall_macro"]
                )
                self.history["f1_macro"].append(
                    val_results["f1_macro"]
                )
                # Exibe as métricas principais de classificação da época, para acompanhar a execução
                print(
                    f"[{phase_name}] "
                    f"Época {epoch + 1}/{num_epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Accuracy: {val_results['accuracy']:.4f} | "
                    f"F1 Macro: {val_results['f1_macro']:.4f}"
                    f"{' | Melhor checkpoint' if saved else ''}"
                )

                # O early stopping monitora a perda de validação, e interrompe a fase atual quando não há melhora suficiente durante o número de épocas de patience
                if self.early_stopping(val_loss):
                    print(
                        f"[{phase_name}] Early Stopping ativado."
                    )
                    break

        # Fase 1: treinamento apenas do classificador com o backbone congelado, utilizando FROZEN_LEARNING_RATE
        if frozen_epochs > 0:
            print(f"-----------------------------------------------------------------------")
            print("--- Fase 1: Backbone congelado                                      ---")
            print(f"-----------------------------------------------------------------------")

            self.freeze()
            run_phase("Frozen", frozen_epochs)

        # Fase 2: fine-tuning da rede completa, utilizando FINETUNE_LEARNING_RATE
        if finetune_epochs > 0:
            print(f"-----------------------------------------------------------------------")
            print("--- Fase 2: Fine-tuning                                             ---")
            print(f"-----------------------------------------------------------------------")

            self.unfreeze()

            # Reinicia o Early Stopping, mas mantém o melhor checkpoint global
            self.early_stopping = self._create_early_stopping()

            run_phase("Fine-tuning", finetune_epochs)

        # Verificação se o arquivo foi salvo efetivamente durante a execução
        if not self.checkpoint.has_saved:
            raise RuntimeError(
                "Nenhum checkpoint foi salvo durante o treinamento. Os pesos não serão restaurados de um arquivo anterior."
            )

        # Carrega os pesos salvos no checkpoint
        best_weights = torch.load(
            self.checkpoint.filepath,
            map_location=self.device,
            weights_only=True,
        )
        # Restaura os melhores pesos no modelo atual, que apresentaram o melhor resultado de validação
        self.model.load_state_dict(best_weights)

        print(f"-----------------------------------------------------------------------")
        print("--- Treinamento concluído                                           ---")
        print(f"-----------------------------------------------------------------------")
        print(f"Melhor Val Loss: {self.checkpoint.best_loss:.4f}")
        print(f"Checkpoint: {self.checkpoint.filepath}")

        # Retorna o histórico completo do treinamento
        return self.history
