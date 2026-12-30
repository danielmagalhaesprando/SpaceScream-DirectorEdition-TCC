########################################################################################################################################################################
# Inferência de probabilidades das classes emocionais sobre uma face já detectada, selecionada e pré-processada, utilizando o modelo de CNN treinado
########################################################################################################################################################################

# Importa dataclass, utilizado para estruturar os resultados da inferência
from dataclasses import dataclass

# Importa as classes abstratas Integral e Real, que permitem verificar se um objeto pertence a uma categoria numérica (Inteiros e Reais, respectivamente)
from numbers import Integral, Real
# Importa math, utilizado para verificar se os valores numéricos são finitos
import math

# Importa a biblioteca PyTorch, responsável pelo carregamento dos tensores e pela execução da inferência pela rede neural
import torch

# Importa as configurações centrais do módulo FER
from .configs.fer_config import (
    MODEL_NAME, # Arquitetura da CNN utilizada
    CHECKPOINT_PATH, # Caminho do arquivo de checkpoint, contendo os pesos treinados
    NUM_CLASSES, # Quantidade de classes emocionais de saída
    CLASS_NAMES, # Nomes das classes emocionais
    IMAGE_SIZE, # Resolução da face esperada pelo modelo
    DEVICE, # Dispositivo de processamento (CPU ou GPU)
)

# Importa a função existente responsável por carregar a arquitetura e os pesos treinados
from .model_loader import load_fer_model

# Importa a estrutura de dados produzida pelo FacePreprocessor
from .preprocessing.face_preprocessor import PreprocessedFace

# Estrutura que representa o resultado de uma inferência emocional
########################################################################################################################################################################
@dataclass(frozen=True, slots=True) # (frozen=True impede alterações nos atributos após a criação; slots=True faz a classe utilizar slots para armazenar seus atributos)
class EmotionInferenceResult:
    # Armazena a distribuição de probabilidades produzida pela CNN, associada a cada classe emocional 
    probabilities: dict[str, float]
    # Armazena o nome da classe emocional que apresentou a maior probabilidade
    predicted_class: str
    # Armazena a maior probabilidade encontrada na distribuição (não representa uma confiança calibrada da previsão)
    max_probability: float

    # Armazena o timestamp do frame de origem utilizado na inferência, recebido do FERPipeline
    timestamp: float
    # Identificador do frame utilizado na inferência (permite relacionar o resultado da CNN com outros dados provenientes do mesmo frame)
    frame_id: int

# Classe principal, responsável pela inferência de emoções faciais utilizando a CNN
########################################################################################################################################################################
class EmotionInference:
    def __init__(self):
        # Valida a quantidade de classes configurada
        if (
            not isinstance(NUM_CLASSES, Integral)
            or isinstance(NUM_CLASSES, bool)
            or NUM_CLASSES < 1
        ):
            raise ValueError(
                "NUM_CLASSES deve ser um número inteiro maior que zero."
            )
        # Valida a lista de classes emocionais
        if not isinstance(CLASS_NAMES, (list, tuple)):
            raise TypeError(
                "CLASS_NAMES deve ser uma lista ou tupla."
            )
        if len(CLASS_NAMES) != NUM_CLASSES:
            raise ValueError(
                "A quantidade de nomes em CLASS_NAMES deve corresponder a NUM_CLASSES."
            )
        if any(
            not isinstance(class_name, str) or not class_name.strip()
            for class_name in CLASS_NAMES
        ):
            raise ValueError(
                "Todos os nomes em CLASS_NAMES devem ser strings não vazias."
            )
        if len(set(CLASS_NAMES)) != len(CLASS_NAMES):
            raise ValueError(
                "CLASS_NAMES não pode conter nomes de classes duplicados."
            )
        # Valida a resolução de entrada configurada.
        if (
            not isinstance(IMAGE_SIZE, Integral)
            or isinstance(IMAGE_SIZE, bool)
            or IMAGE_SIZE < 1
        ):
            raise ValueError(
                "IMAGE_SIZE deve ser um número inteiro maior que zero."
            )

        # Armazena as configurações utilizadas pela inferência:
        self.model_name = MODEL_NAME # Arquitetura da CNN utilizada
        self.checkpoint_path = CHECKPOINT_PATH # Caminho do arquivo de checkpoint, contendo os pesos treinados
        self.num_classes = int(NUM_CLASSES) # Quantidade de classes emocionais de saída
        self.class_names = tuple(CLASS_NAMES) # Nomes das classes emocionais (convertido para tupla para garantir imutabilidade)
        self.image_size = int(IMAGE_SIZE) # Resolução da face esperada pelo modelo

        # Inicializa as referências do modelo e do dispositivo
        self.model = None # armazenará o modelo neural carregado
        self.device = None # armazenará o dispositivo utilizado pelo modelo

        # Indica se o componente já foi encerrado
        self._closed = False

        # Carrega a arquitetura neural e os pesos treinados, uma única vez
        self.model, self.device = load_fer_model(
            model_name=self.model_name,
            checkpoint_path=self.checkpoint_path,
            num_classes=self.num_classes,
            device=DEVICE,
        ) # (O modelo permanece carregado, durante a execução do sistema, para as inferências dos frames seguintes)

        # Verifica se o carregador retornou um modelo PyTorch válido
        if not isinstance(self.model, torch.nn.Module):
            self.close()
            raise RuntimeError(
                "O carregador não retornou um modelo PyTorch válido."
            )

        # Garante que o modelo esteja configurado para o modo avaliação, apropriado à inferência
        self.model.eval()

    # Método de validação estrutural da face pré-processada recebida
    ####################################################################################################################################################################
    def _validate_preprocessed_face(
        self,
        preprocessed_face: PreprocessedFace,
    ) -> torch.Tensor:
        # Verifica se o objeto recebido foi produzido pelo FacePreprocessor (estabelece o contrato entre o pré-processador e a inferência)
        if not isinstance(preprocessed_face, PreprocessedFace):
            raise TypeError(
                "preprocessed_face deve ser uma instância de PreprocessedFace."
            )

        # Extrai o tensor que representa a imagem facial pré-processada
        tensor = preprocessed_face.tensor

        # Verifica se a imagem foi convertida para um tensor PyTorch (o modelo espera uma entrada compatível com suas operações)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                "O campo tensor de PreprocessedFace deve ser um torch.Tensor."
            )

        # Verifica se o tensor possui três dimensões: (canais, altura, largura)
        expected_shape = (
            3,
            self.image_size,
            self.image_size,
        )
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Formato de tensor inválido: {tuple(tensor.shape)}. "
                f"Esperado: {expected_shape}."
            )

        # Verifica o tipo numérico do tensor (a CNN espera um tensor de ponto flutuante)
        if not torch.is_floating_point(tensor):
            raise TypeError(
                "O tensor pré-processado deve possuir valores de ponto flutuante."
            )
        # Verifica se todos os valores do tensor são finitos
        if not torch.isfinite(tensor).all().item():
            raise ValueError(
                "O tensor pré-processado contém valores não finitos."
            )

        # Por fim, retorna o tensor validado
        return tensor

    # Método para validação dos metadados do frame de origem
    ####################################################################################################################################################################
    @staticmethod
    def _validate_metadata(
        frame_id: int,
        timestamp: float,
    ) -> None:
        # Verifica se o identificador do frame é um inteiro válido
        if (
            not isinstance(frame_id, Integral)
            or isinstance(frame_id, bool)
            or frame_id < 0
        ):
            raise ValueError(
                "frame_id deve ser um número inteiro maior ou igual a zero."
            )
        # Verifica se o timestamp é um número real válido
        if (
            not isinstance(timestamp, Real)
            or isinstance(timestamp, bool)
            or not math.isfinite(timestamp)
            or timestamp < 0.0
        ):
            raise ValueError(
                "timestamp deve ser um número real finito maior ou igual a zero."
            )

    # Método para validação da saída (logits) produzida pela CNN
    ####################################################################################################################################################################
    def _validate_logits(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        # Verifica se a saída da arquitetura é um tensor PyTorch
        if not isinstance(logits, torch.Tensor):
            raise RuntimeError(
                "A CNN não retornou um tensor PyTorch."
            )

        # A inferência utiliza batch size = 1. Portanto, a saída esperada possui formato [1, NUM_CLASSES]
        expected_shape = (
            1,
            self.num_classes,
        )
        if tuple(logits.shape) != expected_shape:
            raise RuntimeError(
                f"Formato de saída inválido: {tuple(logits.shape)}. "
                f"Esperado: {expected_shape}."
            )
        # Verifica se os logits possuem valores finitos (importante pois a aplicação de softmax sobre valores inválidos pode produzir uma distribuição contaminada)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError(
                "A CNN produziu logits com valores não-finitos."
            )

        # Por fim, retorna os logits validados
        return logits

    # Método principal de inferência emocional
    ####################################################################################################################################################################
    def infer(
        self,
        preprocessed_face: PreprocessedFace, # Tensor representando a face pré-processada, produzido pelo FacePreprocessor
        frame_id: int, # Identificador do frame de origem, recebido do FERPipeline
        timestamp: float, # Timestamp do frame de origem, recebido do FERPipeline
    ) -> EmotionInferenceResult:
        # Impede a execução após o encerramento do componente
        if self._closed or self.model is None:
            raise RuntimeError(
                "Não é possível executar inferência: EmotionInference foi encerrado."
            )
        # Valida os metadados associados ao frame de origem
        self._validate_metadata(
            frame_id=frame_id,
            timestamp=timestamp,
        )
        # Valida e recupera o tensor da face pré-processada
        face_tensor = self._validate_preprocessed_face(
            preprocessed_face,
        )

        # Adiciona a dimensão de batch ao tensor:
        # Formato original: [3, H, W] -> Formato após unsqueeze: [1, 3, H, W]
        input_tensor = face_tensor.unsqueeze(0)

        # Transfere o tensor para o mesmo dispositivo utilizado pela CNN (o tensor e o modelo precisam estar no mesmo dispositivo para executar operações conjuntamente)
        input_tensor = input_tensor.to(self.device,)

        # Executa a inferência sem calcular gradientes (reduz o consumo de memória e evita operações desnecessárias)
        with torch.inference_mode():
            # Executa a passagem direta pela rede neural (forward pass)
            logits = self.model(input_tensor)

            # Valida a estrutura e os valores produzidos pela CNN
            logits = self._validate_logits(logits)

            # Transforma os logits em uma distribuição de probabilidades por meio da função softmax
            # A transformação garante que: todas as probabilidades estejam entre 0 e 1; a soma de todas as probabilidades seja = 1
            probabilities_tensor = torch.softmax(
                logits,
                dim=1,
            ) # (O parâmetro dim=1 indica que o softmax será aplicado ao longo da dimensão das classes)

            # Verifica se a distribuição de probabilidades possui valores finitos
            if not torch.isfinite(probabilities_tensor).all().item():
                raise RuntimeError(
                    "A CNN produziu probabilidades com valores não finitos."
                )
            # Verifica se as probabilidades estão dentro do intervalo esperado
            if (
                (probabilities_tensor < 0.0).any().item()
                or (probabilities_tensor > 1.0).any().item()
            ):
                raise RuntimeError(
                    "A distribuição de probabilidades contém valores fora do intervalo [0, 1]"
                )
            # Verifica se a soma das probabilidades é aproximadamente igual a 1
            probability_sum = probabilities_tensor.sum(dim=1)
            if not torch.allclose(
                probability_sum,
                torch.ones_like(probability_sum),
                rtol=1e-5,
                atol=1e-6,
            ):
                raise RuntimeError(
                    "A soma das probabilidades produzidas pela CNN é inválida."
                )

            # Recupera o índice da classe que recebeu a maior probabilidade
            predicted_index = int(
                torch.argmax(
                    probabilities_tensor,
                    dim=1,
                ).item()
            ) # (Obs.: .item() transforma o tensor escalar em um valor Python)

            # Recupera o valor da maior probabilidade da distribuição
            max_probability = float(
                probabilities_tensor[0, predicted_index].item()
            )

            # Transfere as probabilidades para a memória da CPU e converte para lista Python
            probability_values = (
                probabilities_tensor[0] # Seleção da imagem (removendo a dimensão do batch)
                .detach() # Desvincula o tensor de qualquer histórico de gradientes
                .cpu() # Transfere o tensor para a memória da CPU (necessário para a conversão para uma lista Python)
                .tolist() # Transforma o tensor em uma lista convencional
            )

        # Associa cada probabilidade ao nome correspondente da classe emocional
        probabilities = {
            class_name: float(probability)
            for class_name, probability in zip(
                self.class_names,
                probability_values,
            )
        } # (A ordem de CLASS_NAMES deve ser exatamente a mesma utilizada no treinamento)

        # Recupera o nome da classe prevista
        predicted_class = self.class_names[predicted_index]

        # Finalmente, constrói o objeto de resultado da inferência
        return EmotionInferenceResult(
            probabilities=probabilities, # Dicionário associando cada classe emocional à sua probabilidade prevista
            predicted_class=predicted_class, # Nome da classe emocional prevista (a com maior probabilidade)
            max_probability=max_probability, # Valor da maior probabilidade prevista (não representa uma confiança calibrada da previsão)
            timestamp=float(timestamp), # Timestamp do frame de origem utilizado na inferência
            frame_id=int(frame_id), # Identificador do frame de origem utilizado na inferência
        )

    # Encerramento do componente
    ####################################################################################################################################################################
    def close(self) -> None:
        # Verifica se o componente já foi encerrado (para evitar executar novamente o processo de encerramento)
        if self._closed:
            return
        # Libera a referência ao modelo
        self.model = None
        # Libera a referência ao dispositivo
        self.device = None
        # Marca o componente como encerrado
        self._closed = True
