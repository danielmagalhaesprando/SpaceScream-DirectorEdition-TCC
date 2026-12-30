########################################################################################################################################################################
# Rastreamento temporal da face selecionada como jogador pelo FERPipeline, associando detecções consecutivas por critérios geométricos e temporais
########################################################################################################################################################################

# Import utilizado para criar classes de dados imutáveis e com slots, destinadas principalmente ao armazenamento de dados
from dataclasses import dataclass
# Import utilizado para criar classes de enumeração, utilizado para representar os estados e os motivos do rastreamento
from enum import Enum
# Import que disponibiliza funções matemáticas, como sqrt() e hypot(), utilizadas para cálculo geométrico
import math
# Importa Integral, utilizado para verificar se um valor é um número inteiro, para validação de timestamps e coordenadas
from numbers import Integral
# Importa Sequence, utilizado para tipagem de sequências (listas, tuplas, etc.)
from typing import Sequence

# Importa a classe FaceDetection, definida em face_detector.py, para representar detecções de faces
from .face_detector import FaceDetection

# Classe que representa uma Máquina de Estados Finita (FSM) do rastreamento
########################################################################################################################################################################
class FaceTrackState(str, Enum):
    # Nenhuma face inicializada: ainda não existe uma referência ao jogador feita por FERPipeline (o tracker não sabe qual face deve acompanhar)
    UNINITIALIZED = "UNINITIALIZED"
    # Associação confiável: estado normal de funcionamento (o tracker encontrou uma detecção considerada compatível com a referência anterior)
    TRACKING = "TRACKING"
    # Face ausente ou associação ambígua: não foi possível estabelecer uma associação suficientemente confiável
    UNCERTAIN = "UNCERTAIN" # (não aceita automaticamente uma face suspeita: preserva a última referência confiável e aguarda uma possível recuperação)
    # Tempo de recuperação esgotado: quando a janela de tentativa de recuperação expirou
    LOST = "LOST"

# Classe que representa os motivos/eventos pelos quais o rastreamento produziu um resultado específico
########################################################################################################################################################################
class FaceTrackReason(str, Enum):
    # O rastreador ainda não foi inicializado com uma face selecionada pelo FERPipeline
    NOT_INITIALIZED = "NOT_INITIALIZED"
    # O rastreador foi inicializado com sucesso com uma face selecionada pelo FERPipeline
    INITIALIZED = "INITIALIZED"
    # O rastreador encontrou uma detecção compatível com a referência anterior e está em estado normal de funcionamento
    TRACKING = "TRACKING"
    # Nenhuma detecção foi recebida no frame atual, impossibilitando a associação
    NO_DETECTIONS = "NO_DETECTIONS"
    # Nenhuma detecção passou pelos filtros geométricos obrigatórios, impossibilitando a associação
    NO_COMPATIBLE_CANDIDATE = "NO_COMPATIBLE_CANDIDATE"
    # A detecção candidata mais compatível apresentou uma movimentação suspeita em relação à referência anterior, impossibilitando a associação
    SUSPICIOUS_MOVEMENT = "SUSPICIOUS_MOVEMENT"
    # Dois candidatos apresentaram pontuações muito próximas, impossibilitando uma associação suficientemente confiável
    AMBIGUOUS_CANDIDATES = "AMBIGUOUS_CANDIDATES"
    # O rastreador estava em estado UNCERTAIN e conseguiu recuperar a associação com uma detecção confiável  
    RECOVERED = "RECOVERED"
    # O rastreador estava em estado UNCERTAIN e a janela de tentativa de recuperação expirou, resultando na transição para LOST
    RECOVERY_TIMEOUT = "RECOVERY_TIMEOUT"
    # O rastreador está em estado LOST e não permite recuperação automática, necessitando de uma nova inicialização com uma face selecionada pelo FERPipeline
    LOST = "LOST"

# Classe que representa o resultado e o motivo associado, produzidos pelo tracker
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class FaceTrackResult:
    state: FaceTrackState # Estado atual do rastreamento
    detection: FaceDetection | None # Detecção efetivamente associada ao jogador (é None quando a associação não é considerada confiável)
    predicted_bbox: tuple[int, int, int, int] | None # Bounding box estimada a partir do movimento anterior (serve para orientar a interface durante UNCERTAIN)
    reason: FaceTrackReason # Motivo pelo qual o resultado foi produzido

# Classe principal do rastreador de faces, responsável por associar detecções consecutivas por critérios geométricos e temporais
########################################################################################################################################################################
class FaceTracker:
    # Pesos iniciais da pontuação heurística de associação:
    DEFAULT_IOU_WEIGHT = 0.50 # Sobreposição entre as bounding boxes
    DEFAULT_DISTANCE_WEIGHT = 0.35 # Proximidade dos centros
    DEFAULT_SCALE_WEIGHT = 0.15 # Semelhança de dimensões
    # Utilizados para calcular a pontuação ponderada de associação entre a detecção prevista e cada candidato

    def __init__(
        self,
        max_uncertain_duration_ms: int = 1000, # Tempo máximo em UNCERTAIN (prazo para tentar recuperação)
        min_iou: float = 0.05, # Sobreposição mínima exigida entre bounding box candidata e referência associada
        max_center_distance_ratio: float = 1.5, # Distância máxima normalizada
        max_scale_change_ratio: float = 1.5, # Variação máxima de escala
        ambiguity_margin: float = 0.10, # Margem mínima entre os dois melhores candidatos
        iou_weight: float = DEFAULT_IOU_WEIGHT, # Peso definido da IoU
        distance_weight: float = DEFAULT_DISTANCE_WEIGHT, # Peso definido da distância
        scale_weight: float = DEFAULT_SCALE_WEIGHT, # Peso definido da escala
    ):
        # Validação da duração máxima de recuperação (não faria sentido valores negativos ou zero para uma janela de tempo)
        if (
            not isinstance(max_uncertain_duration_ms, Integral)
            or isinstance(max_uncertain_duration_ms, bool)
            or max_uncertain_duration_ms <= 0
        ):
            raise ValueError(
                "max_uncertain_duration_ms deve ser um inteiro positivo."
            )
        # Validação do IoU mínimo (o limite mínimo precisa respeitar o intervalo [0,1])
        self._validate_range(
            "min_iou",
            min_iou,
            minimum=0.0,
            maximum=1.0,
        )
        # Validação da distância máxima normalizada (a distância normalizada precisa ser positiva e finita)
        self._validate_positive(
            "max_center_distance_ratio",
            max_center_distance_ratio,
        )
        # Validação da escala (a razão de escala precisa ser igual ou superior a 1)
        if (
            not isinstance(max_scale_change_ratio, (int, float))
            or isinstance(max_scale_change_ratio, bool)
            or not math.isfinite(max_scale_change_ratio)
            or max_scale_change_ratio < 1.0
        ):
            raise ValueError(
                "max_scale_change_ratio deve ser um número finito >= 1.0."
            )
        # Validação da margem de ambiguidade (a margem precisa respeitar o intervalo [0,1])
        self._validate_range(
            "ambiguity_margin",
            ambiguity_margin,
            minimum=0.0,
            maximum=1.0,
        )
        # Validação dos pesos
        weights = (
            iou_weight,
            distance_weight,
            scale_weight,
        )
        for weight in weights:
            if (
                not isinstance(weight, (int, float))
                or isinstance(weight, bool)
                or not math.isfinite(weight)
                or weight < 0.0
            ):
                raise ValueError(
                    "Os pesos devem ser números finitos não negativos."
                )
        weight_sum = sum(weights)
        if weight_sum <= 0.0:
            raise ValueError(
                "A soma dos pesos deve ser maior que zero."
            )

        # Parâmetros configuráveis
        self.max_uncertain_duration_ms = int(max_uncertain_duration_ms)
        self.min_iou = float(min_iou)
        self.max_center_distance_ratio = float(max_center_distance_ratio)
        self.max_scale_change_ratio = float(max_scale_change_ratio)
        self.ambiguity_margin = float(ambiguity_margin)
        # Normaliza os pesos para que sua soma seja igual a 1 (permite trabalhar com diferentes escalas de pesos sem modificar a pontuação final de forma proporcional)
        self.iou_weight = iou_weight / weight_sum
        self.distance_weight = distance_weight / weight_sum
        self.scale_weight = scale_weight / weight_sum

        # Estado inicial
        self.reset()

    # Métodos auxiliares de validação de parâmetros
    ####################################################################################################################################################################
    @staticmethod
    def _validate_range(
        name: str,
        value: float,
        minimum: float,
        maximum: float,
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not minimum <= value <= maximum
        ):
            raise ValueError(
                f"{name} deve ser um número finito entre {minimum} e {maximum}."
            )
    
    @staticmethod
    def _validate_positive(name: str, value: float):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(
                f"{name} deve ser um número positivo e finito."
            )

    # Métodos auxiliares de validação de entradas
    ####################################################################################################################################################################
    @staticmethod
    def _validate_timestamp(timestamp_ms: int):
        if (
            not isinstance(timestamp_ms, Integral)
            or isinstance(timestamp_ms, bool)
        ):
            raise TypeError(
                "timestamp_ms deve ser um número inteiro."
            )

        timestamp_ms = int(timestamp_ms)

        if timestamp_ms < 0:
            raise ValueError(
                "timestamp_ms não pode ser negativo."
            )

        return timestamp_ms

    @staticmethod
    def _validate_detection(detection: FaceDetection):
        if not isinstance(detection, FaceDetection):
            raise TypeError(
                "A detecção deve ser uma instância de FaceDetection."
            )

        bbox = detection.bbox

        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            raise ValueError(
                "A bounding box deve conter quatro coordenadas."
            )

        for coordinate in bbox:
            if (
                not isinstance(coordinate, Integral)
                or isinstance(coordinate, bool)
            ):
                raise ValueError(
                    "As coordenadas da bounding box devem ser inteiros."
                )

        x_min, y_min, x_max, y_max = bbox

        if x_max <= x_min or y_max <= y_min:
            raise ValueError(
                "A bounding box possui dimensões inválidas."
            )

    @classmethod
    def _validate_detections(
        cls,
        detections: Sequence[FaceDetection],
    ) -> list[FaceDetection]:

        if not isinstance(detections, (list, tuple)):
            raise TypeError(
                "detections deve ser uma lista ou tupla de FaceDetection."
            )

        validated = list(detections)

        for detection in validated:
            cls._validate_detection(detection)

        return validated

    # Operações geométricas fundamentais do FaceTracker, para comparar a posição prevista do jogador com as faces encontradas pelo detector
    # Para tal, ele trabalha com bounding boxes, representadas por (x mínimo, y mínimo, x máximo, y máximo)
    ####################################################################################################################################################################
    @staticmethod
    # Calcula o centro geométrico da bounding box (fornece uma referência geométrica estável para estimar deslocamentos)
    def _bbox_center(bbox):
        x_min, y_min, x_max, y_max = bbox

        return (
            (x_min + x_max) / 2.0, # Centro horizontal
            (y_min + y_max) / 2.0, # Centro vertical
        )

    @staticmethod
    # Calcula largura e altura da bounding box (dimensões utilizadas nos cálculos de distância e escala)
    def _bbox_dimensions(bbox):
        x_min, y_min, x_max, y_max = bbox

        return (
            x_max - x_min,
            y_max - y_min,
        )

    @staticmethod
    # Método que calcula a Intersection over Union entre duas bounding boxes (métrica utilizada para medir a sobreposição entre duas bounding boxes)
    ####################################################################################################################################################################
    def _calculate_iou(bbox_a, bbox_b):
        ax1, ay1, ax2, ay2 = bbox_a # Bounding box A
        bx1, by1, bx2, by2 = bbox_b # Bounding box B

        intersection_x1 = max(ax1, bx1) # Calcula o limite esquerdo da interseção entre as duas bounding boxes A e B
        intersection_x2 = min(ax2, bx2) # Calcula o limite direito da interseção entre as duas bounding boxes A e B
        intersection_y1 = max(ay1, by1) # Calcula o limite superior da interseção entre as duas bounding boxes A e B
        intersection_y2 = min(ay2, by2) # Calcula o limite inferior da interseção entre as duas bounding boxes A e B

        # Calcula a largura e a altura da interseção entre as bounding boxes
        intersection_width = max(
            0,
            intersection_x2 - intersection_x1,
        )
        intersection_height = max(
            0,
            intersection_y2 - intersection_y1,
        )

        # Calcula as áreas individuais da interseção entre as bounding boxes
        intersection_area = (
            intersection_width * intersection_height
        )
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)

        # Calcula a área da união das duas bounding boxes
        union_area = area_a + area_b - intersection_area

        if union_area <= 0:
            return 0.0

        # Finalmente, retorna a IoU (O resultado varia entre 0 (nenhuma sobreposição), 1 (caixas geometricamente idênticas) ou valores intermediários)
        return intersection_area / union_area

    @staticmethod
    # Método que calcula a distância entre os centros de duas bounding boxes, normalizada pela dimensão característica da face prevista
    ####################################################################################################################################################################
    def _calculate_center_distance_ratio(
        predicted_bbox, # Bounding box prevista da face do jogador
        candidate_bbox, # Bounding box candidata encontrada pelo detector
    ):
        # Calcula os centros das bounding boxes previstas e candidatas
        predicted_center = FaceTracker._bbox_center(
            predicted_bbox
        )
        candidate_center = FaceTracker._bbox_center(
            candidate_bbox
        )

        # Calcula a diferença horizontal entre os centros das bounding boxes
        dx = candidate_center[0] - predicted_center[0]
        # Calcula a diferença vertical entre os centros das bounding boxes
        dy = candidate_center[1] - predicted_center[1]

        # Então, calcula a distância euclidiana entre os centros das bounding boxes
        distance = math.hypot(dx, dy) # Fórmula: d= sqrt[ (x_2 - x_1)^2 + (y_2 - y_1)^2 ]

        # Mas há uma questão: a distância em pixels depende do tamanho da face
        # (Uma movimentação de 30 pixels pode ser relativamente grande para uma face pequena e relativamente pequena para uma face grande)

        # Calcula o tamanho de referência da bounding box
        predicted_width, predicted_height = (
            FaceTracker._bbox_dimensions(predicted_bbox)
        )
        reference_size = math.sqrt(
            predicted_width * predicted_height
        )

        if reference_size <= 0.0:
            return math.inf

        # Finalmente, retorna a distância entre as bounding boxes, relativa ao tamanho da face
        return distance / reference_size

    @staticmethod
    # Método que calcula a maior variação proporcional entre largura e altura das duas bounding boxes (para verificar alterações na geometria da bounding box
    # (Por exemplo, quando uma pessoa se aproxima da câmera, sua face tende a ocupar uma área maior. Quando se afasta, tende a ocupar uma área menor)
    ####################################################################################################################################################################
    def _calculate_scale_change_ratio(
        reference_bbox,
        candidate_bbox,
    ):
        # Calcula a largura e altura da bounding box de referência
        reference_width, reference_height = (
            FaceTracker._bbox_dimensions(reference_bbox)
        )
        # Calcula a largura e altura da bounding box candidata
        candidate_width, candidate_height = (
            FaceTracker._bbox_dimensions(candidate_bbox)
        )

        if min(
            reference_width,
            reference_height,
            candidate_width,
            candidate_height,
        ) <= 0:
            return math.inf

        # Calcula a razão de escala entre as duas bounding boxes, considerando a largura (o resultado é sempre maior ou igual a 1)
        width_ratio = max(
            candidate_width / reference_width,
            reference_width / candidate_width,
        )
        # Calcula a razão de escala entre as duas bounding boxes, considerando a altura (o resultado é sempre maior ou igual a 1)
        height_ratio = max(
            candidate_height / reference_height,
            reference_height / candidate_height,
        )

        # Por fim, retorna a maior razão de escala entre largura e altura, representando a variação proporcional máxima entre as duas bounding boxes
        return max(width_ratio, height_ratio)

    # Método para predição de movimento: Estima a posição atual da face utilizando MRU (Movimento Retangular Uniforme),
    # com base na última detecção confiável e na velocidade (estimada a partir das duas últimas detecções confiáveis)
    # (A dimensão da bounding box permanece igual à última dimensão confiável)
    ####################################################################################################################################################################
    def _predict_bbox(self, timestamp_ms: int):
        if self.last_detection is None:
            return None

        # Bounding box da última detecção confiável 
        bbox = self.last_detection.bbox

        if self.velocity is None:
            return tuple(bbox)

        if self.last_valid_timestamp_ms is None:
            raise RuntimeError(
                "Timestamp da última detecção confiável não inicializado."
            )

        # Calcula o tempo decorrido desde a última detecção confiável
        elapsed_ms = (
            timestamp_ms - self.last_valid_timestamp_ms
        )
        # Calcula o centro da bounding box da última detecção confiável
        center_x, center_y = self._bbox_center(bbox)
        # Calcula a velocidade (estimada a partir das duas últimas detecções confiáveis)
        velocity_x, velocity_y = self.velocity
        # Calcula a posição prevista do centro da bounding box, considerando o deslocamento baseado na velocidade e no tempo decorrido
        predicted_center_x = (
            center_x + velocity_x * elapsed_ms
        )
        # Calcula a posição prevista do centro da bounding box, considerando o deslocamento baseado na velocidade e no tempo decorrido
        predicted_center_y = (
            center_y + velocity_y * elapsed_ms
        )

        # Mantém a largura e altura da bounding box iguais à última detecção confiável
        width, height = self._bbox_dimensions(bbox) # (o modelo atual prevê movimento translacional, mas não prevê alterações de escala durante a ausência da face)

        # Calcula a coordenada x mínima da bounding box prevista, centralizando-a em torno do centro previsto
        x_min = round(predicted_center_x - width / 2.0)
        # Calcula a coordenada x máxima da bounding box prevista, mantendo a largura igual à última detecção confiável
        x_max = x_min + width
        # Calcula a coordenada y mínima da bounding box prevista, centralizando-a em torno do centro previsto
        y_min = round(predicted_center_y - height / 2.0)
        # Calcula a coordenada y máxima da bounding box prevista, mantendo a altura igual à última detecção confiável
        y_max = y_min + height

        # Retorna a bounding box prevista como uma tupla de coordenadas (x mínimo, y mínimo, x máximo, y máximo)
        return (
            x_min,
            y_min,
            x_max,
            y_max,
        )

    # Método que atualiza a velocidade do centro da bounding box, com base nas duas últimas detecções consideradas confiáveis
    ####################################################################################################################################################################
    def _update_velocity(
        self,
        previous_detection: FaceDetection | None,
        previous_timestamp_ms: int | None,
        current_detection: FaceDetection,
        current_timestamp_ms: int,
    ):
        if (
            previous_detection is None
            or previous_timestamp_ms is None
        ):
            self.velocity = None
            return

        # Calcula o tempo decorrido entre as duas detecções, considerando seus timestamps
        elapsed_ms = (
            current_timestamp_ms - previous_timestamp_ms
        )

        if elapsed_ms <= 0:
            self.velocity = None
            return

        # Calcula o centro da bounding box da detecção anterior
        previous_center = self._bbox_center(
            previous_detection.bbox
        )
        # Calcula o centro da bounding box da detecção atual
        current_center = self._bbox_center(
            current_detection.bbox
        )

        # Calcula a velocidade horizontal do centro da bounding box, considerando o deslocamento entre os centros das duas detecções e o tempo decorrido
        velocity_x = (
            current_center[0] - previous_center[0]
        ) / elapsed_ms
        # Calcula a velocidade vertical do centro da bounding box, considerando o deslocamento entre os centros das duas detecções e o tempo decorrido
        velocity_y = (
            current_center[1] - previous_center[1]
        ) / elapsed_ms

        self.velocity = (
            velocity_x,
            velocity_y,
        )

    # Método que avalia a compatibilidade geométrica entre a posição prevista e uma detecção candidata individual
    ####################################################################################################################################################################
    def _evaluate_candidate(
        self,
        predicted_bbox,
        candidate: FaceDetection,
    ):
        candidate_bbox = candidate.bbox

        # Calcula a sobreposição entre a bounding box prevista e a bounding box candidata
        iou = self._calculate_iou(
            predicted_bbox,
            candidate_bbox,
        )

        # Calcula a distância entre os centros das bounding boxes prevista e candidata, normalizada pelo tamanho da face prevista
        distance_ratio = self._calculate_center_distance_ratio(
            predicted_bbox,
            candidate_bbox,
        )

        if self.last_detection is None:
            raise RuntimeError(
                "Não existe uma detecção confiável para avaliar candidatos."
            )

        # Calcula a maior variação proporcional entre largura e altura das duas bounding boxes (para verificar alterações na geometria da bounding box)
        scale_ratio = self._calculate_scale_change_ratio(
            self.last_detection.bbox,
            candidate_bbox,
        )

        # Primeiro, aplica filtros geométricos obrigatórios (Somente candidatos aprovados recebem uma pontuação. Se qualquer um deles falhar, o candidato é descartado)
        # (Essa estratégia visa evitar que uma métrica compense completamente uma incompatibilidade grave em outra)
        if iou < self.min_iou:
            return None
        if distance_ratio > self.max_center_distance_ratio:
            return None
        if scale_ratio > self.max_scale_change_ratio:
            return None

        # Normalização da distância: Quanto mais próximo o candidato estiver da posição prevista, melhor
        # (Distância zero: pontuação 1; Distância igual ao limite máximo: pontuação 0; Distâncias intermediárias: pontuações intermediárias)
        distance_score = max(
            0.0,
            1.0 - (
                distance_ratio /
                self.max_center_distance_ratio
            ),
        )

        # Normalização da escala: Quanto mais semelhante o candidato estiver à dimensão da face prevista, melhor
        # Razão 1: dimensões idênticas, pontuação 1; Razão igual ao limite: pontuação 0; Valores intermediários: pontuações intermediárias)
        if self.max_scale_change_ratio == 1.0:
            scale_score = 1.0 if scale_ratio == 1.0 else 0.0
        else:
            scale_score = max(
                0.0,
                1.0 - (
                    (scale_ratio - 1.0) /
                    (self.max_scale_change_ratio - 1.0)
                ),
            )

        # Pontuação de associação, ponderada pelos pesos de cada métrica
        score = (
            self.iou_weight * iou
            + self.distance_weight * distance_score
            + self.scale_weight * scale_score
        )

        return {
            "detection": candidate,
            "score": score,
            "iou": iou,
            "distance_ratio": distance_ratio,
            "scale_ratio": scale_ratio,
        }

    # Método que avalia todos os candidatos e retorna os aprovados, em ordem decrescente de pontuação
    ####################################################################################################################################################################
    def _rank_candidates(
        self,
        detections: list[FaceDetection],
        predicted_bbox,
    ):
        candidates = []

        # Percorre todas as detecções e avalia cada uma
        for detection in detections:
            evaluation = self._evaluate_candidate(
                predicted_bbox,
                detection,
            )
            # Se passar pelos filtros, é adicionada à lista
            if evaluation is not None:
                candidates.append(evaluation)
        
        # Depois, os candidatos são ordenados pela pontuação
        candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        # Retorna uma lista ordenada, do candidato mais compatível para o menos compatível
        return candidates

    # Método que atualiza do histórico (somente quando uma associação é considerada confiável)
    ####################################################################################################################################################################
    def _accept_detection(
        self,
        detection: FaceDetection,
        timestamp_ms: int,
    ):
        # Primeiramente, guarda a referência anterior
        previous_detection = self.last_detection
        previous_timestamp_ms = self.last_valid_timestamp_ms
        # Depois, recalcula a velocidade
        self._update_velocity(
            previous_detection,
            previous_timestamp_ms,
            detection,
            timestamp_ms,
        )
        # Em seguida, atualiza o histórico
        self.previous_detection = previous_detection
        self.previous_timestamp_ms = previous_timestamp_ms
        self.last_detection = detection
        self.last_valid_timestamp_ms = timestamp_ms
        # Finalmente, marca a associação como aceita (o tracker voltou ao estado normal)
        self.state = FaceTrackState.TRACKING
        self.uncertain_since_ms = None
        # (A referência confiável somente é atualizada quando existe uma associação aceita. Evitando que uma detecção incorreta contamine o histórico de movimento)

    # Método para transicionar para UNCERTAIN, sem substituir a última referência confiável por uma detecção ambígua ou suspeita
    ####################################################################################################################################################################
    def _enter_uncertain(
        self,
        timestamp_ms: int,
        reason: FaceTrackReason,
        predicted_bbox=None,
    ):
        # O timestamp de início da incerteza só é registrado quando o tracker entra nesse estado pela primeira vez
        if self.state != FaceTrackState.UNCERTAIN: # (Se já está em UNCERTAIN, o tempo não é reiniciado a cada frame. Evitando que o período de recuperação nunca acabe)
            self.uncertain_since_ms = timestamp_ms

        self.state = FaceTrackState.UNCERTAIN

        # Retorna o resultado do rastreamento, indicando que o tracker está em estado UNCERTAIN,
        # sem uma detecção confiável associada, mas fornecendo a bounding box prevista para orientar a interface
        return FaceTrackResult(
            state=self.state,
            detection=None,
            predicted_bbox=predicted_bbox,
            reason=reason,
        )

    # Método para inicializar o rastreamento com uma face previamente selecionada e confirmada pelo FERPipeline
    ####################################################################################################################################################################
    def initialize(
        self,
        detection: FaceDetection,
        timestamp_ms: int,
    ) -> FaceTrackResult:
        # Verificação que impede inicializar um tracker que já esteja em funcionamento
        if self.state != FaceTrackState.UNINITIALIZED:
            raise RuntimeError(
                "O FaceTracker precisa estar UNINITIALIZED para ser inicializado."
            )
        # Valida o timestamp
        timestamp_ms = self._validate_timestamp(
            timestamp_ms
        )
        # Valida a detecção
        self._validate_detection(detection)

        # Estabelece a primeira referência
        self.last_detection = detection
        self.previous_detection = None
        # Inicializa os timestamps
        self.last_timestamp_ms = timestamp_ms
        self.last_valid_timestamp_ms = timestamp_ms
        self.previous_timestamp_ms = None
        # Como ainda não existe uma detecção anterior, não há como calcular velocidade
        self.velocity = None
        self.uncertain_since_ms = None

        # Finalmente, coloca o tracker agora em estado normal de funcionamento, com uma detecção confiável associada
        self.state = FaceTrackState.TRACKING

        # Retorna o resultado do rastreamento, indicando que o tracker foi inicializado com sucesso, com a detecção fornecida como referência confiável
        return FaceTrackResult(
            state=self.state,
            detection=detection,
            predicted_bbox=None,
            reason=FaceTrackReason.INITIALIZED,
        )

    # Método para atulização do rastreamento: recebe as detecções do frame atual e tenta associar uma delas à face previamente selecionada
    # Ele é chamado continuamente, uma vez para cada conjunto de detecções recebido do detector
    ####################################################################################################################################################################
    def update(
        self,
        detections: Sequence[FaceDetection],
        timestamp_ms: int,
    ) -> FaceTrackResult:
        # Validação do timestamp
        timestamp_ms = self._validate_timestamp(
            timestamp_ms
        )

        # Verificação de UNINITIALIZED (Se o tracker ainda não foi inicializado, ele não tenta associar nenhuma face)
        if self.state == FaceTrackState.UNINITIALIZED:
            return FaceTrackResult(
                state=self.state,
                detection=None,
                predicted_bbox=None,
                reason=FaceTrackReason.NOT_INITIALIZED,
            )
        # (A configuração inicial continua sendo responsabilidade do FERPipeline)

        # Verificação de LOST (O estado LOST não permite recuperação automática)
        if self.state == FaceTrackState.LOST:
            if (
                self.last_timestamp_ms is not None
                and timestamp_ms <= self.last_timestamp_ms
            ):
                raise ValueError(
                    "timestamp_ms deve ser estritamente crescente."
                )

            self.last_timestamp_ms = timestamp_ms

            return FaceTrackResult(
                state=self.state,
                detection=None,
                predicted_bbox=None,
                reason=FaceTrackReason.LOST,
            )
        # (Isso impede que uma face que apareceu posteriormente seja aceita simplesmente por proximidade)

        # Valida a sequência temporal (garante que os timestamps sejam crescentes (cada atualização aconteça em um instante posterior ao anterior))
        if (
            self.last_timestamp_ms is not None
            and timestamp_ms <= self.last_timestamp_ms
        ):
            raise ValueError(
                "timestamp_ms deve ser estritamente crescente."
            )

        # Valida as detecções recebidas (Todas as detecções precisam ser válidas)
        detections = self._validate_detections(
            detections
        )

        # Registra o timestamp da última atualização processada, independentemente de ter havido uma associação confiável
        self.last_timestamp_ms = timestamp_ms

        # Verifica se a janela de recuperação expirou
        if self.state == FaceTrackState.UNCERTAIN:
            if self.uncertain_since_ms is None:
                raise RuntimeError(
                    "Estado UNCERTAIN sem timestamp de início."
                )
            # Verifica quando a incerteza começou e compara com o limite máximo do prazo
            elapsed_uncertain_ms = (
                timestamp_ms - self.uncertain_since_ms
            )
            # Se o limite foi atingido, transiciona para o estado LOST
            if (
                elapsed_uncertain_ms
                >= self.max_uncertain_duration_ms
            ):
                self.state = FaceTrackState.LOST

                return FaceTrackResult(
                    state=self.state,
                    detection=None,
                    predicted_bbox=None,
                    reason=FaceTrackReason.RECOVERY_TIMEOUT,
                )

        # Se o tracker ainda não entrou em LOST, prediz a posição esperada da face no frame atual, e avalia os casos
        predicted_bbox = self._predict_bbox(
            timestamp_ms
        )

        # Caso A: Nenhuma face foi detectada: O tracker entra em UNCERTAIN com motivo NO_DETECTIONS
        if not detections:
            return self._enter_uncertain(
                timestamp_ms=timestamp_ms,
                reason=FaceTrackReason.NO_DETECTIONS,
                predicted_bbox=predicted_bbox,
            )

        # Avalia todos os candidatos
        candidates = self._rank_candidates(
            detections,
            predicted_bbox,
        )

        # Caso B: Existem detecções, mas nenhuma detecção passou pelos filtros geométricos: O tracker entra em UNCERTAIN com motivo SUSPICIOUS_MOVEMENT
        if not candidates:
            return self._enter_uncertain(
                timestamp_ms=timestamp_ms,
                reason=FaceTrackReason.SUSPICIOUS_MOVEMENT,
                predicted_bbox=predicted_bbox,
            )

        # Caso C: Existem candidatos compatíveis: O tracker compara os dois candidatos com as melhores pontuações
        if len(candidates) >= 2:
            best_score = candidates[0]["score"]
            second_score = candidates[1]["score"]

            score_difference = (
                best_score - second_score
            )

            # Se os dois candidatos tiverem pontuações muito próximas (considerando a margem definida): Ambiguidade: não permite uma associação suficientemente segura
            if score_difference <= self.ambiguity_margin:
                return self._enter_uncertain(
                    timestamp_ms=timestamp_ms,
                    reason=FaceTrackReason.AMBIGUOUS_CANDIDATES,
                    predicted_bbox=predicted_bbox,
                )

        # O melhor candidato foi considerado compatível
        selected_detection = candidates[0]["detection"]

        # Verificação para distinguir uma associação normal de uma recuperação
        was_uncertain = (
            self.state == FaceTrackState.UNCERTAIN
        )

        # Então, aceita a detecção selecionada como a nova referência confiável, atualizando o histórico e a velocidade
        self._accept_detection(
            selected_detection,
            timestamp_ms,
        )

        # Retorna o resultado do rastreamento, indicando que o tracker está em estado normal de funcionamento, com a detecção selecionada como referência confiável
        return FaceTrackResult(
            state=self.state,
            detection=selected_detection,
            predicted_bbox=None,
            reason=( # TRACKING, se já estava acompanhando normalmente; RECOVERED, se estava em UNCERTAIN
                FaceTrackReason.RECOVERED
                if was_uncertain
                else FaceTrackReason.TRACKING
            ),
        )

    # Método que limpa o histórico do rastreador e retorna-o ao estado UNINITIALIZED
    # (Deve ser chamado pelo FERPipeline quando for necessária uma nova seleção explícita da face do jogador)
    ####################################################################################################################################################################
    def reset(self):
        # Primeiramente, retorna o tracker ao estado inicial, sem nenhuma referência confiável
        self.state = FaceTrackState.UNINITIALIZED
        # Depois remove as referências
        self.last_detection = None
        self.previous_detection = None
        # Limpa os timestamps
        self.last_timestamp_ms = None
        self.last_valid_timestamp_ms = None
        self.previous_timestamp_ms = None
        # E limpa a velocidade e o tempo de incerteza
        self.uncertain_since_ms = None
        self.velocity = None
