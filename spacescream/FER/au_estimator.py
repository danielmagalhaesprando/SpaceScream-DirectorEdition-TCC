########################################################################################################################################################################
# Estimação das Action Units (AUs), a partir dos blendshapes convertidos em observações estruturadas do MediaPipe
########################################################################################################################################################################

# Importa dataclass, utilizado para criar classes destinadas principalmente ao armazenamento estruturado de informações
from dataclasses import dataclass

# Importa a biblioteca math padrão do Python, utilizada para operações e funções numéricas
import math
# Importa as classes abstratas Integral (representa números inteiros) e Real (representa números reais), para verificar de tipos numéricos
from numbers import Integral, Real

# Importa a classe Blendshape definida no face_detector.py, que representa os blendshapes detectados pelo MediaPipe
from .face_detector import Blendshape
# Conceitualmente, um blendshape possui duas informações fundamentais:
# - name: identifica qual característica facial está sendo representada;
# - score: representa a pontuação de ativação estimada pelo MediaPipe

# Estrutura que representa uma observação individual de uma Action Unit derivada de um blendshape
########################################################################################################################################################################
@dataclass(frozen=True, slots=True) # (frozen=True torna a instância imutável depois de criada; slots=True faz a classe utilizar slots para armazenar seus atributos)
class AUObservation:
    action_code: int # Identifica a Action Unit associada à observação (código utilizado na nomenclatura FACS (ex.: Nose Wrinkler, Blink, Upper Lip Raiser, etc))
    side: str # Representa a lateralidade da face na observação (ex.: "left" = lado esquerdo; "right" = lado direito; "not_lateralized" = observação sem lateralização)
    source_blendshape: str # Armazena o nome do blendshape que originou a observação (diferentes blendshapes podem ser associados ao mesmo código de AU)
    activation_score: float # Pontuação original do MediaPipe (entre 0.0 e 1.0)

# Classe que representa o resultado da estimativa de Action Units para uma face em um determinado frame
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class AUResult:
    observations: tuple[AUObservation, ...] # Armazena todas as observações de AUs produzidas naquele frame
    frame_id: int # Identifica o frame ao qual as observações pertencem
    timestamp: float # Representa o instante associado ao processamento daquele frame (estabelecendo uma referência temporal para as observações)

# Classe principal do estimador de Action Units, responsável por converter os blendshapes do MediaPipe em observações de Action Units
########################################################################################################################################################################
class AUEstimator:
    # Dicionário que estabelece a correspondência entre os nomes dos blendshapes e as observações de AUs que o sistema pretende produzir
    BLENDSHAPE_TO_AU = {
        # Região das sobrancelhas:
        "browInnerUp": (1, "not_lateralized"), # elevação da região interna das sobrancelhas
        
        "browOuterUpLeft": (2, "left"), # elevação da região externa da sobrancelha esquerda
        "browOuterUpRight": (2, "right"), # elevação da região externa da sobrancelha direita

        "browDownLeft": (4, "left"), # abaixamento da sobrancelha esquerda
        "browDownRight": (4, "right"), # abaixamento da sobrancelha direita

        # Região dos olhos e bochechas:
        "eyeBlinkLeft": (45, "left"), # piscar do olho esquerdo
        "eyeBlinkRight": (45, "right"), # piscar do olho direito

        "eyeSquintLeft": (7, "left"), # contração palpebral (cemicerrar) do olho esquerdo
        "eyeSquintRight": (7, "right"), # contração palpebral (cemicerrar) do olho direito

        "eyeWideLeft": (5, "left"), # abertura do olho esquerdo (movimento de elevação da pálpebra superior)
        "eyeWideRight": (5, "right"), # abertura do olho direito (movimento de elevação da pálpebra superior)
        
        "cheekSquintLeft": (6, "left"), # elevação da bochecha esquerda, acompanhada de contração palpebral (cemicerrar) do olho esquerdo
        "cheekSquintRight": (6, "right"), # elevação da bochecha direita, acompanhada de contração palpebral (cemicerrar) do olho direito

        # Região do nariz:
        "noseSneerLeft": (9, "left"), # contração do músculo levantador do lábio superior e da asa do nariz esquerda
        "noseSneerRight": (9, "right"), # contração do músculo levantador do lábio superior e da asa do nariz direita

        # Região da boca:
        "mouthFunnel": (22, "not_lateralized"), # movimento de protrusão dos lábios para frente, acompanhado de arredondamento dos lábios (como ao assobiar ou beijar)
        "mouthPucker": (18, "not_lateralized"), # arredondamento dos lábios (movimento de protrusão dos lábios para frente, como ao assobiar ou beijar)

        "mouthSmileLeft": (12, "left"), # elevação do canto esquerdo da boca (sorriso de canto esquerdo)
        "mouthSmileRight": (12, "right"), # elevação do canto direito da boca (sorriso de canto direito)

        "mouthFrownLeft": (15, "left"), # abaixamento do canto esquerdo da boca (carranca)
        "mouthFrownRight": (15, "right"), # abaixamento do canto direito da boca (carranca)

        "mouthDimpleLeft": (14, "left"), # elevação do canto esquerdo da boca (sorriso de canto) acompanhada de depressão (covinha) na região da bochecha esquerda
        "mouthDimpleRight": (14, "right"), # elevação do canto direito da boca (sorriso de canto) acompanhada de depressão (covinha) na região da bochecha direita

        "mouthStretchLeft": (20, "left"), # alongamento do canto esquerdo da boca (movimento de abertura da boca acompanhado de alongamento dos lábios)
        "mouthStretchRight": (20, "right"), # alongamento do canto direito da boca (movimento de abertura da boca acompanhado de alongamento dos lábios)

        "mouthRollLower": (28, "not_lateralized"), # rolamento do lábio inferior (movimento de rotação do lábio inferior para dentro da boca)
        "mouthRollUpper": (10, "not_lateralized"), # rolamento do lábio superior (movimento de rotação do lábio superior para dentro da boca)

        "mouthPressLeft": (24, "left"), # pressão do lado esquerdo da boca (movimento de fechamento dos lábios acompanhado de tensão nos músculos ao redor da boca)
        "mouthPressRight": (24, "right"), # pressão do lado direito da boca (movimento de fechamento dos lábios acompanhado de tensão nos músculos ao redor da boca)

        "mouthLowerDownLeft": (16, "left"), # abaixamento do lado esquerdo da boca (movimento de abertura da boca acompanhado de abaixamento dos lábios)
        "mouthLowerDownRight": (16, "right"), # abaixamento do lado direito da boca (movimento de abertura da boca acompanhado de abaixamento dos lábios)

        "mouthUpperUpLeft": (10, "left"), # elevação do lábio superior esquerdo
        "mouthUpperUpRight": (10, "right"), # elevação do lábio superior direito

        # Região da mandíbula:
        "jawForward": (29, "not_lateralized"), # movimento da mandíbula para frente (protrusão da mandíbula)

        "jawLeft": (30, "left"), # movimento lateral da mandíbula para a esquerda
        "jawRight": (30, "right"), # movimento lateral da mandíbula para a direita
    }

    # Conjunto que declara os valores de lateralidade considerados válidos pelo projeto
    VALID_SIDES = {
        "left",
        "right",
        "not_lateralized",
    }

    # Conjunto que declara os códigos de Action Units considerados válidos pelo projeto (baseado na nomenclatura FACS)
    VALID_ACTION_CODES = {
        1, 2, 4, 5, 6, 7, 9, 10,
        12, 14, 15, 16, 18, 20,
        22, 24, 28, 29, 30, 45,
    }

    def __init__(self):
        self._validate_mapping()

    # Método responsável pela validação da tabela de mapeamento
    ####################################################################################################################################################################
    @classmethod
    def _validate_mapping(cls) -> None:
        for blendshape_name, mapping in cls.BLENDSHAPE_TO_AU.items():
            # Valida o nome do blendshape
            if (
                not isinstance(blendshape_name, str)
                or not blendshape_name.strip()
            ):
                raise ValueError(
                    "Nome inválido na tabela BLENDSHAPE_TO_AU"
                )
            # Valida a estrutura da correspondência
            if (
                not isinstance(mapping, tuple)
                or len(mapping) != 2
            ):
                raise ValueError(
                    f"Mapeamento inválido para {blendshape_name}"
                )

            # Desempacota a tupla, obtendo o código da AU e a lateralidade associada
            action_code, side = mapping

            # Valida o código da ação facial
            if (
                isinstance(action_code, bool)
                or not isinstance(action_code, Integral)
                or action_code not in cls.VALID_ACTION_CODES
            ):
                raise ValueError(
                    f"Código de ação inválido para {blendshape_name}: {action_code}"
                )
            # Valida a lateralidade.
            if (
                not isinstance(side, str)
                or side not in cls.VALID_SIDES
            ):
                raise ValueError(
                    f"Lateralidade inválida para {blendshape_name}: "
                    f"{side}"
                )

    # Método responsável pela validação dos metadados dos frames
    ####################################################################################################################################################################
    @staticmethod
    def _validate_metadata(
        frame_id: int, # Identificador do frame
        timestamp: float, # Referência temporal do frame
    ) -> None:
        # Validação do frame_id (rejeita valores booleanos, não-inteiros e negativos)
        if (
            isinstance(frame_id, bool)
            or not isinstance(frame_id, Integral)
            or frame_id < 0
        ):
            raise ValueError(
                "frame_id deve ser um inteiro não negativo"
            )
        # Validação do timestamp (rejeita valores booleanos, não reais, NaN e infinitos, e negativos)
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, Real)
            or not math.isfinite(timestamp)
            or timestamp < 0.0
        ):
            raise ValueError(
                "timestamp deve ser um número finito não negativo"
            )

    # Método responsável pela validação da coleção de blendshapes de entrada
    ####################################################################################################################################################################
    @staticmethod
    def _validate_blendshapes(
        blendshapes: tuple[Blendshape, ...],
    ) -> None:
        # Validação do tipo da coleção
        if not isinstance(blendshapes, tuple):
            raise TypeError(
                "blendshapes deve ser uma tupla de objetos Blendshape"
            )

        # Cria o conjunto vazio que será utilizado para detectar nomes duplicados
        received_names = set()

        # Analisa cada elemento da coleção individualmente:
        for blendshape in blendshapes:
            # Verifica o tipo de cada elemento (todos os elementos precisam ser instâncias da classe Blendshape)
            if not isinstance(blendshape, Blendshape):
                raise TypeError(
                    "Todos os elementos devem ser objetos Blendshape"
                )
            # Valida o nome do blendshape
            if (
                not isinstance(blendshape.name, str)
                or not blendshape.name.strip()
                or blendshape.name != blendshape.name.strip()
            ):
                raise ValueError(
                    "Blendshape recebido com nome inválido"
                )
            # Detecta duplicatas, rejeitando a entrada
            if blendshape.name in received_names:
                raise ValueError(
                    f"Blendshape duplicado recebido: {blendshape.name}"
                )

            # Depois de confirmar que o nome recebido é válido e não está duplicado, ele é adicionado ao conjunto
            received_names.add(blendshape.name)

            # Valida a pontuação do blendshape
            if (
                isinstance(blendshape.score, bool)
                or not isinstance(blendshape.score, Real)
                or not math.isfinite(blendshape.score)
                or not 0.0 <= blendshape.score <= 1.0
            ):
                raise ValueError(
                    f"Score inválido para o blendshape {blendshape.name}: {blendshape.score}"
                )


    # Método principal, que estima os Action Units, convertendo-o a partir dos blendshapes recebidos do MediaPipe
    ####################################################################################################################################################################
    def estimate(
        self,
        blendshapes: tuple[Blendshape, ...], # Blendshapes produzidos pelo MediaPipe
        frame_id: int, # Identificador do frame
        timestamp: float, # Referência temporal do frame
    ) -> AUResult:
        # Verifica se os metadados dos frames recebidos são válidos
        self._validate_metadata(frame_id, timestamp)
        # Verifica a coleção recebida de blendshapes é válida
        self._validate_blendshapes(blendshapes)

        # Cria a lista vazia, que receberá as observações produzidas a partir dos blendshapes reconhecidos
        observations = []

        # Então, percorre todos os blendshapes recebidos
        for blendshape in blendshapes:
            # Consulta o dicionário, procurando o nome do blendshape, e retorna a correspondência definida no mapeamento
            mapping = self.BLENDSHAPE_TO_AU.get(blendshape.name)
            # (Se o nome não estiver presente no dicionário, retorna None)

            # Ignora os blendshapes nulos (válidos, mas sem mapeamento implementado)
            if mapping is None:
                continue

            # Desempacota a tupla retornada pelo dicionário, obtendo o código da AU e a lateralidade associada
            action_code, side = mapping

            # Constrói a observação de AU propriamente dita, a partir do blendshape, e adiciona à lista de observações produzidas
            observations.append(
                AUObservation(
                    action_code=action_code, # Código da Action Unit associada à observação do mapeamento
                    side=side, # Lateralidade da face associada à observação do mapeamento
                    source_blendshape=blendshape.name, # Nome do blendshape recebido que originou a observação
                    activation_score=float(blendshape.score), # Pontuação de ativação estimada pelo MediaPipe do blendshape recebido
                )
            )

        # Por fim, retorna a estrutura contendo as observações produzidas e seus metadados
        return AUResult(
            observations=tuple(observations),
            frame_id=int(frame_id),
            timestamp=float(timestamp),
        )
