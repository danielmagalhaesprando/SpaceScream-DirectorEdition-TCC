########################################################################################################################################################################
# Pré-processamento das faces detectadas nos frames: recorte quadrado da face, preenchimento de regiões externas e conversão da imagem em tensor PyTorch
########################################################################################################################################################################

# Import que permite criar classes destinadas principalmente ao armazenamento organizado de dados
from dataclasses import dataclass
# Importa a biblioteca math, para utilizar funções matemáticas no cálculo do recorte facial
import math
# Importa as classes Integral, que permite representar números inteiros, e Real, que permite representar números reais
from numbers import Integral, Real

# Importa a biblioteca de visão computacional OpenCV, utilizada para o recorte da face e para converter a imagem do padrão BGR para RGB
import cv2
# Importa a biblioteca NumPy, que fornece estruturas eficientes para trabalhar com arrays multidimensionais
import numpy as np # (Uma imagem capturada pela câmera é representada por um array NumPy (altura, largura, canais))
# Importa a biblioteca PyTorch, o framework utilizado para trabalhar com os modelos de aprendizado profundo do projeto
import torch
# Importa a biblioteca de processamento de imagens Pillow, utilizada para converter o array NumPy em uma imagem PIL
from PIL import Image

# Importa a estrutura utilizada para representar uma detecção facial no frame, produzida pelo detector
from ..face_detector import FaceDetection

# Importa as configurações centrais do módulo FER, definidas em fer_config.py
from ..configs.fer_config import (
    MODEL_NAME, # arquitetura selecionada para realizar a inferência emocional
    IMAGE_SIZE, # resolução de entrada da imagem esperada pelo modelo
)

# Importa a função responsável por construir a transformação utilizada durante a avaliação e inferência
# Fundamental para realizar: redimensionamento da imagem, conversão para tensor, normalização dos valores dos pixels
from .transforms import build_eval_transform

# Classe que representa a estrutura de uma face resultante após o pré-processamento
########################################################################################################################################################################
@dataclass(frozen=True, slots=True) # (frozen=True impede reassociação dos atributos após sua criação; slots=True restringe a adição de atributos dinamicamente)
class PreprocessedFace:
    # Tensor normalizado (representação numérica da imagem facial) que será recebido pela CNN
    tensor: torch.Tensor # (Formato: [C,H,W] = [número_de_canais, altura, largura])

    # Bounding box original da face detectada no frame pelo detector
    source_bbox: tuple[int, int, int, int] # (Formato: (x_min, y_min, x_max, y_max))

    # Região quadrada calculada para o recorte, que será extraída para a CNN
    crop_bbox: tuple[int, int, int, int] # (Pode conter coordenadas negativas ou superiores às dimensões do frame)

    # Dimensões do frame original
    source_size: tuple[int, int] # (Formato: (largura, altura))

    # Dimensões da imagem entregue à CNN
    input_size: tuple[int, int] # (Formato: (largura, altura))

# Classe responsável efetivamente pelo pré-processamento facial
########################################################################################################################################################################
class FacePreprocessor:
    def __init__(
        self,
        model_name: str = MODEL_NAME, # Identifica a arquitetura de CNN que será utilizada
        image_size: int = IMAGE_SIZE, # Define a resolução de entrada que a CNN utiliza
        margin_ratio: float = 0.20, # Define a margem do recorte como proporção da maior dimensão da face detectada
    ):
        # Valida o nome da arquitetura
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                "model_name deve ser uma string não vazia."
            )

        # Normaliza o nome da arquitetura utilizada
        self.model_name = model_name.strip().lower()

        # Valida a resolução de entrada da CNN
        if (
            not isinstance(image_size, Integral)
            or isinstance(image_size, bool)
            or image_size < 1
        ):
            raise ValueError(
                "image_size deve ser um número inteiro maior que zero."
            )

        # Armazena a resolução como um inteiro Python
        self.image_size = int(image_size)

        # Valida a margem proporcional do recorte
        if (
            not isinstance(margin_ratio, Real)
            or isinstance(margin_ratio, bool)
            or not math.isfinite(margin_ratio)
            or margin_ratio < 0.0
        ):
            raise ValueError(
                "margin_ratio deve ser um número finito maior ou igual a zero."
            )

        # Armazena a margem como número de ponto flutuante
        self.margin_ratio = float(margin_ratio)

        # Então, constrói a transformação de avaliação correspondente à arquitetura selecionada e à resolução de entrada configurada
        self.transform = build_eval_transform(
            model_name=self.model_name,
            image_size=self.image_size,
        )

    # Método auxiliar que realiza a validação do frame recebido
    ####################################################################################################################################################################
    @staticmethod
    def _validate_frame(frame: np.ndarray):
        # Verifica se a entrada é um tipo array NumPy (importante pois os métodos seguintes trabalham diretamente com a estrutura de arrays do NumPy e do OpenCV)
        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "frame deve ser um array NumPy."
            )
        # Verifica se o frame possui dimensões e canais de cor válidos
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "frame deve possuir três dimensões e três canais BGR."
            )
        # Verificação que impede o processamento de frames vazios (sem altura e/ou largura)
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            raise ValueError(
                "O frame está vazio."
            )
        # Verifica o tipo dos pixels como unsignedint8 (formato convencional de imagens recebidas pelo OpenCV)
        if frame.dtype != np.uint8:
            raise ValueError(
                "frame deve possuir pixels do tipo uint8."
            )

    # Método auxiliar que realiza a validação da detecção facial
    ####################################################################################################################################################################
    @staticmethod
    def _validate_detection(
        detection: FaceDetection, # detecção facial
        frame_width: int, # largura do frame
        frame_height: int, # altura do frame
    ) -> tuple[int, int, int, int]:
        # Verifica se a entrada representa uma detecção facial válida (o pré-processador espera receber um objeto da classe FaceDetection)
        if not isinstance(detection, FaceDetection):
            raise TypeError(
                "detection deve ser uma instância de FaceDetection."
            )
        
        # Extração da bounding box armazenada no objeto de detecção
        bbox = detection.bbox
        
        # Verifica a estrutura da bounding box (Uma bounding box precisa conter exatamente 4 coordenadas (x_min, y_min, x_max e y_max))
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            raise ValueError(
                "A bounding box deve conter 4 coordenadas."
            )

        # Verifica se todas as 4 coordenadas são inteiras (evita inconsistências ao utilizar as coordenadas para indexar os pixels do NumPy)
        for coordinate in bbox:
            if (
                not isinstance(coordinate, Integral)
                or isinstance(coordinate, bool)
            ):
                raise ValueError(
                    "As coordenadas da bounding box devem ser inteiros."
                )

        # Aplica a função int() a cada elemento da bounding box, e distribui o resultado nas 4 variáveis
        x_min, y_min, x_max, y_max = map(int, bbox)

        # Verifica se a bounding box possui dimensões geometricamente válidas (área positiva)
        if x_max <= x_min or y_max <= y_min:
            raise ValueError(
                "A bounding box possui dimensões inválidas."
            )

        # Verifica se a bounding box possui alguma interseção com o frame
        if (
            x_max <= 0
            or y_max <= 0
            or x_min >= frame_width
            or y_min >= frame_height
        ):
            raise ValueError(
                "A bounding box está completamente fora do frame."
            )
        # (o recorte pode ultrapassar os limites da imagem, desde que a bounding box original possua uma interseção válida)

        # Finalmente, retorna a bounding box validada
        return (
            x_min,
            y_min,
            x_max,
            y_max,
        )

    # Método que realiza o cálculo do recorte quadrado ao redor da face detectada, incluindo uma margem proporcional
    ####################################################################################################################################################################
    def _calculate_crop_bbox(
        self,
        source_bbox: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        # Separa as coordenadas limitantes que definem a bounding box
        x_min, y_min, x_max, y_max = source_bbox

        # Calcula as dimensões originais da bounding box
        face_width = x_max - x_min
        face_height = y_max - y_min

        # Utiliza a maior dimensão como referência para formar um quadrado
        face_side = max(
            face_width,
            face_height,
        )

        # Amplia o recorte para incluir a margem configurada em cada lado 
        crop_side = math.ceil(
            face_side * (1.0 + 2.0 * self.margin_ratio)
        ) # (2*margem_proporcional considera os dois lados, em cada uma das extremidades (20% pra esquerda, 20% pra direita, 20% pra baixo, 20% pra cima))

        # Calcula o centro geométrico da bounding box (será utilizado para posicionar o recorte quadrado)
        center_x = (x_min + x_max) / 2.0
        center_y = (y_min + y_max) / 2.0

        # Calcula o canto superior esquerdo do recorte
        crop_x_min = math.floor(
            center_x - crop_side / 2.0
        )
        crop_y_min = math.floor(
            center_y - crop_side / 2.0
        )
        # Calcula o canto inferior direito do recorte (mantendo exatamente a mesma largura e altura)
        crop_x_max = crop_x_min + crop_side
        crop_y_max = crop_y_min + crop_side

        return (
            crop_x_min,
            crop_y_min,
            crop_x_max,
            crop_y_max,
        )

    # Método para extração efetivamente do recorte e preenchimento das regiões externas ao frame
    ####################################################################################################################################################################
    @staticmethod
    def _extract_crop(
        frame: np.ndarray, # Frame original
        crop_bbox: tuple[int, int, int, int], # Bounding box do recorte calculado
    ) -> np.ndarray:
        # Separação das coordenadas que definem o recorte
        x_min, y_min, x_max, y_max = crop_bbox
        # Recuperação das dimensões do frame ([:2] significa as duas primeiras dimensões: altura e largura)
        frame_height, frame_width = frame.shape[:2]

        # Calcula a interseção entre o recorte desejado e o frame original
        valid_x_min = max(0, x_min)
        valid_x_max = min(frame_width, x_max)
        valid_y_min = max(0, y_min)
        valid_y_max = min(frame_height, y_max)

        # Extrai somente a região existente dentro do frame, utilizando o mecanismo de fatiamento do NumPy (frame[linhas, colunas])
        crop = frame[
            valid_y_min:valid_y_max,
            valid_x_min:valid_x_max,
        ]

        # Calcula a quantidade de pixels que precisa ser preenchida em cada uma das quatro bordas
        pad_left = max(0, -x_min)
        pad_right = max(0, x_max - frame_width)
        pad_top = max(0, -y_min)
        pad_bottom = max(0, y_max - frame_height)

        # Replica os pixels das bordas para completar o recorte quadrado
        if any(( # Se pelo menos um dos valores é diferente de zero (possui pixels que precisam ser preenchidos)
            pad_left,
            pad_top,
            pad_right,
            pad_bottom,
        )):
            # Aiciona pixels nas bordas da imagem, replicando os pixels existentes nas extremidades
            crop = cv2.copyMakeBorder(
                crop,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REPLICATE,
            )

        # Verifica se o recorte produzido possui as dimensões esperadas
        expected_height = y_max - y_min
        expected_width = x_max - x_min
        if crop.shape[:2] != (
            expected_height,
            expected_width,
        ):
            raise RuntimeError(
                "Não foi possível produzir o recorte facial esperado."
            )

        # Por fim, retorna a imagem recortada (e preenchida, se necessário)
        return crop

    # Método principal de pré-processamento completo da face
    ####################################################################################################################################################################
    def preprocess(
        self,
        frame: np.ndarray, # Frame original
        detection: FaceDetection, # Face detectada no frame
    ) -> PreprocessedFace:
        # Valida o frame recebido
        self._validate_frame(frame)

        # Recupera as dimensões limitantes do frame ([:2] significa as duas primeiras dimensões: altura e largura)
        frame_height, frame_width = frame.shape[:2]

        # Valida e recupera a bounding box original
        source_bbox = self._validate_detection(
            detection,
            frame_width,
            frame_height,
        )

        # A partir da bounding box original, calcula a região quadrada ampliada com a margem configurada
        crop_bbox = self._calculate_crop_bbox(source_bbox)

        # Extrai os pixels correspondentes ao recorte da região facial, preenchendo eventuais áreas externas com a replicação das bordas
        face_crop = self._extract_crop(
            frame,
            crop_bbox,
        )

        # Converte a imagem de BGR (formato com o qual o OpenCV trabalha) para RGB (formato com o qual o Pytorch trabalha)
        rgb_face = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2RGB,
        )

        # Converte o array NumPy para uma imagem PIL, formato esperado pela transformação build_eval_transform()
        pil_face = Image.fromarray(rgb_face)

        # Aplica redimensionamento para a resolução esperada, conversão para tensor PyTorch e normalização dos valores dos canais
        face_tensor = self.transform(pil_face)

        # Verifica se a transformação produziu um tensor PyTorch
        if not isinstance(face_tensor, torch.Tensor):
            raise RuntimeError(
                "A transformação não retornou um tensor PyTorch."
            )

        # Verifica o formato esperado: [C, H, W]
        expected_shape = (
            3,
            self.image_size,
            self.image_size,
        )
        if tuple(face_tensor.shape) != expected_shape:
            raise RuntimeError(
                f"Formato inesperado do tensor: {tuple(face_tensor.shape)}. "
                f"Esperado: {expected_shape}."
            )

        # Finalmente, constrói a estrutura organizada do resultado e os metadados necessários para identificar sua origem
        return PreprocessedFace(
            tensor=face_tensor,
            source_bbox=source_bbox,
            crop_bbox=crop_bbox,
            source_size=(
                frame_width,
                frame_height,
            ),
            input_size=(
                self.image_size,
                self.image_size,
            ),
        )
