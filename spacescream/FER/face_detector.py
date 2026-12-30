########################################################################################################################################################################
# Detecção de faces e landmarks (pontos faciais) em frames de vídeo utilizando as bibliotecas OpenCV e MediaPipe
########################################################################################################################################################################

# Importa dataclass, utilizado para criar classes de dados imutáveis e com slots
from dataclasses import dataclass
# Importa Path, utilizado para manipulação de caminhos de arquivos
from pathlib import Path
# Import utilizado para funções matemáticas, como floor() e ceil()
import math

# Importa OpenCV, utilizado para processamento de imagens e vídeo
import cv2
# Importa NumPy, utilizado para manipulação de arrays e operações matemáticas
import numpy as np

# Classe que representa cada coeficiente de blendshape do MediaPipe
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class Blendshape:
    # Nome do coeficiente de blendshape, conforme definido pelo MediaPipe
    name: str
    # Pontuação de confiança do coeficiente de blendshape, variando entre 0.0 e 1.0
    score: float

# Classe que representa uma detecção individual de uma face em um frame
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
# (frozen=True trata uma detecção como um resultado imutável. slots=True utiliza slots definidos para os atributos, evitando dicionário __dict__ por instância)
class FaceDetection:
    # Bounding Box (Caixa delimitadora): região retangular que delimita a face no frame (em pixels: (x_min, y_min, x_max, y_max))
    bbox: tuple[int, int, int, int]
    
    # Tupla de landmarks normalizados: (x, y, z)
    landmarks: tuple[tuple[float, float, float], ...]
    # (x e y variam aproximadamente entre 0 e 1 em relação às dimensões do frame. z representa a profundidade relativa)

    # Tupla de coeficientes de blendshape do MediaPipe, cada um com nome e score (Pode estar vazia se a detecção não tiver blendshapes disponíveis)
    blendshapes: tuple[Blendshape, ...] = ()

# Classe responsável por detectar as faces e extrair landmarks faciais em vídeo
########################################################################################################################################################################
class FaceDetector:
    def __init__(
        self,
        model_path: str | Path, # caminho para o arquivo do modelo .task do MediaPipe Face Landmarker (responsável pela detecção e pelos landmarks)
        max_faces: int = 5, # Define o número máximo de faces que o MediaPipe tentará detectar
        min_detection_confidence: float = 0.5, # Confiança mínima para considerar bem-sucedida a detecção inicial da face
        min_face_presence_confidence: float = 0.5, # Confiança mínima para considerar que a face está presente durante a estimativa dos landmarks
        min_tracking_confidence: float = 0.5, # Confiança mínima para o acompanhamento temporal interno do MediaPipe
    ):
        self.model_path = Path(model_path)

        # Validação do modelo
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Modelo MediaPipe não encontrado: {self.model_path}"
            )
        if max_faces < 1:
            raise ValueError("max_faces deve ser maior ou igual a 1.")
        for name, value in [
            ("min_detection_confidence", min_detection_confidence),
            ("min_face_presence_confidence", min_face_presence_confidence),
            ("min_tracking_confidence", min_tracking_confidence),
        ]:
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} deve estar entre 0.0 e 1.0."
                )

        # Importação do MediaPipe Tasks
        try:
            from mediapipe import Image, ImageFormat
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as error:
            raise ImportError(
                "MediaPipe Tasks não está disponível. Instale uma versão compatível do pacote mediapipe."
            ) from error

        self.Image = Image
        self.ImageFormat = ImageFormat

        # Inicialização do Face Landmarker com o caminho do arquivo do modelo .task
        base_options = python.BaseOptions(
            model_asset_path=str(self.model_path)
        )
        # Configura como o modelo será executado
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            
            # Processamento de sequência de frames de vídeo
            running_mode=vision.RunningMode.VIDEO, # (No modo VIDEO, o método utilizado é detect_for_video(), que permite o acompanhamento temporal interno do MediaPipe)
            # (o acompanhamento temporal e a associação da face do jogador serão responsabilidades do face_tracker.py)

            # Determina o limite de faces que podem ser detectadas em cada frame
            num_faces=max_faces,
            # (o acompanhamento temporal e a associação da face do jogador serão responsabilidades do face_tracker.py)
            
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,

            # Habilita a saída dos 52 coeficientes de blendshapes do MediaPipe
            output_face_blendshapes=True,
            # Mantém desativada a saída das matrizes de transformação facial 4×4
            output_facial_transformation_matrixes=False,
        )

        self.detector = vision.FaceLandmarker.create_from_options(
            options
        )

        self.last_timestamp_ms = -1

        self.closed = False

    # Método para extração dos Landmarks de cada face detectada
    ####################################################################################################################################################################
    @staticmethod
    def _extract_landmarks(face_landmarks):
        landmarks = []

        # O MediaPipe retorna uma coleção de pontos faciais:
        #    - x: posição horizontal normalizada.
        #    - y: posição vertical normalizada.
        #    - z: profundidade relativa.
        # Cada ponto é transformado em uma tupla de números float
        for landmark in face_landmarks:
            landmarks.append((
                float(landmark.x),
                float(landmark.y),
                float(landmark.z),
            ))

        return tuple(landmarks)

    # Método para extração dos Blendshapes (coeficientes de expressão facial) do MediaPipe, para cada face detectada
    ####################################################################################################################################################################
    @staticmethod
    def _extract_blendshapes(face_blendshapes):
        blendshapes = []
 
        for category in face_blendshapes:
            # Obtém o identificador do blendshape
            name = category.category_name
            # Obtém o coeficiente do blendshape
            score = float(category.score)

            # Verifica se o nome e o score do blendshape são válidos
            if not name:
                raise ValueError(
                    "Blendshape recebido sem identificação."
                )
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Score inválido para o blendshape {name}."
                )
            
            # Por fim, organiza os resultados em uma tupla de objetos Blendshape
            blendshapes.append( 
                Blendshape(
                    name=name,
                    score=score,
                )
            )

        return tuple(blendshapes)

    # Método para converter os landmarks normalizados em uma Bounding Box em pixels
    ####################################################################################################################################################################
    @staticmethod
    def _calculate_bbox(
        landmarks,
        frame_width,
        frame_height,
    ) -> tuple[int, int, int, int] | None:
        # Verifica se existem landmarks
        if any(
            not math.isfinite(coordinate)
            for landmark in landmarks
            for coordinate in landmark
        ):
            return None

        # Separa as coordenadas horizontais
        x_coordinates = [
            landmark[0] for landmark in landmarks
        ]
        # Separa as coordenadas verticais
        y_coordinates = [
            landmark[1] for landmark in landmarks
        ]

        # Calcula os extremos dos landmarks (em pixels, em relação à resolução da imagem):
        x_min = math.floor(min(x_coordinates) * frame_width) # Landmark mais horizontalmente à esquerda
        x_max = math.ceil(max(x_coordinates) * frame_width) # Landmark mais horizontalmente à direita
        y_min = math.floor(min(y_coordinates) * frame_height) # Landmark mais verticalmente acima
        y_max = math.ceil(max(y_coordinates) * frame_height) # Landmark mais verticalmente abaixo

        # Limita o bounding box às dimensões do frame (x_max e y_max são limites exclusivos, como em recortes do NumPy)
        x_min = max(0, min(x_min, frame_width))
        x_max = max(0, min(x_max, frame_width))
        y_min = max(0, min(y_min, frame_height))
        y_max = max(0, min(y_max, frame_height))

        # Rejeita bounding boxes sem largura ou altura
        if x_max <= x_min or y_max <= y_min:
            return None

        return (x_min, y_min, x_max, y_max)

    # Método para detectar todas as faces presentes no frame
    ####################################################################################################################################################################
    def detect(self, frame: np.ndarray, timestamp_ms: int) -> list[FaceDetection]: # (recebe um frame: imagem BGR capturada pelo OpenCV)
        # Verifica se o detector está disponível (Impede que o programa tente utilizar o MediaPipe depois que o detector foi fechado)
        if self.closed:
            raise RuntimeError(
                "O FaceDetector já foi encerrado."
            )
        # Valida o timestamp recebido
        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, (int, np.integer)):
            raise TypeError("timestamp_ms deve ser um número inteiro.")
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms < 0:
            raise ValueError("timestamp_ms não pode ser negativo.")
        if timestamp_ms <= self.last_timestamp_ms:
            raise ValueError(
                "timestamp_ms deve ser maior que o timestamp do frame anterior."
            )
        # Valida a imagem recebida (Garante que a entrada seja um array NumPy)
        if not isinstance(frame, np.ndarray):
            raise TypeError("O frame deve ser um numpy.ndarray.")
        # Verifica se a imagem tem 3 dimensões e se possui três canais de cor
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "O frame deve possuir três canais de cor (BGR)."
            )
        # Impede o processamento de uma imagem sem largura ou altura
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            raise ValueError("O frame está vazio.")

        # Obtém a altura e a largura do frame (utilizadas na conversão dos landmarks normalizados para coordenadas em pixels)
        frame_height, frame_width = frame.shape[:2]

        # Converte o formato do frame do OpenCV (BGR) para o formato do MediaPipe (RGB)
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Cria a imagem do MediaPipe, encapsulando o array NumPy em um objeto mediapipe.Image
        mp_image = self.Image(
            image_format=self.ImageFormat.SRGB, # (ImageFormat.SRGB informa que os dados estão no formato RGB)
            data=rgb_frame
        )

        # Executa a inferência propriamente dita, no modo VIDEO
        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        ) # O MediaPipe recebe uma imagem RGB e retorna os resultados da detecção, incluindo os landmarks das faces encontradas

        # Registra o timestamp após a inferência bem-sucedida
        self.last_timestamp_ms = timestamp_ms
        
        detections = []

        # Processa cada face detectada pelo MediaPipe, extraindo os landmarks e blendshapes
        for face_index, face_landmarks in enumerate(result.face_landmarks):
            # Converte os landmarks de cada face retornados pelo MediaPipe para a estrutura definida
            landmarks = self._extract_landmarks(
                face_landmarks
            )
            # Converte os blendshapes de cada face retornados pelo MediaPipe para a estrutura definida
            face_blendshapes = self._extract_blendshapes(
                result.face_blendshapes[face_index]
            )

            # Ignora uma eventual detecção sem landmarks
            if not landmarks:
                continue

            # Então, calcula a bounding box da face detectada
            bbox = self._calculate_bbox(
                landmarks,
                frame_width,
                frame_height
            )

            # Ignora detecções que produziram bounding boxes inválidos
            if bbox is None:
                continue

            # E finalmente, cria o objeto que representa a face detectada, e adiciona à lista de resultados
            detection = FaceDetection(
                bbox=bbox,
                landmarks=landmarks,
                blendshapes=face_blendshapes,
            )

            detections.append(detection)

        # Retorna a Lista de FaceDetection (com todas as faces detectadas, ou vazia quando nenhuma face é encontrada)
        return detections

    # Método para encerramento e liberação dos recursos utilizados pelo MediaPipe
    ####################################################################################################################################################################
    def close(self):
        if not self.closed: # (evita que o encerramento seja executado repetidamente)
            self.detector.close()
            self.closed = True

    # Métodos que permitem utilizar a classe com with (Ao sair do bloco with, o Python chama automaticamente __exit__(), que fecha o detector)
    ####################################################################################################################################################################
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
