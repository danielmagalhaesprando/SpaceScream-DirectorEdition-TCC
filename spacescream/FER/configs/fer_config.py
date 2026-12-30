########################################################################################################################################################################
# Centralização das configurações do módulo FER (Facial Expression Recognition), definindo o modelo a ser usado, as classes e a resolução de inferência
########################################################################################################################################################################

# Import utilizado para a criação de classes de configuração usando dataclasses
from dataclasses import dataclass
# Import utilizado para manipulação de caminhos de arquivos e diretórios
from pathlib import Path

# Configurações de diretórios
########################################################################################################################################################################
# Diretório principal do subsistema FER
FER_ROOT = Path(__file__).resolve().parents[1]

# Caminho do modelo MediaPipe Face Landmarker
FACE_DETECTOR_MODEL_PATH = (
    FER_ROOT
    / "assets"
    / "face_landmarker.task"
)

# Configurações do modelo de CNN treinado e do dataset de reconhecimento de expressões faciais
########################################################################################################################################################################
# Dataset utilizado no treinamento do modelo
DATASET_NAME = "rafdb_basic"

# Modelo selecionado: MobileNet v.3, variante Large, treinado com RAF-DB
MODEL_NAME = "mobilenet_v3_large"

# Checkpoint com os pesos do modelo treinado
CHECKPOINT_PATH = (
    FER_ROOT
    / "checkpoints"
    / "mobilenet_v3_large_224_best.pth"
)

# Quantidade de classes de emoções na saída da camada classificadora do modelo
NUM_CLASSES = 7

# Classes de emoções, definidas conforme o dataset RAF-DB Basic
CLASS_NAMES = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral",
]

# Resolução de entrada do modelo (224x224)
IMAGE_SIZE = 224

# Dispositivo (None permite seleção automática)
DEVICE = None

# Configurações do pipeline FER
########################################################################################################################################################################
@dataclass
class FERConfig:
    # Parâmetros específicos da câmera: índice padrão, resolução 640x380, 30 FPS e backend definido pela webcam
    camera_index: int = 0
    camera_width: int | None = 640
    camera_height: int | None = 480
    camera_fps: float | None = 30.0
    camera_backend: int | None = None

    # Frequências de captura, detecção e processamento
    capture_fps: float = 30.0
    detection_fps: float = 30.0
    emotion_fps: float = 10.0
    au_fps: float = 10.0
    preview_fps: float = 10.0

    # Histórico de detecções para seleção facial
    selection_history_seconds: float = 2.0
    selection_history_max_frames: int = 90

    # Reconexão da câmera
    camera_reconnect_attempts: int = 3
    camera_reconnect_interval: float = 2.0

    # Modelo de detecção facial
    face_detector_model_path: Path = FACE_DETECTOR_MODEL_PATH
