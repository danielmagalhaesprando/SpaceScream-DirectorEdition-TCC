########################################################################################################################################################################
# TCC - SPACESCREAM | MÓDULO FER
# Captura de frames, detecção e rastreamento facial do jogador. Pré-processamento e inferência emocional da CNN; e Estimativa de Action Units (AUs)
########################################################################################################################################################################

# Importa dataclass, utilizada para criar classes de dados imutáveis e com slots
from dataclasses import dataclass
# Importa a biblioteca NumPy, utilizado para representação e manipulação de frames, armazenados em CameraPreview, através de arrays NumPy
import numpy as np

# Importa Enum, utilizado para criar enumeradores de estados e modos do pipeline
from enum import Enum
# Importa a estrutura de dados queue, utilizada para criar filas de comandos e eventos
import queue
# Importa a estrutura de dados deque (double-ended queue), utilizada para criar uma fila de histórico de frames para seleção facial
from collections import deque

# Importa threading, utilizado para identificar a thread que executa o pipeline, e para receber solicitações da MAIN (orquestrador)
import threading
# Importa time, utilizado para medir intervalos de tempo e timestamps
import time

# Importa as configurações do módulo FER, definidas em fer_config.py
from .configs.fer_config import FERConfig
# Importa Camera para capturar frames da webcam do jogador usando OpenCV
from .camera import Camera
# Importa FaceDetector para detectar faces e bounding boxes nos frames capturados usando MediaPipe
from .face_detector import FaceDetector
# Importa os componentes para rastreamento temporal da face do jogador:
from .face_tracker import (
    FaceTracker, # FaceTracker para rastrear a face selecionada do jogador 
    FaceTrackState, # FaceTrackState para representar o estado do rastreamento da face (TRACKING, UNCERTAIN, LOST, etc)
)
# Importa FacePreprocessor para pré-processar o recorte da região facial antes da inferência emocional
from .preprocessing.face_preprocessor import FacePreprocessor
# Importa EmotionInference para realizar a inferência emocional usando a CNN treinada
from .emotion_inference import EmotionInference
# Importa AUEstimator para estimar Action Units (AUs) a partir dos blendshapes da região facial
from .au_estimator import AUEstimator

# Classe Enumeradora que define o estado operacional geral do subsistema FER
########################################################################################################################################################################
class FERStatus(str, Enum):
    STOPPED = "STOPPED" # O pipeline está parado, ou ainda não foi iniciado; não está capturando frames nem processando dados
    STARTING = "STARTING" # O pipeline está em processo de inicialização, preparando os componentes necessários para iniciar a captura e processamento
    RUNNING = "RUNNING" # O pipeline está operacional; capturando frames, detectando e rastreando a face, e realizando inferência emocional e estimativa de AUs
    DEGRADED = "DEGRADED" # O pipeline está degradado, indicando que algum componente essencial (como a câmera) está indisponível ou não-funcional
    ERROR = "ERROR" # O pipeline encontrou um erro crítico que interrompeu o ciclo principal (falhas em componentes essenciais ou problemas de configuração)
    STOPPING = "STOPPING" # O pipeline está em processo de encerramento, liberando recursos e finalizando operações antes de parar completamente

# Classe Enumeradora que define o modo de funcionamento da etapa de seleção e rastreamento facial do pipeline
########################################################################################################################################################################
class FERMode(str, Enum):
    WAITING_SELECTION = "WAITING_SELECTION" # O sistema está aguardando que o jogador vá fazer a configuração facial, e selecione explicitamente a face que o representa
    SELECTING_FACE = "SELECTING_FACE" # O sistema está configurando a face e mostrando a preview, no processo de permitir seleção da face do jogador
    TRACKING = "TRACKING" # O sistema está funcional, detectando e rastreando a face selecionada do jogador com associação confiável
    UNCERTAIN = "UNCERTAIN" # O sistema está em um estado de incerteza no rastreamento da face do jogado (a detecção facial não é confiável ou a face está oculta)
    LOST = "LOST" # O sistema perdeu o rastreamento da face do jogador (a face não foi detectada por um período prolongado. A face deve ser configurada novamente)

# Classe Enumeradora que define o status de cada modalidade específica (EmotionInference e AUEstimator) dentro do pipeline
########################################################################################################################################################################
class ModalityStatus(str, Enum):
    AVAILABLE = "AVAILABLE" # A modalidade está disponível e funcionando corretamente, produzindo resultados obteníveis e válidos
    UNAVAILABLE = "UNAVAILABLE" # A modalidade está indisponível, ou não é possível produzir resultados devido a falhas noutros componentes, impedindo seu funcionamento
    STALE = "STALE" # A modalidade está obsoleta, indicando que os resultados são obteníveis, mas estão desatualizados (o sistema está INCERTO sobre a face do jogador)
    INVALID = "INVALID" # A modalidade está inválida, indicando que os resultados obtidos não são válidos ou confiáveis (falhas nos modelos, dados corrompidos, etc)
    ERROR = "ERROR" # A modalidade encontrou um erro crítico que impede seu processamento normal (falhas nos componentes essenciais, problemas de configuração, etc)

# Classes de comando e solicitação enviadas pelo main.py para o pipeline FER
########################################################################################################################################################################
# Solicita o início configuração de detecção para seleção explícita da face do jogador 
@dataclass(frozen=True, slots=True)
class StartFaceSelectionCommand:
    pass

# Solicita o cancelamento do processo de seleção facial em andamento
@dataclass(frozen=True, slots=True)
class CancelFaceSelectionCommand:
    pass

# Solicita uma nova tentativa de reconexão da câmera (quando as tentativas automáticas de reconexão já foram esgotadas)
@dataclass(frozen=True, slots=True)
class RetryCameraCommand:
    pass

# Solicita seleção baseada no frame efetivamente apresentado ao usuário
@dataclass(frozen=True, slots=True)
class FaceSelectionRequest:
    frame_id: int # identifica o frame que estava sendo apresentado quando o usuário clicou
    
    x: int # coordenada horizontal do clique na imagem original
    y: int # coordenada vertical do clique na imagem original
    # (obs.: x e y devem estar no sistema de coordenadas da imagem original, e não nas coordenadas redimensionadas da interface)
    
    source_width: int # largura original da imagem
    source_height: int # altura original da imagem
    # (se precisar converter o ponto clicado pelo usuário para as coordenadas da imagem original (redimensionada))

# Estrutura que representa o resultado de uma modalidade específica (Inferência Emocional ou Estimativa de AUs)
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class ModalityResult:
    # Indica a situação da modalidade, utilizando o enum ModalityStatus
    status: ModalityStatus
    # Contém o resultado efetivo: EmotionInferenceResult ou AUResult (ou None, caso não exista resultado disponível)
    value: object = None

    # Identifica o frame que foi efetivamente utilizado pela modalidade (não necessariamente o frame da publicação do pipeline)
    frame_id: int | None = None
    # Indica o timestamp do frame utilizado (não necessariamente o frame da publicação do pipeline)
    timestamp: float | None = None

    # Armazena uma descrição textual de um erro ou de uma indisponibilidade
    error: str | None = None

# Estrutura que representa o resultado principal de uma atualização do pipeline FER
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class FERPipelineResult:
    # Identifica a publicação dentro da sequência de resultados do pipeline
    sequence_id: int
    # Identifica o frame associado à atualização
    frame_id: int
    # Indica o timestamp desse frame
    frame_timestamp: float

    # Informa à Main a situação operacional no momento da publicação
    pipeline_status: FERStatus
    # Informa à Main o modo de funcionamento facial no momento da publicação
    mode: FERMode

    # Armazena o resultado produzido pelo FaceTracker (estado do rastreamento, detecção associada, informações de confiança e associação)
    tracking: object = None

    # Contém o resultado da modalidade emocional (seu value será normalmente um EmotionInferenceResult)
    emotion: ModalityResult | None = None
    # Contém o resultado da modalidade emocional (seu value será normalmente um AUResult)
    aus: ModalityResult | None = None

    # Reservado para informações de qualidade facial que podem produzidas por um componente específico
    face_quality: object = None

# Estrutura que representa uma prévia da imagem da câmera durante a configuração de face (destinada à interface)
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class CameraPreview:
    # Identifica o frame capturado pela câmera atualmente
    frame_id: int
    # Indica o instante em que o frame foi capturado pela câmera
    timestamp: float

    # Imagem propriamente dita, capturada pela câmera (em formato NumPy array, normalmente BGR)
    frame: np.ndarray
    # Tupla de detecções faciais (FaceDetection) correspondentes ao frame capturado pela câmera
    detections: tuple

# Estrutura que representa um evento discreto enviado ao main.py (não representa uma atualização contínua de dados, mas registra algo que aconteceu)
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class FEREvent:
    # Identifica o tipo de evento (ex.: "CAMERA_ERROR", "SELECTION_STARTED", "FACE_LOST", etc)
    event_type: str
    # Indica o instante em que o evento foi gerado
    timestamp: float

    # Mensagem descritiva do evento (opcional, pode ser None)
    message: str | None = None
    # Dados adicionais relacionados ao evento (opcional, pode ser None. Pode conter informações específicas do evento, como detalhes de erro, rastreamento, etc)
    data: object = None

# Estrutura que representa detecções associadas a um frame apresentado na interface (destinado a manter as informações para validar posteriormente o clique do usuário)
# (O histórico permite que a seleção continue válida mesmo que alguns frames tenham sido capturados depois daquele que o usuário clicou)
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
class SelectionFrame:
    # Identifica o frame capturado pela câmera que foi apresentado na interface para seleção
    frame_id: int
    # Indica o instante em que o frame foi capturado pela câmera
    timestamp: float

    # Largura original do frame capturado pela câmera
    width: int
    # Altura original do frame capturado pela câmera
    height: int

    # Tupla de detecções faciais (FaceDetection) correspondentes ao frame capturado pela câmera (apresentadas na interface para seleção)
    detections: tuple

# Classe principal que implementa o pipeline completo de FER, incluindo: captura, detecção, rastreamento, inferência emocional e estimativa de AUs
########################################################################################################################################################################
class FERPipeline:
    def __init__(self, config: FERConfig):
        # Verifica se o objeto recebido é realmente uma instância de FERConfig (impede que o pipeline seja inicializado com um objeto incompatível)
        if not isinstance(config, FERConfig):
            raise TypeError(
                "config deve ser uma instância de FERConfig."
            )

        # Guarda a configuração centralizada a ser utilizada durante todo o funcionamento
        self.config = config

        # Cria as referências a cada um dos componentes do pipeline:
        self.camera = None # Camera (captura de frames da webcam)
        self.detector = None # FaceDetector (detecção de faces e bounding boxes)
        self.tracker = None # FaceTracker (rastreamento temporal da face selecionada)
        self.preprocessor = None # FacePreprocessor (pré-processamento da região facial antes da inferência)
        self.emotion_inference = None # EmotionInference (inferência emocional usando a CNN treinada)
        self.au_estimator = None # AUEstimator (estimativa de Action Units a partir dos blendshapes da região facial)
        # (A instaciação, utilização e encerramento de todos os componentes será feito posteriormente dentro da thread FER (preservando a afinidade arquitetural))

        # Define os estados operacionais do pipeline FER:
        self.status = FERStatus.STOPPED # inicialmente, o pipeline se encontra "PARADO"
        self.mode = FERMode.WAITING_SELECTION # e inicialmente está "AGUARDANDO SELEÇÃO" (assim, quando estiver operacional, o próximo passo será selecionar uma face)

        # Controle do ciclo de vida do processo, da inicialização ao encerramento:
        self._initialized = False # indica se os componentes foram inicializados com sucesso
        self._started = False # indica se o pipeline está em execução (impede que a mesma instância seja iniciada mais de uma vez)
        self._closed = False # indica se os recursos do pipeline foram encerrados e não pode mais ser reutilizados
        self._worker_thread_id = None # guarda o identificador da thread que executa o pipeline (para garantir que certas operações sejam feitas apenas na thread FER)

        # Identifica o frame capturado pela câmera (incrementado a cada captura bem-sucedida)
        self._frame_id = 0
        # Identifica a sequência de resultados publicados pelo pipeline (incrementado a cada publicação de FERPipelineResult)
        self._sequence_id = 0

        # Cria a fila que armazenará o histórico dos frames apresentados durante a seleção facial
        self._selection_history = deque()

        # Controle temporal de cada operação, para limitar a frequência de captura, detecção, inferência e publicação de preview:
        self._last_capture_time = 0.0 # Guarda o instante do último frame capturado pela câmera
        self._last_detection_time = 0.0 # Guarda o instante da última detecção facial realizada
        self._last_emotion_time = 0.0 # Guarda o instante da última inferência emocional realizada
        self._last_au_time = 0.0 # Guarda o instante da última estimativa de AUs realizada
        self._last_preview_time = 0.0 # Guarda o instante da última publicação de preview realizada

        # Canais de comunicação fornecidos por main.py:
        self._result_channel = None # Canal para publicar FERPipelineResult (preferencialmente um mailbox que mantém somente o resultado mais recente)
        self._preview_channel = None # Canal opcional para publicar CameraPreview (destinado à interface)
        self._event_queue = None # Fila opcional para publicar FEREvent (eventos discretos que não devem ser sobrescritos por resultados contínuos)
        self._result_handler = None # Callback opcional executado sincronamente na thread FER para cada FERPipelineResult publicado (deve ser curto e não bloquear)

        # Controle de falhas e reconexão da câmera:
        self._camera_error_reported = False # Indica se um erro de leitura da câmera já foi reportado (evita publicar eventos repetidos a cada frame com falha)
        self._camera_reconnect_attempts_used = 0 # Conta quantas tentativas automáticas de reconexão da câmera já foram realizadas (para limitar o número de tentativas)
        self._camera_retry_at = None # Indica quando a próxima tentativa de reconexão da câmera poderá ocorrer (None indica que não há tentativa pendente)
        self._camera_reconnect_exhausted = False # Indica se o limite de tentativas automáticas de reconexão já foi atingido (impede novas tentativas automáticas)

        # Controle de erros das modalidades:
        self._emotion_error_active = False # Indica se um erro de inferência emocional já foi reportado
        self._au_error_active = False # Indica se um erro de estimativa de AUs já foi reportado
        # (Evitam publicar um evento repetido a cada frame com falha)

    # Método responsável pela inicialização e preparação dos componentes do pipeline
    ####################################################################################################################################################################
    def _initialize_components(self):
        # Assim que a inicialização começa, o estado operacional passa para "INICIANDO"
        self.status = FERStatus.STARTING

        # Inicialização da Câmera (com os parâmetros obtidos na configuração), para captura de frames da webcam, usando OpenCV:
        self.camera = Camera(
            camera_index=self.config.camera_index, # Índice do dispositivo de câmera a ser utilizado (0 para a primeira câmera, 1 para a segunda, etc)
            width=self.config.camera_width, # Largura desejada para os frames capturados (em pixels)
            height=self.config.camera_height, # Altura desejada para os frames capturados (em pixels)
            fps=self.config.camera_fps, # Taxa de quadros desejada para captura (frames por segundo)
            backend=self.config.camera_backend, # Backend do OpenCV a ser utilizado para captura (ex.: "MSMF", "DSHOW", etc)
        )

        # Inicialmente, considera a câmera indisponível
        camera_available = False
        # Então, tenta abrir a câmera com as especificações definidas. Se open() funcionar, marca a câmera como disponível
        try:
            self.camera.open()
            camera_available = True
        # Caso contrário, captura uma execeção (uma câmera indisponível não necessariamente impede que o restante do pipeline seja inicializado)
        except Exception as error:
            # O pipeline passa para o estado DEGRADED (componente câmera está indisponível)
            self.status = FERStatus.DEGRADED
            # Registra o erro como já reportado
            self._camera_error_reported = True
            # E então agenda uma tentativa de reconexão da câmera (algum tempo depois do momento em que a falha foi detectada)
            self._camera_retry_at = (
                time.monotonic()
                + self.config.camera_reconnect_interval
            )
            # Então, publica o evento de erro e envia para a MAIN (que poderá então informar ao usuário que a câmera não foi inicializada)
            self._publish_event(
                "CAMERA_INITIALIZATION_FAILED",
                (
                    "Não foi possível inicializar a câmera. O pipeline continuará em modo degradado e tentará reconectar automaticamente. "
                    f"Detalhes: {error}"
                ),
            )

        # Inicialização dos demais componentes:
        try:
            # Inicialização do detector facial (com o caminho do modelo especificado em FERConfig), para detectar faces e bounding boxes, usando MediaPipe
            self.detector = FaceDetector(
                model_path=str(
                    self.config.face_detector_model_path
                )
            )
            # Inicialização do rastreador facial, preparando a lógica para rastrear a face selecionada do jogador ao longo da execução, usando MediaPipe
            self.tracker = FaceTracker()
            # Preparação do pré-processador facial, responsável por preparar o recorte da região facial antes da inferência emocional
            self.preprocessor = FacePreprocessor()
            # Carregamento do modelo de CNN, treinado para inferência emocional, usando a região facial do jogador
            self.emotion_inference = EmotionInference()
            # Preparação do mapeamento das Action Units (AUs), a partir dos blendshapes da região facial (obtidos do FaceDetector anteriormente)
            self.au_estimator = AUEstimator()
            
            # Então, marca a inicialização dos componentes como concluída com sucesso
            self._initialized = True

            # O estado final depende da disponibilidade da câmera:
            self.status = (
                FERStatus.RUNNING # câmera disponível + demais componentes inicializados: RUNNING
                if camera_available
                else FERStatus.DEGRADED # câmera indisponível + demais componentes inicializados: DEGRADED
            )
            # Por fim, publica um evento correspondente (permitindo que a Main saiba que o pipeline foi inicializado, inclusive quando a câmera não está disponível):
            self._publish_event(
                (
                    "INITIALIZED"
                    if camera_available
                    else "INITIALIZED_DEGRADED"
                ),
                (
                    "Pipeline FER inicializado."
                    if camera_available
                    else (
                        "Pipeline FER inicializado sem câmera. Aguardando reconexão."
                    )
                ),
            )

        # Se a falha ocorrer em um componente essencial (com exceção da câmera), a política se distingue:
        except Exception:
            # O pipeline tenta encerrar os componentes que já foram criados
            self._cleanup_components()
            # A exceção original é propagada
            raise
            # A inicialização não é considerada bem-sucedida
    
    # Método que consome os comandos enviados pela Main
    ####################################################################################################################################################################
    def _process_commands(self, command_queue):
        # Loop infinito para processar todos os comandos disponíveis na fila de comandos
        while True:
            # Tenta obter um comando da fila de comandos (get_nowait() retorna imediatamente, sem bloquear a thread caso a fila esteja vazia)
            try:
                command = command_queue.get_nowait()
            # Se a fila estiver vazia, interrompe o loop e retorna (não há mais comandos para processar no momento)
            except queue.Empty:
                break

            # Então, processa o comando obtido, tratando cada tipo de comando de acordo com sua finalidade
            try:
                # Chama o comando para iniciar a seleção facial do jogador
                if isinstance(
                    command,
                    StartFaceSelectionCommand,
                ):
                    self._start_face_selection()
                # Chama o comando para cancelar a seleção facial em andamento
                elif isinstance(
                    command,
                    CancelFaceSelectionCommand,
                ):
                    self._cancel_face_selection()
                # Chama o comando para solicitar uma nova tentativa de reconexão da câmera
                elif isinstance(
                    command,
                    RetryCameraCommand,
                ):
                    # Se o limite de tentativas automáticas ainda não foi atingido, a solicitação é rejeitada
                    if not self._camera_reconnect_exhausted:
                        # E um evento é publicado informando que não é possível solicitar uma nova tentativa
                        self._publish_event(
                            "CAMERA_RETRY_REJECTED",
                            (
                                "Não é possível solicitar uma nova tentativa: o limite de tentativas automáticas ainda não foi atingido."
                            ),
                        )
                    # Se o limite de tentativas automáticas já foi atingido, a solicitação é aceita e o pipeline prepara uma nova tentativa de reconexão da câmera
                    else:
                        # Então, contador é zerado e o bloqueio é removido
                        self._camera_reconnect_attempts_used = 0
                        self._camera_reconnect_exhausted = False
                        
                        # E a próxima passagem pelo ciclo principal tentará reconectar imediatamente
                        self._camera_retry_at = time.monotonic()

                        self.status = FERStatus.DEGRADED

                        self._publish_event(
                            "CAMERA_RETRY_REQUESTED",
                            "Nova tentativa de reconexão solicitada.",
                        )
                # Chama o comando para processar a seleção facial baseada no frame apresentado ao usuário
                elif isinstance(
                    command,
                    FaceSelectionRequest,
                ):
                    self._handle_face_selection(command)
                # Se o comando não for reconhecido, publica um evento de comando desconhecido (para informar a Main que o comando recebido não é válido)
                else:
                    self._publish_event(
                        "UNKNOWN_COMMAND",
                        (
                            "Comando não reconhecido: "
                            f"{type(command).__name__}."
                        ),
                    )

            # Se o comando for inválido ou ocorrer uma falha na sua execução, informa que houve uma falha ao processar o comando (não encerra o pipeline)
            except Exception as error:
                self._publish_event(
                    "COMMAND_ERROR",
                    str(error),
                )

    # Método que centraliza a publicação de eventos discreto para a fila de eventos (FEREvent), informando a Main sobre os acontecimentos no pipeline
    ####################################################################################################################################################################
    def _publish_event(
        self,
        event_type, # Tipo do evento (ex.: "CAMERA_ERROR", "SELECTION_STARTED", "FACE_LOST", etc)
        message=None, # Mensagem descritiva do evento (opcional, pode ser None)
        data=None, # Dados adicionais relacionados ao evento (opcional, pode ser None. Pode conter informações sobre o evento, como detalhes de erro, rastreamento, etc)
    ):
        # Primeiramente, se a fila de eventos não estiver configurada, não publica o evento (evita exceções caso a fila não tenha sido fornecida)
        if self._event_queue is None:
            return
        
        # Então, cria uma instância de FEREvent com os parâmetros fornecidos e o timestamp atual (obtido no momento da publicação)
        event = FEREvent(
            event_type=event_type,
            timestamp=time.monotonic(),
            message=message,
            data=data,
        )

        # Por fim, insere o evento na fila (Obs.: Eventos não usam o mesmo canal dos resultados. Não devem ser sobrescritos pelo mailbox dos FERPipelineResults)
        self._event_queue.put(event)

    # Método para controle da frequência de captura de frames no pipeline
    ####################################################################################################################################################################
    def _wait_for_capture_interval(self, stop_event):
        # Se todas as tentativas automáticas foram esgotadas, o pipeline não tenta capturar continuamente. Ele aguarda 50 milissegundos e retorna False
        if self._camera_reconnect_exhausted:
            stop_event.wait(0.05)

            return False

        # Se existe uma tentativa de reconexão agendada, respeita o instante definido para a próxima tentativa
        if self._camera_retry_at is not None:
            # Calcula quanto tempo falta para o momento agendado, considerando: o momento agendado para reconexão; o momento atual
            remaining = (self._camera_retry_at - time.monotonic())
            # Se ainda não chegou a hora, a thread aguarda (no máximo 50 ms para executar a captura)
            if remaining > 0.0:
                stop_event.wait(min(remaining, 0.05))
                # (Obs.: stop_event.wait() torna uma interrupção mais responsiva caso ocorra uma chamada para encerramento)

                return False

            # Se o instante da tentativa chegou, o próximo ciclo poderá executar _capture_frame() para tentar a reconexão
            return True

        # Funcionamento normal: controle da frequência de captura:
        # Calcula o intervalo entre capturas, considerando a inversa da frequência (em quadros por segundo) definida para captura
        interval = 1.0 / self.config.capture_fps # (Ex.: Se FPS = 30, interval = 1/30 = 33.̅3 milissegundos)
        
        # Se ainda não houve uma captura, a primeira captura pode acontecer imediatamente
        if self._last_capture_time <= 0.0:
            return True
        
        # Caso contrário, calcula o tempo transcorrido desde a última captura
        elapsed = (time.monotonic() - self._last_capture_time)
        # e calcula quanto tempo falta para completar o intervalo desejado
        remaining = interval - elapsed
        # Se ainda falta tempo, aguarda (no máximo 10 milissegundos) e retorna False
        if remaining > 0.0:
            stop_event.wait(min(remaining, 0.01))

            return False
        # Se o intervalo já foi alcançado, retorna True
        return True

    # Método responsável por capturar um frame da câmera, tratando falhas e reconexões
    ####################################################################################################################################################################
    def _capture_frame(self):
        # Primeiro, verifica se existe uma instância de câmera (o pipeline não deveria estar tentando capturar sem ter inicializado o componente)
        if self.camera is None:
            raise RuntimeError(
                "A câmera não foi inicializada."
            )

        # Em seguida, verifica se existe uma tentativa de reconexão agendada
        if self._camera_retry_at is not None:
            now = time.monotonic()
            # Se ainda não chegou o momento, não tenta abrir a câmera
            if now < self._camera_retry_at:
                return None
            # Se chegou, chama o método para tentar reconectar a câmera
            self._attempt_camera_reconnection()

            return None

        # Então, o pipeline solicita um frame ao componente Camera
        try:
            camera_frame = self.camera.read()

        # Se ocorrer uma exceção, o pipeline trata a falha
        except Exception as error:
            # Primeiro, publica o erro somente se ele ainda não tiver sido reportado (evita uma sequência enorme de erros quando a câmera permanece desconectada)
            if not self._camera_error_reported:
                self._publish_event(
                    "CAMERA_READ_ERROR",
                    str(error),
                )

                self._camera_error_reported = True
            
            # Depois, estado geral passa a ser "DEGRADADO"
            self.status = FERStatus.DEGRADED
            # Em seguida, agenda uma nova tentativa
            self._camera_retry_at = (
                time.monotonic()
                + self.config.camera_reconnect_interval
            )

            # Então, tenta fechar a câmera (o fechamento é protegido por try/except para uma falha ao fechar o dispositivo não impedir o agendamento da reconexão)
            try:
                self.camera.close()
            except Exception:
                pass

            return None

        # Se a leitura for bem-sucedida, encerra a sequência de falhas da câmera
        self._camera_error_reported = False
        self._camera_reconnect_attempts_used = 0
        self._camera_retry_at = None

        # Se a câmera voltou, o estado geral passa a ser "RODANDO"
        self.status = FERStatus.RUNNING

        # Atualiza o instante da última captura e incrementa o identificador do frame
        self._last_capture_time = camera_frame.timestamp

        self._frame_id += 1

        # Por fim, retorna o frame capturado
        return camera_frame

    # Método que executa uma tentativa de reconexão da câmera
    ####################################################################################################################################################################
    def _attempt_camera_reconnection(self):
        # Primeiro, verifica se existe uma instância de câmera aberta
        if self.camera is None:
            raise RuntimeError(
                "Não existe uma câmera disponível para reconexão."
            )

        # Então, obtém o limite de tentativas automáticas definido em FERConfig
        max_attempts = self.config.camera_reconnect_attempts

        # Verifica se o limite já foi atingido. Se foi, interrompe as tentativas automáticas e aguarda uma solicitação explícita da Main
        if self._camera_reconnect_attempts_used >= max_attempts:
            self._camera_retry_at = None
            self._camera_reconnect_exhausted = True
            self.status = FERStatus.DEGRADED

            self._publish_event(
                "CAMERA_RECONNECT_EXHAUSTED",
                (
                    "O limite de tentativas automáticas de reconexão foi atingido."
                    "O FER permanece indisponível, aguardando uma nova solicitação de tentativa."
                ),
            )

            return

        # Caso ainda existam tentativas, incrementa o contador de tentativas
        self._camera_reconnect_attempts_used += 1

        # E publica um evento, sinalizando a Main que uma tentativa está sendo realizada
        self._publish_event(
            "CAMERA_RECONNECT_ATTEMPT",
            (
                "Tentativa de reconexão da câmera "
                f"{self._camera_reconnect_attempts_used}/{max_attempts}."
            ),
        )

        # Então, realiza a tentativa de reconexão propriamente dita da câmera
        try:
            self.camera.open()
        # Se falhar, publica o evento de erro
        except Exception as error:
            self._publish_event(
                "CAMERA_RECONNECT_FAILED",
                str(error),
            )
            # E verifica se ainda existem tentativas disponíveis
            if self._camera_reconnect_attempts_used < max_attempts:
                # Caso hajam, agenda outra tentativa, considerando o intervalo definido de reconexão
                self._camera_retry_at = (
                    time.monotonic()
                    + self.config.camera_reconnect_interval
                )
            # Se não houver mais tentativas disponíveis, marca a reconexão como esgotada
            else:
                self._camera_retry_at = None
                self._camera_reconnect_exhausted = True
                self.status = FERStatus.DEGRADED
                # E publica o evento de exaurimento das tentativas automáticas de reconexão
                self._publish_event(
                    "CAMERA_RECONNECT_EXHAUSTED",
                    (
                        "Todas as tentativas automáticas de reconexão falharam. O FER aguarda uma nova solicitação."
                    ),
                )

            return

        # Se a reconexão da câmera foi bem sucedida, mas a identidade anterior não pode ser considerada válida após uma desconexão
        if self.tracker is not None:
            # Então, o rastreador é reiniciado (uma desconexão da câmera interrompe a continuidade temporal das observações)
            self.tracker.reset() # (Não se pode presumir que a face que estava sendo acompanhada antes da falha continua sendo a mesma depois da reconexão)
        
        # Então, o sistema volta a aguardar uma nova seleção explícita
        self.mode = FERMode.WAITING_SELECTION
        # E, como a seleção anterior não é mais válida, o histórico de seleção é limpo
        self._selection_history.clear()

        # Depois, zera os controles temporais, permitindo que as operações voltem a ser executadas sem herdar intervalos anteriores à desconexão
        self._last_capture_time = 0.0
        self._last_detection_time = 0.0
        self._last_preview_time = 0.0
        self._last_emotion_time = 0.0
        self._last_au_time = 0.0
        # Também limpa os controles de reconexão, permitindo que o pipeline volte a operar normalmente
        self._camera_retry_at = None
        self._camera_reconnect_exhausted = False
        self._camera_reconnect_attempts_used = 0
        self._camera_error_reported = False

        # E, finalmente, o pipeline volta a estar operacional
        self.status = FERStatus.RUNNING

        self._publish_event(
            "CAMERA_RECONNECTED",
            (
                "Câmera reconectada. Uma nova seleção facial é necessária."
            ),
        )

    # Método que inicia o processo de seleção facial do jogador (aguardando a interação do usuário para selecionar a face desejada)
    ####################################################################################################################################################################
    def _start_face_selection(self):
        # Primeiro, verifica se o pipeline está operacional
        if self.status != FERStatus.RUNNING:
            self._publish_event(
                "SELECTION_START_REJECTED",
                (
                    "Não é possível iniciar a seleção facial enquanto o FER está indisponível."
                ),
            )

            return
        # Se estiver operacional, verifica se o tracker existe
        if self.tracker is None:
            raise RuntimeError(
                "O rastreador facial não foi inicializado."
            )

        # Então, o rastreador é reiniciado (para que a nova seleção não herde uma associação anterior)
        self.tracker.reset()
        # Em seguida, o pipeline entra no modo de seleção
        self.mode = FERMode.SELECTING_FACE
        # E o histórico de seleção é limpo
        self._selection_history.clear()
        # E reinicia os controles temporais de detecção, prévia e modalidades
        self._last_detection_time = 0.0
        self._last_preview_time = 0.0
        self._last_emotion_time = 0.0
        self._last_au_time = 0.0
        # Por fim, publica o evento que marca o início da seleção (A partir do próximo ciclo, o pipeline executará detecção facial e publicará as prévias)
        self._publish_event(
            "SELECTION_STARTED",
            "Selecione a face que representa o jogador."
        )

    # Método que cancela o processo de seleção facial do jogador (retornando ao estado de espera por uma nova seleção)
    ####################################################################################################################################################################
    def _cancel_face_selection(self):
        # O cancelamento da seleção facial só é permitido enquanto o pipeline está aguardando uma seleção facial
        if self.mode != FERMode.SELECTING_FACE:
            # Se não estiver nesse estado, publica um evento sinalizando (evita que um comando de cancelamento altere indevidamente um estado de rastreamento ativo)
            self._publish_event(
                "SELECTION_CANCEL_REJECTED",
                "Não existe uma seleção facial em andamento."
            )

            return

        # Se a seleção estiver em andamento, O tracker é reiniciado
        if self.tracker is not None:
            self.tracker.reset()
        # O pipeline volta a aguardar uma seleção
        self.mode = FERMode.WAITING_SELECTION
        # E o histórico de seleção é descartado
        self._selection_history.clear()

        # Por fim, publica o evento que marca o cancelamento da seleção (permitindo que a Main saiba que o usuário cancelou a operação)
        self._publish_event(
            "SELECTION_CANCELLED",
            "Seleção facial cancelada."
        )

    # Método que processa a seleção facial do jogador, validando as coordenadas recebidas e associando a detecção correspondente ao ponto selecionado
    ####################################################################################################################################################################
    def _handle_face_selection(self, command):
        # O pipeline só aceita uma seleção facial quando está no modo de seleção (aguardando a interação do usuário)
        if self.mode != FERMode.SELECTING_FACE:
            self._publish_event(
                "SELECTION_REJECTED",
                "O pipeline não está aguardando uma seleção facial."
            )
            return

        # Agrupa os valores relacionados à seleção em uma tupla para validação
        values = (
            command.frame_id,
            command.x,
            command.y,
            command.source_width,
            command.source_height,
        )
        # Valida os tipos das coordenadas e dimensões recebidas
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            for value in values
        ):
            self._publish_event(
                "SELECTION_REJECTED",
                "Os dados da seleção possuem tipos inválidos."
            )
            return
        # Valida os valores das coordenadas e dimensões recebidas
        if (
            command.frame_id < 0
            or command.x < 0
            or command.y < 0
            or command.source_width <= 0
            or command.source_height <= 0
        ):
            self._publish_event(
                "SELECTION_REJECTED",
                "As coordenadas ou dimensões da seleção são inválidas."
            )
            return

        # Então, o pipeline localiza, dentro do histórico, o frame exato apresentado ao usuário (correspondente ao frame_id recebido)
        selection_frame = next( # (next() retorna o primeiro elemento que satisfaz a condição)
            (
                item
                for item in self._selection_history
                if item.frame_id == command.frame_id
            ),
            None,
        )
        # Se não encontrar nenhum, significa que o frame já expirou ou não foi registrado
        if selection_frame is None:
            self._publish_event(
                "SELECTION_REJECTED",
                "O frame utilizado na seleção expirou."
            )
            return
        # Verifica se as dimensões recebidas da Main correspondem à imagem original do frame armazenado
        if (
            command.source_width != selection_frame.width
            or command.source_height != selection_frame.height
        ):
            self._publish_event(
                "SELECTION_REJECTED",
                "As dimensões do frame não correspondem."
            )
            return
        # Verifica se o ponto está dentro dos limites da imagem
        if (
            command.x >= selection_frame.width
            or command.y >= selection_frame.height
        ):
            self._publish_event(
                "SELECTION_REJECTED",
                "O ponto selecionado está fora do frame."
            )
            return

        # Então identifica as bounding boxes que contêm o ponto selecionado
        matching = []
        # Percorrendo todas as detecções identificadas no frame
        for detection in selection_frame.detections:
            # A bounding box representa os limites da região facial na imagem (x_min, y_min, x_max, y_max)
            x1, y1, x2, y2 = detection.bbox

            # Verifica se o ponto clicado está dentro dessa região (o limite máximo é exclusivo, assim como no recorte de imagens realizado pelo NumPy)
            if (
                x1 <= command.x < x2
                and y1 <= command.y < y2
            ):
                # O ponto selecionado é associado à detecção cuja bounding box contém esse ponto
                matching.append(detection)

        # Verifica se o ponto clicado está dentro dessa região (a seleção somente é válida quando existe exatamente uma detecção correspondente ao ponto)
        if len(matching) != 1:
            self._publish_event(
                "SELECTION_REJECTED",
                "A seleção não identificou exatamente uma face."
            )
            return

        # Obtém a única detecção correspondente
        selected_detection = matching[0]

        # Verifica se o rastreador foi inicializado (o rastreador é necessário para associar a detecção selecionada ao pipeline de rastreamento)
        if self.tracker is None:
            raise RuntimeError(
                "O rastreador facial não foi inicializado."
            )

        # Utiliza o timestamp utilizado na inicialização correspondente ao frame efetivamente selecionado
        timestamp_ms = round(
            selection_frame.timestamp * 1000.0
        )
        # Em seguida, o tracker é inicializado com a detecção selecionada (passando então a acompanhar aquela face)
        tracking_result = self.tracker.initialize(
            selected_detection,
            timestamp_ms,
        )

        # Então, o modo é atualizado e o histórico é descartado
        self.mode = FERMode.TRACKING
        self._selection_history.clear()
        # E os controles temporais das modalidades são zerados para permitir uma primeira execução imediata
        self._last_emotion_time = 0.0
        self._last_au_time = 0.0

        # Por fim, a Main recebe o evento e pode informar ao usuário que a seleção foi concluída
        self._publish_event(
            "SELECTION_ACCEPTED",
            "Face do jogador selecionada.",
            tracking_result,
        )

    # Método que publica a prévia do frame capturado, incluindo as detecções faciais encontradas, respeitando a frequência definida para publicação de preview
    ####################################################################################################################################################################
    def _publish_preview(
        self,
        camera_frame, # Frame capturado pela câmera, contendo a imagem original e o timestamp correspondente
        detections, # Lista de detecções faciais encontradas no frame (cada detecção contém a bounding box e os blendshapes correspondentes)
    ):
        # Obtém o instante atual do frame capturado (em segundos, com precisão de milissegundos)
        now = camera_frame.timestamp
        # Calcula o intervalo mínimo entre publicações de preview, considerando a inversa da frequência definida para preview (em quadros por segundo)
        interval = 1.0 / self.config.preview_fps
        
        # Se o intervalo mínimo ainda não foi atingido desde a última publicação de preview, retorna sem publicar (não realiza a publicação neste ciclo)
        if now - self._last_preview_time < interval:
            return

        # Quando chega o momento de publicar: Atualiza o instante da última preview realizada
        self._last_preview_time = now

        # Então, obtém as dimensões originais da imagem capturada (altura e largura em pixels)
        height, width = camera_frame.image.shape[:2]

        # Cria uma instância de SelectionFrame, que representa o frame capturado e as detecções faciais encontradas nele
        selection_frame = SelectionFrame(
            frame_id=self._frame_id, # Identificador único do frame (incrementado a cada captura)
            timestamp=camera_frame.timestamp, # Timestamp do frame capturado (em segundos, com precisão de milissegundos)
            width=width, # Largura da imagem capturada (em pixels)
            height=height, # Altura da imagem capturada (em pixels)
            detections=tuple(detections), # Tupla contendo as detecções faciais encontradas no frame (cada uma com a bounding box e os blendshapes correspondentes)
        )

        # Depois, diciona o registro ao histórico, guardando somente frames que podem ser efetivamente apresentados e selecionados pela interface
        self._selection_history.append(
            selection_frame
        )
        # Em seguida, remove os registros antigos ou excedentes
        self._trim_selection_history(
            camera_frame.timestamp
        )

        # Se não houver canal de prévia, o pipeline mantém o histórico, mas não publica a imagem
        if self._preview_channel is None:
            return

        # Se houver, cria o objeto de prévia
        preview = CameraPreview(
            frame_id=self._frame_id,
            timestamp=camera_frame.timestamp,
            frame=camera_frame.image.copy(),
            detections=tuple(detections),
        ) # (A cópia evita compartilhar a mesma memória de imagem entre a thread FER e a thread principal)

        # Por fim, publica a prévia no canal de preview (permitindo que a Main apresente na interface a imagem ao usuário)
        self._preview_channel.publish(preview)

    # Método que mantém o histórico de seleção, dentro dos limites de idade e quantidade definidos em FERConfig
    ####################################################################################################################################################################
    def _trim_selection_history(self, now):
            # Obtém o limite de quantidade de frames
            max_frames = self.config.selection_history_max_frames
            # Obtém o limite de idade dos frames
            max_age = self.config.selection_history_seconds

            # Então, percorre o histórico enquanto houver elementos
            while self._selection_history:
                # O primeiro elemento é sempre o mais antigo
                oldest = self._selection_history[0]

                # Calcula se a idade dele expirou, considerando o instante atual e o timestamp do frame mais antigo
                expired = (now - oldest.timestamp > max_age)
                # Calcula se o histórico excedeu a quantidade máxima de frames
                overflow = (len(self._selection_history) > max_frames)

                # Se nenhuma das condições for verdadeira, o histórico está dentro dos limites
                if not expired and not overflow:
                    break
                # Caso contrário, remove o elemento mais antigo
                self._selection_history.popleft()

    # Método que processa a detecção facial, limitando a frequência de execução e retornando as detecções encontradas
    ####################################################################################################################################################################
    def _process_face_detection(self, camera_frame):
        # Primeiramente, obtém o instante atual do frame capturado (em segundos, com precisão de milissegundos)
        now = camera_frame.timestamp
        # Calcula o intervalo mínimo entre detecções, considerando a inversa da frequência definida para detecção (em quadros por segundo)
        interval = 1.0 / self.config.detection_fps # (Obs.: a frequência de detecção é independente da frequência de captura)
        
        # Se o intervalo mínimo ainda não foi atingido desde a última detecção, retorna None (não realiza a detecção neste ciclo)
        if now - self._last_detection_time < interval: #
            return None
        # Atualiza o instante da última detecção realizada
        self._last_detection_time = now
        
        # Verifica se o detector facial foi inicializado (o detector é necessário para identificar faces e bounding boxes na imagem)
        if self.detector is None:
            raise RuntimeError(
                "O detector facial não foi inicializado."
            )

        # Converte o instante de segundos para milissegundos (O MediaPipe VIDEO exige timestamps em milissegundos)
        timestamp_ms = round(
            camera_frame.timestamp * 1000.0
        )
        # Executa a detecção facial na imagem capturada, retornando uma lista de detecções (cada detecção contém a bounding box e os blendshapes correspondentes)
        detections = self.detector.detect(
            camera_frame.image,
            timestamp_ms,
        )

        # Por fim, retorna como resultado uma tupla contendo as detecções encontradas (se nenhuma face foi detectada, uma lista vazia)
        return tuple(detections)

    # Método que processa o ciclo de rastreamento de uma face selecionada, atualizando o estado do rastreador e retornando o resultado do rastreamento
    ####################################################################################################################################################################
    def _process_tracking_cycle(self, camera_frame):
        # Primeiro, tenta executar a detecção facial no frame atual
        detections = self._process_face_detection(camera_frame)

        # Como a frequência de detecção pode ser menor que a de captura, o método pode retornar None (Nesse caso, não há atualização do tracker naquele frame)
        if detections is None:
            return None
        
        # Verifica se o rastreador foi inicializado (o rastreador é necessário para acompanhar a face selecionada ao longo do tempo)
        if self.tracker is None:
            raise RuntimeError(
                "O rastreador facial não foi inicializado."
            )

        # Então, converte o timestamp para milissegundos
        timestamp_ms = round(camera_frame.timestamp * 1000.0)
        # Atualiza o rastreador com as detecções encontradas no frame atual
        tracking_result = self.tracker.update(
            detections,
            timestamp_ms,
        )
        # E salva qual era o modo anterior do tracking
        previous_mode = self.mode

        # Se o tracker conseguiu associar uma detecção à face selecionada, o pipeline permanece em TRACKING
        if tracking_result.state == FaceTrackState.TRACKING:
            self.mode = FERMode.TRACKING
        # Se a associação não é suficientemente confiável, o modo passa para UNCERTAIN
        elif tracking_result.state == FaceTrackState.UNCERTAIN:
            self.mode = FERMode.UNCERTAIN
        # Se o tracker perdeu completamente a face, o pipeline passa para LOST
        elif tracking_result.state == FaceTrackState.LOST:
            self.mode = FERMode.LOST
            # Nesse caso, o histórico de seleção é limpo
            self._selection_history.clear()
            # E verifica se houve uma transição para LOST, em cujo caso publica o evento de "ROSTO PERDIDO"
            if previous_mode != FERMode.LOST:
                self._publish_event(
                    "FACE_LOST",
                    (
                        "O rastreamento foi perdido. Uma nova seleção é necessária."
                    ),
                )

        # Por fim, retorna o resultado do rastreamento, contendo o estado atual do tracker e a detecção associada (se houver)
        return tracking_result

    # Método que coordena a preparação da face e a inferência emocional
    ####################################################################################################################################################################
    def _process_emotion_inference(
        self,
        camera_frame, # Frame capturado pela câmera, contendo a imagem original e o timestamp correspondente
        detection, # Detecção facial correspondente à face selecionada, contendo a bounding box da face a ser inferida
    ):
        # Obtém o instante atual do frame capturado (em segundos, com precisão de milissegundos)
        now = camera_frame.timestamp
        # Calcula o intervalo mínimo entre inferências emocionais, considerando a inversa da frequência definida para inferência (em quadros por segundo)
        interval = 1.0 / self.config.emotion_fps

        # Se o intervalo mínimo ainda não foi atingido desde a última inferência, retorna None (não realiza a inferência neste ciclo)
        if now - self._last_emotion_time < interval:
            return None

        # Depois, atualiza o instante da última inferência realizada
        self._last_emotion_time = now

        try:
            # Verifica se o pré-processador e o inferidor foram inicializados (esses componentes são necessários para preparar a face e executar a inferência emocional)
            if self.preprocessor is None:
                raise RuntimeError(
                    "O pré-processador não foi inicializado."
                )
            if self.emotion_inference is None:
                raise RuntimeError(
                    "EmotionInference não foi inicializado."
                )

            # Então, realiza o pré-processamento da face, produzindo o tensor facial esperado pela CNN
            prepared_face = self.preprocessor.preprocess(
                camera_frame.image, # imagem original do frame
                detection, # detecção associada ao jogador ao FacePreprocessor
            )

            # Passa o tensor pré-processado para a CNN, que executa a inferência propriamente dita
            prediction = self.emotion_inference.infer(
                preprocessed_face=prepared_face,
                frame_id=self._frame_id,
                timestamp=camera_frame.timestamp,
            ) # O resultado é um EmotionInferenceResult, com as probabilidades das classes emocionais, a classe prevista, a maior probabilidade e os metadados temporais

            # Se anteriormente havia uma falha, mas a inferência voltou a funcionar, o pipeline publica um evento de recuperação
            if self._emotion_error_active:
                self._publish_event(
                    "EMOTION_INFERENCE_RECOVERED",
                    "A inferência CNN voltou a funcionar."
                )

                self._emotion_error_active = False

            # Depois, retorna o resultado da inferência, encapsulado em ModalityResult
            return ModalityResult(
                status=ModalityStatus.AVAILABLE, # O status indica que a inferência emocional está disponível e funcionando corretamente
                value=prediction, # O valor contém o resultado produzido pela inferência emocional
                frame_id=prediction.frame_id, # O identificador do frame no qual a inferência foi realizada
                timestamp=prediction.timestamp, # O timestamp corresponde ao instante do frame no qual a inferência foi realizada
            )

        # Se qualquer etapa falhar, o método cria um resultado de erro, encapsulado em ModalityResult
        except Exception as error:
            result = ModalityResult(
                status=ModalityStatus.ERROR, # O status indica que ocorreu um erro durante a inferência emocional
                frame_id=self._frame_id, # O identificador do frame no qual a falha ocorreu
                timestamp=camera_frame.timestamp, # O timestamp corresponde ao instante do frame no qual a falha ocorreu
                error=str(error), # A mensagem de erro descreve a exceção que ocorreu durante a inferência emocional
            )
            # Depois, publica o evento (somente se ainda não houver um erro ativo)
            if not self._emotion_error_active:
                self._publish_event(
                    "EMOTION_INFERENCE_ERROR",
                    str(error),
                )

                self._emotion_error_active = True
            # Finalmente, retorna o resultado de erro
            return result

    # Método que coordena a estimativa de Action Units (AUs) a partir dos blendshapes fornecidos pelo detector facial
    ####################################################################################################################################################################
    def _process_au_estimation(
        self,
        camera_frame, # Frame capturado pela câmera, contendo a imagem original e o timestamp correspondente
        detection, # Detecção facial correspondente à face selecionada, contendo a bounding box com os blendshapes a serem mapeados
    ):
        # Obtém o instante atual do frame capturado (em segundos, com precisão de milissegundos)
        now = camera_frame.timestamp
        # Calcula o intervalo mínimo entre estimativas de AUs, considerando a inversa da frequência definida para estimativa (em quadros por segundo)
        interval = 1.0 / self.config.au_fps

        # Se o intervalo mínimo ainda não foi atingido desde a última estimativa, retorna None (não realiza a estimativa neste ciclo)
        if now - self._last_au_time < interval:
            return None

        # Depois, atualiza o instante da última estimativa realizada
        self._last_au_time = now

        try:
            # Verifica se o estimador foi inicializado (esse componente é necessário para executar o mapeamento de AUs)
            if self.au_estimator is None:
                raise RuntimeError(
                    "AUEstimator não foi inicializado."
                )

            # Então, obtém os blendshapes, que já foram extraídos anteriormente pelo FaceDetector
            blendshapes = detection.blendshapes

            # Se o detector não forneceu blendshapes, o estimador não pode produzir AUs
            if not blendshapes:
                return ModalityResult(
                    status=ModalityStatus.UNAVAILABLE, # O resultado da estimativa é marcado como "INDISPONÍVEL"
                    value=None, # Não há valor de AUs disponível
                    frame_id=self._frame_id, # O identificador do frame no qual a estimativa foi solicitada
                    timestamp=camera_frame.timestamp, # o timestamp corresponde ao instante do frame no qual a estimativa foi solicitada
                    error="O detector não forneceu blendshapes.", # indica que os blendshapes necessários para a estimativa de AUs não estavam disponíveis
                )

            # Então, o estimador recebe os blendshapes e os metadados temporais, e executa o mapeamento entre os nomes dos blendshapes e os códigos de AUs
            prediction = self.au_estimator.estimate(
                blendshapes=blendshapes,
                frame_id=self._frame_id,
                timestamp=camera_frame.timestamp,
            ) # O resultado é um AUResult, com os códigos de AUs, os valores correspondentes e os metadados temporais

            # Se anteriormente havia uma falha, mas o estimador voltou a funcionar, o pipeline publica um evento de recuperação
            if self._au_error_active:
                self._publish_event(
                    "AU_ESTIMATION_RECOVERED",
                    "A estimativa de Action Units voltou a funcionar."
                )

                self._au_error_active = False

            # Depois, retorna o resultado da estimativa, encapsulado em ModalityResult
            return ModalityResult(
                status=ModalityStatus.AVAILABLE, # O status indica que a estimativa de AUs está disponível e funcionando corretamente
                value=prediction, # O valor contém o resultado produzido pela estimativa de AUs
                frame_id=prediction.frame_id, # O identificador do frame no qual a estimativa foi realizada
                timestamp=prediction.timestamp, # O timestamp corresponde ao instante do frame no qual a estimativa foi realizada
            )

        # Se qualquer etapa falhar, o método cria um resultado de erro, encapsulado em ModalityResult
        except Exception as error:
            result = ModalityResult(
                status=ModalityStatus.ERROR, # O status indica que ocorreu um erro durante a estimativa de AUs
                frame_id=self._frame_id, # O identificador do frame no qual a falha ocorreu
                timestamp=camera_frame.timestamp, # O timestamp corresponde ao instante do frame no qual a falha ocorreu
                error=str(error), # A mensagem de erro descreve a exceção que ocorreu durante a estimativa de AUs
            )
            # Depois, publica o evento (somente se ainda não houver um erro ativo)
            if not self._au_error_active:
                self._publish_event(
                    "AU_ESTIMATION_ERROR",
                    str(error),
                )

                self._au_error_active = True
            # Finalmente, retorna o resultado de erro
            return result

    # Método responsável pelo ciclo principal do pipeline (chamado pela thread FER criada por main.py)
    # (O método é bloqueante: quando chamado, permanece executando seu ciclo até que receba uma solicitação da MAIN de encerramento (ou ocorra uma falha não tratada))
    ####################################################################################################################################################################
    def run(
        self,
        stop_event, # objeto threading.Event, utilizado pela Main para solicitar o encerramento (o pipeline verifica periodicamente se o evento foi sinalizado)
        command_queue, # fila queue.Queue de comandos enviados pela Main (ex.: StartFaceSelectionCommand, RetryCameraCommand, FaceSelectionRequest, etc)
        result_channel, # canal no qual os resultados FER são publicados, com método publish(result) (pode ser um mailbox que mantém só o resultado mais recente)
        preview_channel=None, # canal opcional para publicar as imagens e detecções no CameraPreview, utilizadas na seleção facial
        event_queue=None, # fila queue.Queue opcional para eventos discretos que não devem ser sobrescritos por resultados contínuos
        result_handler=None, # Callback opcional fornecido pela Main e executado sincronamente na thread FER para cada FERPipelineResult (deve ser curto e nao bloquear)
    ):
        # Antes de começar o processamento, verifica se a instância já foi iniciada
        if self._started:
            raise RuntimeError(
                "Esta instância de FERPipeline já foi iniciada."
            )
        # E verifica se o pipeline já foi encerrado
        if self._closed:
            raise RuntimeError(
                "Não é possível executar um FERPipeline encerrado."
            )
        # Em seguida, Verifica a interface dos objetos recebidos
        if not hasattr(stop_event, "is_set"):
            raise TypeError(
                "stop_event deve oferecer o método is_set()."
            )
        if not hasattr(command_queue, "get_nowait"):
            raise TypeError(
                "command_queue deve oferecer o método get_nowait()."
            )
        if not callable(getattr(result_channel, "publish", None)):
            raise TypeError(
                "result_channel deve oferecer o método publish()."
            )
        if result_handler is not None and not callable(result_handler):
            raise TypeError("result_handler deve ser callable ou None.")

        # Então, a instância é marcada como iniciada, e o identificador da thread atual é armazenado
        self._started = True
        self._worker_thread_id = threading.get_ident()
        # (O identificador será utilizado posteriormente para garantir que o encerramento dos componentes aconteça na própria thread FER)

        # O pipeline guarda as referências aos canais e ao callback
        self._result_channel = result_channel
        self._preview_channel = preview_channel
        self._event_queue = event_queue
        self._result_handler = result_handler

        try:
            # Primeiramente, inicializa os componentes
            self._initialize_components()

            # Depois, inicia o ciclo principal (que continua enquanto o evento de encerramento não estiver sinalizado)
            while not stop_event.is_set():
                # 1. Processa comandos pendentes (como iniciar seleção facial, cancelar seleção, solicitar nova tentativa de reconexão da câmera, etc)
                self._process_commands(command_queue)

                # Logo depois, verifica se foi solicitado o encerramento (evita iniciar uma nova captura caso o comando de encerramento tenha sido solicitado)
                if stop_event.is_set():
                    break

                # 2. Controla a frequência do intervalo entre capturas (se ainda não chegou o momento de capturar, o pipeline retorna ao início do loop)
                if not self._wait_for_capture_interval(stop_event):
                    continue
                # (Isso evita que o ciclo consuma CPU desnecessariamente)

                # 3. Tenta capturar um frame (Se a captura for bem-sucedida, o pipeline recebe um CameraFrame, conforme a estrutura implementada no módulo camera.py)
                camera_frame = self._capture_frame()
                # (Se não conseguir capturar, não executa as etapas seguintes naquele ciclo)
                if camera_frame is None:
                    continue

                # 4. Se ainda estiver "ESPERANDO SELEÇÃO" da face do jogador, a câmera continua ativa, mas não há detecção, rastreamento ou processamento facial
                if self.mode == FERMode.WAITING_SELECTION:
                    continue

                # Se estiver em LOST, o pipeline não tenta presumir a identidade da face anterior (câmera ativa, mas sem detecção, rastreamento ou processamento facial)
                if self.mode == FERMode.LOST:
                    continue
                # (O usuário precisará iniciar uma nova seleção facial)

                # 5. Durante o processo de "SELECIONAR FACE", quando o usuário está configurando o rosto que o representa
                if self.mode == FERMode.SELECTING_FACE:
                    # O pipeline realiza a detecção facial dos frames da camera (respeitando a frequência configurada)
                    detections = self._process_face_detection(
                        camera_frame
                    )
                    # E publica a preview para a interface, permitindo que o usuário selecione explicitamente dentre as faces detectadas (usando o clique do mouse)
                    if detections is not None:
                        self._publish_preview(
                            camera_frame,
                            detections,
                        )
                    # (Obs.: continue impede que o mesmo frame seja encaminhado para o ciclo de rastreamento)
                    continue

                # 6. Durante "RASTREANDO" ou "INCERTO", então executa o processamento
                if self.mode in (
                    FERMode.TRACKING,
                    FERMode.UNCERTAIN,
                ):
                    # O pipeline processa o ciclo de rastreamento, atualizando o estado do tracker e obtendo a detecção associada à face selecionada (se houver)
                    tracking_result = self._process_tracking_cycle(camera_frame)

                    # Se não houver resultado de rastreamento, significa que não houve uma nova atualização de detecção/rastreamento nesse ciclo
                    if tracking_result is None:
                        continue

                    # Sem uma detecção confiável, não executa modalidades
                    if tracking_result.detection is None:
                        # Mesmo sem detecção, o pipeline publica o resultado do rastreamento (com status LOST ou UNCERTAIN)
                        # (permitindo que a Main saiba que não há face confiável naquele frame)
                        self._publish_result(
                            camera_frame,
                            tracking_result,
                        )
                        continue

                    # Se existe uma detecção associada:
                    # Executa a inferência CNN, respeitando sua frequência configurada
                    emotion_result = self._process_emotion_inference(
                        camera_frame, # Frame capturado pela câmera, contendo a imagem original e o timestamp correspondente
                        tracking_result.detection, # Detecção facial correspondente à face selecionada, contendo a bounding box da face a ser inferida
                    )
                    # E executa a estimativa de AUs, também respeitando sua frequência
                    au_result = self._process_au_estimation(
                        camera_frame, # Frame capturado pela câmera, contendo a imagem original e o timestamp correspondente
                        tracking_result.detection, # Detecção facial correspondente à face selecionada, contendo a bounding box com os blendshapes a serem mapeados
                    )

                    # Finalmente, reúne e publica o resultado
                    self._publish_result(
                        camera_frame, # Frame capturado pela câmera, contendo a imagem original e o timestamp correspondente
                        tracking_result, # Resultado do rastreamento facial, contendo o estado atual do tracker e a detecção associada (se houver)
                        emotion_result, # Resultado da inferência emocional, encapsulado em ModalityResult (pode ser None se a inferência não foi realizada neste ciclo)
                        au_result, # Resultado da estimativa de AUs, encapsulado em ModalityResult (pode ser None se a estimativa não foi realizada neste ciclo)
                    )

        # Se uma exceção escapar do ciclo principal, o pipeline passa para "ERRO"
        except Exception as error:
            self.status = FERStatus.ERROR
            # Depois publica um evento e propaga a exceção para que a Main saiba que o pipeline encontrou um erro não tratado
            self._publish_event(
                "PIPELINE_ERROR",
                str(error),
            )
            raise

        # Independentemente de como o try terminou, os componentes são encerrados, todos dentro da própria thread FER
        finally:
            if self.status != FERStatus.ERROR:
                self.status = FERStatus.STOPPING
            self._cleanup_components()
            # Se não ocorreu erro crítico, o estado passa para STOPPED
            if self.status != FERStatus.ERROR:
                self.status = FERStatus.STOPPED
            self._publish_event(
                "STOPPED",
                "Pipeline FER encerrado."
            )

    # Método que transforma e publica todo o resultado final do processamento do pipeline (incluindo rastreamento, inferência emocional e estimativa de AUs)
    ####################################################################################################################################################################
    def _publish_result(
        self,
        camera_frame, # Frame capturado pela câmera, contendo a imagem original e o timestamp correspondente
        tracking_result, # Resultado do rastreamento facial, contendo o estado atual do tracker e a detecção associada (se houver)
        emotion_result=None, # Resultado da inferência emocional, encapsulado em ModalityResult (pode ser None se a inferência não foi realizada neste ciclo)
        au_result=None, # Resultado da estimativa de Action Units, encapsulado em ModalityResult (pode ser None se a estimativa não foi realizada neste ciclo)
    ):
        # Incrementa o identificador único da publicação de resultados (cada resultado publicado recebe um identificador único, que incrementa a cada publicação)
        self._sequence_id += 1

        # O resultado final do pipeline é construído e encapsulado em FERPipelineResult, contendo todos os dados relevantes do ciclo de processamento
        result = FERPipelineResult(
            # Identificador único da sequência de resultados (incrementado a cada publicação)
            sequence_id=self._sequence_id,
            # Identificador único do frame capturado (incrementado a cada captura)
            frame_id=self._frame_id,
            # Timestamp do frame capturado (em segundos, com precisão de milissegundos)
            frame_timestamp=camera_frame.timestamp, 

            # Status geral do pipeline (RUNNING, DEGRADED ou STOPPED)
            pipeline_status=self.status,
            # Modo atual do pipeline (WAITING_SELECTION, SELECTING_FACE, TRACKING, UNCERTAIN ou LOST)
            mode=self.mode,

            # Resultado do rastreamento facial, contendo o estado atual do tracker e a detecção associada (se houver)
            tracking=tracking_result,
            # Resultado da inferência emocional, encapsulado em ModalityResult (pode ser None se a inferência não foi realizada neste ciclo)
            emotion=emotion_result,
            # Resultado da estimativa de Action Units, encapsulado em ModalityResult (pode ser None se a estimativa não foi realizada neste ciclo)
            aus=au_result,
            # (Somente resultados novos são publicados. Não se reaproveitam inferências antigas como atuais)

            # O FERPipelineResult não calcula a qualidade da face, mas o campo é mantido para compatibilidade com a estrutura de resultados do pipeline
            face_quality=None,
        )
        # Então, publica o resultado no canal de resultados fornecido pela Main
        if self._result_channel is not None:
            self._result_channel.publish(result)

        # A Main recebe o resultado na mesma thread do FER (O callback deve ser curto; falhas externas nao podem interromper o pipeline)
        if self._result_handler is not None:
            try:
                self._result_handler(result)
            except Exception as error:
                self._publish_event(
                    "RESULT_HANDLER_ERROR",
                    str(error),
                )

    # Método que encerra todos os componentes do pipeline, liberando recursos e fechando conexões (executado na própria thread FER)
    ####################################################################################################################################################################
    def _cleanup_components(self):
        # A ordem inversa da inicialização facilita o encerramento de dependências que já não serão mais utilizadas
        components = (
            self.au_estimator,
            self.emotion_inference,
            self.preprocessor,
            self.tracker,
            self.detector,
            self.camera,
        )

        # Verificação de cada componente
        for component in components:
            # Se um componente não chegou a ser inicializado (quando houve uma falha durante a inicialização parcial), ele é ignorado
            if component is None:
                continue

            # Procura o método chamado close (Se o componente não possuir esse método, o resultado será None)
            close = getattr(component, "close", None)
            
            # Depois, verifica se o atributo encontrado pode ser chamado
            if callable(close):
                # Se puder, executa o fechamento do componente
                try:
                    close()
                # Se o encerramento de um componente falhar, o pipeline publica um evento e continua tentando encerrar os demais
                except Exception as error:
                    self._publish_event(
                        "CLEANUP_ERROR",
                        str(error),
                    )

        # Depois do loop, todas as referências são limpas (impede que o pipeline continue mantendo referências aos componentes encerrados)
        self.camera = None
        self.detector = None
        self.tracker = None
        self.preprocessor = None
        self.emotion_inference = None
        self.au_estimator = None
        # Por fim, o pipeline deixa de ser considerado inicializado e passa a ser considerado encerrado
        self._initialized = False
        self._closed = True

    # Método público que solicita o encerramento do pipeline (deve ser chamado pela thread principal, não pela thread FER)
    ####################################################################################################################################################################
    def close(self):
        # Se o pipeline já foi encerrado, retorna (Isso torna a operação idempotente: chamar close() novamente não tenta liberar recursos pela segunda vez)
        if self._closed:
            return

        # Os componentes devem ser encerrados na thread FER. A thread principal deve solicitar o encerramento por meio do stop_event e aguardar a finalização da thread
        if (
            self._worker_thread_id is not None
            and threading.get_ident() != self._worker_thread_id
        ):
            raise RuntimeError(
                "O FERPipeline deve ser encerrado pela própria thread FER. Sinalize stop_event e aguarde a thread finalizar."
            )

        self._cleanup_components()