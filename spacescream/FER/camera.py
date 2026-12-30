########################################################################################################################################################################
# Captura e gerenciamento de frames de imagens da webcam e parâmetros de configuração para o módulo FER
########################################################################################################################################################################

# Importa a instrução annotations, que modifica o comportamento das anotações de tipo (type hints), permitindo que sejam tratadas de maneira adiada
from __future__ import annotations

# Importa a biblioteca padrão logging do Python para registrar eventos da aplicação, permitindo integrar os registros da câmera ao sistema de logs do FER
import logging
# Import que permite identificar o sistema operacional (cada SO possui diferentes mecanismos de acesso e disponibilidade dos dispositivos de vídeo)
import platform
# Import utilizado principalmente para obter timestamps monotônicos (sem sofrer os ajustes do relógio civil do computador)
import time

# Importa a estrutura de dados deque (double-ended queue), que permite adicionar elementos ao final e remover automaticamente os mais antigos quando um limite é atingido
from collections import deque
# Importa dataclass, que facilita a criação de classes destinadas principalmente a armazenar dados
from dataclasses import dataclass
# Importa Any, que representa um tipo genérico, quando o tipo concreto não é especificado
from typing import Any

# Importa a biblioteca OpenCV, a grande responsável pela interface com a webcam
import cv2
# Importa a biblioteca Numpy, utilizada para representar e manipular imagens como matrizes multidimensionais
import numpy as np

# Cria um logger associado ao módulo atual (pode ser configurado centralmente pelo sistema principal)
########################################################################################################################################################################
logger = logging.getLogger(__name__)

# Hierarquia de Exceções, para tratar erros relacionados à câmera
########################################################################################################################################################################
# Classe-base: representa qualquer erro relacionado à câmera
class CameraError(RuntimeError):
    """Erro genérico relacionado à câmera."""

# Classe derivada que indica que a inicialização não foi concluída
class CameraOpenError(CameraError):
    """Não foi possível inicializar a câmera."""

# Classe derivada que indica uma falha durante a captura após a inicialização
class CameraReadError(CameraError):
    """Não foi possível obter um quadro válido."""

# Classe que representa a estrutura de um quadro capturado pela câmera
########################################################################################################################################################################
@dataclass(frozen=True, slots=True)
# (frozen=True impede a alteração dos atributos da instância após a criação; slots=True evita a criação do dicionário de atributos convencional de cada instância)
class CameraFrame:
    # Imagem BGR capturada, com 3 canais e tipo uint8
    image: np.ndarray
    # Instante monotônico em que a aplicação recebeu o quadro da câmera
    timestamp: float # (Não representa necessariamente o instante físico de exposição do sensor)


# Classe central que reúne o estado e as operações necessárias para gerenciar a captura de imagens da webcam
# Representa o objeto de software que controla a comunicação com a webcam por meio do OpenCV
########################################################################################################################################################################
class Camera:
    # Número máximo de tentativas para ler o primeiro quadro válido durante a inicialização
    INITIAL_READ_ATTEMPTS = 3
    # Quantidade de timestamps mantidos na janela para estimativa da taxa de quadros efetivamente recebida
    FPS_HISTORY_SIZE = 30

    def __init__(
        self,
        camera_index: int = 0, # Índice do dispositivo de vídeo que será aberto (0 significa padrão)
        width: int | None = None, # Largura solicitada para captura
        height: int | None = None, # Altura solicitada para caputra
        fps: float | None = None, # Frequência de quadros (FPS = Frames Per Second) solicitada
        backend: int | None = None, # Backend (implementação que o OpenCV utiliza para conversar com o sistema operacional e acessar o dispositivo de vídeo) solicitado
        # (Se for None, o módulo selecionará automaticamente os candidatos conforme o sistema operacional)
    ) -> None:
        # Armazenamento dos parâmetros:
        self.camera_index = camera_index # índice do dispositivo de vídeo que será aberto (para quando há mais de uma webcam)
        
        self.requested_width = width # largura solicitada (não necessariamente a que a câmera efetivamente entrega)
        self.requested_height = height # altura solicitada (não necessariamente a que a câmera efetivamente entrega)
        self.requested_fps = fps # FPS solicitado (não necessariamente o que a câmera efetivamente entrega)
        self.requested_backend = backend # backend solicitado (não necessariamente o que a câmera efetivamente entrega)

        self._capture: cv2.VideoCapture | None = None # Armazena o objeto VideoCapture (Depois da inicialização bem-sucedida, passa a armazenar a captura aberta)
        self._first_frame: CameraFrame | None = None # Primeiro quadro validado (A inicialização já faz uma leitura para verificar se a câmera realmente entrega imagens)

        self._backend_id: int | None = None # Identificador numérico do backend efetivamente utilizado (depende da implementação do OpenCV)
        self._backend_name: str | None = None # Nome do backend efetivamente utilizado

        self._reported_width: float | None = None # Largura informada pelo backend (pode ser diferente da solicitada)
        self._reported_height: float | None = None # Altura informada pelo backend (pode ser diferente da solicitada)
        self._reported_fps: float | None = None # FPS informado pelo backend (pode ser diferente do solicitado)
        self._reported_fourcc: str | None = None # FOURCC informado pelo backend, quando disponível (representa o formato de codificação do vídeo)

        self._observed_width: int | None = None # Armazena a largura dos quadros efetivamente recebidos
        self._observed_height: int | None = None # Armazena a altura dos quadros efetivamente recebidos

        # Cria uma fila limitada de timestamps (Cada novo timestamp é inserido ao final. Quando o limite é ultrapassado, o mais antigo é removido)
        self._fps_timestamps: deque[float] = deque(
            maxlen=self.FPS_HISTORY_SIZE
        )

        # Informações sobre as cada parâmetro solicitado nas tentativas de configuração
        self._configuration_results: dict[str, dict[str, Any]] = {}

        # Histórico de tentativas de abertura do backend
        self._backend_attempts: list[dict[str, Any]] = []

    # Propriedades da classe câmera:
    ####################################################################################################################################################################
    @property
    # Verifica se existe um objeto de captura e se ele está aberto
    def is_open(self) -> bool:
        return (
            self._capture is not None
            and self._capture.isOpened()
        ) # (Obs.: Python utiliza avaliação de curto-circuito (short-circuit evaluation): Se _capture for None, a segunda expressão não será executada)

    @property
    # Identificador numérico do backend utilizado
    def backend_id(self) -> int | None:
        return self._backend_id

    @property
    # Nome do backend utilizado (DSHOW (DirectShow), MSMF (Microsoft Media Foundation), V4L2 (Video4Linux2), etc)
    def backend_name(self) -> str | None:
        return self._backend_name

    @property
    # Largura informada pelo backend
    def reported_width(self) -> float | None:
        return self._reported_width

    @property
    # Altura informada pelo backend
    def reported_height(self) -> float | None:
        return self._reported_height

    @property
    # FPS informado pelo backend
    def reported_fps(self) -> float | None:
        return self._reported_fps

    @property
    # FOURCC (Four Character Code) informado pelo backend, quando disponível
    def reported_fourcc(self) -> str | None:
        return self._reported_fourcc

    @property
    # Largura efetivamente observada nos quadros
    def observed_width(self) -> int | None:
        return self._observed_width

    @property
    # Altura efetivamente observada nos quadros
    def observed_height(self) -> int | None:
        return self._observed_height

    @property
    # Estimativa do FPS efetivamente recebido pela aplicação (Não representa necessariamente o FPS físico do sensor)
    def observed_fps(self) -> float | None:
        # Calculada com base nos timestamps monotônicos de pelo menos 2 quadros
        if len(self._fps_timestamps) < 2:
            return None
        # Calculado com o intervalo entre os timestamps mais recente ([-1] = último) e mais antigo ([0] = primeiro)
        elapsed = (
            self._fps_timestamps[-1]
            - self._fps_timestamps[0]
        )

        # Evita divisão por zero ou um intervalo inválido
        if elapsed <= 0:
            return None

        return (len(self._fps_timestamps) - 1) / elapsed

    @property
    # Resultados das solicitações de configuração
    def configuration_results(self) -> dict[str, dict[str, Any]]:
        return {
            key: value.copy()
            for key, value in self._configuration_results.items()
        }

    @property
    # Histórico das tentativas de inicialização
    def backend_attempts(self) -> list[dict[str, Any]]:
        return [
            attempt.copy()
            for attempt in self._backend_attempts
        ]

    # Método que retorna a ordem de preferência dos backends conforme o sistema operacional
    # (A ordem representa uma preferência de tentativa, não uma garantia de compatibilidade com determinado dispositivo)
    ####################################################################################################################################################################
    @staticmethod
    def _get_automatic_backends() -> list[int]:
        system = platform.system()

        if system == "Windows": # Família Windows NT
            names = [
                "CAP_DSHOW", # DirectShow (infraestrutura multimídia do Windows que pode ser utilizada para acessar dispositivos de vídeo)
                "CAP_MSMF", # Media Foundation (infraestrutura multimídia mais recente do Windows (Pode oferecer vantagens em determinados dispositivos e drivers)
                "CAP_ANY", # Constante especial de seleção automática do OpenCV
            ]

        elif system == "Linux": # Distribuições Linux
            names = [
                "CAP_V4L2", # Video4Linux2 (interface tradicional de dispositivos de vídeo no Linux)
                "CAP_ANY", # Constante especial de seleção automática do OpenCV
            ]

        elif system == "Darwin": # macOS
            names = [
                "CAP_AVFOUNDATION", # AVFoundation (framework multimídia da Apple)
                "CAP_ANY", # Constante especial de seleção automática do OpenCV
            ]

        else:
            names = ["CAP_ANY"] # Constante especial de seleção automática do OpenCV

        # Construção da lista de identificadores:
        backends: list[int] = []

        for name in names:
            backend_id = getattr(cv2, name, None) # Consulta se o objeto cv2 possui um atributo com aquele nome (Se existir, retorna o ID correspondente)

            if backend_id is None: # Ignora backends que não possuem identificador disponível
                continue

            if backend_id not in backends: # Evita inserir o mesmo identificador mais de uma vez
                backends.append(backend_id)

        # Retorna uma lista de números inteiros, porque é esse formato que a API VideoCapture utiliza
        return backends

    # Método que consulta se determinado backend está disponível na instalação do OpenCV
    ####################################################################################################################################################################
    @staticmethod # (3 retornos possíveis: True = disponível; False = não disponível; None: não é possível determinar)
    def _backend_is_available(backend_id: int) -> bool | None:
        # videoio_registry é uma interface do OpenCV que permite consultar informações sobre os backends de vídeo
        registry = getattr(cv2, "videoio_registry", None)
        
        # Se não existir, não é possível verificar a disponibilidade
        if registry is None: 
            return None
        # Depois, tenta obter a função responsável pela consulta 
        has_backend = getattr(registry, "hasBackend", None)
        # (Se ela não existir, novamente retorna None)
        if has_backend is None:
            return None
        # Executa efetivamente a consulta e converte o resultado para booleano
        try:
            return bool(has_backend(backend_id))

        # Tratamento de exceções, caso a disponibilidade seja considerada desconhecida
        except (cv2.error, AttributeError, TypeError):
            return None

    # Método que determina os backends que poderão ser utilizados
    ####################################################################################################################################################################
    def _get_backend_candidates(self) -> list[int]:
        # (Se um backend for explicitamente informado, somente ele será considerado)
        if self.requested_backend is not None:
            return [self.requested_backend]
        # Caso contrário, utiliza a estratégia automática com fallback
        return self._get_automatic_backends()

    @staticmethod
    # Método que converte o identificador numérico do backend em uma identificação legível
    ####################################################################################################################################################################
    def _backend_label(backend_id: int) -> str:
        known_backends = {
            getattr(cv2, "CAP_ANY", -1): "CAP_ANY",
            getattr(cv2, "CAP_DSHOW", -2): "DSHOW",
            getattr(cv2, "CAP_MSMF", -3): "MSMF",
            getattr(cv2, "CAP_V4L2", -4): "V4L2",
            getattr(cv2, "CAP_AVFOUNDATION", -5): "AVFOUNDATION",
        }
        # Se o identificador não estiver no dicionário, utiliza uma identificação genérica
        return known_backends.get(
            backend_id,
            f"BACKEND_{backend_id}",
        )

    # Método que solicita a configuração de resolução e FPS ao backend (depois da abertura do dispositivo)
    # (Obs.: O aceite da solicitação não garante que o dispositivo esteja efetivamente operando com os valores solicitados)
    ####################################################################################################################################################################
    def _configure_capture(
        self,
        capture: cv2.VideoCapture,
    ) -> None:
        # Construção da lista de parâmetros
        settings = [
            (
                "width", # Largura solicitada ao backend
                cv2.CAP_PROP_FRAME_WIDTH,
                self.requested_width,
            ),
            (
                "height", # Altura solicitada ao backend
                cv2.CAP_PROP_FRAME_HEIGHT,
                self.requested_height,
            ),
            (
                "fps", # FPS solicitado ao backend
                cv2.CAP_PROP_FPS,
                self.requested_fps,
            ),
        ]

        # Apaga os registros de uma configuração anterior (para garantir a representação das solicitações da inicialização atual)
        self._configuration_results = {}

        # Desempacota cada tupla
        for name, prop, requested_value in settings:
            # Ignorando parâmetros não solicitados (se não foi especificado, não tenta configurá-lo)
            if requested_value is None:
                continue

            # Inicializa um registro para preparar o resultado do parâmetro
            result = {
                "requested": requested_value, # valor desejado
                "set_returned": None, # resultado da tentativa de configuração
                "reported": None, # valor posteriormente informado pelo backend
            }
            
            try:
                # Operação que efetivamente solicita a configuração
                result["set_returned"] = bool(
                    capture.set(prop, requested_value)
                )
                # Posteriormente, consulta o valor informado pelo backend depois da solicitação
                reported = float(capture.get(prop))

                if np.isfinite(reported) and reported > 0:
                    result["reported"] = reported
            # Não encerra necessariamente a inicialização da câmera (uma falha ao configurar um parâmetro não significa que a captura inteira seja impossível)
            except cv2.error as exc:
                result["error"] = str(exc)

            # Ao final, cada parâmetro possui seu próprio registro de configuração
            self._configuration_results[name] = result

    @staticmethod
    # Método que converte o valor numérico FOURCC (4CC) para texto
    # (Four Character Code é um identificador de quatro bytes utilizado para representar formatos de vídeo (ex.: YUY2, MJPG, etc))
    # (A ausência de um valor válido não é considerada erro)
    ####################################################################################################################################################################
    def _decode_fourcc(value: float) -> str | None:
        # Verificação inicial (se o valor não for finito, não se pode interpretá-lo com segurança)
        if not np.isfinite(value):
            return None

        # Transforma o valor numérico em inteiro (round() para evitar problemas com representações numéricas de ponto flutuante)
        code = int(round(value))

        # O valor zero é tratado como ausência de informação FOURCC
        if code == 0:
            return None
        
        # Decodificação byte a byte do inteiro em um caractere ASCII
        characters = [
            chr((code >> (8 * index)) & 0xFF)
            for index in range(4)
        ]
        # Une os caracteres em uma string, removendo espaços em branco nas extremidades
        decoded = "".join(characters).strip()

        # Rejeita uma string vazia
        if not decoded:
            return None
        # Verifica se todos os caracteres podem ser representados como caracteres imprimíveis
        if not all(character.isprintable() for character in decoded):
            return None

        # Retorna o FOURCC decodificado (informado pelo backend)
        return decoded

    # Método que registra informações técnicas reportadas pelo backend
    ####################################################################################################################################################################
    def _collect_capture_information(
        self,
        capture: cv2.VideoCapture,
    ) -> None:
        try:
            # Consulta a largura informada pelo backend
            self._reported_width = float(
                capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            )
            # Consulta a altura informada pelo backend
            self._reported_height = float(
                capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )
            # Consulta a frequência reportada (não necessariamente a frequência real de captura)
            self._reported_fps = float(
                capture.get(cv2.CAP_PROP_FPS)
            )
            # Consulta o identificador numérico do FOURCC (e converte para texto)
            fourcc_value = capture.get(cv2.CAP_PROP_FOURCC)
            self._reported_fourcc = self._decode_fourcc(
                fourcc_value
            )
        # Se não for possível consultar alguma dessas informações, registra um aviso
        except cv2.error as exc:
            logger.warning(
                "Não foi possível consultar todas as informações da câmera: %s", exc,
            )

        # Consulta o nome do backend que está sendo utilizado
        try:
            self._backend_name = capture.getBackendName()

        except (cv2.error, AttributeError):
            self._backend_name = self._backend_label(
                self._backend_id
                if self._backend_id is not None
                else -1
            )

    @staticmethod
    # Método que verifica a estrutura básica de um quadro, e se ele atende aos requisitos de imagem definidos pelo módulo
    # (Formatos inesperados são rejeitados para que o problema seja identificado)
    ####################################################################################################################################################################
    def _validate_frame(frame: Any) -> bool:
        # Exige-se um tipo array NumPy
        if not isinstance(frame, np.ndarray):
            return False
        # Exige-se que o conteúdo da imagem não seja vazio (caso contrário, não pode ser processada)
        if frame.size == 0:
            return False
        # Exige-se que a imagem possua 3 dimensões (altura × largura × canais)
        if frame.ndim != 3:
            return False
        # Exige-se que a imagem possua 3 canais (BLUE;GREEN;RED)
        if frame.shape[2] != 3:
            return False
        # Exige-se que os pixels utilizem inteiros sem sinal de oito bits
        if frame.dtype != np.uint8:
            return False
        # Exige altura e largura positivas
        if frame.shape[0] <= 0 or frame.shape[1] <= 0:
            return False

        # Se todas as verificações forem aprovadas, o quadro é considerado estruturalmente válido
        return True

    # Método que constrói CameraFrame a partir de uma imagem validada, e atualiza os metadados observados
    ####################################################################################################################################################################
    def _build_frame(self, image: np.ndarray) -> CameraFrame:
        # Registra o instante monotônico após a imagem ter sido recebida
        timestamp = time.monotonic()

        # Atualiza as dimensões efetivamente observadas
        self._observed_height = int(image.shape[0])
        self._observed_width = int(image.shape[1])

        # Adiciona o timestamp ao histórico para cálculo de FPS
        self._fps_timestamps.append(timestamp)

        # Então, constrói o objeto imagem, acompanhada de seu timestamp
        return CameraFrame(
            image=image,
            timestamp=timestamp,
        )

    # Método que abre a câmera utilizando a estratégia de backend definida
    ####################################################################################################################################################################
    def open(self) -> None:
        # Se a câmera já estiver aberta, a chamada não produz uma segunda captura (Isso torna a operação idempotente em relação a uma câmera que já esteja funcionando)
        if self.is_open:
            logger.debug(
                "Câmera %s já está aberta.", self.camera_index,
            )
            return
        # Se a câmera não estiver aberta, limpa os recursos e metadados anteriores (garante que a nova tentativa comece a partir de um estado interno limpo)
        self.close()
        # Começando um novo histórico. Assim, os resultados armazenados correspondem à tentativa atual de inicialização
        self._backend_attempts = []

        # Recupera os backends que poderão ser utilizados
        candidates = self._get_backend_candidates()

        # Se nenhum candidato estiver disponível, não faz sentido continuar sem nenhum backend
        if not candidates:
            raise CameraOpenError(
                "Nenhum backend de captura está disponível na instalação atual do OpenCV"
            )
        # Cria uma lista para armazenar as falhas ocorridas nas tentativas (permite apresentar um diagnóstico mais completo, se todos os backends falharem)
        errors: list[str] = []

        # Agora, testa todos os backends, um por vez:
        for backend_id in candidates:
            # Obtem o nome legível do backend
            backend_label = self._backend_label(backend_id)
            # Cria um registro da tentativa
            attempt = {
                "backend_id": backend_id,
                "backend": backend_label,
                "status": "pending",
            }
            # Armazena esse registro no histórico (o estado inicial é "pending", pois a tentativa ainda não terminou)
            self._backend_attempts.append(attempt)
            
            # Consulta se o backend está disponível na instalação do OpenCV
            availability = self._backend_is_available(
                backend_id
            )
            # Se sabe-se que ele não está disponível, constrói a mensagem explicativa e atualiza o registro, armazenando a falha
            if availability is False:
                message = (
                    f"Backend {backend_label} indisponível na instalação atual do OpenCV."
                )

                attempt["status"] = "unavailable"
                attempt["message"] = message

                errors.append(message)

                # Se o backend foi explicitamente solicitado, não há fallback
                if self.requested_backend is not None:
                    break
                # Se a seleção for automática, continua para o próximo candidato
                continue

            # Cria um objeto de captura (sem ainda associá-lo a um dispositivo)
            capture = cv2.VideoCapture()

            try:
                # Tenta abrir o dispositivo utilizandoo índice da câmera e o backend selecionado
                opened = capture.open(
                    self.camera_index,
                    backend_id,
                )
                # Verifica se método open() retornou sucesso e se objeto indica que a captura está aberta
                if not opened or not capture.isOpened(): # Se qualquer uma delas falhar, considera que a abertura não foi bem-sucedida
                    message = (
                        f"Não foi possível abrir a câmera com o backend {backend_label}."
                    )

                    attempt["status"] = "open_failed"
                    attempt["message"] = message

                    errors.append(message)

                    continue

                # Se a abertura funcionou, solicita a resolução e FPS
                self._configure_capture(capture)

                # Armazena o primeiro quadro válido
                first_frame: CameraFrame | None = None
                # Armazena a última descrição de falha de leitura ou validação
                last_validation_error: str | None = None

                # Depois, realiza até três tentativas (O caractere '_' (underscore) indica que não precisa utilizar o índice da iteração)
                for _ in range(self.INITIAL_READ_ATTEMPTS):
                    # Tenta ler um quadro da câmera (retorna um indicador de sucesso e a imagem recebida)
                    success, image = capture.read()

                    # Se não houver sucesso, tenta novamente
                    if not success:
                        last_validation_error = (
                            "O backend não conseguiu entregar um quadro."
                        )
                        continue
                    # Se houver sucesso, ainda precisa validar a imagem
                    if not self._validate_frame(image):
                        last_validation_error = (
                            "O backend entregou um quadro com estrutura ou formato inválido."
                        )
                        continue

                    # Quando uma imagem válida é encontrada, constrói o CameraFrame, atualiza as informações observadas e encerra o laço
                    first_frame = self._build_frame(image)

                    break

                # A inicialização somente é considerada válida quando o backend consegue entregar pelo menos um quadro válido
                if first_frame is None: # Se nenhuma das tentativas produzir um quadro válido, a inicialização é considerada malsucedida
                    message = (
                        f"Backend {backend_label} abriu a câmera, mas não entregou um quadro válido."
                        f"Detalhe: {last_validation_error}"
                    )

                    attempt["status"] = "invalid_stream"
                    attempt["message"] = message

                    errors.append(message)

                    continue

                # Atribui a captura somente depois de validar que ela realmente consegue entregar imagens
                self._capture = capture
                self._first_frame = first_frame

                self._backend_id = backend_id

                # Consulta a resolução reportada, o FPS reportado, o FOURCC e o nome do backend
                self._collect_capture_information(capture)

                # Atualiza o histórico, registrando que o backend foi capaz de abrir a câmera e entregar um quadro válido
                attempt["status"] = "success"
                attempt["backend_name"] = self._backend_name
                attempt["observed_width"] = self._observed_width
                attempt["observed_height"] = self._observed_height

                logger.info(
                    "Câmera %s inicializada: backend=%s, resolução=%sx%s, FPS reportado=%s, FOURCC=%s",
                    self.camera_index,
                    self._backend_name,
                    self._observed_width,
                    self._observed_height,
                    self._reported_fps,
                    self._reported_fourcc,
                )

                # Por fim, finaliza com a inicialização bem-sucedida (não precisa tentar outros backends)
                return

            # Se ocorrer um erro do OpenCV ou do sistema operacional durante a tentativa, registra o problema
            except (cv2.error, OSError) as exc:
                message = (
                    f"Falha ao inicializar com {backend_label}: {exc}"
                )

                attempt["status"] = "error"
                attempt["message"] = message

                errors.append(message)

                logger.warning(message)

            # Independentemente de a tentativa ter sido bem-sucedida ou não
            finally:
                # A captura somente é preservada quando foi atribuída a self._capture após validação.
                if capture is not self._capture:
                    try:
                        capture.release()
                    except cv2.error:
                        pass

        # Se todos os candidatos falharam em inicializar a câmera, limpa qualquer estado restante
        self.close()

        details = "\n".join(errors) # Une todas as mensagens de erro em uma única string, separadas por quebras de linha

        raise CameraOpenError(
            f"Não foi possível inicializar a câmera de índice {self.camera_index}.\n{details}"
        )

    # Método que realiza a leitura do próximo quadro válido e entrega-o como CameraFrame
    ####################################################################################################################################################################
    def read(self) -> CameraFrame:
        # Cria uma referência local para o objeto de captura
        capture = self._capture

        # Se a câmera ainda não estiver aberta, não é possível realizar a leitura
        if capture is None or not capture.isOpened():
            raise CameraError(
                "Não é possível capturar imagens: a câmera não está aberta."
            )
        # (Obs.: Não se tenta abrir a câmera automaticamente (a reconexão será decidida pelo FERPipeline))

        # Entrega o primeiro quadro validado durante open()
        if self._first_frame is not None:
            frame = self._first_frame
            # Limpa a referência interna (garante que ele seja entregue somente uma vez)
            self._first_frame = None

            return frame

        # Se não houver um primeiro quadro pendente, solicita um novo quadro ao OpenCV
        try:
            success, image = capture.read()
        # (Essa operação pode bloquear enquanto o backend aguarda a disponibilidade de uma imagem)

        # Se a leitura falhar ou o quadro for inválido, lança uma exceção própria do módulo
        except cv2.error as exc:
            raise CameraReadError(
                f"Erro durante a leitura da câmera: {exc}"
            ) from exc
        if not success:
            raise CameraReadError(
                "A câmera não conseguiu entregar um novo quadro."
            )
        if not self._validate_frame(image):
            raise CameraReadError(
                "A câmera entregou um quadro inválido. Esperado: imagem BGR, três canais e uint8."
            )

        # Se a leitura e a validação forem bem-sucedidas, constrói um novo CameraFrame, registrando o timestamp e atualizando as dimensões e FPS
        return self._build_frame(image)

    # Método que libera os recursos utilizados pela câmera (É essencial porque dispositivos de captura são recursos externos ao programa)
    # (Pode ser chamado repetidamente sem produzir erro (idempotência))
    ####################################################################################################################################################################
    def close(self) -> None:
        # Guarda temporariamente a referência ao objeto de captura
        capture = self._capture

        # Primeiro, limpa as referências do estado interno para que o objeto permaneça consistente mesmo se release() falhar
        self._capture = None
        self._first_frame = None
        # Depois, limpa as informações do backend
        self._backend_id = None
        self._backend_name = None
        # Em seguida, limpa os dados reportados
        self._reported_width = None
        self._reported_height = None
        self._reported_fps = None
        self._reported_fourcc = None
        # Também, limpa os dados observados
        self._observed_width = None
        self._observed_height = None
        # Finalmente, limpa o histórico de FPS e os resultados de configuração
        self._fps_timestamps.clear()
        self._configuration_results.clear()

        # Então, se havia uma captura, solicita sua liberação efetiva do dispositivo
        if capture is not None:
            try:
                capture.release()
            except cv2.error as exc:
                logger.warning(
                    "Erro ao liberar recursos da câmera: %s", exc,
                )

        logger.debug(
            "Recursos da câmera %s liberados.",
            self.camera_index,
        )

    # Métodos de contexto para utilização com a instrução with (garante que a câmera seja aberta e fechada corretamente)
    ####################################################################################################################################################################
    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> bool:
        self.close()
        # Não suprime exceções ocorridas dentro do bloco with
        return False
