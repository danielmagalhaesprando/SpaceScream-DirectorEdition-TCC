####################################################################################################
# TCC - SPACESCREAM
# MAIN | ORQUESTRACAO DO GAME, AI DIRECTOR, FER E EMOTION SYSTEM
####################################################################################################

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import ctypes
import importlib
import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import pygame

from AI_DIRECTOR.ai_director import AIDirector
from GAME.game import Game
from FER.configs.fer_config import FERConfig
from FER.fer_pipeline import (
    CancelFaceSelectionCommand,
    FaceSelectionRequest,
    FERMode,
    FERPipeline,
    RetryCameraCommand,
    StartFaceSelectionCommand,
)


####################################################################################################
# CONFIGURACOES GERAIS
####################################################################################################

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
FPS = 60

WINDOW_TITLE = "SpaceScream"
WINDOW_ICON = "icon.png"
WINDOW_APP_ID = "tcc.spacescream.game.1"

# Valor inicial configuravel. Deve ser calibrado nos testes de integracao
# conforme a frequencia real de atualizacao do EmotionSystem.
EMOTION_TREND_MAX_AGE_SECONDS = 2.0

# A janela de selecao e desenhada sobre a janela principal do jogo.
PREVIEW_PANEL_WIDTH = 420
PREVIEW_PANEL_HEIGHT = 300
PREVIEW_IMAGE_MAX_WIDTH = 400
PREVIEW_IMAGE_MAX_HEIGHT = 225
PREVIEW_PANEL_MARGIN = 20

# Quantidade maxima de eventos discretos tratados em uma iteracao do game loop.
MAX_EVENTS_PER_FRAME = 100

VALID_EMOTIONAL_TENDENCIES = {"DOWN", "STABLE", "UP"}


####################################################################################################
# ESTRUTURAS DE DADOS
####################################################################################################

@dataclass(frozen=True, slots=True)
class InputState:
    """Entradas destinadas exclusivamente ao Game."""

    movement: pygame.Vector2
    aim_position: tuple[int, int]
    fire: bool
    confirm: bool = False
    pause: bool = False
    debug_toggle: bool = False


@dataclass(frozen=True, slots=True)
class CollectedInput:
    """Entradas coletadas na thread principal e separadas por destino."""

    running: bool
    game_input: InputState
    fer_commands: tuple[object, ...] = ()


@dataclass(frozen=True, slots=True)
class EmotionTrend:
    """Representacao local da tendencia recebida do EmotionSystem."""

    tendency: str
    timestamp: float
    valid: bool = True

    def as_director_input(self) -> dict[str, str]:
        return {"tendency": self.tendency}


@dataclass(frozen=True, slots=True)
class WorkerEvent:
    """Evento discreto produzido pelo worker de orquestracao emocional."""

    event_type: str
    timestamp: float
    message: str | None = None


####################################################################################################
# CANAL THREAD-SAFE DE ULTIMO VALOR
####################################################################################################

class LatestValueChannel:
    """Mailbox thread-safe que conserva somente o valor mais recente."""

    def __init__(self):
        self._lock = threading.Lock()
        self._value: Any = None
        self._version = 0

    def publish(self, value: Any) -> int:
        with self._lock:
            self._value = value
            self._version += 1
            return self._version

    def get_latest(self) -> tuple[Any, int]:
        with self._lock:
            return self._value, self._version

    def clear(self) -> None:
        with self._lock:
            self._value = None
            self._version += 1


####################################################################################################
# CONTRATO FUTURO DO EMOTION SYSTEM
####################################################################################################

# Contrato esperado para a futura classe EMOTION_SYSTEM.emotion_system.EmotionSystem:
#
#   process_fer_result(fer_result) -> dict | None
#
# O dicionario retornado deve conter:
#   {
#       "tendency": "DOWN" | "STABLE" | "UP",
#       "timestamp": time.monotonic()  # opcional; a Main usa o instante atual se ausente
#       "valid": True                  # opcional; default True
#   }
#
#   close() -> None                     # opcional, executado na thread emocional
#
# O EmotionSystem nao deve importar a Main. O contrato e estrutural, evitando
# dependencia circular. O worker adapta a saida ao tipo EmotionTrend da Main.


def _default_emotion_system_factory():
    module = importlib.import_module("EMOTION_SYSTEM.emotion_system")
    emotion_system_class = getattr(module, "EmotionSystem")
    return emotion_system_class()


def _publish_worker_event(event_queue: queue.Queue, event_type: str, message: str | None = None) -> None:
    event_queue.put(
        WorkerEvent(
            event_type=event_type,
            timestamp=time.monotonic(),
            message=message,
        )
    )


def _normalize_emotion_system_output(output: Any) -> EmotionTrend | None:
    if output is None:
        return None

    if not isinstance(output, dict):
        raise TypeError(
            "EmotionSystem.process_fer_result() deve retornar dict ou None."
        )

    tendency = str(output.get("tendency", "")).upper()
    if tendency not in VALID_EMOTIONAL_TENDENCIES:
        raise ValueError(f"Tendencia emocional invalida: {tendency!r}.")

    timestamp = output.get("timestamp", time.monotonic())
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise TypeError("O timestamp da tendencia deve ser numerico.")

    valid = output.get("valid", True)
    if not isinstance(valid, bool):
        raise TypeError("O campo 'valid' da tendencia deve ser bool.")

    return EmotionTrend(
        tendency=tendency,
        timestamp=float(timestamp),
        valid=valid,
    )


####################################################################################################
# ORQUESTRACAO DA THREAD EMOCIONAL
####################################################################################################

def emotional_thread_worker(
    stop_event: threading.Event,
    fer_command_queue: queue.Queue,
    fer_result_channel: LatestValueChannel,
    fer_preview_channel: LatestValueChannel,
    fer_event_queue: queue.Queue,
    emotion_trend_channel: LatestValueChannel,
    worker_event_queue: queue.Queue,
    emotion_system_factory: Callable[[], Any] | None = None,
    fer_pipeline_factory: Callable[[FERConfig], Any] = FERPipeline,
    fer_config: FERConfig | None = None,
) -> None:
    """Coordena FERPipeline e EmotionSystem na mesma thread emocional."""

    emotion_system = None
    last_sequence_id = 0
    emotion_processing_error_active = False

    try:
        # O EmotionSystem ainda esta em desenvolvimento. A falha de importacao
        # nao impede o FER de funcionar nem bloqueia a execucao do Game.
        factory = emotion_system_factory or _default_emotion_system_factory
        try:
            emotion_system = factory()
        except Exception as error:
            _publish_worker_event(
                worker_event_queue,
                "EMOTION_SYSTEM_UNAVAILABLE",
                f"EmotionSystem indisponivel: {error}",
            )

        pipeline = fer_pipeline_factory(fer_config or FERConfig())

        def handle_fer_result(result) -> None:
            nonlocal last_sequence_id, emotion_processing_error_active

            # Protecao adicional contra publicacao duplicada ou fora de ordem.
            if result.sequence_id <= last_sequence_id:
                return
            last_sequence_id = result.sequence_id

            if emotion_system is None:
                return

            try:
                output = emotion_system.process_fer_result(result)
                trend = _normalize_emotion_system_output(output)

                if trend is not None and trend.valid:
                    emotion_trend_channel.publish(trend)

                if emotion_processing_error_active:
                    _publish_worker_event(
                        worker_event_queue,
                        "EMOTION_SYSTEM_RECOVERED",
                        "O processamento afetivo voltou a funcionar.",
                    )
                    emotion_processing_error_active = False

            except Exception as error:
                # Falha afetiva nao deve derrubar o pipeline de reconhecimento.
                if not emotion_processing_error_active:
                    _publish_worker_event(
                        worker_event_queue,
                        "EMOTION_SYSTEM_PROCESSING_ERROR",
                        str(error),
                    )
                    emotion_processing_error_active = True

        pipeline.run(
            stop_event=stop_event,
            command_queue=fer_command_queue,
            result_channel=fer_result_channel,
            preview_channel=fer_preview_channel,
            event_queue=fer_event_queue,
            result_handler=handle_fer_result,
        )

    except Exception as error:
        _publish_worker_event(
            worker_event_queue,
            "FER_WORKER_ERROR",
            str(error),
        )

    finally:
        if emotion_system is not None:
            close = getattr(emotion_system, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as error:
                    _publish_worker_event(
                        worker_event_queue,
                        "EMOTION_SYSTEM_CLEANUP_ERROR",
                        str(error),
                    )

        _publish_worker_event(worker_event_queue, "WORKER_STOPPED")


####################################################################################################
# GEOMETRIA E RENDERIZACAO DA PREVIA FACIAL
####################################################################################################

def _preview_geometry(preview):
    """Retorna painel e retangulo da imagem, preservando a proporcao."""

    panel = pygame.Rect(
        SCREEN_WIDTH - PREVIEW_PANEL_WIDTH - PREVIEW_PANEL_MARGIN,
        PREVIEW_PANEL_MARGIN,
        PREVIEW_PANEL_WIDTH,
        PREVIEW_PANEL_HEIGHT,
    )

    image = preview.frame
    source_height, source_width = image.shape[:2]

    available_width = PREVIEW_IMAGE_MAX_WIDTH
    available_height = PREVIEW_IMAGE_MAX_HEIGHT
    scale = min(
        available_width / source_width,
        available_height / source_height,
    )

    display_width = max(1, round(source_width * scale))
    display_height = max(1, round(source_height * scale))

    image_rect = pygame.Rect(
        panel.centerx - display_width // 2,
        panel.y + 48 + (PREVIEW_IMAGE_MAX_HEIGHT - display_height) // 2,
        display_width,
        display_height,
    )

    return panel, image_rect


def _screen_to_source_coordinates(position, preview):
    if preview is None:
        return None

    _, image_rect = _preview_geometry(preview)
    if not image_rect.collidepoint(position):
        return None

    source_height, source_width = preview.frame.shape[:2]

    x = int((position[0] - image_rect.x) * source_width / image_rect.width)
    y = int((position[1] - image_rect.y) * source_height / image_rect.height)

    x = min(max(x, 0), source_width - 1)
    y = min(max(y, 0), source_height - 1)

    return x, y


def render_face_selection_overlay(screen, preview, message: str | None = None) -> None:
    """Desenha a previa e as deteccoes sobre a janela do jogo."""

    panel = pygame.Rect(
        SCREEN_WIDTH - PREVIEW_PANEL_WIDTH - PREVIEW_PANEL_MARGIN,
        PREVIEW_PANEL_MARGIN,
        PREVIEW_PANEL_WIDTH,
        PREVIEW_PANEL_HEIGHT,
    )

    pygame.draw.rect(screen, (18, 22, 31), panel, border_radius=10)
    pygame.draw.rect(screen, (90, 105, 125), panel, width=2, border_radius=10)

    font = pygame.font.Font(None, 25)
    small_font = pygame.font.Font(None, 20)
    title = font.render("Selecao facial do jogador", True, (245, 248, 255))
    screen.blit(title, (panel.x + 12, panel.y + 10))

    if preview is None:
        waiting = small_font.render(
            "Aguardando previa da camera...", True, (220, 225, 235)
        )
        screen.blit(waiting, (panel.x + 12, panel.y + 65))
    else:
        _, image_rect = _preview_geometry(preview)
        rgb = np.ascontiguousarray(preview.frame[:, :, ::-1])
        surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        surface = pygame.transform.smoothscale(
            surface, (image_rect.width, image_rect.height)
        )
        screen.blit(surface, image_rect)

        source_height, source_width = preview.frame.shape[:2]
        scale_x = image_rect.width / source_width
        scale_y = image_rect.height / source_height

        for detection in preview.detections:
            x1, y1, x2, y2 = detection.bbox
            box = pygame.Rect(
                image_rect.x + round(x1 * scale_x),
                image_rect.y + round(y1 * scale_y),
                max(1, round((x2 - x1) * scale_x)),
                max(1, round((y2 - y1) * scale_y)),
            )
            pygame.draw.rect(screen, (70, 220, 130), box, width=2)

        pygame.draw.rect(screen, (220, 225, 235), image_rect, width=1)

    footer_text = message or "Clique sobre a face que representa o jogador."
    footer = small_font.render(footer_text[:58], True, (225, 230, 240))
    screen.blit(footer, (panel.x + 12, panel.bottom - 25))


def render_fer_status(screen, status_message: str | None, status_until: float) -> None:
    if not status_message or time.monotonic() > status_until:
        return

    font = pygame.font.Font(None, 24)
    surface = font.render(status_message[:100], True, (255, 235, 180))
    background = surface.get_rect(topleft=(18, 18)).inflate(20, 12)
    pygame.draw.rect(screen, (25, 28, 35), background, border_radius=6)
    screen.blit(surface, (background.x + 10, background.y + 6))


####################################################################################################
# COLETA E SEPARACAO DAS ENTRADAS
####################################################################################################

def collect_input(
    selection_active: bool,
    preview,
    current_selection_active: bool | None = None,
) -> CollectedInput:
    running = True
    confirm = False
    pause = False
    debug_toggle = False
    fer_commands: list[object] = []
    if current_selection_active is None:
        current_selection_active = selection_active

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if selection_active:
                source_point = _screen_to_source_coordinates(event.pos, preview)
                if source_point is not None:
                    source_x, source_y = source_point
                    source_height, source_width = preview.frame.shape[:2]
                    fer_commands.append(
                        FaceSelectionRequest(
                            frame_id=preview.frame_id,
                            x=source_x,
                            y=source_y,
                            source_width=source_width,
                            source_height=source_height,
                        )
                    )
            elif not current_selection_active:
                confirm = True

        elif event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_SPACE) and not selection_active:
                confirm = True

            elif event.key == pygame.K_ESCAPE:
                if current_selection_active:
                    fer_commands.append(CancelFaceSelectionCommand())
                else:
                    pause = True

            elif event.key == pygame.K_F3:
                debug_toggle = True

            # F4 inicia uma selecao ou cancela a selecao em andamento.
            elif event.key == pygame.K_F4:
                fer_commands.append(
                    CancelFaceSelectionCommand()
                    if current_selection_active
                    else StartFaceSelectionCommand()
                )

            # F5 solicita nova tentativa quando o FER esgotou as reconexoes.
            elif event.key == pygame.K_F5:
                fer_commands.append(RetryCameraCommand())

    movement = pygame.Vector2(0, 0)
    keys = pygame.key.get_pressed()

    if keys[pygame.K_w]:
        movement.y -= 1
    if keys[pygame.K_s]:
        movement.y += 1
    if keys[pygame.K_a]:
        movement.x -= 1
    if keys[pygame.K_d]:
        movement.x += 1

    if movement.length_squared() > 0.0:
        movement = movement.normalize()

    aim_position = pygame.mouse.get_pos()
    fire = (
        pygame.mouse.get_pressed()[0]
        and not selection_active
        and not current_selection_active
    )

    game_input = InputState(
        movement=movement,
        aim_position=aim_position,
        fire=fire,
        confirm=confirm,
        pause=pause,
        debug_toggle=debug_toggle,
    )

    return CollectedInput(
        running=running,
        game_input=game_input,
        fer_commands=tuple(fer_commands),
    )


####################################################################################################
# PROCESSAMENTO DE EVENTOS E ESTADO EMOCIONAL
####################################################################################################

def _drain_queue(event_queue: queue.Queue, limit: int = MAX_EVENTS_PER_FRAME) -> list[Any]:
    events = []
    for _ in range(limit):
        try:
            events.append(event_queue.get_nowait())
        except queue.Empty:
            break
    return events


def _update_status_message(message: str | None, duration: float = 4.0) -> tuple[str | None, float]:
    if not message:
        return None, 0.0
    return message, time.monotonic() + duration


def _handle_fer_event(event, state: dict[str, Any]) -> None:
    event_type = event.event_type
    message = event.message

    if event_type == "SELECTION_STARTED":
        state["fer_mode"] = FERMode.SELECTING_FACE
        state["preview"] = None
        state["preview_channel"].clear()
    elif event_type in {"SELECTION_ACCEPTED"}:
        state["fer_mode"] = FERMode.TRACKING
        state["status_message"], state["status_until"] = _update_status_message(
            "Face do jogador selecionada."
        )
    elif event_type in {"SELECTION_CANCELLED", "CAMERA_RECONNECTED"}:
        state["fer_mode"] = FERMode.WAITING_SELECTION
        state["preview"] = None
        if event_type == "CAMERA_RECONNECTED":
            state["fer_status"] = "RUNNING"
    elif event_type == "FACE_LOST":
        state["fer_mode"] = FERMode.LOST
        state["status_message"], state["status_until"] = _update_status_message(
            message or "Rastreamento facial perdido. Pressione F4 para selecionar novamente."
        )
    elif event_type == "SELECTION_REJECTED":
        state["status_message"], state["status_until"] = _update_status_message(
            message or "Selecao facial rejeitada. Tente novamente."
        )
    elif event_type in {
        "CAMERA_INITIALIZATION_FAILED",
        "CAMERA_READ_ERROR",
        "CAMERA_RECONNECT_EXHAUSTED",
        "PIPELINE_ERROR",
    }:
        state["fer_status"] = "DEGRADED" if event_type != "PIPELINE_ERROR" else "ERROR"
        state["status_message"], state["status_until"] = _update_status_message(
            message or "Sistema FER indisponivel. O jogo continuara normalmente."
        )
    elif event_type == "INITIALIZED":
        state["fer_status"] = "RUNNING"
    elif event_type == "INITIALIZED_DEGRADED":
        state["fer_status"] = "DEGRADED"
    elif event_type in {"SELECTION_START_REJECTED", "SELECTION_CANCEL_REJECTED", "CAMERA_RETRY_REJECTED"}:
        state["status_message"], state["status_until"] = _update_status_message(
            message or "Comando FER nao aceito."
        )


def _refresh_emotion_trend(
    emotion_trend_channel: LatestValueChannel,
    state: dict[str, Any],
) -> None:
    trend, version = emotion_trend_channel.get_latest()
    if version == state["emotion_channel_version"]:
        return

    state["emotion_channel_version"] = version

    if trend is None or not trend.valid:
        return

    if trend.timestamp > state["last_trend_timestamp"]:
        state["last_trend_timestamp"] = trend.timestamp
        state["last_emotion_trend"] = trend


def _get_current_emotion_trend(state: dict[str, Any]) -> EmotionTrend | None:
    trend = state["last_emotion_trend"]
    if trend is None:
        return None

    age = time.monotonic() - trend.timestamp
    if age < 0.0 or age > EMOTION_TREND_MAX_AGE_SECONDS:
        state["last_emotion_trend"] = None
        return None

    return trend


####################################################################################################
# INICIALIZACAO DO PYGAME
####################################################################################################

def _configure_windows_app_id() -> None:
    if hasattr(ctypes, "windll"):
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOW_APP_ID)
        except Exception:
            # O identificador visual nao e essencial para a execucao.
            pass


def _initialize_pygame():
    _configure_windows_app_id()
    pygame.init()

    icon_path = Path(__file__).resolve().parent / WINDOW_ICON
    if icon_path.is_file():
        try:
            pygame.display.set_icon(pygame.image.load(str(icon_path)))
        except Exception:
            pass

    pygame.display.set_caption(WINDOW_TITLE)
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    clock = pygame.time.Clock()
    return screen, clock


####################################################################################################
# FUNCAO PRINCIPAL - THREAD PRINCIPAL
####################################################################################################

def main(
    emotion_system_factory: Callable[[], Any] | None = None,
    fer_pipeline_factory: Callable[[FERConfig], Any] = FERPipeline,
) -> None:
    """Ponto de entrada: orquestra Game e AI Director na thread principal."""

    screen = None
    worker_thread = None
    pygame_initialized = False

    # Canais e filas sao criados antes do worker para evitar publicacoes
    # anteriores a preparacao dos consumidores.
    fer_stop_event = threading.Event()
    fer_command_queue: queue.Queue = queue.Queue()
    fer_result_channel = LatestValueChannel()
    fer_preview_channel = LatestValueChannel()
    fer_event_queue: queue.Queue = queue.Queue()
    emotion_trend_channel = LatestValueChannel()
    worker_event_queue: queue.Queue = queue.Queue()

    state: dict[str, Any] = {
        "fer_mode": FERMode.WAITING_SELECTION,
        "fer_status": "STARTING",
        "preview": None,
        "preview_channel": fer_preview_channel,
        "last_result_sequence": 0,
        "last_result_version": 0,
        "emotion_channel_version": 0,
        "last_trend_timestamp": 0.0,
        "last_emotion_trend": None,
        "status_message": None,
        "status_until": 0.0,
        "worker_finished": False,
        # Snapshot da previa efetivamente desenhada no frame anterior.
        # O clique deve usar esse mesmo frame_id, nao uma previa mais nova
        # que possa ter chegado antes do processamento do evento.
        "rendered_selection_active": False,
        "rendered_preview": None,
    }

    try:
        screen, clock = _initialize_pygame()
        pygame_initialized = True

        game = Game()
        ai_director = AIDirector()

        worker_thread = threading.Thread(
            target=emotional_thread_worker,
            name="SpaceScream-Emotional",
            daemon=False,
            kwargs={
                "stop_event": fer_stop_event,
                "fer_command_queue": fer_command_queue,
                "fer_result_channel": fer_result_channel,
                "fer_preview_channel": fer_preview_channel,
                "fer_event_queue": fer_event_queue,
                "emotion_trend_channel": emotion_trend_channel,
                "worker_event_queue": worker_event_queue,
                "emotion_system_factory": emotion_system_factory,
                "fer_pipeline_factory": fer_pipeline_factory,
            },
        )
        worker_thread.start()

        running = True

        while running:
            dt = clock.tick(FPS) / 1000.0

            # Atualiza resultados continuos sem bloquear a thread principal.
            result, result_version = fer_result_channel.get_latest()
            if result is not None and result_version != state["last_result_version"]:
                state["last_result_version"] = result_version
                if result.sequence_id > state["last_result_sequence"]:
                    state["last_result_sequence"] = result.sequence_id
                    state["fer_mode"] = result.mode
                    state["fer_status"] = result.pipeline_status

            preview, _ = fer_preview_channel.get_latest()
            if preview is not None:
                state["preview"] = preview

            _refresh_emotion_trend(emotion_trend_channel, state)

            # Eventos discretos nao podem ser sobrescritos por mailboxes.
            for event in _drain_queue(fer_event_queue):
                _handle_fer_event(event, state)

            for event in _drain_queue(worker_event_queue):
                if event.event_type == "WORKER_STOPPED":
                    state["worker_finished"] = True
                elif event.event_type in {
                    "EMOTION_SYSTEM_UNAVAILABLE",
                    "EMOTION_SYSTEM_PROCESSING_ERROR",
                    "FER_WORKER_ERROR",
                    "EMOTION_SYSTEM_CLEANUP_ERROR",
                }:
                    state["status_message"], state["status_until"] = _update_status_message(
                        event.message or event.event_type
                    )

            selection_active = state["rendered_selection_active"]
            current_selection_active = state["fer_mode"] == FERMode.SELECTING_FACE
            collected = collect_input(
                selection_active,
                state["rendered_preview"],
                current_selection_active=current_selection_active,
            )
            running = collected.running
            input_state = collected.game_input

            for command in collected.fer_commands:
                if isinstance(command, StartFaceSelectionCommand):
                    state["preview"] = None
                    fer_preview_channel.clear()
                fer_command_queue.put(command)

            preview, _ = fer_preview_channel.get_latest()
            if preview is not None:
                state["preview"] = preview

            if not running:
                break

            if input_state.debug_toggle:
                game.toggle_debug()

            # Menus continuam sendo processados antes do gameplay.
            previous_state = game.state
            menu_handled = game.handle_menu_input(input_state)

            if not game.running:
                break

            if (
                previous_state in (Game.INITIAL_SCREEN, Game.GAME_OVER)
                and game.state == Game.PLAYING
            ):
                ai_director.reset()
                state["last_emotion_trend"] = None

            if menu_handled:
                game.render(screen)
                if state["fer_mode"] == FERMode.SELECTING_FACE:
                    render_face_selection_overlay(
                        screen, state["preview"], state["status_message"]
                    )
                render_fer_status(
                    screen, state["status_message"], state["status_until"]
                )
                pygame.display.flip()
                state["rendered_selection_active"] = (
                    state["fer_mode"] == FERMode.SELECTING_FACE
                )
                state["rendered_preview"] = state["preview"]
                continue

            if input_state.pause and game.state in (Game.PLAYING, Game.WAVE_REST):
                game.toggle_pause()

            # A tendencia expirada deixa de alimentar o AI Director.
            emotion_trend = _get_current_emotion_trend(state)

            if game.state == Game.PLAYING and emotion_trend is not None:
                director_emotion = emotion_trend.as_director_input()
                game.record_playing_emotion(director_emotion)

                game_context = game.get_director_context()
                adaptation = ai_director.update(
                    context=game_context,
                    emotion=director_emotion,
                    dt=dt,
                )

                game.record_director_debug(
                    director_state=ai_director.get_state(),
                    adaptation=adaptation,
                )

                if adaptation is not None:
                    game.apply_adaptation(adaptation)

            # O Game atualiza mesmo sem camera, FER ou tendencia emocional.
            game.update(dt=dt, input_state=input_state)
            game.render(screen)

            if state["fer_mode"] == FERMode.SELECTING_FACE:
                render_face_selection_overlay(
                    screen, state["preview"], state["status_message"]
                )

            render_fer_status(
                screen, state["status_message"], state["status_until"]
            )
            pygame.display.flip()
            state["rendered_selection_active"] = (
                state["fer_mode"] == FERMode.SELECTING_FACE
            )
            state["rendered_preview"] = state["preview"]

            # O worker pode terminar por falha. A aplicacao principal continua.
            if worker_thread is not None and not worker_thread.is_alive():
                state["worker_finished"] = True

    finally:
        # Solicita parada e aguarda o encerramento na propria thread emocional.
        fer_stop_event.set()

        if worker_thread is not None and worker_thread.is_alive():
            worker_thread.join(timeout=10.0)
            if worker_thread.is_alive():
                print(
                    "AVISO: a thread emocional nao encerrou dentro do limite de 10 segundos."
                )

        if pygame_initialized:
            pygame.quit()


if __name__ == "__main__":
    main()
