"""
Controlador de barrera deflectora con servomotor MG996R para Estación 2.
(OrangeQuality-AI - Raspberry Pi 5 / Edge)

Características:
1. Compatible con Raspberry Pi 5 mediante `gpiozero` + `lgpio` (sin depender de RPi.GPIO/pigpio).
2. Degradación elegante a modo simulación (`dry_run`) si no hay hardware GPIO o librería instalada.
3. Ejecución asíncrona en hilo de fondo para no bloquear la inferencia ni el handshake en RAM (/dev/shm).
4. Libera el pulso PWM (`detach()`) en reposo para evitar vibración y picos de consumo eléctrico.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple
import argparse
import os
import threading
import time

try:
    from gpiozero import AngularServo
    HAS_GPIOZERO = True
except ImportError:
    AngularServo = None  # type: ignore[assignment]
    HAS_GPIOZERO = False


DEFAULT_SERVO_PIN = 18
DEFAULT_REST_ANGLE = 180.0
DEFAULT_REJECT_ANGLE = 100.0
DEFAULT_HOLD_SEC = 1.2
DEFAULT_SETTLE_SEC = 0.45
DEFAULT_RETRACT_SEC = 0.3  # MG996R: ~0.2 s/60° -> tiempo para volver 90° a reposo antes de re-golpear
DEFAULT_MIN_PULSE_WIDTH = 0.0005  # 0.5 ms (MG996R 0°)
DEFAULT_MAX_PULSE_WIDTH = 0.0025  # 2.5 ms (MG996R 180°)
DEFAULT_REJECT_CLASSES: Tuple[str, ...] = ("mal_estado",)


def _clamp_angle(angle: float) -> float:
    return max(0.0, min(180.0, float(angle)))


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


class ServoBackend(Protocol):
    """Interfaz mínima compatible con `gpiozero.AngularServo` para hardware o simulación."""

    @property
    def angle(self) -> Optional[float]:
        ...

    @angle.setter
    def angle(self, value: Optional[float]) -> None:
        ...

    def detach(self) -> None:
        ...

    def close(self) -> None:
        ...


class SimulatedServoBackend:
    """Backend simulado para pruebas sin servomotor conectado o en PC de desarrollo."""

    def __init__(self, pin: int):
        self.pin = pin
        self._angle: Optional[float] = None
        self.closed = False
        self.history: list[Tuple[str, Optional[float]]] = []

    @property
    def angle(self) -> Optional[float]:
        return self._angle

    @angle.setter
    def angle(self, value: Optional[float]) -> None:
        self._angle = None if value is None else _clamp_angle(value)
        self.history.append(("angle", self._angle))

    def detach(self) -> None:
        self._angle = None
        self.history.append(("detach", None))

    def close(self) -> None:
        self._angle = None
        self.closed = True
        self.history.append(("close", None))


@dataclass(frozen=True)
class ServoConfig:
    """Configuración del servomotor MG996R y lógica de barrera deflectora."""

    pin: int = DEFAULT_SERVO_PIN
    rest_angle: float = DEFAULT_REST_ANGLE
    reject_angle: float = DEFAULT_REJECT_ANGLE
    hold_sec: float = DEFAULT_HOLD_SEC
    settle_sec: float = DEFAULT_SETTLE_SEC
    retract_sec: float = DEFAULT_RETRACT_SEC
    min_pulse_width: float = DEFAULT_MIN_PULSE_WIDTH
    max_pulse_width: float = DEFAULT_MAX_PULSE_WIDTH
    reject_classes: Tuple[str, ...] = DEFAULT_REJECT_CLASSES
    min_confidence: float = 0.0
    dry_run: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "rest_angle", _clamp_angle(self.rest_angle))
        object.__setattr__(self, "reject_angle", _clamp_angle(self.reject_angle))
        object.__setattr__(self, "hold_sec", max(0.1, float(self.hold_sec)))
        object.__setattr__(self, "settle_sec", max(0.05, float(self.settle_sec)))
        object.__setattr__(self, "retract_sec", max(0.05, float(self.retract_sec)))
        object.__setattr__(self, "min_confidence", max(0.0, min(1.0, float(self.min_confidence))))


class DeflectorController:
    """
    Controla la barrera deflectora de naranjas no aptas mediante un hilo dedicado.

    Cuando se detecta una clase de rechazo (`mal_estado`), mueve el MG996R al ángulo
    de descarte durante `hold_sec` (extendiendo el tiempo si llega otra naranja mala
    en ráfaga) y luego regresa al ángulo de reposo liberando el pulso PWM.
    """

    def __init__(
        self,
        config: Optional[ServoConfig] = None,
        backend: Optional[ServoBackend] = None,
        center_on_init: bool = True,
        verbose: bool = True,
    ):
        self.config = config or ServoConfig()
        self.verbose = verbose
        self.is_simulated = False
        self.backend: ServoBackend = self._init_backend(backend)

        self._cond = threading.Condition()
        self._stop_requested = False
        self._reject_until: Optional[float] = None
        self._is_rejecting = False
        self._busy = False
        # Golpe pedido mientras la paleta ya está extendida: hay que retroceder y volver a golpear
        self._restrike_hold: Optional[float] = None
        self.trigger_count = 0

        if center_on_init:
            self._move_and_detach(self.config.rest_angle, label="POSICIÓN INICIAL (PASO LIBRE)")

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="ServoDeflectorWorker",
            daemon=True,
        )
        self._worker.start()

    def _init_backend(self, custom_backend: Optional[ServoBackend]) -> ServoBackend:
        if custom_backend is not None:
            return custom_backend

        if self.config.dry_run:
            self.is_simulated = True
            self._log(f"Modo simulación activo (dry-run) en GPIO {self.config.pin}.")
            return SimulatedServoBackend(self.config.pin)

        if not HAS_GPIOZERO or AngularServo is None:
            self.is_simulated = True
            self._log(
                "AVISO: 'gpiozero' no está disponible. Usando modo simulación (dry-run)."
            )
            return SimulatedServoBackend(self.config.pin)

        try:
            servo = AngularServo(
                self.config.pin,
                min_angle=0,
                max_angle=180,
                min_pulse_width=self.config.min_pulse_width,
                max_pulse_width=self.config.max_pulse_width,
                initial_angle=None,
            )
            self._log(
                f"MG996R listo en GPIO {self.config.pin} "
                f"(reposo={self.config.rest_angle:.0f}°, descarte={self.config.reject_angle:.0f}°)."
            )
            return servo
        except Exception as exc:
            self.is_simulated = True
            self._log(
                f"AVISO: No se pudo inicializar GPIO {self.config.pin} ({exc}). "
                "Cambiando a modo simulación."
            )
            return SimulatedServoBackend(self.config.pin)

    def _log(self, msg: str) -> None:
        if self.verbose:
            tag = "[SERVO-SIM]" if self.is_simulated else "[SERVO]"
            print(f"{tag} {msg}")

    def _move_to(self, angle: float, label: str = "") -> None:
        target = _clamp_angle(angle)
        suffix = f" -> {label}" if label else ""
        self._log(f"Moviendo a {target:.0f}°{suffix}")
        self.backend.angle = target

    def _move_and_detach(self, angle: float, label: str = "") -> None:
        self._move_to(angle, label=label)
        time.sleep(self.config.settle_sec)
        self.backend.detach()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop_requested and self._reject_until is None:
                    self._busy = False
                    self._cond.notify_all()
                    self._cond.wait()

                if self._stop_requested:
                    self._busy = False
                    self._cond.notify_all()
                    return

                self._busy = True
                deadline = self._reject_until
                should_open = not self._is_rejecting
                self._is_rejecting = True

            if should_open:
                self._move_to(self.config.reject_angle, label="DESCARTE (NO APTA)")

            # Esperar hasta que expire el tiempo de apertura (permite extensiones por ráfagas)
            while True:
                restrike_hold: Optional[float] = None
                with self._cond:
                    if self._stop_requested:
                        self._is_rejecting = False
                        self._reject_until = None
                        self._restrike_hold = None
                        self._busy = False
                        self._cond.notify_all()
                        return
                    if self._restrike_hold is not None:
                        restrike_hold, self._restrike_hold = self._restrike_hold, None
                    else:
                        deadline = self._reject_until
                        if deadline is None:
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            self._reject_until = None
                            break
                        self._cond.wait(timeout=remaining)
                        continue

                # Llegó otro golpe con la paleta extendida: retroceder y golpear de nuevo
                self._move_to(self.config.rest_angle, label="RETROCESO PARA NUEVO GOLPE")
                time.sleep(self.config.retract_sec)
                self._move_to(self.config.reject_angle, label="GOLPE (NO APTA)")
                with self._cond:
                    self._reject_until = time.monotonic() + restrike_hold

            # Volver a posición neutra (paso libre)
            self._move_to(self.config.rest_angle, label="REPOSO (APTA)")
            with self._cond:
                self._is_rejecting = False
                if self._restrike_hold is not None:
                    # El golpe llegó justo mientras volvía: ya está en reposo, golpea en el próximo ciclo
                    self._reject_until = time.monotonic() + self._restrike_hold
                    self._restrike_hold = None
                # Esperar asentamiento antes de soltar PWM, pero abortar espera si llega nuevo rechazo
                self._cond.wait(timeout=self.config.settle_sec)
                if self._reject_until is None and not self._stop_requested:
                    self.backend.detach()

    def trigger_reject(self, hold_sec: Optional[float] = None) -> None:
        """Activa o extiende de forma asíncrona la posición de descarte."""
        self._trigger_now(hold_sec)

    def strike(self, hold_sec: Optional[float] = None) -> None:
        """
        Golpe inmediato: salta del reposo al ángulo de descarte, se queda `hold_sec` segundos y
        vuelve a reposo. Si la paleta ya estaba extendida (otra mala hace poco), retrocede a reposo
        y vuelve a golpear, para que la nueva fruta reciba un golpe y no choque con la paleta quieta.
        """
        self._log("GOLPE a fruta no apta")
        duration = self.config.hold_sec if hold_sec is None else max(0.1, float(hold_sec))
        with self._cond:
            if self._stop_requested:
                return
            if self._is_rejecting:
                self._restrike_hold = duration
                self._busy = True
                self.trigger_count += 1
                self._cond.notify_all()
                return
        self._trigger_now(duration, replace=True)

    def block(self, hold_sec: Optional[float] = None, replace: bool = False) -> None:
        """
        Barrera: se cruza en diagonal `hold_sec` segundos (se extiende si llega otra) y vuelve.
        Con `replace=True` el plazo queda en exactamente `hold_sec` desde ahora, aunque acorte
        uno anterior más largo (lo usa el sensor para soltar una barrera mantenida en cadena).
        """
        self._log("BARRERA en diagonal: desviando fruta no apta")
        self._trigger_now(hold_sec, replace=replace)

    def _trigger_now(self, hold_sec: Optional[float] = None, replace: bool = False) -> None:
        """Activa o extiende de forma asíncrona la posición de descarte."""
        duration = self.config.hold_sec if hold_sec is None else max(0.1, float(hold_sec))
        with self._cond:
            if self._stop_requested:
                return
            new_deadline = time.monotonic() + duration
            if replace or self._reject_until is None or new_deadline > self._reject_until:
                self._reject_until = new_deadline
            self._busy = True
            self.trigger_count += 1
            self._cond.notify_all()

    def evaluate_prediction(
        self,
        predicted_class: str,
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Evalúa una predicción de calidad y acciona la barrera si no es apta.

        Retorna un resumen estructurado del estado de actuación.
        """
        conf = float(confidence)
        if conf > 1.0:
            conf = conf / 100.0

        is_reject_class = predicted_class in self.config.reject_classes
        if is_reject_class and conf >= self.config.min_confidence:
            self.trigger_reject()
            return {
                "triggered": True,
                "action": "reject",
                "predicted_class": predicted_class,
                "confidence": round(conf, 4),
                "target_angle": self.config.reject_angle,
                "simulated": self.is_simulated,
            }

        action = "ignored_low_conf" if is_reject_class else "accept"
        return {
            "triggered": False,
            "action": action,
            "predicted_class": predicted_class,
            "confidence": round(conf, 4),
            "target_angle": self.config.rest_angle,
            "simulated": self.is_simulated,
        }

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Espera a que la barrera complete su ciclo y vuelva a reposo."""
        expire = time.monotonic() + timeout
        with self._cond:
            while (self._busy or self._reject_until is not None or self._is_rejecting
                   or self._restrike_hold is not None):
                remaining = expire - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def test_cycle(self) -> None:
        """Ejecuta un ciclo completo síncrono de prueba de la barrera."""
        self._log("Iniciando ciclo de prueba de barrera...")
        self._trigger_now()
        self.wait_idle(timeout=self.config.hold_sec + self.config.settle_sec + 2.0)
        self._log("Ciclo de prueba completado.")

    def close(self) -> None:
        """Detiene el trabajador en segundo plano y libera el pin GPIO de forma segura."""
        with self._cond:
            was_rejecting = self._is_rejecting or self._reject_until is not None
            self._stop_requested = True
            self._reject_until = None
            self._restrike_hold = None
            self._cond.notify_all()

        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

        try:
            if was_rejecting:
                self._move_and_detach(self.config.rest_angle, label="CIERRE SEGURO")
            else:
                self.backend.detach()
        finally:
            self.backend.close()


class StreamRejectDebouncer:
    """
    Filtro anti-rebote para flujos de video continuos (`inference.py`).
    Requiere N cuadros seguidos clasificados como rechazo y respeta enfriamiento.
    """

    def __init__(
        self,
        consecutive_frames: int = 3,
        min_confidence: float = 0.65,
        cooldown_sec: float = 1.5,
        reject_classes: Tuple[str, ...] = DEFAULT_REJECT_CLASSES,
    ):
        self.consecutive_frames = max(1, int(consecutive_frames))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.reject_classes = reject_classes
        self._streak = 0
        self._last_trigger_ts = -1e9

    def should_trigger(self, predicted_class: str, confidence: float) -> bool:
        now = time.monotonic()
        if (now - self._last_trigger_ts) < self.cooldown_sec:
            self._streak = 0
            return False

        conf = float(confidence)
        if conf > 1.0:
            conf = conf / 100.0

        if predicted_class in self.reject_classes and conf >= self.min_confidence:
            self._streak += 1
        else:
            self._streak = 0
            return False

        if self._streak >= self.consecutive_frames:
            self._streak = 0
            self._last_trigger_ts = now
            return True
        return False


def add_servo_cli_args(
    parser: argparse.ArgumentParser,
    enabled_by_default: bool = True,
) -> None:
    """Agrega argumentos estándar del servomotor MG996R a un ArgumentParser."""
    group = parser.add_argument_group("Servomotor Barrera Deflectora (MG996R)")
    if enabled_by_default:
        group.add_argument(
            "--no-servo",
            action="store_true",
            help="Desactiva el control de barrera deflectora MG996R",
        )
    else:
        group.add_argument(
            "--servo",
            action="store_true",
            help="Activa el control de barrera deflectora MG996R en flujo de cámara",
        )
    group.add_argument(
        "--servo-pin",
        type=int,
        default=_env_int("SERVO_GPIO_PIN", DEFAULT_SERVO_PIN),
        help=f"Pin GPIO BCM de señal PWM (por defecto {DEFAULT_SERVO_PIN}, Pin físico 12)",
    )
    group.add_argument(
        "--servo-rest-angle",
        type=float,
        default=_env_float("SERVO_REST_ANGLE", DEFAULT_REST_ANGLE),
        help=f"Ángulo de reposo / naranja apta (por defecto {DEFAULT_REST_ANGLE}°)",
    )
    group.add_argument(
        "--servo-reject-angle",
        type=float,
        default=_env_float("SERVO_REJECT_ANGLE", DEFAULT_REJECT_ANGLE),
        help=f"Ángulo de descarte / naranja no apta (por defecto {DEFAULT_REJECT_ANGLE}°)",
    )
    group.add_argument(
        "--servo-hold-sec",
        type=float,
        default=_env_float("SERVO_HOLD_SEC", DEFAULT_HOLD_SEC),
        help=f"Segundos que mantiene abierta la barrera de descarte (por defecto {DEFAULT_HOLD_SEC}s)",
    )
    group.add_argument(
        "--servo-retract-sec",
        type=float,
        default=_env_float("SERVO_RETRACT_SEC", DEFAULT_RETRACT_SEC),
        help="En modo golpe, segundos para retroceder a reposo antes de volver a golpear "
             f"cuando llegan malas seguidas (por defecto {DEFAULT_RETRACT_SEC}s)",
    )
    group.add_argument(
        "--servo-min-conf",
        type=float,
        default=_env_float("SERVO_MIN_CONF", 0.0),
        help="Confianza mínima [0.0-1.0] para activar descarte (por defecto 0.0)",
    )
    group.add_argument(
        "--servo-dry-run",
        action="store_true",
        help="Simula los movimientos del servomotor en consola sin usar GPIO",
    )


def build_deflector_from_args(
    args: argparse.Namespace,
    enabled_by_default: bool = True,
    verbose: bool = True,
) -> Optional[DeflectorController]:
    """Construye un `DeflectorController` a partir de argumentos CLI."""
    if enabled_by_default:
        if getattr(args, "no_servo", False):
            return None
    else:
        if not getattr(args, "servo", False):
            return None

    cfg = ServoConfig(
        pin=args.servo_pin,
        rest_angle=args.servo_rest_angle,
        reject_angle=args.servo_reject_angle,
        hold_sec=args.servo_hold_sec,
        retract_sec=getattr(args, "servo_retract_sec", DEFAULT_RETRACT_SEC),
        min_confidence=args.servo_min_conf,
        dry_run=bool(getattr(args, "servo_dry_run", False)),
    )
    return DeflectorController(config=cfg, verbose=verbose)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prueba independiente de barrera deflectora MG996R (Estación 2)"
    )
    parser.add_argument(
        "--pin",
        type=int,
        default=_env_int("SERVO_GPIO_PIN", DEFAULT_SERVO_PIN),
        help=f"Pin GPIO BCM de señal PWM (por defecto {DEFAULT_SERVO_PIN})",
    )
    parser.add_argument(
        "--rest-angle",
        type=float,
        default=_env_float("SERVO_REST_ANGLE", DEFAULT_REST_ANGLE),
        help=f"Ángulo de reposo en grados (por defecto {DEFAULT_REST_ANGLE})",
    )
    parser.add_argument(
        "--reject-angle",
        type=float,
        default=_env_float("SERVO_REJECT_ANGLE", DEFAULT_REJECT_ANGLE),
        help=f"Ángulo de descarte en grados (por defecto {DEFAULT_REJECT_ANGLE})",
    )
    parser.add_argument(
        "--hold-sec",
        type=float,
        default=_env_float("SERVO_HOLD_SEC", DEFAULT_HOLD_SEC),
        help=f"Tiempo de apertura en segundos (por defecto {DEFAULT_HOLD_SEC})",
    )
    parser.add_argument(
        "--angle",
        type=float,
        default=None,
        help="Mueve el servo a un ángulo específico (0-180) y suelta PWM",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Ejecuta un ciclo completo de descarte (reposo -> descarte -> reposo)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ejecuta en modo simulación sin requerir servomotor conectado",
    )
    args = parser.parse_args()

    cfg = ServoConfig(
        pin=args.pin,
        rest_angle=args.rest_angle,
        reject_angle=args.reject_angle,
        hold_sec=args.hold_sec,
        dry_run=args.dry_run,
    )
    controller = DeflectorController(config=cfg, center_on_init=(args.angle is None))
    try:
        if args.angle is not None:
            controller._move_and_detach(args.angle, label="PRUEBA MANUAL")
        else:
            controller.test_cycle()
    except KeyboardInterrupt:
        print("\n[SERVO] Prueba interrumpida por el usuario.")
    finally:
        controller.close()


if __name__ == "__main__":
    main()
