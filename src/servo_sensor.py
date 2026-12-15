"""
Descarte de la Estación 2 sincronizado con un sensor ultrasónico HC-SR04 junto a la barrera.

Problema: cuando la IA califica una naranja como mala, delante de ella todavía va otra naranja
(normalmente buena) que no ha pasado la barrera. Si el servo se mueve de inmediato desvía la
buena. Por eso el servo espera a que el sensor vea PASAR una fruta (la de adelante) y recién
entonces actúa: la siguiente en llegar a la barrera es la mala.

Regla general (cola de frutas malas pendientes):
  - Cada naranja mala queda pendiente esperando `pasadas` frutas por el sensor (por defecto 1).
  - Cada vez que el sensor ve pasar una fruta se descuenta una pasada a todas las pendientes.
  - Por cada pasada se suelta como máximo UNA mala (en el orden en que se calificaron).

Dos (o más) malas seguidas:
  - La segunda mala no puede soltarse en la misma pasada que la primera: queda esperando una
    pasada más que la de adelante (la pasada de la primera mala).
  - Modo barrera: al soltar la primera, si la siguiente mala se suelta en la próxima pasada, la
    barrera NO vuelve a reposo: queda cruzada hasta que pase la primera mala (y así en cadena).
    Recién con la última mala de la racha corre el tiempo normal `barrier_sec` y vuelve a reposo.
    Como seguridad, una barrera en cadena no queda cerrada más de `chain_max_sec`.
  - Modo golpe: un golpe por cada mala, cada uno después de pasar la fruta de adelante. Si la
    paleta sigue extendida por el golpe anterior, retrocede a reposo y vuelve a golpear.

Modo golpe (configuración de planta): `action_delay_sec` (1 s) después de la pasada, la paleta
salta de reposo (180°) al ángulo de descarte (90°) de una vez, empujando la fruta; queda ahí
`hit_sec` (2 s) y vuelve a reposo.

Si una mala espera más de `timeout_sec` sin que el sensor vea pasar nada (sensor tapado,
desconectado, cinta detenida...), se descarta igual y se avisa en el log.

Conexiones (BCM): TRIG -> GPIO23 (pin 16), ECHO -> GPIO24 (pin 18) con divisor de voltaje.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
import argparse
import os
import statistics
import threading
import time

from src.servo_deflector import DeflectorController, _env_float, _env_int

try:
    import lgpio
    HAS_LGPIO = True
except ImportError:
    lgpio = None  # type: ignore[assignment]
    HAS_LGPIO = False


DEFAULT_TRIG_PIN = 23
DEFAULT_ECHO_PIN = 24
DEFAULT_MIN_CM = 10.0          # bajo esto es zona ciega / ruido del HC-SR04
DEFAULT_MAX_CM = 25.0          # debe ser menor que la distancia al fondo (pared opuesta de la cinta)
DEFAULT_PASSES = 1             # frutas que deben pasar antes de descartar la mala
DEFAULT_EVENT = "salida"       # "salida": la fruta terminó de pasar | "entrada": apenas aparece
DEFAULT_ACTION_DELAY_SEC = 0.0 # retardo extra entre la pasada y el movimiento del servo
DEFAULT_TIMEOUT_SEC = 60.0     # una mala que espera más que esto se descarta igual
DEFAULT_CHAIN_MAX_SEC = 15.0   # máximo que la barrera queda cerrada esperando la siguiente mala
DEFAULT_POLL_SEC = 0.05
DEFAULT_EXIT_READINGS = 2      # lecturas seguidas fuera de rango para dar la fruta por pasada
DEFAULT_MOTION_CM = 3.0        # cuánto más cerca que el fondo debe estar algo para contar como fruta
DEFAULT_SETTLE_SEC = 2.0       # segundos quieto para que una lectura pase a ser el fondo estático
EVENTS = ("salida", "entrada")


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "si", "sí", "on")


# --- Sensor -------------------------------------------------------------------------------

class UltrasonicSensor:
    """HC-SR04 medido con alertas de lgpio: el kernel marca la hora de cada flanco de ECHO,
    así la medición no depende de que Python esté atento justo a tiempo."""

    NO_ECHO_US = 30000  # pulsos más largos (~59 ms en clones) = no hubo eco

    def __init__(self, trig: int = DEFAULT_TRIG_PIN, echo: int = DEFAULT_ECHO_PIN):
        if not HAS_LGPIO:
            raise RuntimeError("lgpio no está instalado (apt install python3-lgpio)")
        self.trig, self.echo = trig, echo
        self.h = lgpio.gpiochip_open(0)
        lgpio.gpio_claim_output(self.h, trig, 0)
        lgpio.gpio_claim_alert(self.h, echo, lgpio.BOTH_EDGES)
        self._rise_ns: Optional[int] = None
        self._pulse_us: Optional[float] = None
        self._ready = threading.Event()
        self._cb = lgpio.callback(self.h, echo, lgpio.BOTH_EDGES, self._edge)

    def _edge(self, _chip, _gpio, level, tick_ns) -> None:
        if level == 1:
            self._rise_ns = tick_ns
        elif level == 0 and self._rise_ns is not None:
            self._pulse_us = (tick_ns - self._rise_ns) / 1000.0
            self._rise_ns = None
            self._ready.set()

    def _read_once_cm(self) -> Optional[float]:
        # Si ECHO sigue alto por un "sin eco" anterior, esperar a que baje
        t0 = time.monotonic()
        while lgpio.gpio_read(self.h, self.echo) == 1:
            if time.monotonic() - t0 > 0.3:
                return None
            time.sleep(0.002)
        self._ready.clear()
        self._rise_ns = None
        self._pulse_us = None
        lgpio.gpio_write(self.h, self.trig, 1)
        time.sleep(0.00001)
        lgpio.gpio_write(self.h, self.trig, 0)
        if not self._ready.wait(0.1) or self._pulse_us is None:
            return None
        if self._pulse_us > self.NO_ECHO_US:
            return None
        return self._pulse_us / 58.0

    def read_cm(self, samples: int = 3) -> Optional[float]:
        """Mediana de varias lecturas; None si la mayoría no tuvo eco."""
        readings = []
        for _ in range(samples):
            cm = self._read_once_cm()
            if cm is not None:
                readings.append(cm)
            time.sleep(0.01)
        if len(readings) <= samples // 2:
            return None
        return statistics.median(readings)

    def close(self) -> None:
        try:
            self._cb.cancel()
        finally:
            lgpio.gpiochip_close(self.h)


class SimulatedSensor:
    """Sensor sin hardware: siempre "vacío". Las pasadas se simulan con `simulate_pass()`."""

    def read_cm(self, samples: int = 3) -> Optional[float]:
        return None

    def close(self) -> None:
        pass


class PassDetector:
    """
    Convierte lecturas de distancia en eventos "pasó una fruta", detectando sólo MOVIMIENTO.

    El detector aprende el fondo estático (lo que el sensor ve cuando nada se mueve: la pared
    opuesta, un soporte, o "nada" si no hay eco en el rango). Una lectura que se mantiene estable
    `settle_sec` segundos pasa a ser el fondo. Hay fruta sólo cuando la lectura queda al menos
    `motion_cm` más cerca que ese fondo, así un objeto quieto frente al sensor nunca cuenta.
    Si algo se detiene frente al sensor, tras `settle_sec` se absorbe como fondo (sin contar
    pasada). Mientras el fondo no se ha aprendido (al arrancar) no se detecta nada.

    Sólo se consideran lecturas en [min_cm, max_cm]; las demás equivalen a "nada al frente".
    Se da por pasada tras `exit_readings` lecturas seguidas sin fruta (evita contar una fruta dos
    veces por una lectura perdida).
    """

    FAR = float("inf")  # "nada al frente": sin eco o fuera de [min_cm, max_cm]

    def __init__(self, min_cm: float, max_cm: float, event: str = DEFAULT_EVENT,
                 exit_readings: int = DEFAULT_EXIT_READINGS,
                 motion_cm: float = DEFAULT_MOTION_CM, settle_sec: float = DEFAULT_SETTLE_SEC,
                 clock: Callable[[], float] = time.monotonic):
        self.min_cm, self.max_cm = min_cm, max_cm
        self.event = event
        self.exit_readings = max(1, int(exit_readings))
        self.motion_cm = max(0.5, float(motion_cm))
        self.settle_sec = max(0.0, float(settle_sec))
        self._clock = clock
        self.present = False
        self.baseline: Optional[float] = None   # fondo aprendido (FAR = nada en rango)
        self._absent_streak = 0
        self._stable_ref: Optional[float] = None
        self._stable_since = 0.0
        self._stable_vals: List[float] = []

    def _value(self, distance_cm: Optional[float]) -> float:
        if distance_cm is None or not (self.min_cm <= distance_cm <= self.max_cm):
            return self.FAR
        return float(distance_cm)

    def _similar(self, a: float, b: float) -> bool:
        if a == self.FAR or b == self.FAR:
            return a == b
        return abs(a - b) <= self.motion_cm / 2

    def _learn(self, value: float, now: float) -> bool:
        """Acumula lecturas estables; True si el fondo se (re)aprendió en esta lectura."""
        if self._stable_ref is None or not self._similar(value, self._stable_ref):
            self._stable_ref, self._stable_since, self._stable_vals = value, now, [value]
        else:
            self._stable_vals.append(value)
            if len(self._stable_vals) > 200:
                self._stable_vals = self._stable_vals[-200:]
        if now - self._stable_since < self.settle_sec:
            return False
        new = self.FAR if value == self.FAR else statistics.median(self._stable_vals)
        changed = self.baseline is None or not self._similar(new, self.baseline)
        self.baseline = new
        return changed

    def update(self, distance_cm: Optional[float], now: Optional[float] = None) -> bool:
        """Procesa una lectura; True si en esta lectura se completó una pasada."""
        now = self._clock() if now is None else now
        value = self._value(distance_cm)
        if self._learn(value, now) and self.present:
            # Lo que estaba "presente" se quedó quieto: es parte del fondo, no una pasada
            self.present = False
            self._absent_streak = 0
            return False
        near = (self.baseline is not None and value != self.FAR
                and value <= self.baseline - self.motion_cm)
        if near:
            self._absent_streak = 0
            if not self.present:
                self.present = True
                return self.event == "entrada"
            return False
        if self.present:
            self._absent_streak += 1
            if self._absent_streak >= self.exit_readings:
                self.present = False
                self._absent_streak = 0
                return self.event == "salida"
        return False


# --- Descarte sincronizado con el sensor --------------------------------------------------

@dataclass(frozen=True)
class SensorConfig:
    passes: int = DEFAULT_PASSES
    mode: str = "barrera"                 # "barrera" o "golpe" (igual que servo_timing)
    barrier_sec: float = 1.5
    hit_sec: float = 0.35
    action_delay_sec: float = DEFAULT_ACTION_DELAY_SEC
    timeout_sec: float = DEFAULT_TIMEOUT_SEC
    chain_max_sec: float = DEFAULT_CHAIN_MAX_SEC


@dataclass
class _PendingFruit:
    number: int
    remaining: int
    created: float


class SensorGatedDeflector:
    """
    Reemplaza al `DeflectorController` en el listener: las naranjas malas quedan en cola y el
    servo se mueve cuando el sensor ve pasar la fruta de adelante. Expone `evaluate_prediction()`
    y `close()` igual que el controlador. `on_pass()` se puede llamar a mano (pruebas/simulación).
    """

    uses_reference_time = False

    def __init__(
        self,
        deflector: DeflectorController,
        config: Optional[SensorConfig] = None,
        sensor=None,
        detector: Optional[PassDetector] = None,
        poll_sec: float = DEFAULT_POLL_SEC,
        verbose: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.deflector = deflector
        self.config = config or SensorConfig()
        self.sensor = sensor
        self.detector = detector
        self.poll_sec = poll_sec
        self.verbose = verbose
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: List[_PendingFruit] = []
        self._counter = 0
        self._chain_open = False
        self._closed = False
        self._timers: set = set()
        self.passes_seen = 0
        self.fired = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if sensor is not None and detector is not None:
            self._thread = threading.Thread(target=self._sensor_loop, name="SensorPasadas", daemon=True)
            self._thread.start()

    @property
    def is_simulated(self) -> bool:
        return self.deflector.is_simulated

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[SERVO-SENSOR] {msg}", flush=True)

    # -- calificaciones --
    def evaluate_prediction(self, predicted_class: str, confidence: float = 1.0, **_ignored) -> Dict[str, Any]:
        conf = float(confidence)
        if conf > 1.0:
            conf = conf / 100.0
        cfg = self.deflector.config
        is_reject_class = predicted_class in cfg.reject_classes
        should_reject = is_reject_class and conf >= cfg.min_confidence
        result: Dict[str, Any] = {
            "triggered": should_reject,
            "action": "accept",
            "predicted_class": predicted_class,
            "confidence": round(conf, 4),
            "simulated": self.deflector.is_simulated,
        }
        if not should_reject:
            result["action"] = "ignored_low_conf" if is_reject_class else "accept"
            return result

        with self._lock:
            if self._closed:
                result["action"] = "closed"
                return result
            self._counter += 1
            # Una mala nunca se suelta en la misma pasada que la mala de adelante
            remaining = max(1, self.config.passes)
            if self._pending:
                remaining = max(remaining, self._pending[-1].remaining + 1)
            fruit = _PendingFruit(self._counter, remaining, self._clock())
            self._pending.append(fruit)
            in_queue = len(self._pending)

        seguidas = f" ({in_queue} malas en cola)" if in_queue > 1 else ""
        self._log(f"Naranja NO APTA #{fruit.number}: espera {remaining} fruta(s) por el sensor{seguidas}.")
        result["action"] = "waiting_sensor"
        result["passes_to_wait"] = remaining
        result["queue_position"] = in_queue
        return result

    # -- pasadas --
    def on_pass(self) -> None:
        """El sensor vio pasar una fruta: descuenta y suelta como máximo una mala."""
        with self._lock:
            if self._closed:
                return
            self.passes_seen += 1
            for f in self._pending:
                f.remaining -= 1
            to_fire = None
            if self._pending and self._pending[0].remaining <= 0:
                to_fire = self._pending.pop(0)
            chain = bool(self._pending) and self._pending[0].remaining <= 1
            was_chain = self._chain_open
        if to_fire is None:
            if was_chain:
                # La barrera esperaba a la siguiente mala y pasó otra cosa: se suelta normal
                self._release_chain()
            return
        self._fire(to_fire, chain=chain, reason=f"pasó la fruta de adelante (pasada #{self.passes_seen})")

    def _release_chain(self) -> None:
        with self._lock:
            self._chain_open = False
        if self.config.mode == "barrera":
            self._log("Fin de cadena: barrera vuelve a reposo tras el tiempo normal.")
            self.deflector.block(self.config.barrier_sec, replace=True)

    def _fire(self, fruit: _PendingFruit, chain: bool, reason: str) -> None:
        delay = max(0.0, self.config.action_delay_sec)
        if delay > 0:
            timer = threading.Timer(delay, self._act, args=(fruit, chain, reason))
            timer.daemon = True
            with self._lock:
                if self._closed:
                    return
                self._timers.add(timer)
            timer.start()
        else:
            self._act(fruit, chain, reason)

    def _act(self, fruit: _PendingFruit, chain: bool, reason: str) -> None:
        with self._lock:
            self._timers.discard(threading.current_thread())
            if self._closed:
                return
            self.fired += 1
            self._chain_open = chain and self.config.mode == "barrera"
        if self.config.mode == "golpe":
            self._log(f"Golpe a NO APTA #{fruit.number}: {reason}.")
            self.deflector.strike(self.config.hit_sec)
        elif chain:
            self._log(f"Barrera para NO APTA #{fruit.number}: {reason}. Viene otra mala detrás: "
                      "la barrera se mantiene cerrada.")
            self.deflector.block(self.config.chain_max_sec, replace=True)
        else:
            self._log(f"Barrera para NO APTA #{fruit.number}: {reason}.")
            self.deflector.block(self.config.barrier_sec, replace=True)

    def check_timeouts(self) -> None:
        """Descarta igual las malas que esperaron demasiado sin pasadas del sensor."""
        now = self._clock()
        with self._lock:
            if self._closed or not self._pending:
                return
            head = self._pending[0]
            if now - head.created < self.config.timeout_sec:
                return
            self._pending.pop(0)
            # Las de atrás ahora esperan una pasada menos (la de esta mala ya no se cuenta aparte)
            for f in self._pending:
                f.remaining = max(1, f.remaining - 1)
            chain = bool(self._pending) and self._pending[0].remaining <= 1
        self._log(f"AVISO: NO APTA #{head.number} esperó {now - head.created:.0f}s sin pasadas del sensor; "
                  "se descarta igual (revisar sensor / cinta).")
        self._fire(head, chain=chain, reason="tiempo de espera agotado")

    def _sensor_loop(self) -> None:
        while not self._stop.is_set():
            try:
                distance = self.sensor.read_cm()
            except Exception as exc:  # un fallo de lectura no debe tumbar el servicio
                self._log(f"Error leyendo el sensor: {exc}")
                distance = None
            if self.detector.update(distance):
                self.on_pass()
            self.check_timeouts()
            self._stop.wait(self.poll_sec)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for timer in list(self._timers):
                timer.cancel()
            self._timers.clear()
            if self._pending:
                self._log(f"AVISO: se cierra con {len(self._pending)} naranja(s) mala(s) sin descartar.")
            self._pending.clear()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.sensor is not None:
            self.sensor.close()
        self.deflector.close()


# --- CLI ------------------------------------------------------------------------------

def add_sensor_cli_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Sensor ultrasónico en la barrera (HC-SR04)")
    group.add_argument("--sensor", action="store_true", default=_env_bool("SENSOR_ENABLED"),
                       help="Descarta la naranja mala recién cuando el sensor ve pasar la fruta de adelante "
                            "(tiene prioridad sobre --retardo-foto)")
    group.add_argument("--sensor-trig", type=int, default=_env_int("SENSOR_TRIG_PIN", DEFAULT_TRIG_PIN),
                       help=f"GPIO BCM de TRIG (por defecto {DEFAULT_TRIG_PIN})")
    group.add_argument("--sensor-echo", type=int, default=_env_int("SENSOR_ECHO_PIN", DEFAULT_ECHO_PIN),
                       help=f"GPIO BCM de ECHO, con divisor de voltaje (por defecto {DEFAULT_ECHO_PIN})")
    group.add_argument("--sensor-min-cm", type=float, default=_env_float("SENSOR_MIN_CM", DEFAULT_MIN_CM),
                       help=f"Distancia mínima en que se considera fruta (por defecto {DEFAULT_MIN_CM})")
    group.add_argument("--sensor-max-cm", type=float, default=_env_float("SENSOR_MAX_CM", DEFAULT_MAX_CM),
                       help=f"Distancia máxima en que se considera fruta (por defecto {DEFAULT_MAX_CM})")
    group.add_argument("--sensor-movimiento-cm", type=float,
                       default=_env_float("SENSOR_MOTION_CM", DEFAULT_MOTION_CM),
                       help="Cuánto más cerca que el fondo estático debe estar algo para contar como fruta "
                            f"(por defecto {DEFAULT_MOTION_CM})")
    group.add_argument("--sensor-reposo-seg", type=float,
                       default=_env_float("SENSOR_SETTLE_SEC", DEFAULT_SETTLE_SEC),
                       help="Segundos que una lectura debe quedar quieta para tomarla como fondo "
                            f"(por defecto {DEFAULT_SETTLE_SEC}); debe ser mayor que lo que tarda una fruta en pasar")
    group.add_argument("--sensor-pasadas", type=int, default=_env_int("SENSOR_PASSES", DEFAULT_PASSES),
                       help=f"Frutas que deben pasar por el sensor antes de descartar la mala (por defecto {DEFAULT_PASSES})")
    group.add_argument("--sensor-evento", choices=EVENTS,
                       default=(os.environ.get("SENSOR_EVENT", "").strip().lower() or DEFAULT_EVENT),
                       help="salida: cuenta la fruta cuando terminó de pasar | entrada: apenas aparece")
    group.add_argument("--sensor-retardo", type=float,
                       default=_env_float("SENSOR_ACTION_DELAY_SEC", DEFAULT_ACTION_DELAY_SEC),
                       help="Segundos entre la pasada y el movimiento del servo (por defecto 0)")
    group.add_argument("--sensor-timeout", type=float, default=_env_float("SENSOR_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC),
                       help=f"Si una mala espera más que esto sin pasadas, se descarta igual (por defecto {DEFAULT_TIMEOUT_SEC:.0f}s)")
    group.add_argument("--sensor-cadena-max", type=float,
                       default=_env_float("SENSOR_CHAIN_MAX_SEC", DEFAULT_CHAIN_MAX_SEC),
                       help="Con malas seguidas, máximo de segundos que la barrera queda cerrada esperando "
                            f"la siguiente (por defecto {DEFAULT_CHAIN_MAX_SEC:.0f})")


def build_pass_detector(args: argparse.Namespace) -> PassDetector:
    return PassDetector(
        args.sensor_min_cm, args.sensor_max_cm, event=args.sensor_evento,
        motion_cm=getattr(args, "sensor_movimiento_cm", DEFAULT_MOTION_CM),
        settle_sec=getattr(args, "sensor_reposo_seg", DEFAULT_SETTLE_SEC),
    )


def build_sensor_deflector(args: argparse.Namespace, deflector: Optional[DeflectorController],
                           verbose: bool = True):
    """Con --sensor envuelve el deflector con el sensor de pasadas; si no, devuelve None."""
    if deflector is None or not getattr(args, "sensor", False):
        return None
    if getattr(args, "servo_dry_run", False) or deflector.is_simulated:
        sensor = SimulatedSensor()
        print("[SERVO-SENSOR] Sensor en simulación (sin pasadas reales).", flush=True)
    else:
        try:
            sensor = UltrasonicSensor(args.sensor_trig, args.sensor_echo)
        except Exception as exc:
            print(f"[SERVO-SENSOR] ERROR: no se pudo abrir el HC-SR04 ({exc}). "
                  "Las malas se descartarán al agotar --sensor-timeout.", flush=True)
            sensor = SimulatedSensor()
    gated = SensorGatedDeflector(
        deflector,
        SensorConfig(
            passes=max(1, args.sensor_pasadas),
            mode=getattr(args, "servo_mode", "barrera"),
            barrier_sec=max(0.1, getattr(args, "barrier_sec", 1.5)),
            hit_sec=max(0.1, getattr(args, "hit_sec", 0.35)),
            action_delay_sec=max(0.0, args.sensor_retardo),
            timeout_sec=max(1.0, args.sensor_timeout),
            chain_max_sec=max(1.0, args.sensor_cadena_max),
        ),
        sensor=sensor,
        detector=build_pass_detector(args),
        verbose=verbose,
    )
    if verbose:
        print(f"[SERVO-SENSOR] Descarte tras {args.sensor_pasadas} fruta(s) por el sensor "
              f"(TRIG GPIO{args.sensor_trig}, ECHO GPIO{args.sensor_echo}, "
              f"rango {args.sensor_min_cm:.0f}-{args.sensor_max_cm:.0f} cm, sólo movimiento "
              f"(>= {args.sensor_movimiento_cm:.1f} cm sobre el fondo, fondo tras {args.sensor_reposo_seg:.1f}s quieto), "
              f"evento {args.sensor_evento}, "
              f"modo {getattr(args, 'servo_mode', 'barrera')}, retardo {args.sensor_retardo:.2f}s).", flush=True)
    return gated
