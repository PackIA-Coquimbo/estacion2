"""
Momento del descarte de la Estación 2 (sin sensor de presencia).

La cinta avanza a velocidad constante, así que una naranja tarda siempre lo mismo en ir de
la cámara a la barrera:

    PHOTO_DELAY_SEC = distancia cámara -> barrera / velocidad de la cinta

`PhotoTimedDeflector` mueve el servo ese tiempo después de la FOTO de la naranja (no después
de calificarla), así lo que tarde la IA no corre el momento del descarte.

Modos de descarte:
    barrera (por defecto): se cruza en diagonal sobre la cinta `barrier_sec`; la fruta resbala
                           por la barrera hacia el costado. Luego vuelve a reposo.
    golpe:                 va al ángulo de descarte solo `hit_sec` y vuelve (empuja la fruta).

Si llegan varias naranjas malas seguidas, la barrera se mantiene cerrada hasta que pase la última.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import argparse
import os
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.servo_deflector import DeflectorController, _env_float  # noqa: E402


DEFAULT_PHOTO_DELAY_SEC = 2.0   # Foto -> mover el servo
DEFAULT_MODE = "barrera"        # "barrera" (desvío en diagonal) o "golpe"
DEFAULT_BARRIER_SEC = 1.5       # Tiempo que la barrera queda cruzada en diagonal
DEFAULT_HIT_SEC = 0.35          # Tiempo que el servo queda extendido en modo golpe
MODES = ("barrera", "golpe")


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "si", "sí", "on")


@dataclass(frozen=True)
class TimingConfig:
    photo_delay_sec: float = DEFAULT_PHOTO_DELAY_SEC
    mode: str = DEFAULT_MODE
    barrier_sec: float = DEFAULT_BARRIER_SEC
    hit_sec: float = DEFAULT_HIT_SEC

    @property
    def action_sec(self) -> float:
        """Segundos que el servo queda en el ángulo de descarte según el modo."""
        return self.hit_sec if self.mode == "golpe" else self.barrier_sec


class PhotoTimedDeflector:
    """
    Reemplaza al `DeflectorController` en el listener: en vez de mover el servo apenas llega la
    calificación, lo mueve `photo_delay_sec` después del instante de la foto (`reference_time`,
    reloj `time.monotonic`). Expone `evaluate_prediction()` y `close()` igual que el controlador.
    """

    uses_reference_time = True

    def __init__(
        self,
        deflector: DeflectorController,
        config: Optional[TimingConfig] = None,
        verbose: bool = True,
    ):
        self.deflector = deflector
        self.config = config or TimingConfig()
        self.verbose = verbose
        self._lock = threading.Lock()
        self._timers: set = set()
        self._closed = False
        self.hits_scheduled = 0

    @property
    def is_simulated(self) -> bool:
        return self.deflector.is_simulated

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[SERVO-TIEMPO] {msg}", flush=True)

    def evaluate_prediction(
        self,
        predicted_class: str,
        confidence: float = 1.0,
        reference_time: Optional[float] = None,
    ) -> Dict[str, Any]:
        conf = float(confidence)
        if conf > 1.0:
            conf = conf / 100.0
        cfg = self.deflector.config
        is_reject_class = predicted_class in cfg.reject_classes
        should_hit = is_reject_class and conf >= cfg.min_confidence
        result: Dict[str, Any] = {
            "triggered": should_hit,
            "action": "accept",
            "predicted_class": predicted_class,
            "confidence": round(conf, 4),
            "photo_delay_sec": self.config.photo_delay_sec,
            "simulated": self.deflector.is_simulated,
        }
        if not should_hit:
            result["action"] = "ignored_low_conf" if is_reject_class else "accept"
            return result

        ref = time.monotonic() if reference_time is None else float(reference_time)
        wait = ref + self.config.photo_delay_sec - time.monotonic()
        what = "barrera en diagonal" if self.config.mode == "barrera" else "golpe"
        if wait < 0:
            # La calificación llegó después del momento previsto: se actúa ya y se avisa
            self._log(f"AVISO: calificación tarde por {-wait:.2f}s; {what} inmediato "
                      "(la naranja puede haber pasado la barrera).")
            result["late_sec"] = round(-wait, 3)
        else:
            self._log(f"Naranja NO APTA: {what} en {wait:.2f}s.")
        result["action"] = "scheduled_barrier" if self.config.mode == "barrera" else "scheduled_hit"
        result["wait_sec"] = round(max(0.0, wait), 3)
        self._schedule_hit(max(0.0, wait))
        return result

    def _schedule_hit(self, wait: float) -> None:
        timer = threading.Timer(wait, self._do_hit)
        timer.daemon = True
        with self._lock:
            if self._closed:
                return
            self._timers.add(timer)
            self.hits_scheduled += 1
        timer.start()

    def _do_hit(self) -> None:
        with self._lock:
            self._timers.discard(threading.current_thread())
            if self._closed:
                return
        if self.config.mode == "golpe":
            self.deflector.strike(self.config.hit_sec)
        else:
            self.deflector.block(self.config.barrier_sec)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for timer in list(self._timers):
                timer.cancel()
            self._timers.clear()
        self.deflector.close()


# --- CLI ------------------------------------------------------------------------------

def add_timing_cli_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Momento del descarte (retardo desde la foto)")
    group.add_argument(
        "--retardo-foto",
        action="store_true",
        default=_env_bool("PHOTO_DELAY_ENABLED"),
        help="Mueve el servo --photo-delay-sec segundos después de la foto de la naranja "
             "(si no, apenas termina la calificación)",
    )
    group.add_argument("--photo-delay-sec", type=float,
                       default=_env_float("PHOTO_DELAY_SEC", DEFAULT_PHOTO_DELAY_SEC),
                       help="Segundos entre la foto y el paso de la naranja por la barrera "
                            f"(distancia cámara->barrera / velocidad cinta; por defecto {DEFAULT_PHOTO_DELAY_SEC})")
    group.add_argument("--servo-mode", choices=MODES,
                       default=(os.environ.get("SERVO_MODE", "").strip().lower() or DEFAULT_MODE),
                       help="barrera: se cruza en diagonal y la fruta cae al costado; golpe: empuja y vuelve")
    group.add_argument("--barrier-sec", type=float,
                       default=_env_float("BARRIER_SEC", DEFAULT_BARRIER_SEC),
                       help=f"Segundos que la barrera queda en diagonal (por defecto {DEFAULT_BARRIER_SEC})")
    group.add_argument("--hit-sec", type=float,
                       default=_env_float("HIT_SEC", DEFAULT_HIT_SEC),
                       help=f"Segundos que el servo queda extendido en el golpe (por defecto {DEFAULT_HIT_SEC})")


def build_timed_deflector(
    args: argparse.Namespace,
    deflector: Optional[DeflectorController],
    verbose: bool = True,
):
    """Con --retardo-foto envuelve el deflector con el retardo desde la foto; si no, lo devuelve igual."""
    if deflector is None or not getattr(args, "retardo_foto", False):
        return deflector
    timed = PhotoTimedDeflector(
        deflector,
        TimingConfig(
            photo_delay_sec=max(0.0, args.photo_delay_sec),
            mode=args.servo_mode,
            barrier_sec=max(0.1, args.barrier_sec),
            hit_sec=max(0.1, args.hit_sec),
        ),
        verbose=verbose,
    )
    if verbose:
        print(f"[SERVO-TIEMPO] Servo {args.photo_delay_sec:.2f}s después de la foto "
              f"(modo {args.servo_mode}).", flush=True)
    return timed
