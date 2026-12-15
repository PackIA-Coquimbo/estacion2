"""
PRUEBA con el sensor HC-SR04 CONECTADO, usando la misma lógica que el servicio (SensorGatedDeflector).

Dos modos:

  1. Calibración (--solo-sensor): sólo lee el sensor, sin mover el servo. Muestra cada lectura,
     marca cuándo hay fruta en el rango [SENSOR_MIN_CM, SENSOR_MAX_CM] y cuenta las pasadas.
     Al salir resume las distancias vistas (fondo de la cinta, fruta más cercana/lejana) para
     ajustar el rango.

  2. Interactiva (por defecto): reemplaza a la IA por el teclado. Tú calificas y el sensor decide
     cuándo se mueve el servo, igual que en producción:
         m + Enter   -> una naranja MALA (queda en cola esperando SENSOR_PASSES pasadas)
         b + Enter   -> una naranja BUENA (no hace nada, sólo queda en el registro)
         p + Enter   -> simula una pasada por el sensor (sin poner un objeto)
         e + Enter   -> estado: malas en cola, pasadas, golpes
         q + Enter   -> salir y mostrar el resumen
     Ej.: escribe "m", luego pasa 2 objetos por el sensor: el 1º pasa libre y al 2º le llega
     el golpe (con SENSOR_PASSES=1, evento salida). Prueba también "m" "m" para malas seguidas.

Usa los ángulos, tiempos y rango del sensor de /etc/default/estacion2 (o scripts/estacion2.env);
cualquier opción se puede sobreescribir por línea de comandos (ver --help).

Detener el servicio antes (usa los mismos GPIO):
  sudo systemctl stop estacion2
Uso:
  .venv-pi/bin/python tools/prueba_sensor_conectado.py --solo-sensor
  .venv-pi/bin/python tools/prueba_sensor_conectado.py
  .venv-pi/bin/python tools/prueba_sensor_conectado.py --ver --sensor-evento entrada
Al terminar:
  sudo systemctl start estacion2
"""

from pathlib import Path
from typing import List, Optional
import argparse
import os
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG = Path("/etc/default/estacion2")


def cargar_config(path: Path) -> None:
    """Carga KEY=VALUE del archivo del servicio en el entorno (antes de crear los argumentos)."""
    if not path.exists():
        path = PROJECT_ROOT / "scripts" / "estacion2.env"
    for linea in path.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            k, v = linea.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    print(f"[PRUEBA] Configuración: {path}")


class Reloj:
    def __init__(self) -> None:
        self.t0 = time.monotonic()

    def __call__(self) -> str:
        return f"t={time.monotonic() - self.t0:7.2f}s"


# --- Modo 1: calibración ------------------------------------------------------------------

def solo_sensor(args: argparse.Namespace) -> None:
    from src.servo_sensor import UltrasonicSensor, build_pass_detector

    try:
        sensor = UltrasonicSensor(args.sensor_trig, args.sensor_echo)
    except Exception as exc:
        sys.exit(f"[PRUEBA] ERROR: no se pudo abrir el HC-SR04 ({exc}). "
                 "¿Está corriendo el servicio estacion2? (sudo systemctl stop estacion2)")
    detector = build_pass_detector(args)
    ts = Reloj()
    print(f"[PRUEBA] Sólo sensor (TRIG GPIO{args.sensor_trig}, ECHO GPIO{args.sensor_echo}), rango "
          f"{args.sensor_min_cm:.0f}-{args.sensor_max_cm:.0f} cm, evento {args.sensor_evento}. "
          "Sólo cuenta movimiento: deja el sensor quieto "
          f"{args.sensor_reposo_seg:.1f}s para que aprenda el fondo y luego pasa objetos. Ctrl+C para salir.", flush=True)

    fuera: List[float] = []      # lecturas fuera del rango (fondo / ruido)
    dentro: List[float] = []     # lecturas dentro del rango (fruta)
    sin_eco = 0
    pasadas = 0
    try:
        while True:
            cm = sensor.read_cm()
            presente_antes = detector.present
            fondo_antes = detector.baseline
            paso = detector.update(cm)
            if detector.baseline != fondo_antes:
                fondo = "nada en rango" if detector.baseline == detector.FAR else f"{detector.baseline:.1f} cm"
                print(f"[PRUEBA] {ts()}  fondo estático aprendido: {fondo}", flush=True)
            if cm is None:
                sin_eco += 1
            elif args.sensor_min_cm <= cm <= args.sensor_max_cm:
                dentro.append(cm)
            else:
                fuera.append(cm)
            cambio = detector.present != presente_antes
            if args.ver or cambio or paso:
                lectura = "sin eco" if cm is None else f"{cm:5.1f} cm"
                marca = "FRUTA" if detector.present else "  -  "
                extra = ""
                if cambio:
                    extra = "  <- aparece" if detector.present else "  <- terminó de pasar"
                if paso:
                    pasadas += 1
                    extra += f"  ** PASADA #{pasadas} **"
                print(f"[PRUEBA] {ts()}  {lectura:>9}  {marca}{extra}", flush=True)
            time.sleep(args.poll)
    except KeyboardInterrupt:
        print()
    finally:
        sensor.close()

    total = len(fuera) + len(dentro) + sin_eco
    print("\n[PRUEBA] ===== RESUMEN SENSOR =====")
    print(f"[PRUEBA] Lecturas: {total}  (en rango {len(dentro)}, fuera {len(fuera)}, sin eco {sin_eco})")
    print(f"[PRUEBA] Pasadas detectadas: {pasadas}")
    if fuera:
        print(f"[PRUEBA] Fuera de rango: mediana {statistics.median(fuera):.1f} cm "
              f"(min {min(fuera):.1f}, max {max(fuera):.1f})  <- normalmente el fondo de la cinta")
    if dentro:
        print(f"[PRUEBA] En rango (fruta): min {min(dentro):.1f} cm, max {max(dentro):.1f} cm")
    if fuera and min(fuera) > args.sensor_max_cm and min(fuera) - args.sensor_max_cm < 3:
        print("[PRUEBA] AVISO: el fondo está a menos de 3 cm de SENSOR_MAX_CM; puede dar pasadas falsas.")
    if total and sin_eco / total > 0.3:
        print("[PRUEBA] AVISO: más de 30% de lecturas sin eco; revisar cableado / divisor de ECHO / ángulo.")


# --- Modo 2: interactivo con servo --------------------------------------------------------

def interactivo(args: argparse.Namespace) -> None:
    from src.servo_deflector import build_deflector_from_args
    from src.servo_sensor import SimulatedSensor, build_sensor_deflector

    args.sensor = True
    ts = Reloj()

    deflector = build_deflector_from_args(args, enabled_by_default=True, verbose=False)
    if deflector.is_simulated:
        print("[PRUEBA] AVISO: el servo está en SIMULACIÓN (no hay GPIO); sólo se verá el registro.")

    movimientos = []
    mover_original = deflector._move_to

    def mover_con_log(angle, label=""):
        movimientos.append((time.monotonic(), angle, label))
        print(f"[PRUEBA] {ts()}  SERVO -> {angle:.0f}°  {label}", flush=True)
        mover_original(angle, label)

    deflector._move_to = mover_con_log
    gated = build_sensor_deflector(args, deflector, verbose=True)
    if isinstance(gated.sensor, SimulatedSensor):
        print("[PRUEBA] AVISO: el sensor NO está conectado/abierto; usa 'p' para simular pasadas.")

    if args.ver:
        leer_original = gated.sensor.read_cm

        def leer_con_log(samples=3):
            cm = leer_original(samples)
            print(f"[PRUEBA] {ts()}  sensor: {'sin eco' if cm is None else f'{cm:.1f} cm'}", flush=True)
            return cm

        gated.sensor.read_cm = leer_con_log

    on_pass_original = gated.on_pass

    def on_pass_con_log():
        print(f"[PRUEBA] {ts()}  SENSOR: pasó una fruta (pasada #{gated.passes_seen + 1}, "
              f"malas en cola antes: {gated.pending_count})", flush=True)
        on_pass_original()

    gated.on_pass = on_pass_con_log  # el hilo del sensor llama a self.on_pass -> usa este

    registro: List[str] = []
    print(f"[PRUEBA] Modo {args.servo_mode}: reposo {args.servo_rest_angle:.0f}°, descarte "
          f"{args.servo_reject_angle:.0f}°, golpe {args.hit_sec:.1f}s / barrera {args.barrier_sec:.1f}s, "
          f"retardo {args.sensor_retardo:.1f}s tras la pasada.")
    print("[PRUEBA] Comandos: m=mala  b=buena  p=pasada simulada  e=estado  q=salir", flush=True)

    def estado() -> None:
        print(f"[PRUEBA] {ts()}  Estado: malas en cola {gated.pending_count}, pasadas {gated.passes_seen}, "
              f"descartes {gated.fired}", flush=True)

    try:
        while True:
            try:
                cmd = input().strip().lower()
            except EOFError:
                break
            if not cmd:
                continue
            for c in cmd:  # permite "mm" o "mbm" de una vez
                if c == "m":
                    registro.append("M")
                    print(f"[PRUEBA] {ts()}  IA (teclado): naranja MALA", flush=True)
                    gated.evaluate_prediction("mal_estado", 1.0)
                elif c == "b":
                    registro.append("B")
                    print(f"[PRUEBA] {ts()}  IA (teclado): naranja buena", flush=True)
                    gated.evaluate_prediction("buen_estado", 1.0)
                elif c == "p":
                    gated.on_pass()
                elif c == "e":
                    estado()
                elif c == "q":
                    raise KeyboardInterrupt
                else:
                    print(f"[PRUEBA] Comando desconocido: {c!r} (m, b, p, e, q)")
    except KeyboardInterrupt:
        print()

    # Dejar terminar un descarte en curso antes de cerrar
    pendientes = gated.pending_count
    time.sleep(max(0.0, args.sensor_retardo) + 0.2)
    deflector.wait_idle(timeout=max(args.hit_sec, args.barrier_sec) + 3)
    descartes = gated.fired
    pasadas = gated.passes_seen
    gated.close()

    golpes = sum(1 for _, a, _ in movimientos if a == args.servo_reject_angle)
    print("\n[PRUEBA] ===== RESUMEN =====")
    print(f"[PRUEBA] Calificaciones: {''.join(registro) or 'ninguna'}  "
          f"(malas {registro.count('M')}, buenas {registro.count('B')})")
    print(f"[PRUEBA] Pasadas del sensor: {pasadas}")
    print(f"[PRUEBA] Descartes ordenados: {descartes}  | movimientos al ángulo de descarte: {golpes}")
    if pendientes:
        print(f"[PRUEBA] Quedaron {pendientes} mala(s) en cola sin descartar al salir.")


def main() -> None:
    cargar_config(CONFIG)
    from src.servo_deflector import add_servo_cli_args
    from src.servo_timing import add_timing_cli_args
    from src.servo_sensor import add_sensor_cli_args

    parser = argparse.ArgumentParser(description="Prueba con el sensor HC-SR04 conectado")
    add_servo_cli_args(parser, enabled_by_default=True)
    add_timing_cli_args(parser)
    add_sensor_cli_args(parser)
    parser.add_argument("--solo-sensor", action="store_true",
                        help="Calibración: sólo lee el sensor y cuenta pasadas, sin mover el servo")
    parser.add_argument("--ver", action="store_true", help="Imprime cada lectura del sensor")
    parser.add_argument("--poll", type=float, default=0.05,
                        help="Segundos entre lecturas en --solo-sensor (por defecto 0.05)")
    args = parser.parse_args()

    if args.solo_sensor:
        solo_sensor(args)
    else:
        interactivo(args)


if __name__ == "__main__":
    main()
