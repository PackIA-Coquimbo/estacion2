"""
PRUEBA FÍSICA del descarte por golpe (servo MG996R + sensor HC-SR04), sin cámara ni IA.

Todo lo decide el sensor:
  1. El PRIMER objeto que detecta NO se descarta (el servo no se mueve).
  2. El SEGUNDO objeto que detecta SÍ: 1 s después de detectarlo el servo golpea de una vez
     (180° -> 90°), queda 2 s en 90° y vuelve a 180°.

Por defecto cuenta cada objeto apenas APARECE frente al sensor (evento "entrada").
Con --sensor-evento salida lo cuenta cuando termina de pasar.

Usa ángulos, tiempos y rango del sensor de /etc/default/estacion2. Detener el servicio antes:
  sudo systemctl stop estacion2
Uso:
  .venv-pi/bin/python tools/prueba_golpe_fisico.py              # espera hasta 180 s los objetos
  .venv-pi/bin/python tools/prueba_golpe_fisico.py --ver        # muestra cada lectura del sensor
  .venv-pi/bin/python tools/prueba_golpe_fisico.py --sensor-retardo 0.5
"""

from pathlib import Path
import argparse
import os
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


def main() -> None:
    cargar_config(CONFIG)
    from src.servo_deflector import add_servo_cli_args, build_deflector_from_args
    from src.servo_timing import add_timing_cli_args
    from src.servo_sensor import add_sensor_cli_args, build_sensor_deflector

    parser = argparse.ArgumentParser(description="Prueba física: el 1er objeto pasa, el 2º se golpea")
    add_servo_cli_args(parser, enabled_by_default=True)
    add_timing_cli_args(parser)
    add_sensor_cli_args(parser)
    parser.add_argument("--espera-max", type=float, default=180.0,
                        help="Segundos máximos esperando que el sensor detecte los dos objetos")
    parser.add_argument("--ver", action="store_true", help="Imprime cada lectura del sensor")
    # El golpe es para el 2º objeto que detecte el sensor, contado apenas aparece
    parser.set_defaults(sensor_pasadas=2, sensor_evento="entrada", servo_mode="golpe")
    args = parser.parse_args()
    args.sensor = True
    args.sensor_timeout = max(args.sensor_timeout, args.espera_max + 60)  # que no golpee por timeout

    t0 = time.monotonic()
    ts = lambda: f"t={time.monotonic() - t0:6.2f}s"

    deflector = build_deflector_from_args(args, enabled_by_default=True, verbose=False)
    if deflector.is_simulated:
        print("[PRUEBA] AVISO: el servo está en SIMULACIÓN (no hay GPIO); la prueba no es física.")
    movimientos = []
    mover_original = deflector._move_to

    def mover_con_tiempo(angle, label=""):
        movimientos.append((time.monotonic() - t0, angle, label))
        print(f"[PRUEBA] {ts()}  SERVO -> {angle:.0f}°  {label}", flush=True)
        mover_original(angle, label)

    deflector._move_to = mover_con_tiempo
    gated = build_sensor_deflector(args, deflector, verbose=True)

    if args.ver:
        leer_original = gated.sensor.read_cm

        def leer_con_log(samples=3):
            cm = leer_original(samples)
            print(f"[PRUEBA] {ts()}  sensor: {'sin eco' if cm is None else f'{cm:.1f} cm'}", flush=True)
            return cm

        gated.sensor.read_cm = leer_con_log

    nombres = ["objeto 1 -> NO se descarta", "objeto 2 -> SE DESCARTA"]
    detecciones = []
    on_pass_original = gated.on_pass

    def on_pass_con_log():
        n = len(detecciones)
        nombre = nombres[n] if n < len(nombres) else f"objeto {n + 1} (extra, se ignora)"
        detecciones.append(time.monotonic() - t0)
        print(f"[PRUEBA] {ts()}  SENSOR detectó {nombre}", flush=True)
        on_pass_original()

    gated.on_pass = on_pass_con_log

    print(f"[PRUEBA] Golpe {args.servo_rest_angle:.0f}° -> {args.servo_reject_angle:.0f}°, "
          f"{args.sensor_retardo:.1f}s después de detectar el objeto {args.sensor_pasadas}, "
          f"{args.hit_sec:.1f}s en {args.servo_reject_angle:.0f}°. Rango sensor "
          f"{args.sensor_min_cm:.0f}-{args.sensor_max_cm:.0f} cm (evento {args.sensor_evento}).")
    gated.evaluate_prediction("mal_estado", 1.0)  # queda esperando al objeto N del sensor
    print(f"[PRUEBA] >>> Pasa ahora 2 objetos por el sensor, uno detrás del otro "
          f"(tienes {args.espera_max:.0f}s). <<<", flush=True)

    try:
        limite = time.monotonic() + args.espera_max
        while len(detecciones) < args.sensor_pasadas and time.monotonic() < limite:
            time.sleep(0.1)
        if len(detecciones) >= args.sensor_pasadas:
            # El golpe sale con retardo tras la detección: esperarlo y que complete su ciclo
            limite_golpe = time.monotonic() + args.sensor_retardo + 2
            while gated.fired < 1 and time.monotonic() < limite_golpe:
                time.sleep(0.05)
            time.sleep(0.2)
            deflector.wait_idle(timeout=args.hit_sec + 3)
            time.sleep(0.5)
        else:
            print(f"[PRUEBA] Tiempo agotado: el sensor detectó {len(detecciones)} de {args.sensor_pasadas} objetos.")
    except KeyboardInterrupt:
        print("\n[PRUEBA] Interrumpida.")
    finally:
        golpes = gated.fired
        gated.close()

    print("\n[PRUEBA] ===== RESULTADO =====")
    print(f"[PRUEBA] Objetos detectados: {len(detecciones)} "
          f"({', '.join(f'{d:.2f}s' for d in detecciones) or 'ninguno'})")
    print(f"[PRUEBA] Golpes del servo: {golpes}")
    golpe = next((m for m in movimientos if m[1] == args.servo_reject_angle), None)
    vuelta = next((m for m in movimientos if golpe and m[0] > golpe[0]
                   and m[1] == args.servo_rest_angle and m[2] == "REPOSO (APTA)"), None)
    objetivo = args.sensor_pasadas - 1
    antes = golpe is not None and len(detecciones) > objetivo and golpe[0] < detecciones[objetivo]
    if golpe and len(detecciones) > objetivo:
        print(f"[PRUEBA] Golpe {golpe[0] - detecciones[objetivo]:.2f}s después de detectar el objeto "
              f"{args.sensor_pasadas} (esperado {args.sensor_retardo:.2f}s)")
    if golpe and vuelta:
        print(f"[PRUEBA] En {args.servo_reject_angle:.0f}°: {vuelta[0] - golpe[0]:.2f}s "
              f"(esperado {args.hit_sec:.2f}s)")
    ok = (len(detecciones) >= args.sensor_pasadas and golpes == 1 and not antes
          and golpe is not None and vuelta is not None
          and abs(vuelta[0] - golpe[0] - args.hit_sec) < 0.3)
    print("[PRUEBA] OK: el 1er objeto pasó libre y el 2º recibió el golpe." if ok
          else "[PRUEBA] REVISAR: no se cumplió objeto 1 libre -> objeto 2 golpeado.")


if __name__ == "__main__":
    main()
