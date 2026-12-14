"""
PRUEBA TEMPORAL: HC-SR04 + servo MG996R (borrar cuando termine la prueba).

Cuando el sensor ultrasónico detecta un objeto dentro del rango de detección
(entre --min-cm y --max-cm), el servo se mueve a 90° y luego vuelve a su reposo de 180°.

Conexiones:
  HC-SR04 TRIG -> GPIO23 (pin 16)
  HC-SR04 ECHO -> GPIO24 (pin 18) a través del divisor de voltaje
  Servo señal  -> GPIO18 (pin 12)

Uso:
  python3 tools/prueba_ultrasonico_servo.py
  python3 tools/prueba_ultrasonico_servo.py --min-cm 12 --max-cm 22 --espera 1.5
  python3 tools/prueba_ultrasonico_servo.py --ver   # muestra cada lectura
Ctrl+C para salir.
"""

import argparse
import statistics
import threading
import time
from typing import Optional

import lgpio
from gpiozero import AngularServo

PIN_SERVO = 18
PIN_TRIG = 23
PIN_ECHO = 24

ANGULO_REPOSO = 180
ANGULO_ACTIVO = 90


class SensorUltrasonico:
    """HC-SR04 medido con alertas de lgpio: el kernel marca la hora exacta de cada
    flanco de ECHO, así la medición no depende de que Python esté atento justo a tiempo."""

    SIN_ECO_US = 30000  # pulsos más largos (~59 ms en clones) = no hubo eco

    def __init__(self, trig: int, echo: int):
        self.trig, self.echo = trig, echo
        self.h = lgpio.gpiochip_open(0)
        lgpio.gpio_claim_output(self.h, trig, 0)
        lgpio.gpio_claim_alert(self.h, echo, lgpio.BOTH_EDGES)
        self._subida_ns: Optional[int] = None
        self._pulso_us: Optional[float] = None
        self._listo = threading.Event()
        self._cb = lgpio.callback(self.h, echo, lgpio.BOTH_EDGES, self._flanco)

    def _flanco(self, _chip, _gpio, nivel, tick_ns) -> None:
        if nivel == 1:
            self._subida_ns = tick_ns
        elif nivel == 0 and self._subida_ns is not None:
            self._pulso_us = (tick_ns - self._subida_ns) / 1000.0
            self._subida_ns = None
            self._listo.set()

    def _lectura_cm(self) -> Optional[float]:
        # Si ECHO sigue alto por un "sin eco" anterior, esperar a que baje
        t0 = time.monotonic()
        while lgpio.gpio_read(self.h, self.echo) == 1:
            if time.monotonic() - t0 > 0.3:
                return None
            time.sleep(0.002)
        self._listo.clear()
        self._subida_ns = None
        self._pulso_us = None
        lgpio.gpio_write(self.h, self.trig, 1)
        time.sleep(0.00001)
        lgpio.gpio_write(self.h, self.trig, 0)
        if not self._listo.wait(0.1) or self._pulso_us is None:
            return None
        if self._pulso_us > self.SIN_ECO_US:
            return None
        return self._pulso_us / 58.0

    def medir_cm(self, muestras: int = 3) -> Optional[float]:
        """Mediana de varias lecturas; None si la mayoría no tuvo eco."""
        lecturas = []
        for _ in range(muestras):
            cm = self._lectura_cm()
            if cm is not None:
                lecturas.append(cm)
            time.sleep(0.01)
        if len(lecturas) <= muestras // 2:
            return None
        return statistics.median(lecturas)

    def close(self) -> None:
        self._cb.cancel()
        lgpio.gpiochip_close(self.h)


def mover(servo: AngularServo, angulo: float, asentar: float = 0.5) -> None:
    servo.angle = angulo
    time.sleep(asentar)
    servo.detach()  # libera el PWM para que no vibre en reposo


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueba HC-SR04 + servo")
    parser.add_argument("--min-cm", type=float, default=10.0,
                        help="Distancia mínima del rango de detección (cm); bajo esto es zona ciega/ruido")
    parser.add_argument("--max-cm", type=float, default=25.0,
                        help="Distancia máxima del rango de detección (cm); debe ser menor que el fondo")
    parser.add_argument("--espera", type=float, default=1.0,
                        help="Segundos que el servo se queda en 90° antes de volver")
    parser.add_argument("--ver", action="store_true",
                        help="Imprime cada lectura del sensor (diagnóstico)")
    args = parser.parse_args()

    sensor = SensorUltrasonico(PIN_TRIG, PIN_ECHO)
    servo = AngularServo(
        PIN_SERVO,
        min_angle=0,
        max_angle=180,
        min_pulse_width=0.0005,
        max_pulse_width=0.0025,
        initial_angle=None,
    )

    print(f"[PRUEBA] Servo a reposo ({ANGULO_REPOSO}°)...")
    mover(servo, ANGULO_REPOSO)
    print(f"[PRUEBA] Esperando detecciones entre {args.min_cm:.0f} y {args.max_cm:.0f} cm. Ctrl+C para salir.")

    objeto_presente = False
    try:
        while True:
            distancia_cm = sensor.medir_cm()
            if args.ver:
                print("  lectura:", "sin eco" if distancia_cm is None else f"{distancia_cm:.1f} cm")
            cerca = distancia_cm is not None and args.min_cm <= distancia_cm <= args.max_cm

            # Dispara solo cuando el objeto ENTRA en el rango (no repetidamente mientras sigue ahí)
            if cerca and not objeto_presente:
                print(f"[PRUEBA] Detección a {distancia_cm:.1f} cm -> servo a {ANGULO_ACTIVO}°")
                mover(servo, ANGULO_ACTIVO)
                time.sleep(args.espera)
                print(f"[PRUEBA] Volviendo a reposo ({ANGULO_REPOSO}°)")
                mover(servo, ANGULO_REPOSO)

            objeto_presente = cerca
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[PRUEBA] Saliendo...")
    finally:
        sensor.close()
        mover(servo, ANGULO_REPOSO)
        servo.close()


if __name__ == "__main__":
    main()
