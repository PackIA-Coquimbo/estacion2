"""Pruebas del descarte sincronizado con el sensor de pasadas (sin hardware)."""

from pathlib import Path
import sys
import time
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.servo_deflector import DeflectorController, ServoConfig, SimulatedServoBackend
from src.servo_sensor import PassDetector, SensorConfig, SensorGatedDeflector

REJECT = 100.0
REST = 180.0


def moves(backend, angle):
    return sum(1 for ev, a in backend.history if ev == "angle" and a == angle)


def make(mode="barrera", passes=1, barrier=0.2, chain_max=2.0, timeout=60.0, clock=time.monotonic):
    backend = SimulatedServoBackend(pin=18)
    cfg = ServoConfig(rest_angle=REST, reject_angle=REJECT, settle_sec=0.05)
    ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
    gated = SensorGatedDeflector(
        ctrl,
        SensorConfig(passes=passes, mode=mode, barrier_sec=barrier, hit_sec=0.1,
                     timeout_sec=timeout, chain_max_sec=chain_max),
        verbose=False, clock=clock,
    )
    return backend, gated


class TestSensorGated(unittest.TestCase):
    def test_bad_waits_for_the_fruit_ahead(self):
        backend, gated = make()
        try:
            res = gated.evaluate_prediction("mal_estado", 0.9)
            self.assertEqual(res["action"], "waiting_sensor")
            time.sleep(0.1)
            self.assertEqual(moves(backend, REJECT), 0)  # no se mueve al calificar
            gated.on_pass()                              # pasa la buena de adelante
            time.sleep(0.05)
            self.assertEqual(moves(backend, REJECT), 1)
            time.sleep(0.4)
            self.assertEqual(backend.history[-1][0], "detach")  # volvió a reposo
            self.assertEqual(moves(backend, REST), 1)
        finally:
            gated.close()

    def test_good_fruit_never_moves(self):
        backend, gated = make()
        try:
            gated.evaluate_prediction("buen_estado", 0.9)
            gated.on_pass()
            gated.on_pass()
            time.sleep(0.1)
            self.assertEqual(moves(backend, REJECT), 0)
            self.assertEqual(gated.pending_count, 0)
        finally:
            gated.close()

    def test_two_bad_in_a_row_keep_barrier_closed_until_second_passes(self):
        backend, gated = make(barrier=0.2, chain_max=2.0)
        try:
            gated.evaluate_prediction("mal_estado", 0.9)
            r2 = gated.evaluate_prediction("mal_estado", 0.9)
            self.assertEqual(r2["passes_to_wait"], 2)
            gated.on_pass()            # pasa la buena -> barrera para la 1ª mala
            time.sleep(0.5)            # más que barrier_sec: igual sigue cerrada (cadena)
            self.assertEqual(moves(backend, REJECT), 1)
            self.assertEqual(moves(backend, REST), 0)
            gated.on_pass()            # pasa la 1ª mala -> sigue cerrada para la 2ª
            time.sleep(0.1)
            self.assertEqual(moves(backend, REST), 0)
            self.assertEqual(gated.pending_count, 0)
            time.sleep(0.3)            # termina barrier_sec de la última -> reposo
            self.assertEqual(moves(backend, REST), 1)
            self.assertEqual(moves(backend, REJECT), 1)  # nunca se reabrió en medio
        finally:
            gated.close()

    def test_two_bad_in_a_row_golpe_one_strike_per_pass(self):
        backend, gated = make(mode="golpe")
        try:
            gated.evaluate_prediction("mal_estado", 0.9)
            gated.evaluate_prediction("mal_estado", 0.9)
            gated.on_pass()
            time.sleep(0.3)
            self.assertEqual(moves(backend, REJECT), 1)
            gated.on_pass()
            time.sleep(0.3)
            self.assertEqual(moves(backend, REJECT), 2)
        finally:
            gated.close()

    def test_golpe_waits_delay_then_holds_and_returns(self):
        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(rest_angle=180.0, reject_angle=90.0, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
        gated = SensorGatedDeflector(
            ctrl, SensorConfig(mode="golpe", hit_sec=0.3, action_delay_sec=0.2), verbose=False)
        try:
            gated.evaluate_prediction("mal_estado", 0.9)
            gated.on_pass()
            time.sleep(0.1)
            self.assertEqual(moves(backend, 90.0), 0)      # aún dentro del retardo
            time.sleep(0.2)
            self.assertEqual(moves(backend, 90.0), 1)      # golpe directo 180 -> 90
            self.assertEqual(backend.angle, 90.0)
            time.sleep(0.15)
            self.assertEqual(backend.angle, 90.0)          # sigue extendido durante hit_sec
            time.sleep(0.3)
            self.assertEqual(moves(backend, 180.0), 1)     # volvió a reposo
            self.assertEqual(backend.history[-1][0], "detach")
        finally:
            gated.close()

    def test_strike_while_extended_retracts_and_hits_again(self):
        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(rest_angle=180.0, reject_angle=90.0, settle_sec=0.05, retract_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
        try:
            ctrl.strike(0.5)
            time.sleep(0.1)
            ctrl.strike(0.3)                               # 2ª mala con la paleta aún en 90°
            time.sleep(0.15)
            angles = [a for ev, a in backend.history if ev == "angle"]
            self.assertEqual(angles, [90.0, 180.0, 90.0])  # retrocede y golpea de nuevo
            self.assertTrue(ctrl.wait_idle(2.0))
            self.assertEqual([a for ev, a in backend.history if ev == "angle"][-1], 180.0)
        finally:
            ctrl.close()

    def test_bad_good_bad(self):
        backend, gated = make(barrier=0.15)
        try:
            gated.evaluate_prediction("mal_estado", 0.9)
            gated.on_pass()                    # descarta la 1ª
            time.sleep(0.4)
            gated.evaluate_prediction("buen_estado", 0.9)
            gated.evaluate_prediction("mal_estado", 0.9)
            gated.on_pass()                    # pasa la buena de adelante -> descarta la 2ª
            time.sleep(0.05)
            self.assertEqual(moves(backend, REJECT), 2)
        finally:
            gated.close()

    def test_timeout_discards_anyway(self):
        now = [100.0]
        backend, gated = make(timeout=5.0, clock=lambda: now[0])
        try:
            gated.evaluate_prediction("mal_estado", 0.9)
            gated.check_timeouts()
            self.assertEqual(gated.pending_count, 1)
            now[0] += 6.0
            gated.check_timeouts()
            time.sleep(0.05)
            self.assertEqual(gated.pending_count, 0)
            self.assertEqual(moves(backend, REJECT), 1)
        finally:
            gated.close()


class TestPassDetector(unittest.TestCase):
    @staticmethod
    def feed(d, seq, t0=0.0, dt=0.1):
        """Alimenta lecturas cada `dt` s a partir de `t0`; devuelve los eventos."""
        return [d.update(x, now=t0 + i * dt) for i, x in enumerate(seq)]

    def test_counts_on_exit_and_ignores_single_dropout(self):
        d = PassDetector(10, 25, event="salida", exit_readings=2, settle_sec=1.0)
        seq = [None] * 11 + [None, 40, 15, 16, None, 15, 14, 40, 40, 40]
        events = self.feed(d, seq)
        self.assertEqual(events.count(True), 1)
        self.assertTrue(events[11 + 8])

    def test_counts_on_entry(self):
        d = PassDetector(10, 25, event="entrada", settle_sec=1.0)
        events = self.feed(d, [40] * 12 + [15, 15, 40, 40, 18])
        self.assertEqual(events[12:], [True, False, False, False, True])

    def test_static_object_in_range_is_not_a_fruit(self):
        d = PassDetector(10, 25, event="entrada", settle_sec=1.0)
        events = self.feed(d, [20.0, 20.3, 19.8] * 30)
        self.assertEqual(events.count(True), 0)
        self.assertFalse(d.present)
        self.assertAlmostEqual(d.baseline, 20.0, delta=0.5)

    def test_detects_movement_in_front_of_static_object(self):
        d = PassDetector(10, 25, event="salida", settle_sec=1.0, motion_cm=3)
        seq = [20] * 15 + [14, 13, 14] + [20] * 3 + [19, 18] + [20] * 3
        events = self.feed(d, seq)
        self.assertEqual(events.count(True), 1)  # 19/18 no alcanzan los 3 cm de movimiento

    def test_nothing_detected_before_background_learned(self):
        d = PassDetector(10, 25, event="entrada", settle_sec=1.0)
        self.assertEqual(self.feed(d, [15, 15, 15]), [False, False, False])

    def test_object_that_stops_becomes_background_without_pass(self):
        d = PassDetector(10, 25, event="salida", settle_sec=1.0)
        events = self.feed(d, [None] * 12 + [15] * 15 + [None] * 15)
        self.assertEqual(events.count(True), 0)
        self.assertFalse(d.present)


if __name__ == "__main__":
    unittest.main()
