"""Pruebas del descarte con retardo desde la foto (sin hardware)."""

from pathlib import Path
import sys
import time
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.servo_deflector import DeflectorController, ServoConfig, SimulatedServoBackend
from src.servo_timing import PhotoTimedDeflector, TimingConfig


def strikes(backend):
    return sum(1 for ev, a in backend.history if ev == "angle" and a == 100.0)


def make_timed(delay=0.3, mode="golpe", hold=0.1):
    backend = SimulatedServoBackend(pin=18)
    cfg = ServoConfig(rest_angle=180.0, reject_angle=100.0, settle_sec=0.05)
    ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
    timed = PhotoTimedDeflector(ctrl, TimingConfig(photo_delay_sec=delay, hit_sec=hold, barrier_sec=hold, mode=mode),
                                verbose=False)
    return backend, timed


class TestPhotoTimed(unittest.TestCase):
    def test_moves_after_delay_counted_from_photo_not_from_grading(self):
        backend, timed = make_timed(delay=0.5)
        try:
            photo = time.monotonic() - 0.3  # la IA tardó 0.3 s en calificar
            res = timed.evaluate_prediction("mal_estado", 0.9, reference_time=photo)
            self.assertTrue(res["triggered"])
            self.assertAlmostEqual(res["wait_sec"], 0.2, delta=0.05)
            time.sleep(0.1)
            self.assertEqual(strikes(backend), 0)
            time.sleep(0.4)
            self.assertEqual(strikes(backend), 1)
        finally:
            timed.close()

    def test_good_fruit_does_not_move(self):
        backend, timed = make_timed(delay=0.05)
        try:
            res = timed.evaluate_prediction("buen_estado", 0.9, reference_time=time.monotonic())
            self.assertFalse(res["triggered"])
            time.sleep(0.2)
            self.assertEqual(strikes(backend), 0)
        finally:
            timed.close()

    def test_late_grading_acts_immediately_and_reports_it(self):
        backend, timed = make_timed(delay=0.2)
        try:
            res = timed.evaluate_prediction("mal_estado", 0.9, reference_time=time.monotonic() - 1.0)
            self.assertAlmostEqual(res["late_sec"], 0.8, delta=0.05)
            time.sleep(0.1)
            self.assertEqual(strikes(backend), 1)
        finally:
            timed.close()

    def test_consecutive_bad_oranges_keep_barrier_closed(self):
        backend, timed = make_timed(delay=0.1, mode="barrera", hold=0.4)
        try:
            now = time.monotonic()
            timed.evaluate_prediction("mal_estado", 0.9, reference_time=now)
            timed.evaluate_prediction("mal_estado", 0.9, reference_time=now + 0.3)
            time.sleep(1.2)
            self.assertEqual(strikes(backend), 1)  # no se abrió entre las dos
            self.assertEqual([a for ev, a in backend.history if ev == "angle"][-1], 180.0)
        finally:
            timed.close()


if __name__ == "__main__":
    unittest.main()
