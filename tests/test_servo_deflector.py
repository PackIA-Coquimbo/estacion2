"""
Pruebas unitarias para el controlador de barrera deflectora MG996R (Estación 2).
"""

from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import DEFAULT_CLASSES, QualityPredictor
from src.servo_deflector import (
    DeflectorController,
    ServoConfig,
    SimulatedServoBackend,
    StreamRejectDebouncer,
)
from src.station_listener import StationListener


class TestServoDeflector(unittest.TestCase):
    def test_default_angles_are_0_rest_and_45_reject(self):
        cfg = ServoConfig()
        self.assertEqual(cfg.rest_angle, 180.0)
        self.assertEqual(cfg.reject_angle, 100.0)

    def test_init_centers_and_detaches(self):
        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(pin=18, rest_angle=90.0, reject_angle=45.0, hold_sec=0.15, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=True, verbose=False)
        try:
            self.assertEqual(backend.history, [("angle", 90.0), ("detach", None)])
            self.assertIsNone(backend.angle)
        finally:
            ctrl.close()
        self.assertTrue(backend.closed)

    def test_accept_classes_do_not_trigger_deflector(self):
        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(rest_angle=90.0, reject_angle=45.0, hold_sec=0.15, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
        try:
            res_good = ctrl.evaluate_prediction("buen_estado", 0.95)
            res_med = ctrl.evaluate_prediction("marginalmente_buena", 0.80)
            self.assertFalse(res_good["triggered"])
            self.assertEqual(res_good["action"], "accept")
            self.assertFalse(res_med["triggered"])
            self.assertEqual(res_med["action"], "accept")
            self.assertEqual(ctrl.trigger_count, 0)
            self.assertEqual(backend.history, [])
        finally:
            ctrl.close()

    def test_mal_estado_triggers_reject_hold_return_and_detach(self):
        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(rest_angle=90.0, reject_angle=45.0, hold_sec=0.15, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
        try:
            res = ctrl.evaluate_prediction("mal_estado", 0.88)
            self.assertTrue(res["triggered"])
            self.assertEqual(res["action"], "reject")
            self.assertEqual(res["target_angle"], 45.0)
            self.assertTrue(ctrl.wait_idle(timeout=2.0))
            self.assertEqual(
                backend.history,
                [("angle", 45.0), ("angle", 90.0), ("detach", None)],
            )
        finally:
            ctrl.close()

    def test_burst_rejects_extend_open_window_without_closing_early(self):
        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(rest_angle=90.0, reject_angle=135.0, hold_sec=0.18, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
        try:
            ctrl.evaluate_prediction("mal_estado", 0.90)
            time.sleep(0.08)
            ctrl.evaluate_prediction("mal_estado", 0.92)
            self.assertTrue(ctrl.wait_idle(timeout=2.0))
            self.assertEqual(ctrl.trigger_count, 2)
            # Debe abrir una sola vez y cerrar una sola vez al finalizar ambas naranjas
            self.assertEqual(
                backend.history,
                [("angle", 135.0), ("angle", 90.0), ("detach", None)],
            )
        finally:
            ctrl.close()

    def test_min_confidence_filters_low_confidence_rejects(self):
        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(min_confidence=0.75, hold_sec=0.15, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)
        try:
            res = ctrl.evaluate_prediction("mal_estado", 0.60)
            self.assertFalse(res["triggered"])
            self.assertEqual(res["action"], "ignored_low_conf")
            self.assertEqual(ctrl.trigger_count, 0)
        finally:
            ctrl.close()

    def test_stream_debouncer_requires_consecutive_frames_and_cooldown(self):
        debouncer = StreamRejectDebouncer(
            consecutive_frames=3,
            min_confidence=0.65,
            cooldown_sec=0.2,
        )
        self.assertFalse(debouncer.should_trigger("mal_estado", 0.80))
        self.assertFalse(debouncer.should_trigger("mal_estado", 0.80))
        self.assertTrue(debouncer.should_trigger("mal_estado", 0.80))
        # Dentro del cooldown no dispara de nuevo
        self.assertFalse(debouncer.should_trigger("mal_estado", 0.80))
        self.assertFalse(debouncer.should_trigger("mal_estado", 0.80))
        time.sleep(0.22)
        self.assertFalse(debouncer.should_trigger("mal_estado", 0.80))
        self.assertFalse(debouncer.should_trigger("mal_estado", 0.80))
        self.assertTrue(debouncer.should_trigger("mal_estado", 0.80))

    def test_station_listener_triggers_deflector_on_mal_estado(self):
        predictor = MagicMock()
        predictor.predict_cv2.return_value = (
            {
                "predicted_class": "mal_estado",
                "confidence": 0.91,
                "confidence_percent": 91.0,
                "probabilities": {
                    "buen_estado": 0.04,
                    "marginalmente_buena": 0.05,
                    "mal_estado": 0.91,
                },
                "latency_preprocess_ms": 1.1,
                "latency_inference_ms": 4.2,
                "latency_ms": 5.3,
            },
            None,
        )

        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(rest_angle=90.0, reject_angle=45.0, hold_sec=0.12, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)

        with tempfile.TemporaryDirectory() as tmp_dir:
            listener = StationListener(
                predictor=predictor,
                shm_dir=Path(tmp_dir),
                deflector=ctrl,
            )
            try:
                frame = np.full((120, 120, 3), 50, dtype=np.uint8)
                listener.communicator.send_frame_from_station1(frame, id_lote="L1", id_fruta="F1")
                payload = listener.process_pending_event()
                self.assertIsNotNone(payload)
                assert payload is not None
                self.assertIn("servo_action", payload)
                self.assertTrue(payload["servo_action"]["triggered"])
                self.assertTrue(ctrl.wait_idle(timeout=2.0))
                self.assertEqual(
                    backend.history,
                    [("angle", 45.0), ("angle", 90.0), ("detach", None)],
                )
            finally:
                ctrl.close()

    def test_multi_photo_orange_triggers_once_only_when_averaged_verdict_is_mal_estado(self):
        predictor = QualityPredictor.__new__(QualityPredictor)
        predictor.class_names = DEFAULT_CLASSES

        def fake_infer(frame):
            mean_val = float(frame.mean())
            if mean_val < 80:
                probs = [0.1, 0.2, 0.7]  # mal_estado
            elif mean_val < 150:
                probs = [0.25, 0.25, 0.50]  # leve mal_estado en 1 foto
            else:
                probs = [0.70, 0.20, 0.10]  # buen_estado
            return np.asarray(probs, dtype=np.float32), 1.0, 2.0

        predictor._infer_probs = fake_infer

        dark = np.full((48, 64, 3), 40, dtype=np.uint8)
        mid = np.full((48, 64, 3), 120, dtype=np.uint8)
        bright = np.full((48, 64, 3), 210, dtype=np.uint8)

        backend = SimulatedServoBackend(pin=18)
        cfg = ServoConfig(rest_angle=90.0, reject_angle=45.0, hold_sec=0.12, settle_sec=0.05)
        ctrl = DeflectorController(config=cfg, backend=backend, center_on_init=False, verbose=False)

        with tempfile.TemporaryDirectory() as tmp_dir:
            listener = StationListener(
                predictor=predictor,
                shm_dir=Path(tmp_dir),
                expected_photos=2,
                deflector=ctrl,
            )
            try:
                # Naranja 1: 1 foto buena + 1 foto dudosa -> promedio buen_estado -> NO acciona
                listener.communicator.send_orange_photos_from_station1("7712323", 1, [bright, mid])
                # Naranja 2: 2 fotos malas -> promedio mal_estado -> acciona UNA sola vez
                listener.communicator.send_orange_photos_from_station1("7712323", 2, [dark, dark])

                results = listener.process_pending_oranges()
                self.assertEqual(len(results), 2)
                by_id = {r["orange_id"]: r for r in results}
                self.assertEqual(by_id["7712323-1"]["predicted_class"], "buen_estado")
                self.assertFalse(by_id["7712323-1"]["servo_action"]["triggered"])
                self.assertEqual(by_id["7712323-2"]["predicted_class"], "mal_estado")
                self.assertTrue(by_id["7712323-2"]["servo_action"]["triggered"])
                self.assertEqual(ctrl.trigger_count, 1)

                self.assertTrue(ctrl.wait_idle(timeout=2.0))
                self.assertEqual(
                    backend.history,
                    [("angle", 45.0), ("angle", 90.0), ("detach", None)],
                )
            finally:
                ctrl.close()


if __name__ == "__main__":
    unittest.main()
