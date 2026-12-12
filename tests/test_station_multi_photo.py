"""
Pruebas del canal inter-estaciones multi-foto (/dev/shm):
la Estación 1 deja <uid>-<naranja>.<foto>.jpg en la bandeja y la Estación 2
califica cada naranja promediando sus fotos.
"""

from pathlib import Path
import os
import sys
import time

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

cv2 = pytest.importorskip("cv2")

from src.inference import DEFAULT_CLASSES, QualityPredictor
from src.inference import EXPECTED_PHOTOS_PER_ORANGE
from src.station_listener import StationListener

DARK = np.full((48, 64, 3), 40, np.uint8)
BRIGHT = np.full((48, 64, 3), 210, np.uint8)


def make_stub_predictor():
    """Predictor sin modelo: fotos oscuras -> mal_estado, claras -> buen_estado."""
    predictor = QualityPredictor.__new__(QualityPredictor)
    predictor.class_names = DEFAULT_CLASSES

    def fake_infer(frame):
        probs = [0.1, 0.2, 0.7] if frame.mean() < 128 else [0.7, 0.2, 0.1]
        return np.asarray(probs, dtype=np.float32), 1.0, 2.0

    predictor._infer_probs = fake_infer
    return predictor


def make_listener(tmp_path, timeout=5.0):
    return StationListener(
        predictor=make_stub_predictor(),
        shm_dir=tmp_path,
        expected_photos=EXPECTED_PHOTOS_PER_ORANGE,
        photo_timeout_sec=timeout,
    )


def age_files(folder: Path, seconds: float) -> None:
    old = time.time() - seconds
    for p in folder.iterdir():
        os.utime(p, (old, old))


def age_pending(listener: StationListener, seconds: float) -> None:
    """Simula que el servicio vio las naranjas pendientes hace `seconds` segundos."""
    for key in listener._first_seen:
        listener._first_seen[key] -= seconds


def test_complete_orange_is_averaged_and_delivered(tmp_path):
    listener = make_listener(tmp_path)
    comm = listener.communicator
    comm.send_orange_photos_from_station1("7712323", 1, [BRIGHT, DARK, DARK])

    results = listener.process_pending_oranges()

    assert len(results) == 1
    res = results[0]
    assert res["orange_id"] == "7712323-1"
    assert res["photos_count"] == 3 and res["expected_photos"] == 3 and res["complete"] is True
    assert res["photos_agree"] is False
    # Promedio de las 3 fotos: (0.7+0.1+0.1)/3, (0.2*3)/3, (0.1+0.7+0.7)/3
    assert res["predicted_class"] == "mal_estado"
    assert res["probabilities"] == pytest.approx(
        {"buen_estado": 0.3, "marginalmente_buena": 0.2, "mal_estado": 0.5}, abs=1e-4
    )
    assert [p["image_name"] for p in res["photos"]] == [
        "7712323-1.1.jpg", "7712323-1.2.jpg", "7712323-1.3.jpg"
    ]
    assert list(comm.inbox_dir.iterdir()) == []

    delivered = comm.wait_for_orange_result_in_station1("7712323-1", timeout_sec=0.5)
    assert delivered == res
    assert list(comm.results_dir.iterdir()) == []


def test_incomplete_orange_waits_then_is_graded_after_timeout(tmp_path):
    listener = make_listener(tmp_path, timeout=5.0)
    comm = listener.communicator
    comm.send_orange_photos_from_station1("7712323", 2, [DARK])

    assert listener.process_pending_oranges() == []
    assert len(list(comm.inbox_dir.iterdir())) == 1

    age_pending(listener, 10.0)
    results = listener.process_pending_oranges()

    assert len(results) == 1
    assert results[0]["predicted_class"] == "mal_estado"
    assert results[0]["photos_count"] == 1
    assert results[0]["complete"] is False


def test_two_of_three_photos_waits_for_third(tmp_path):
    listener = make_listener(tmp_path, timeout=5.0)
    comm = listener.communicator
    comm.send_orange_photos_from_station1("7712323", 5, [BRIGHT, BRIGHT])

    assert listener.process_pending_oranges() == []
    assert len(list(comm.inbox_dir.iterdir())) == 2


def test_copied_photo_with_old_date_still_waits_for_second_photo(tmp_path):
    # Copy-Item / scp -p conservan la fecha original: la naranja no debe darse por vencida
    listener = make_listener(tmp_path, timeout=5.0)
    comm = listener.communicator
    comm.send_orange_photos_from_station1("7712323", 1, [BRIGHT])
    age_files(comm.inbox_dir, 3600.0)

    assert listener.process_pending_oranges() == []

    comm.send_orange_photos_from_station1("7712323", 1, [BRIGHT, DARK, DARK])
    results = listener.process_pending_oranges()
    assert len(results) == 1 and results[0]["photos_count"] == 3
    assert listener._first_seen == {}


def test_multiple_oranges_and_tmp_files(tmp_path):
    listener = make_listener(tmp_path)
    comm = listener.communicator
    comm.send_orange_photos_from_station1("7712323", 1, [BRIGHT, BRIGHT, BRIGHT])
    comm.send_orange_photos_from_station1("7712323", 2, [DARK, DARK, DARK])
    # Foto en plena escritura: no debe contarse
    (comm.inbox_dir / "7712323-3.1.jpg.tmp").write_bytes(b"parcial")

    results = listener.process_pending_oranges()

    assert {r["orange_id"]: r["predicted_class"] for r in results} == {
        "7712323-1": "buen_estado",
        "7712323-2": "mal_estado",
    }
    assert all(r["photos_agree"] for r in results)
    assert [p.name for p in comm.inbox_dir.iterdir()] == ["7712323-3.1.jpg.tmp"]


def test_unreadable_photos_produce_error_result_after_timeout(tmp_path):
    listener = make_listener(tmp_path, timeout=5.0)
    comm = listener.communicator
    (comm.inbox_dir / "7712323-4.1.jpg").write_bytes(b"no es jpeg")
    (comm.inbox_dir / "7712323-4.2.jpg").write_bytes(b"tampoco")

    assert listener.process_pending_oranges() == []  # se reintenta antes del timeout

    age_pending(listener, 10.0)
    results = listener.process_pending_oranges()

    assert len(results) == 1 and "error" in results[0]
    assert (comm.results_dir / "7712323-4.json").exists()
    assert list(comm.inbox_dir.iterdir()) == []


def test_start_listening_once_processes_one_orange(tmp_path):
    listener = make_listener(tmp_path)
    listener.communicator.send_orange_photos_from_station1("abc", 7, [BRIGHT, BRIGHT])

    listener.start_listening(max_events=1)

    assert listener.processed_count == 1
    assert (listener.communicator.results_dir / "abc-7.json").exists()


class _RecordingDeflector:
    uses_reference_time = True

    def __init__(self):
        self.calls = []

    def evaluate_prediction(self, predicted_class, confidence=1.0, reference_time=None):
        self.calls.append((predicted_class, reference_time))
        return {"triggered": predicted_class == "mal_estado"}

    def close(self):
        pass


def test_servo_gets_photo_time_not_grading_time(tmp_path):
    listener = make_listener(tmp_path)
    listener.deflector = _RecordingDeflector()
    listener.communicator.send_orange_photos_from_station1("7712323", 1, [DARK, DARK, DARK])
    listener.process_pending_oranges()
    (cls, ref), = listener.deflector.calls
    assert cls == "mal_estado"
    assert ref is not None and ref <= time.monotonic()


def test_servo_ignores_old_copied_photo_dates(tmp_path):
    listener = make_listener(tmp_path)
    listener.deflector = _RecordingDeflector()
    listener.communicator.send_orange_photos_from_station1("7712323", 1, [DARK, DARK, DARK])
    age_files(listener.communicator.inbox_dir, 3600)  # copia que conserva una fecha vieja
    before = time.monotonic()
    listener.process_pending_oranges()
    (_, ref), = listener.deflector.calls
    assert ref >= before  # se usa cuando el servicio la vio, no la fecha de hace 1 h
