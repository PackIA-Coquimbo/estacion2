"""
Pruebas de las fotos tomadas desde E5 (GET /api/v1/imagenes-e1): cada naranja nueva se califica
una sola vez con máx. 2 fotos (las más recientes) y una mala pasa al servo.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

cv2 = pytest.importorskip("cv2")

from src.e5_images import E5ImageSource
from src.station_listener import StationListener
from tests.test_station_multi_photo import DARK, BRIGHT, make_stub_predictor


def img(id_imagen, id_fruta, id_lote="L1"):
    return {"id_imagen": id_imagen, "id_lote": id_lote, "id_fruta": id_fruta,
            "url": f"/api/v1/imagenes-e1/{id_imagen}"}


class FakeE5(E5ImageSource):
    """E5 en memoria: `listing` es la lista (más reciente primero), `frames` id_imagen -> imagen."""

    def __init__(self, **kw):
        kw.setdefault("photo_timeout_sec", 60.0)
        super().__init__(base_url="http://e5", **kw)
        self.listing = []
        self.frames = {}

    def list_images(self):
        return list(self.listing)

    def download_image(self, meta):
        return self.frames[meta["id_imagen"]]


class FakeDeflector:
    def __init__(self):
        self.calls = []

    def evaluate_prediction(self, predicted_class, confidence):
        self.calls.append(predicted_class)
        return {"action": "waiting_sensor" if predicted_class == "mal_estado" else "accept"}

    def close(self):
        pass


def make_listener(src, deflector=None, tmp_path=None):
    return StationListener(
        predictor=make_stub_predictor(), shm_dir=tmp_path, e5_images=src,
        e5_images_poll_sec=0.0, deflector=deflector,
    )


def test_backlog_ignored_on_start_new_fruit_processed(tmp_path):
    src = FakeE5()
    src.listing = [img("b", "N1"), img("a", "N1")]
    assert src.poll_ready() == []  # ya estaba en E5 al arrancar

    src.listing = [img("d", "N2"), img("c", "N2")] + src.listing
    ready = src.poll_ready()
    assert [r["id_fruta"] for r in ready] == ["N2"]
    assert [m["id_imagen"] for m in ready[0]["images"]] == ["d", "c"]
    assert src.poll_ready() == []  # no se repite


def test_include_latest_on_start(tmp_path):
    src = FakeE5(include_latest_on_start=True)
    src.listing = [img("c", "N2"), img("b", "N1"), img("a", "N1")]
    ready = src.poll_ready()  # N2 tiene 1 sola foto pero se toma igual
    assert [r["id_fruta"] for r in ready] == ["N2"]


def test_max_two_photos_and_waits_for_second(tmp_path):
    src = FakeE5()
    src.poll_ready()
    src.listing = [img("x1", "N5")]
    assert src.poll_ready() == []  # espera la 2ª foto
    src.listing = [img("x3", "N5"), img("x2", "N5"), img("x1", "N5")]
    ready = src.poll_ready()
    assert [m["id_imagen"] for m in ready[0]["images"]] == ["x3", "x2"]


def test_single_photo_after_timeout(tmp_path):
    src = FakeE5(photo_timeout_sec=0.0)
    src.poll_ready()
    src.listing = [img("x1", "N6")]
    ready = src.poll_ready()
    assert ready and ready[0]["complete"] is False


def test_listener_bad_orange_goes_to_servo(tmp_path):
    src = FakeE5()
    deflector = FakeDeflector()
    listener = make_listener(src, deflector, tmp_path)
    assert listener.process_e5_oranges() == []

    src.listing = [img("m2", "N7"), img("m1", "N7"), img("g2", "N8"), img("g1", "N8")]
    src.frames = {"m1": DARK, "m2": DARK, "g1": BRIGHT, "g2": BRIGHT}
    src.listing = src.listing[2:]  # primero pasa la buena N8
    out = listener.process_e5_oranges()
    src.listing = [img("m2", "N7"), img("m1", "N7")] + src.listing
    out += listener.process_e5_oranges()

    assert [(o["id_fruta"], o["predicted_class"]) for o in out] == [
        ("N8", "buen_estado"), ("N7", "mal_estado")]
    assert deflector.calls == ["buen_estado", "mal_estado"]
    assert out[1]["servo_action"]["action"] == "waiting_sensor"
    assert out[1]["photos_count"] == 2 and out[1]["id_lote"] == "L1"


def test_reused_id_fruta_is_a_new_orange(tmp_path):
    """E1 puede repetir id_fruta (p. ej. N-0001) en varias pasadas: cuentan las fotos nuevas."""
    src = FakeE5()
    src.listing = [img("old2", "N-0001"), img("old1", "N-0001")]
    assert src.poll_ready() == []  # ya estaba al arrancar

    src.listing = [img("new2", "N-0001"), img("new1", "N-0001")] + src.listing
    ready = src.poll_ready()
    assert [m["id_imagen"] for m in ready[0]["images"]] == ["new2", "new1"]
    assert src.poll_ready() == []

    src.listing = [img("new3", "N-0001")] + src.listing  # otra pasada más
    src.photo_timeout_sec = 0.0
    ready = src.poll_ready()
    assert [m["id_imagen"] for m in ready[0]["images"]] == ["new3"]
