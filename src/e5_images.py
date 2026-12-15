"""
Fuente de fotos desde la Estación 5 (E5).

E1 sube las fotos de cada naranja a E5 (POST /api/v1/ingest/e1/imagen). Este módulo consulta
GET /api/v1/imagenes-e1 (la más reciente primero), agrupa las fotos por (id_lote, id_fruta)
y entrega cada naranja NUEVA una sola vez, con un máximo de `max_photos` fotos (las más recientes).

"Nueva" se decide por FOTO (id_imagen) que esta estación no había visto, no por `recibida_en`
(los relojes de E5 y E2 pueden diferir) ni por id_fruta (E1 puede repetir el mismo id_fruta,
p. ej. N-0001, en varias pasadas). Las fotos nuevas de un mismo id_fruta forman una naranja;
si llega otra foto de ese id_fruta después de calificarla, es otra pasada.
Lo que ya estaba en E5 al arrancar se ignora (salvo la naranja más reciente si
`include_latest_on_start=True`).
"""

from typing import Any, Dict, List, Optional, Tuple
import json
import socket
import time
import urllib.error
import urllib.request

import numpy as np

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

E5_IMAGES_LIST_PATH = "/api/v1/imagenes-e1"
DEFAULT_MAX_PHOTOS = 2

FruitKey = Tuple[str, str]  # (id_lote, id_fruta)


class E5ImageError(RuntimeError):
    pass


class E5ImageSource:
    def __init__(
        self,
        base_url: str,
        timeout_sec: float = 3.0,
        list_limit: int = 20,
        max_photos: int = DEFAULT_MAX_PHOTOS,
        photo_timeout_sec: float = 2.0,
        include_latest_on_start: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.list_limit = max(1, min(500, int(list_limit)))
        self.max_photos = max(1, int(max_photos))
        self.photo_timeout_sec = photo_timeout_sec
        self.include_latest_on_start = include_latest_on_start
        self._initialized = False
        self._seen_images: Dict[str, float] = {}       # id_imagen ya usadas o ignoradas
        self._first_seen: Dict[FruitKey, float] = {}   # time.monotonic() al ver la naranja
        self._first_seen_wall: Dict[FruitKey, float] = {}

    # ---------------------------------------------------------------- HTTP
    def _get(self, path: str) -> Tuple[bytes, str]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.read(), resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as err:
            raise E5ImageError(f"HTTP {err.code} en {path}") from err
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as err:
            raise E5ImageError(f"{path}: {err}") from err

    def list_images(self) -> List[Dict[str, Any]]:
        body, _ = self._get(f"{E5_IMAGES_LIST_PATH}?limit={self.list_limit}")
        try:
            data = json.loads(body.decode("utf-8"))
        except ValueError as err:
            raise E5ImageError(f"Respuesta inválida de {E5_IMAGES_LIST_PATH}") from err
        return list(data.get("imagenes") or [])

    def download_image(self, meta: Dict[str, Any]) -> Optional[np.ndarray]:
        url = meta.get("url") or f"{E5_IMAGES_LIST_PATH}/{meta['id_imagen']}"
        body, _ = self._get(url)
        if not HAS_OPENCV:
            raise E5ImageError("OpenCV no disponible para decodificar imágenes de E5")
        frame = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
        return frame

    # ------------------------------------------------------------ Agrupar
    @staticmethod
    def group_by_fruit(images: List[Dict[str, Any]]) -> Dict[FruitKey, List[Dict[str, Any]]]:
        """Agrupa conservando el orden de E5 (más reciente primero). También ordena las frutas así."""
        groups: Dict[FruitKey, List[Dict[str, Any]]] = {}
        for img in images:
            if not img.get("id_fruta") or not (img.get("url") or img.get("id_imagen")):
                continue
            key = (str(img.get("id_lote") or ""), str(img["id_fruta"]))
            groups.setdefault(key, []).append(img)
        return groups

    @staticmethod
    def _image_id(meta: Dict[str, Any]) -> str:
        return str(meta.get("id_imagen") or meta.get("url"))

    def _mark_done(self, key: FruitKey, imgs: List[Dict[str, Any]]) -> None:
        now = time.monotonic()
        for meta in imgs:
            self._seen_images[self._image_id(meta)] = now
        self._first_seen.pop(key, None)
        self._first_seen_wall.pop(key, None)
        if len(self._seen_images) > 5000:  # acotar memoria en turnos largos
            for old in sorted(self._seen_images, key=self._seen_images.get)[:1000]:
                del self._seen_images[old]

    # --------------------------------------------------------------- Poll
    def poll_ready(self) -> List[Dict[str, Any]]:
        """
        Retorna las naranjas listas para calificar, de la más antigua a la más reciente:
        [{"id_lote", "id_fruta", "images": [meta...], "photo_time": monotonic, "complete": bool}]
        Una naranja está lista cuando tiene `max_photos` fotos o pasó `photo_timeout_sec`
        desde que se vio su primera foto.
        """
        images = self.list_images()
        now = time.monotonic()

        if not self._initialized:
            self._initialized = True
            groups = self.group_by_fruit(images)
            keys = list(groups)
            if self.include_latest_on_start and keys:
                # La última naranja ya existente: sus fotos más recientes quedan como nuevas
                latest = groups[keys[0]][: self.max_photos]
                latest_ids = {self._image_id(m) for m in latest}
                self._mark_done(None, [m for m in images if self._image_id(m) not in latest_ids])
                self._first_seen[keys[0]] = now - self.photo_timeout_sec
            else:
                self._mark_done(None, images)

        new_images = [m for m in images if self._image_id(m) not in self._seen_images]
        groups = self.group_by_fruit(new_images)

        ready: List[Dict[str, Any]] = []
        for key, imgs in groups.items():
            first = self._first_seen.setdefault(key, now)
            self._first_seen_wall.setdefault(key, time.time())
            complete = len(imgs) >= self.max_photos
            if not complete and (now - first) < self.photo_timeout_sec:
                continue
            ready.append({
                "id_lote": key[0] or None,
                "id_fruta": key[1],
                "images": imgs[: self.max_photos],
                "photo_time": first,
                "complete": complete,
            })
            # Todas las fotos nuevas de esta naranja quedan usadas (si hubo más de max_photos,
            # se calificó con las más recientes)
            self._mark_done(key, imgs)

        # Olvidar "en espera" de naranjas que ya no aparecen en la lista
        for key in list(self._first_seen):
            if key not in groups:
                self._first_seen.pop(key, None)
                self._first_seen_wall.pop(key, None)

        ready.reverse()  # E5 lista primero la más reciente; calificar en orden de paso
        return ready
