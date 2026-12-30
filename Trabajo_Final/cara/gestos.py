"""Mide con MediaPipe si los ojos estan cerrados y la boca abierta."""

import time
from pathlib import Path

import cv2

MODELO = Path(__file__).resolve().parent.parent / "modelos" / "face_landmarker.task"
PUNTA_NARIZ = 1  # numero del punto en la malla de MediaPipe


class Gestos:
    def __init__(self):
        self.detector = None
        self.instante = 0
        try:
            import mediapipe
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as error:
            print(f"AVISO: sin los retos de parpadear y abrir la boca, falta {error.name}")
            return
        self.mediapipe = mediapipe
        self.detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            # Se lee aqui porque MediaPipe no abre rutas con tildes.
            base_options=BaseOptions(model_asset_buffer=MODELO.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True))

    @property
    def disponible(self):
        return self.detector is not None

    def medir(self, fotograma, cara):
        """Devuelve (ojos cerrados, boca abierta), de 0 a 1, o None si no ve la cara."""
        if self.detector is None or cara is None:
            return None
        imagen = self.mediapipe.Image(image_format=self.mediapipe.ImageFormat.SRGB,
                                      data=cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB))
        # Cada instante tiene que ser mayor que el anterior.
        self.instante = max(self.instante + 1, int(time.monotonic() * 1000))
        resultado = self.detector.detect_for_video(imagen, self.instante)
        if not resultado.face_landmarks:
            return None
        nariz = resultado.face_landmarks[0][PUNTA_NARIZ]
        alto, ancho = fotograma.shape[:2]
        x, y, w, h = cara[:4]
        if not (x <= nariz.x * ancho <= x + w and y <= nariz.y * alto <= y + h):
            return None  # es otra cara
        valores = {v.category_name: v.score for v in resultado.face_blendshapes[0]}
        ojos = (valores["eyeBlinkLeft"] + valores["eyeBlinkRight"]) / 2
        return ojos, valores["jawOpen"]

    def cerrar(self):
        if self.detector is not None:
            self.detector.close()
