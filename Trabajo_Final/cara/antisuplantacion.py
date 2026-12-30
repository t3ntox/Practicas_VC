"""Anti-suplantacion pasiva: estima con MiniFASNet si la cara es real.

Modelos y arquitectura (MiniFASNet.py), con licencia Apache-2.0:
https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
"""

from collections import deque
from pathlib import Path

import cv2
import torch

from modelos.MiniFASNet import MiniFASNetV1SE, MiniFASNetV2

# Con todos los hilos, torch y OpenCV compiten por el procesador y va mas lento.
torch.set_num_threads(2)

CARPETA = Path(__file__).parent.parent / "modelos"
# (arquitectura, pesos, cuantas veces la cara abarca el recorte)
MODELOS = [
    (MiniFASNetV2, "2.7_80x80_MiniFASNetV2.pth", 2.7),
    (MiniFASNetV1SE, "4_0_0_80x80_MiniFASNetV1SE.pth", 4.0),
]
LADO_ENTRADA = 80
CLASE_REAL = 1

NUM_FOTOGRAMAS = 10
IOU_MINIMO = 0.3  # por debajo, la cara ha saltado de sitio
# Por calibrar con ataques grabados. Con None se muestra, pero no se descarta.
UMBRAL_REAL = 0.9


def cargar_modelo(arquitectura, pesos):
    ruta = CARPETA / pesos
    if not ruta.is_file():
        raise SystemExit(f"Falta el modelo: {ruta}")
    with ruta.open("rb") as archivo:
        estado = torch.load(archivo, map_location="cpu", weights_only=True)
    # Los pesos se guardaron con DataParallel, que antepone 'module.'.
    estado = {clave.removeprefix("module."): valor for clave, valor in estado.items()}
    modelo = arquitectura(conv6_kernel=(5, 5))  # 5 corresponde a entradas de 80x80
    modelo.load_state_dict(estado)
    return modelo.eval()


def recortar(fotograma, caja, escala):
    """Recorta la cara con su entorno, igual que el codigo original."""
    alto_img, ancho_img = fotograma.shape[:2]
    x, y, ancho, alto = caja
    escala = min((alto_img - 1) / alto, (ancho_img - 1) / ancho, escala)
    x0, x1 = tramo(x + ancho / 2, ancho * escala, ancho_img - 1)
    y0, y1 = tramo(y + alto / 2, alto * escala, alto_img - 1)
    recorte = fotograma[y0:y1 + 1, x0:x1 + 1]
    return cv2.resize(recorte, (LADO_ENTRADA, LADO_ENTRADA))


def tramo(centro, longitud, maximo):
    """Inicio y fin del recorte en un eje; si se sale, se desplaza hacia dentro."""
    inicio, fin = centro - longitud / 2, centro + longitud / 2
    if inicio < 0:
        inicio, fin = 0, fin - inicio
    if fin > maximo:
        inicio, fin = max(inicio - (fin - maximo), 0), maximo
    return int(inicio), int(fin)


def iou(a, b):
    ancho = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    alto = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    comun = max(ancho, 0) * max(alto, 0)
    return comun / (a[2] * a[3] + b[2] * b[3] - comun)


class AntiSuplantacion:
    """Promedia la puntuacion de los ultimos fotogramas de una misma cara."""

    def __init__(self):
        self.modelos = [(cargar_modelo(arq, pesos), escala)
                        for arq, pesos, escala in MODELOS]
        self.puntuaciones = deque(maxlen=NUM_FOTOGRAMAS)
        self.caja = None

    def reiniciar(self):
        self.puntuaciones.clear()
        self.caja = None

    @torch.inference_mode()
    def puntuar(self, fotograma, caja):
        """Probabilidad (0 a 1) de que la cara de este fotograma sea real."""
        total = 0.0
        for modelo, escala in self.modelos:
            recorte = recortar(fotograma, caja, escala)
            # BGR y de 0 a 255, sin normalizar: asi se entrenaron los modelos.
            entrada = torch.from_numpy(recorte).permute(2, 0, 1).unsqueeze(0).float()
            total += modelo(entrada).softmax(dim=1)[0, CLASE_REAL].item()
        return total / len(self.modelos)

    def actualizar(self, fotograma, cara):
        """Anade un fotograma y devuelve la media acumulada."""
        caja = cara[:4].astype(int).tolist()
        if self.caja is not None and iou(self.caja, caja) < IOU_MINIMO:
            self.reiniciar()
        self.caja = caja
        self.puntuaciones.append(self.puntuar(fotograma, caja))
        return sum(self.puntuaciones) / len(self.puntuaciones)

    @property
    def completa(self):
        return len(self.puntuaciones) == NUM_FOTOGRAMAS
