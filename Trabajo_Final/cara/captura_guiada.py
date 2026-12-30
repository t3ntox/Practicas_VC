"""Guia al usuario (frente, izquierda, derecha) y reune fotogramas validos.

CapturaGuiada no abre la camara ni muestra ventanas: recibe fotogramas y
devuelve el estado, asi que sirve igual en la aplicacion y en un cuaderno.
main() es una prueba con la webcam; se cierra con 'q' o Esc.
"""

import threading
import time
import winsound  # viene con Python, solo en Windows

import cv2

from cara import detectar_caras as dc
from cara.antisuplantacion import AntiSuplantacion

SEGUNDOS_POR_POSTURA = 5  # solo cuenta el tiempo con la imagen y el giro correctos
FOTOGRAMAS_POR_POSTURA = 5  # el tiempo se reparte en partes: el mejor de cada una
# (nombre, instruccion, giro minimo, giro maximo), con la imagen en espejo.
# PROVISIONALES: por ajustar con los valores de Giro medidos con la webcam.
POSTURAS = [
    ("frente", "Mira al frente", -0.10, 0.10),
    ("izquierda", "Gira a la izquierda", -0.45, -0.20),
    ("derecha", "Gira a la derecha", 0.20, 0.45),
]
VENTANA = "Captura guiada"

SONIDO = True  # False para apagarlo
# Cada sonido es una lista de pitidos (frecuencia en Hz, duracion en ms).
SONIDO_CAPTURA = [(700, 60)]  # fotograma guardado: el giro es correcto y cuenta
SONIDO_CAMBIO = [(1000, 150), (1400, 250)]  # postura completa: toca la siguiente
SONIDO_FIN = [(1000, 150), (1300, 150), (1700, 400)]


def puntuar(fotograma, cara, minimo, maximo):
    """Cuanto conviene guardar el fotograma: nitido y centrado en el rango de giro.

    En el borde del rango la nitidez cuenta la mitad que en el centro.
    """
    centro, margen = (minimo + maximo) / 2, (maximo - minimo) / 2
    alejamiento = min(abs(dc.medir_giro(cara) - centro) / margen, 1.0)
    return dc.medir_calidad(fotograma, cara)["nitidez"] * (1 - alejamiento / 2)


class CapturaGuiada:
    """Recuerda por que postura va y guarda los mejores fotogramas de cada una."""

    def __init__(self):
        # Por cada postura, una lista de (fotograma, cara).
        self.capturas = {nombre: [] for nombre, *_ in POSTURAS}
        self.indice = 0
        self.empezar_postura()

    def empezar_postura(self):
        self.segundos = 0.0
        self.ultimo_valido = None  # instante del fotograma anterior, si era valido
        self.mejor_puntuacion = 0.0  # la del ultimo fotograma guardado

    @property
    def postura(self):
        """Postura pendiente, o None si ya estan todas."""
        return POSTURAS[self.indice] if self.indice < len(POSTURAS) else None

    @property
    def total(self):
        """Fotogramas guardados entre todas las posturas."""
        return sum(len(lista) for lista in self.capturas.values())

    def actualizar(self, fotograma, cara, motivos, ahora=None):
        """Tiene en cuenta el fotograma si es valido y con la postura pedida.

        cara es una fila de detectar(), o None si no hay exactamente una.
        motivos es la lista de motivos de rechazo; vacia si la imagen sirve.
        ahora es el instante en segundos; por defecto, el del reloj.
        """
        ahora = time.monotonic() if ahora is None else ahora
        valido = self.es_valido(cara, motivos)
        if valido:
            self.contar_tiempo(ahora)
            self.guardar_si_mejora(fotograma, cara)
            if self.segundos >= SEGUNDOS_POR_POSTURA:
                self.indice += 1
                self.empezar_postura()
        else:
            self.ultimo_valido = None
        return self.estado(valido)

    def es_valido(self, cara, motivos):
        if self.postura is None or cara is None or motivos:
            return False
        _, _, minimo, maximo = self.postura
        return minimo <= dc.medir_giro(cara) <= maximo

    def contar_tiempo(self, ahora):
        if self.ultimo_valido is not None:
            # Con tope, para que un paron de la camara no se salte una parte.
            tope = SEGUNDOS_POR_POSTURA / FOTOGRAMAS_POR_POSTURA / 2
            self.segundos += min(ahora - self.ultimo_valido, tope)
        self.ultimo_valido = ahora

    def guardar_si_mejora(self, fotograma, cara):
        """Se queda con el fotograma mejor puntuado de cada parte del tiempo."""
        nombre, _, minimo, maximo = self.postura
        lista = self.capturas[nombre]
        parte = int(self.segundos * FOTOGRAMAS_POR_POSTURA / SEGUNDOS_POR_POSTURA)
        if parte >= FOTOGRAMAS_POR_POSTURA:
            return
        puntuacion = puntuar(fotograma, cara, minimo, maximo)
        # Copia, para que lo que se dibuje despues no la altere.
        if parte == len(lista):
            lista.append((fotograma.copy(), cara.copy()))
        elif puntuacion > self.mejor_puntuacion:
            lista[-1] = (fotograma.copy(), cara.copy())
        else:
            return
        self.mejor_puntuacion = puntuacion

    def estado(self, valido=False):
        if self.postura is None:
            return {"instruccion": "Captura terminada", "valido": valido,
                    "terminada": True}
        tiempo = f"{self.segundos:.1f}/{SEGUNDOS_POR_POSTURA} s"
        return {"instruccion": f"{self.postura[1]} ({tiempo})",
                "valido": valido, "terminada": False}


def analizar(detector, antisuplantacion, fotograma):
    """Devuelve la cara (None si no hay exactamente una) y los motivos de rechazo."""
    caras = dc.detectar(detector, fotograma)
    if len(caras) != 1:
        antisuplantacion.reiniciar()
        return None, ["Debe haber en pantalla 1 cara."]
    cara = caras[0]
    motivos = dc.motivos_rechazo(dc.medir_calidad(fotograma, cara))
    if motivos:
        # La media de 10 debe salir de fotogramas seguidos, todos con calidad.
        antisuplantacion.reiniciar()
    else:
        _, motivos = dc.comprobar_suplantacion(antisuplantacion, fotograma, cara)
    return cara, motivos


def sonar(pitidos):
    """Suena en otro hilo, para no parar la imagen."""
    if not SONIDO:
        return

    def tocar():
        for frecuencia, duracion in pitidos:
            winsound.Beep(frecuencia, duracion)
    threading.Thread(target=tocar).start()


def main():
    """Prueba con la webcam. Devuelve las capturas, aunque se cierre antes."""
    detector = dc.crear_detector()
    antisuplantacion = AntiSuplantacion()
    captura = CapturaGuiada()
    camara = cv2.VideoCapture(dc.CAMARA)
    try:
        if not camara.isOpened():
            raise SystemExit(f"No se puede abrir la camara {dc.CAMARA}")
        while captura.postura is not None:
            leido, fotograma = camara.read()
            if not leido:
                raise SystemExit("La camara ha dejado de enviar imagen")
            fotograma = cv2.flip(fotograma, 1)
            cara, motivos = analizar(detector, antisuplantacion, fotograma)
            indice, total = captura.indice, captura.total
            estado = captura.actualizar(fotograma, cara, motivos)
            if estado["terminada"]:
                sonar(SONIDO_FIN)
            elif captura.indice > indice:
                sonar(SONIDO_CAMBIO)
            elif captura.total > total:
                sonar(SONIDO_CAPTURA)

            color = dc.ROJO if motivos else dc.VERDE
            lineas = [estado["instruccion"], *motivos]
            if cara is not None:
                dc.dibujar_cara(fotograma, cara, color)
                lineas.insert(1, f"Giro: {dc.medir_giro(cara):+.2f}")
            dc.escribir(fotograma, lineas, color)
            cv2.imshow(VENTANA, fotograma)
            tecla = cv2.waitKey(1) & 0xFF
            cerrada = cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1
            if tecla in (ord("q"), 27) or cerrada:
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()
    return captura.capturas


if __name__ == "__main__":
    for nombre, fotogramas in main().items():
        print(f"{nombre}: {len(fotogramas)} fotogramas")
