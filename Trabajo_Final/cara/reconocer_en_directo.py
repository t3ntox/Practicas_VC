"""Dice en la ventana de la camara quien es la persona. Se cierra con 'q' o Esc."""

import time
from collections import deque

import cv2

from cara import captura_guiada
from cara import detectar_caras as dc
from cara import reconocimiento as rc
from cara.antisuplantacion import AntiSuplantacion
from datos import personas as pe

VENTANA = "Reconocer en directo"

# Se reconoce en 1 de cada 5 fotogramas, para no cargar el procesador.
CADA_CUANTOS = 5

# Para abrir una carpeta: 3 aciertos en los 5 ultimos reconocimientos.
ACIERTOS = 3
RECONOCIMIENTOS = 5
SEGUNDOS_PARA_ABRIR = 30


def main(personas=None, para_abrir=False):
    """Reconoce a las de personas ({nombre: caras_medias}) o, sin ellas, a todas.

    Con para_abrir devuelve el nombre de quien ha reconocido (None si a nadie) y, si no,
    la ultima foto con una cara rechazada (None si no se vio ninguna).
    """
    if personas is None:
        personas = pe.cargar_personas()
    if not personas:
        raise SystemExit("No hay ninguna persona registrada")
    modelo = rc.cargar_modelo()
    detector = dc.crear_detector()
    antisuplantacion = AntiSuplantacion()
    camara = cv2.VideoCapture(dc.CAMARA)
    numero = 0
    resultado = None  # ultimo texto y color; None si aun no hay
    reconocidos = deque(maxlen=RECONOCIMIENTOS)  # nombres; None si no era nadie
    foto = None
    limite = time.monotonic() + SEGUNDOS_PARA_ABRIR
    try:
        if not camara.isOpened():
            raise SystemExit(f"No se puede abrir la camara {dc.CAMARA}")
        while not para_abrir or time.monotonic() < limite:
            leido, fotograma = camara.read()
            if not leido:
                raise SystemExit("La camara ha dejado de enviar imagen")
            fotograma = cv2.flip(fotograma, 1)  # en espejo, como en la captura
            cara, motivos = captura_guiada.analizar(detector, antisuplantacion, fotograma)

            if motivos:
                # Se olvida el resultado: la siguiente cara puede ser de otra persona.
                resultado = None
                reconocidos.clear()
                if cara is not None:
                    foto = fotograma.copy()  # antes de dibujar encima
                textos, color = motivos, dc.ROJO
            else:
                if resultado is None or numero % CADA_CUANTOS == 0:
                    vector = rc.calcular_vector(modelo, fotograma, cara)
                    nombre, valor = rc.identificar(vector, personas)
                    reconocidos.append(nombre)
                    # Los aciertos tienen que ser todos de la misma persona.
                    if para_abrir and nombre and reconocidos.count(nombre) >= ACIERTOS:
                        return nombre, None
                    if nombre is None:
                        foto = fotograma.copy()
                        resultado = f"No registrado ({valor:.0%})", dc.ROJO
                    else:
                        resultado = f"{nombre} ({valor:.0%})", dc.VERDE
                texto, color = resultado
                textos = [texto]
            numero += 1

            if cara is not None:
                dc.dibujar_cara(fotograma, cara, color)
            dc.escribir(fotograma, textos, color)
            cv2.imshow(VENTANA, fotograma)
            tecla = cv2.waitKey(1) & 0xFF
            cerrada = cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1
            if tecla in (ord("q"), 27) or cerrada:
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()
    if para_abrir:
        return None, foto


if __name__ == "__main__":
    main()
