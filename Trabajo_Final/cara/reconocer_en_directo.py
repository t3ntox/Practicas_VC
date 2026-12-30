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


def main(caras_medias=None, para_abrir=False):
    """Sin argumentos reconoce a las personas guardadas; con caras_medias, solo a esa.

    Con para_abrir devuelve True al reconocer a la persona y False si no lo consigue.
    """
    if caras_medias is None:
        personas = pe.cargar_personas()
    else:
        personas = {"Reconocido": caras_medias}
    if not personas:
        raise SystemExit("No hay ninguna persona registrada")
    modelo = rc.cargar_modelo()
    detector = dc.crear_detector()
    antisuplantacion = AntiSuplantacion()
    camara = cv2.VideoCapture(dc.CAMARA)
    numero = 0
    resultado = None  # ultimo texto y color; None si aun no hay
    aciertos = deque(maxlen=RECONOCIMIENTOS)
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
                aciertos.clear()
                textos, color = motivos, dc.ROJO
            else:
                if resultado is None or numero % CADA_CUANTOS == 0:
                    vector = rc.calcular_vector(modelo, fotograma, cara)
                    nombre, valor = rc.identificar(vector, personas)
                    aciertos.append(nombre is not None)
                    if para_abrir and sum(aciertos) >= ACIERTOS:
                        return True
                    if nombre is None:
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
        return False


if __name__ == "__main__":
    main()
