"""Hace los retos con la webcam. Se cierra con 'q' o Esc."""

import cv2

from cara import captura_guiada
from cara import detectar_caras as dc
from cara.antisuplantacion import AntiSuplantacion
from cara.retos import Retos, medir_altura

VENTANA = "Retos"
GIRO_BARRA = 0.45  # giro en los extremos de la barra
SONIDO_FALLO = [(400, 500)]


def dibujar_barra(fotograma, objetivo, giro):
    """El circulo verde es adonde hay que ir y la raya blanca, tu cabeza."""
    alto, ancho = fotograma.shape[:2]
    y = alto - 40

    def posicion(valor):
        valor = min(max(valor, -GIRO_BARRA), GIRO_BARRA)
        return int(ancho / 2 + valor / GIRO_BARRA * ancho * 0.4)

    cv2.line(fotograma, (posicion(-GIRO_BARRA), y), (posicion(GIRO_BARRA), y), (200, 200, 200), 3)
    cv2.circle(fotograma, (posicion(objetivo), y), 14, dc.VERDE, -1)
    cv2.line(fotograma, (posicion(giro), y - 22), (posicion(giro), y + 22), (255, 255, 255), 4)


def main():
    """Devuelve True si se superan, False si no y None si se cierra antes."""
    detector = dc.crear_detector()
    antisuplantacion = AntiSuplantacion()
    retos = Retos()
    camara = cv2.VideoCapture(dc.CAMARA)
    try:
        if not camara.isOpened():
            raise SystemExit(f"No se puede abrir la camara {dc.CAMARA}")
        while retos.superado is None:
            leido, fotograma = camara.read()
            if not leido:
                raise SystemExit("La camara ha dejado de enviar imagen")
            fotograma = cv2.flip(fotograma, 1)
            cara, motivos = captura_guiada.analizar(detector, antisuplantacion, fotograma)
            indice, objetivo = retos.indice, retos.objetivo
            retos.actualizar(cara, motivos)
            if retos.superado is not None:
                sonido = captura_guiada.SONIDO_FIN if retos.superado else SONIDO_FALLO
                captura_guiada.sonar(sonido)
            elif retos.indice > indice:
                captura_guiada.sonar(captura_guiada.SONIDO_CAMBIO)
            elif objetivo is not None and retos.objetivo != objetivo:
                captura_guiada.sonar(captura_guiada.SONIDO_CAPTURA)  # la pelota salta

            lineas = [retos.instruccion]
            if cara is not None:
                lineas.append(f"Giro: {dc.medir_giro(cara):+.2f}  Altura: {medir_altura(cara):.2f}")
                if retos.objetivo is not None:
                    dibujar_barra(fotograma, retos.objetivo, dc.medir_giro(cara))
            if not retos.en_reto:
                lineas += motivos
            dc.escribir(fotograma, lineas, dc.ROJO if retos.superado is False else dc.VERDE)
            cv2.imshow(VENTANA, fotograma)
            # Al terminar se deja el resultado dos segundos en pantalla.
            tecla = cv2.waitKey(1 if retos.superado is None else 2000) & 0xFF
            cerrada = cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1
            if tecla in (ord("q"), 27) or cerrada:
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()
    return retos.superado


if __name__ == "__main__":
    print({True: "Superados", False: "No superados", None: "Cancelado"}[main()])
