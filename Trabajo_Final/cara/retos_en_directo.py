"""Hace los retos con la webcam. Se cierra con 'q' o Esc."""

import cv2

from cara import captura_guiada
from cara import detectar_caras as dc
from cara.antisuplantacion import AntiSuplantacion
from cara.gestos import Gestos
from cara.retos import BOCA_ABIERTA, OJOS_CERRADOS, PARPADEOS, SUBIDA_ARRIBA, Retos, medir_altura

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


def dibujar(fotograma, retos, cara, motivos, instruccion, color):
    lineas = [instruccion]
    if cara is not None:
        lineas.append(f"Giro: {dc.medir_giro(cara):+.2f}  Altura: {medir_altura(cara):.2f}")
        if retos.en_reto and retos.reto == "arriba":
            lineas[-1] += f" (baja a {retos.altura_frente - SUBIDA_ARRIBA:.2f})"
        if retos.en_reto and retos.gestos is not None:
            ojos, boca = retos.gestos
            if retos.reto == "parpadear":
                lineas.append(f"Parpadeos: {retos.parpadeos}/{PARPADEOS}  Ojos: {ojos:.2f}"
                              f" (cerrados: {retos.ojos_frente + OJOS_CERRADOS:.2f})")
            elif retos.reto == "boca":
                lineas.append(f"Boca: {boca:.2f} (sube a {retos.boca_frente + BOCA_ABIERTA:.2f})")
        if retos.objetivo is not None:
            dibujar_barra(fotograma, retos.objetivo, dc.medir_giro(cara))
    if not retos.en_reto:
        lineas += motivos
    dc.escribir(fotograma, lineas, color)


def main():
    """Devuelve True si se superan, False si no y None si se cierra antes."""
    detector = dc.crear_detector()
    antisuplantacion = AntiSuplantacion()
    gestos = Gestos()
    retos = Retos(gestos.disponible)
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
            retos.actualizar(cara, motivos, gestos=gestos.medir(fotograma, cara))
            if retos.superado is not None:
                sonido = captura_guiada.SONIDO_FIN if retos.superado else SONIDO_FALLO
                captura_guiada.sonar(sonido)
            elif retos.indice > indice:
                captura_guiada.sonar(captura_guiada.SONIDO_CAMBIO)
            elif objetivo is not None and retos.objetivo != objetivo:
                captura_guiada.sonar(captura_guiada.SONIDO_CAPTURA)  # la pelota salta

            color = dc.ROJO if retos.superado is False else dc.VERDE
            dibujar(fotograma, retos, cara, motivos, retos.instruccion, color)
            cv2.imshow(VENTANA, fotograma)
            # Al terminar se deja el resultado dos segundos en pantalla.
            tecla = cv2.waitKey(1 if retos.superado is None else 2000) & 0xFF
            cerrada = cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1
            if tecla in (ord("q"), 27) or cerrada:
                break
    finally:
        camara.release()
        gestos.cerrar()
        cv2.destroyAllWindows()
    return retos.superado


if __name__ == "__main__":
    print({True: "Superados", False: "No superados", None: "Cancelado"}[main()])
