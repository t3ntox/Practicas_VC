"""Comprueba quien esta delante y que no es una foto ni un video.

La reconoce, le pide tres retos y vuelve a reconocerla entre uno y otro y al final.
Se cierra con 'q' o Esc, y entonces cuenta como que no.
"""

import time
from collections import deque

import cv2

from cara import captura_guiada
from cara import detectar_caras as dc
from cara import reconocimiento as rc
from cara import retos_en_directo as rt
from cara.antisuplantacion import AntiSuplantacion
from cara.gestos import Gestos
from cara.reconocer_en_directo import ACIERTOS, CADA_CUANTOS, RECONOCIMIENTOS
from cara.retos import Retos
from datos import personas as pe

VENTANA = "Verificar"
SEGUNDOS_PRIMERA = 30  # para reconocer a la persona al empezar
SEGUNDOS_SIGUIENTES = 10  # para volver a reconocerla despues de cada reto


class Verificacion:
    """Recuerda por donde va. resultado es None hasta que se termina."""

    def __init__(self, modelo, personas, con_gestos=False):
        self.modelo = modelo
        self.personas = personas
        self.nombre = None  # al reconocerla; desde entonces no vale ninguna otra
        self.foto = None  # ultima imagen con una cara que no ha valido
        self.retos = Retos(con_gestos)
        self.resultado = None
        self.limite = None
        self.reconocidos = deque(maxlen=RECONOCIMIENTOS)  # nombres; None si no era nadie
        self.numero = 0

    @property
    def reconocida(self):
        return self.nombre is not None and self.reconocidos.count(self.nombre) >= ACIERTOS

    @property
    def instruccion(self):
        if self.resultado is not None:
            return "Verificado" if self.resultado else "No verificado"
        if self.retos.superado:
            return "Mira al frente para terminar"
        return self.retos.instruccion

    def actualizar(self, fotograma, cara, motivos, ahora=None, gestos=None):
        """Devuelve los motivos por los que aun no se puede seguir."""
        if self.resultado is not None:
            return motivos
        ahora = time.monotonic() if ahora is None else ahora
        if self.limite is None:
            self.limite = ahora + SEGUNDOS_PRIMERA
        if self.retos.en_reto:
            self.seguir_reto(cara, motivos, ahora, gestos)
        else:
            motivos = self.mirar_al_frente(fotograma, cara, motivos, ahora, gestos)
        if self.resultado is False and cara is not None:
            self.foto = fotograma.copy()
        return motivos

    def seguir_reto(self, cara, motivos, ahora, gestos):
        indice = self.retos.indice
        self.retos.actualizar(cara, motivos, ahora, gestos)
        if self.retos.superado is False:
            self.resultado = False
        elif self.retos.superado or self.retos.indice > indice:
            self.reconocidos.clear()
            self.retos.pedir_frente()
            self.limite = ahora + SEGUNDOS_SIGUIENTES

    def mirar_al_frente(self, fotograma, cara, motivos, ahora, gestos):
        self.reconocer(fotograma, cara, motivos)
        if not motivos and not self.reconocida:
            motivos = ["Comprobando quien eres"]
        if ahora > self.limite:
            self.resultado = False
        elif self.retos.superado:
            if self.retos.cara_perdida(cara, ahora):
                self.resultado = False
            elif not motivos:
                self.resultado = True
        else:
            self.retos.actualizar(cara, motivos, ahora, gestos)
            if self.retos.superado is False:
                self.resultado = False
        return motivos

    def reconocer(self, fotograma, cara, motivos):
        if motivos:
            self.reconocidos.clear()
            self.numero = 0
            if cara is not None:
                self.foto = fotograma.copy()
            return
        if self.numero % CADA_CUANTOS == 0:
            vector = rc.calcular_vector(self.modelo, fotograma, cara)
            nombre, _ = rc.identificar(vector, self.personas)
            self.reconocidos.append(nombre)
            if nombre is None:
                self.foto = fotograma.copy()
            elif self.nombre is None and self.reconocidos.count(nombre) >= ACIERTOS:
                self.nombre = nombre
        self.numero += 1


def verificar(personas):
    """Busca a una de personas ({nombre: caras_medias}) y le pide los retos.

    Devuelve su nombre (None si no lo consigue) y, si no, la ultima foto con una cara
    rechazada (None si no se vio ninguna).
    """
    if not personas:
        raise SystemExit("No hay ninguna persona registrada")
    gestos = Gestos()
    verificacion = Verificacion(rc.cargar_modelo(), personas, gestos.disponible)
    retos = verificacion.retos
    detector = dc.crear_detector()
    antisuplantacion = AntiSuplantacion()
    camara = cv2.VideoCapture(dc.CAMARA)
    try:
        if not camara.isOpened():
            raise SystemExit(f"No se puede abrir la camara {dc.CAMARA}")
        while verificacion.resultado is None:
            leido, fotograma = camara.read()
            if not leido:
                raise SystemExit("La camara ha dejado de enviar imagen")
            fotograma = cv2.flip(fotograma, 1)
            cara, motivos = captura_guiada.analizar(detector, antisuplantacion, fotograma)
            antes = retos.indice, retos.superado
            objetivo = retos.objetivo
            medidas = gestos.medir(fotograma, cara)
            motivos = verificacion.actualizar(fotograma, cara, motivos, gestos=medidas)
            if verificacion.resultado is not None:
                sonido = captura_guiada.SONIDO_FIN if verificacion.resultado else rt.SONIDO_FALLO
                captura_guiada.sonar(sonido)
            elif (retos.indice, retos.superado) != antes:
                captura_guiada.sonar(captura_guiada.SONIDO_CAMBIO)
            elif objetivo is not None and retos.objetivo != objetivo:
                captura_guiada.sonar(captura_guiada.SONIDO_CAPTURA)  # la pelota salta

            color = dc.ROJO if verificacion.resultado is False else dc.VERDE
            rt.dibujar(fotograma, retos, cara, motivos, verificacion.instruccion, color)
            cv2.imshow(VENTANA, fotograma)
            tecla = cv2.waitKey(1 if verificacion.resultado is None else 2000) & 0xFF
            cerrada = cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1
            if tecla in (ord("q"), 27) or cerrada:
                break
    finally:
        camara.release()
        gestos.cerrar()
        cv2.destroyAllWindows()
    if verificacion.resultado:
        return verificacion.nombre, None
    return None, verificacion.foto


def main():
    nombre, _ = verificar(pe.cargar_personas())
    print(f"Verificado: {nombre}" if nombre else "No verificado")


if __name__ == "__main__":
    main()
