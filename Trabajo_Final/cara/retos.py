"""Pide tres retos al azar para comprobar que hay una persona delante.

Aqui no se abre la camara: eso lo hace retos_en_directo.py.
"""

import secrets
import time

import numpy as np

from cara import detectar_caras as dc
from cara.antisuplantacion import IOU_MINIMO, iou

# nombre: (instruccion, segundos maximos, segundos que hay que aguantar)
RETOS = {
    "marca": ("Gira hasta la marca y aguanta", 10, 1),
    "pelota": ("Lleva la raya a la pelota", 7, 0.5),
    "izquierda": ("Gira a la izquierda", 6, 0.3),
    "derecha": ("Gira a la derecha", 6, 0.3),
    "arriba": ("Mira arriba y sube la barbilla", 8, 0.2),
    "parpadear": ("Parpadea 2 veces", 8, 0),
    "boca": ("Abre la boca", 6, 0.3),
}
OBLIGATORIOS = ["marca", "pelota"]  # siempre sale uno
OTROS = ["izquierda", "derecha", "arriba"]  # y dos de estos
GESTOS = ["parpadear", "boca"]  # o de estos, si funciona MediaPipe

# PROVISIONALES: por ajustar con la webcam.
GIRO_FRENTE = 0.10
GIRO_LADO = 0.20
SUBIDA_ARRIBA = 0.06
# Cuanto cambian los ojos y la boca respecto a como estaban de frente.
OJOS_CERRADOS, OJOS_ABIERTOS = 0.30, 0.15
BOCA_ABIERTA = 0.30
PARPADEOS = 2
MARCA_MINIMA, MARCA_MAXIMA = 0.20, 0.35
MARGEN_MARCA = 0.06
SITIOS_PELOTA = 3  # los segundos de la pelota son para cada sitio
PELOTA_MAXIMO = 0.35
SEPARACION_PELOTA = 0.25  # entre un sitio y el siguiente
MARGEN_PELOTA = 0.08
MOVIMIENTO_PELOTA = 0.08  # lo que se puede mover la cabeza mientras aguanta
ESPERA_PELOTA = 2  # segundos de mas en el primer sitio, para leer

SEGUNDOS_FRENTE = 1
SEGUNDOS_SIN_CARA = 0.5

azar = secrets.SystemRandom()


def elegir_retos(con_gestos=False):
    posibles = OTROS + GESTOS if con_gestos else OTROS
    otros = azar.sample(posibles, 2)
    while set(otros) == {"izquierda", "derecha"}:
        otros = azar.sample(posibles, 2)
    retos = [azar.choice(OBLIGATORIOS), *otros]
    azar.shuffle(retos)
    return retos


def elegir_sitios():
    """Sitios de la pelota: lejos del anterior y con alguno a cada lado."""
    while True:
        sitios = [azar.uniform(-PELOTA_MAXIMO, PELOTA_MAXIMO) for _ in range(SITIOS_PELOTA)]
        saltos = np.abs(np.diff([0, *sitios]))
        if saltos.min() >= SEPARACION_PELOTA and min(sitios) < 0 < max(sitios):
            return sitios


def medir_altura(cara):
    """Altura de la nariz: 0 en los ojos y 1 en la boca. Baja al mirar arriba."""
    puntos = cara[4:14].reshape(5, 2)
    ojos, nariz, boca = puntos[:2].mean(axis=0), puntos[2], puntos[3:].mean(axis=0)
    linea = boca - ojos
    return float((nariz - ojos) @ linea) / max(float(linea @ linea), 1.0)


class Retos:
    """Recuerda por que reto va. superado es None hasta que se termina."""

    def __init__(self, con_gestos=False):
        self.superado = None
        self.con_gestos = con_gestos
        self.gestos = None  # (ojos, boca) del ultimo fotograma
        self.lista = elegir_retos(con_gestos)
        self.indice = 0
        self.caja = None
        self.ultima_cara = None
        self.pedir_frente()

    def pedir_frente(self):
        """Antes de cada reto hay que volver al frente."""
        self.en_reto = False
        self.desde = None  # desde cuando se cumple lo que se pide
        self.alturas = []
        self.gestos_vistos = []
        self.objetivo = None

    def empezar_reto(self, ahora):
        self.en_reto = True
        self.desde = None
        self.inicio = ahora
        self.altura_frente = float(np.median(self.alturas))
        if self.con_gestos:
            self.ojos_frente, self.boca_frente = np.median(self.gestos_vistos, axis=0)
        self.parpadeos = 0
        self.ojos_cerrados = False
        if self.reto == "marca":
            lado = azar.choice([-1, 1])
            self.objetivo = lado * azar.uniform(MARCA_MINIMA, MARCA_MAXIMA)
        elif self.reto == "pelota":
            self.sitios = elegir_sitios()
            self.objetivo = self.sitios.pop(0)
            self.inicio += ESPERA_PELOTA
            self.giro_parada = None

    @property
    def reto(self):
        return self.lista[self.indice]

    @property
    def instruccion(self):
        if self.superado is not None:
            return "Retos superados" if self.superado else "Retos no superados"
        texto = RETOS[self.reto][0] if self.en_reto else "Mira al frente"
        return f"{self.indice + 1}/{len(self.lista)} {texto}"

    def actualizar(self, cara, motivos, ahora=None, gestos=None):
        """cara y motivos son los de captura_guiada.analizar() y gestos, los de Gestos.medir()."""
        if self.superado is not None:
            return
        ahora = time.monotonic() if ahora is None else ahora
        self.gestos = gestos
        if self.cara_perdida(cara, ahora):
            self.perder_cara()
        elif self.en_reto:
            self.seguir_reto(cara, ahora)
        elif self.aguanta(self.de_frente(cara, motivos), SEGUNDOS_FRENTE, ahora):
            self.empezar_reto(ahora)

    def cara_perdida(self, cara, ahora):
        """Si la cara falta un rato o salta de sitio, puede ser otra."""
        if cara is None:
            return (self.ultima_cara is not None
                    and ahora - self.ultima_cara > SEGUNDOS_SIN_CARA)
        caja = cara[:4].tolist()
        salta = self.caja is not None and iou(self.caja, caja) < IOU_MINIMO
        self.caja, self.ultima_cara = caja, ahora
        return salta

    def perder_cara(self):
        if self.en_reto or self.indice > 0:
            self.superado = False
        else:
            self.ultima_cara = None
            self.pedir_frente()

    def aguanta(self, correcto, segundos, ahora):
        if not correcto:
            self.desde = None
            return False
        if self.desde is None:
            self.desde = ahora
        return ahora - self.desde >= segundos

    def de_frente(self, cara, motivos):
        sin_gestos = self.con_gestos and self.gestos is None
        if cara is None or motivos or sin_gestos or abs(dc.medir_giro(cara)) > GIRO_FRENTE:
            self.alturas = []
            self.gestos_vistos = []
            return False
        self.alturas.append(medir_altura(cara))
        self.gestos_vistos.append(self.gestos)
        return True

    def seguir_reto(self, cara, ahora):
        _, maximo, aguantar = RETOS[self.reto]
        pasados = ahora - self.inicio
        if self.aguanta(cara is not None and self.cumple(cara), aguantar, ahora):
            if self.reto == "pelota" and self.sitios:
                self.mover_pelota(ahora)
            else:
                self.terminar_reto(True)
        elif pasados > maximo:
            self.terminar_reto(False)

    def mover_pelota(self, ahora):
        self.objetivo = self.sitios.pop(0)
        self.inicio = ahora
        self.desde = None

    def parado_en_pelota(self, giro):
        """Hay que pararse en la pelota: pasar por encima no cuenta."""
        if self.desde is None:
            self.giro_parada = giro
        elif abs(giro - self.giro_parada) > MOVIMIENTO_PELOTA:
            return False
        return abs(giro - self.objetivo) <= MARGEN_PELOTA

    def cumple_gesto(self, giro):
        if self.gestos is None or abs(giro) > GIRO_LADO:
            return False
        ojos, boca = self.gestos
        if self.reto == "boca":
            return boca >= self.boca_frente + BOCA_ABIERTA
        if ojos >= self.ojos_frente + OJOS_CERRADOS:
            self.ojos_cerrados = True
        elif self.ojos_cerrados and ojos <= self.ojos_frente + OJOS_ABIERTOS:
            self.ojos_cerrados = False  # el parpadeo cuenta al volver a abrirlos
            self.parpadeos += 1
        return self.parpadeos >= PARPADEOS

    def cumple(self, cara):
        giro = dc.medir_giro(cara)
        if self.reto in GESTOS:
            return self.cumple_gesto(giro)
        if self.reto == "pelota":
            return self.parado_en_pelota(giro)
        if self.reto == "marca":
            return abs(giro - self.objetivo) <= MARGEN_MARCA
        if self.reto == "izquierda":
            return giro <= -GIRO_LADO
        if self.reto == "derecha":
            return giro >= GIRO_LADO
        return medir_altura(cara) <= self.altura_frente - SUBIDA_ARRIBA

    def terminar_reto(self, bien):
        if not bien:
            self.superado = False
        elif self.indice + 1 == len(self.lista):
            self.superado = True
        else:
            self.indice += 1
            self.pedir_frente()
