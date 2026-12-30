"""Registro de quien abre las carpetas, con una foto cifrada de los intentos fallidos."""

import uuid
from datetime import datetime, timedelta

import cv2
import numpy as np

from boveda import boveda
from datos import base as bd

DIAS_FOTOS = 30


def carpeta_fotos():
    return bd.RUTA.parent / "fotos"


def registrar(carpeta_id, nombre, metodo, resultado, foto=None):
    """foto es una imagen de OpenCV, o None."""
    borrar_fotos_antiguas()
    archivo = None
    if foto is not None:
        archivo = f"{uuid.uuid4()}.bin"
        carpeta_fotos().mkdir(parents=True, exist_ok=True)
        jpg = cv2.imencode(".jpg", foto)[1].tobytes()
        cifrada = boveda.dpapi(boveda.crypt32.CryptProtectData, jpg)
        (carpeta_fotos() / archivo).write_bytes(cifrada)
    with bd.conectar() as base:
        base.execute(
            "INSERT INTO accesos (fecha, carpeta_id, nombre, metodo, resultado, foto)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(" ", "seconds"), carpeta_id, nombre, metodo, resultado,
             archivo))


def borrar_fotos_antiguas():
    # shortcut: solo se ejecuta al anotar un acceso; si la app pasa a estar siempre
    # abierta, llamarla tambien una vez al dia.
    limite = (datetime.now() - timedelta(days=DIAS_FOTOS)).isoformat(" ", "seconds")
    with bd.conectar() as base:
        antiguas = base.execute("SELECT id, foto FROM accesos WHERE foto IS NOT NULL"
                                " AND fecha < ?", (limite,)).fetchall()
        for fila in antiguas:
            (carpeta_fotos() / fila["foto"]).unlink(missing_ok=True)
            base.execute("UPDATE accesos SET foto = NULL WHERE id = ?", (fila["id"],))


def ultimos(cuantos=20):
    """Los accesos mas recientes, con la ruta de la carpeta."""
    with bd.conectar() as base:
        filas = base.execute(
            "SELECT fecha, ruta, nombre, metodo, resultado, foto FROM accesos"
            " LEFT JOIN carpetas ON carpetas.id = carpeta_id"
            " ORDER BY accesos.id DESC LIMIT ?", (cuantos,)).fetchall()
    return [dict(fila) for fila in filas]


def ver_foto(archivo):
    """Descifra una foto de ultimos() y la devuelve como imagen de OpenCV."""
    cifrada = (carpeta_fotos() / archivo).read_bytes()
    jpg = boveda.dpapi(boveda.crypt32.CryptUnprotectData, cifrada)
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
