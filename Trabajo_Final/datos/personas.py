"""Guarda en la base de datos las caras medias de las personas registradas."""

import sqlite3
import uuid

import numpy as np

from boveda import boveda
from cara.reconocimiento import MODELO
from datos.base import conectar, id_persona

VERSION_MODELO = MODELO.stem
POSTURAS = ["frente", "izquierda", "derecha"]


def cifrar_caras(persona_id, caras_medias):
    # Con el id dentro, no sirve copiar las caras de una persona en la fila de otra.
    caras = {postura: caras_medias[postura].tolist() for postura in POSTURAS}
    return boveda.cifrar_windows({"persona": persona_id, "caras": caras})


def descifrar_caras(persona_id, cifrado):
    datos = boveda.descifrar_windows(cifrado)
    if datos["persona"] != persona_id:
        raise ValueError("Las caras guardadas son de otra persona")
    return {postura: np.array(datos["caras"][postura], np.float32) for postura in POSTURAS}


def existe(nombre):
    with conectar() as base:
        fila = base.execute("SELECT id FROM personas WHERE nombre = ?", (nombre,)).fetchone()
    return fila is not None


def guardar_persona(nombre, caras_medias):
    if existe(nombre):
        raise ValueError(f"Ya hay una persona llamada {nombre}: borrala antes o usa otro nombre")
    persona_id = str(uuid.uuid4())
    with conectar() as base:
        base.execute(
            "INSERT INTO personas VALUES (?, ?, ?, ?)",
            (persona_id, nombre, cifrar_caras(persona_id, caras_medias), VERSION_MODELO),
        )


def cambiar_caras(nombre, caras_medias):
    """Quien llama debe comprobar antes que es esa persona: conserva sus permisos."""
    with conectar() as base:
        persona_id = id_persona(base, nombre)
        base.execute(
            "UPDATE personas SET caras_medias = ?, version_modelo = ? WHERE id = ?",
            (cifrar_caras(persona_id, caras_medias), VERSION_MODELO, persona_id),
        )


def cargar_personas(carpeta_id=None):
    """Devuelve {nombre: caras_medias} de todos o, con carpeta_id, de sus autorizados."""
    consulta = "SELECT * FROM personas"
    valores = ()
    if carpeta_id is not None:
        consulta += " WHERE id IN (SELECT persona_id FROM permisos WHERE carpeta_id = ?)"
        valores = (carpeta_id,)
    with conectar() as base:
        filas = base.execute(consulta, valores).fetchall()

    personas = {}
    for fila in filas:
        nombre = fila["nombre"]
        if fila["version_modelo"] != VERSION_MODELO:
            print(f"{nombre} se registro con otro modelo: tiene que repetir la captura")
            continue
        try:
            personas[nombre] = descifrar_caras(fila["id"], fila["caras_medias"])
        except (boveda.ErrorBoveda, ValueError, KeyError):
            print(f"AVISO: no se pueden leer las caras de {nombre}")
    return personas


def borrar_persona(nombre):
    """Borra tambien sus permisos. No deja borrar al propietario de una carpeta."""
    try:
        with conectar() as base:
            base.execute("DELETE FROM personas WHERE id = ?", (id_persona(base, nombre),))
    except sqlite3.IntegrityError:
        raise ValueError(f"{nombre} es propietario de alguna carpeta: cedela antes") from None
