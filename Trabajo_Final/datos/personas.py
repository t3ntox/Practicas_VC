"""Guarda en una base de datos las caras medias de las personas registradas."""

import os
import sqlite3
import uuid
from pathlib import Path

import numpy as np

from cara.reconocimiento import MODELO

RUTA = Path(os.environ["LOCALAPPDATA"]) / "Cerberus" / "cerberus.db"
VERSION_MODELO = MODELO.stem
POSTURAS = ["frente", "izquierda", "derecha"]


def conectar():
    RUTA.parent.mkdir(parents=True, exist_ok=True)
    base = sqlite3.connect(RUTA)
    base.execute("PRAGMA foreign_keys = ON")
    base.execute("""
        CREATE TABLE IF NOT EXISTS personas (
            id TEXT PRIMARY KEY,
            nombre TEXT NOT NULL UNIQUE,
            caras_medias BLOB NOT NULL,
            version_modelo TEXT NOT NULL
        )
    """)
    return base


def existe(nombre):
    base = conectar()
    fila = base.execute("SELECT id FROM personas WHERE nombre = ?", (nombre,)).fetchone()
    base.close()
    return fila is not None


def guardar_persona(nombre, caras_medias):
    if existe(nombre):
        raise ValueError(f"Ya hay una persona llamada {nombre}: borrala antes o usa otro nombre")
    vectores = [caras_medias[postura] for postura in POSTURAS]
    datos = np.array(vectores, dtype=np.float32).tobytes()

    base = conectar()
    base.execute(
        "INSERT INTO personas VALUES (?, ?, ?, ?)",
        (str(uuid.uuid4()), nombre, datos, VERSION_MODELO),
    )
    base.commit()
    base.close()


def cargar_personas():
    """Devuelve {nombre: caras_medias} con todas las personas."""
    base = conectar()
    filas = base.execute("SELECT nombre, caras_medias, version_modelo FROM personas").fetchall()
    base.close()

    personas = {}
    for nombre, datos, version in filas:
        if version != VERSION_MODELO:
            print(f"{nombre} se registro con otro modelo: tiene que registrarse otra vez")
            continue
        vectores = np.frombuffer(datos, dtype=np.float32).reshape(len(POSTURAS), -1)
        personas[nombre] = dict(zip(POSTURAS, vectores))
    return personas


def borrar_persona(nombre):
    if not existe(nombre):
        raise ValueError(f"No hay ninguna persona llamada {nombre}")
    base = conectar()
    base.execute("DELETE FROM personas WHERE nombre = ?", (nombre,))
    base.commit()
    base.close()
