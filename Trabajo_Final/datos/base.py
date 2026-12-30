"""La base de datos: donde esta, sus tablas y como se abre.

Las caras, las claves de las carpetas y las fotos se guardan cifradas. Los nombres,
las rutas y las fechas, no.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

RUTA = Path(os.environ["LOCALAPPDATA"]) / "Cerberus" / "cerberus.db"

TABLAS = """
    CREATE TABLE IF NOT EXISTS personas (
        id TEXT PRIMARY KEY,
        nombre TEXT NOT NULL UNIQUE,
        caras_medias BLOB NOT NULL,
        version_modelo TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS carpetas (
        id TEXT PRIMARY KEY,
        ruta TEXT NOT NULL,
        propietario_id TEXT NOT NULL REFERENCES personas(id),
        secreto_contrasena TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS permisos (
        persona_id TEXT NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
        carpeta_id TEXT NOT NULL REFERENCES carpetas(id) ON DELETE CASCADE,
        secreto_cara BLOB NOT NULL,
        secreto_personal TEXT,
        PRIMARY KEY (persona_id, carpeta_id)
    );
    CREATE TABLE IF NOT EXISTS accesos (
        id INTEGER PRIMARY KEY,
        fecha TEXT NOT NULL,
        carpeta_id TEXT REFERENCES carpetas(id) ON DELETE SET NULL,
        nombre TEXT,
        metodo TEXT NOT NULL,
        resultado TEXT NOT NULL,
        foto TEXT
    );
"""


@contextmanager
def conectar():
    """Guarda los cambios al salir del with; si hay un error, los deshace todos."""
    RUTA.parent.mkdir(parents=True, exist_ok=True)
    base = sqlite3.connect(RUTA)
    try:
        base.row_factory = sqlite3.Row
        base.execute("PRAGMA foreign_keys = ON")
        base.execute("PRAGMA secure_delete = ON")  # lo borrado se sobrescribe con ceros
        base.executescript(TABLAS)
        with base:
            yield base
    finally:
        base.close()


def limpiar_nombre(nombre):
    """Quita espacios sobrantes y pone mayusculas: ' ana  maria ' pasa a 'Ana Maria'."""
    return " ".join(nombre.split()).title()


def id_persona(base, nombre):
    fila = base.execute("SELECT id FROM personas WHERE nombre = ?", (nombre,)).fetchone()
    if fila is None:
        raise ValueError(f"No hay ninguna persona llamada {nombre}")
    return fila["id"]
