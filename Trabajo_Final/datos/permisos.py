"""Carpetas protegidas y personas que pueden abrir cada una.

Cada permiso lleva su propia copia cifrada del secreto de la boveda, asi que anadir
una fila a mano no da acceso. No importa nada de cara: la contrasena no lo necesita.
"""

import json

from boveda import boveda
from datos.base import conectar, id_persona


def guardar_permiso(base, persona_id, carpeta_id, secreto, contrasena=None):
    """Sin contrasena personal es el propietario, que usa la de la carpeta."""
    secreto_cara = boveda.cifrar_windows({
        "secreto": secreto, "persona": persona_id, "carpeta": carpeta_id,
        "propietario": contrasena is None})
    secreto_personal = None
    if contrasena is not None:
        secreto_personal = json.dumps(boveda.cifrar_con_contrasena(secreto, contrasena))
    base.execute("INSERT OR REPLACE INTO permisos VALUES (?, ?, ?, ?)",
                 (persona_id, carpeta_id, secreto_cara, secreto_personal))


def registrar_carpeta(carpeta_id, ruta, propietario, secreto_contrasena, secreto):
    with conectar() as base:
        persona_id = id_persona(base, propietario)
        base.execute("INSERT INTO carpetas VALUES (?, ?, ?, ?)",
                     (carpeta_id, str(ruta), persona_id, json.dumps(secreto_contrasena)))
        guardar_permiso(base, persona_id, carpeta_id, secreto)


def buscar_carpeta(carpeta_id, ruta):
    """Devuelve el propietario y el secreto_contrasena, o None si no esta registrada."""
    with conectar() as base:
        fila = base.execute(
            "SELECT ruta, nombre, secreto_contrasena FROM carpetas"
            " JOIN personas ON personas.id = propietario_id WHERE carpetas.id = ?",
            (carpeta_id,)).fetchone()
        if fila is None:
            return None
        if fila["ruta"] != str(ruta):  # la han movido o renombrado
            base.execute("UPDATE carpetas SET ruta = ? WHERE id = ?", (str(ruta), carpeta_id))
    return {"propietario": fila["nombre"],
            "secreto_contrasena": json.loads(fila["secreto_contrasena"])}


def autorizar(carpeta_id, nombre, secreto, contrasena):
    """Si ya estaba autorizada, le cambia la contrasena personal."""
    with conectar() as base:
        guardar_permiso(base, id_persona(base, nombre), carpeta_id, secreto, contrasena)


def quitar(carpeta_id, nombre):
    with conectar() as base:
        borrados = base.execute("DELETE FROM permisos WHERE persona_id = ? AND carpeta_id = ?",
                                (id_persona(base, nombre), carpeta_id)).rowcount
    if not borrados:
        raise ValueError(f"{nombre} no estaba en la lista de autorizados")


def ceder(carpeta_id, nombre, secreto):
    """Cambia el propietario. El anterior pierde el acceso hasta que se le autorice."""
    with conectar() as base:
        nuevo = id_persona(base, nombre)
        base.execute("DELETE FROM permisos WHERE carpeta_id = ? AND persona_id ="
                     " (SELECT propietario_id FROM carpetas WHERE id = ?)",
                     (carpeta_id, carpeta_id))
        base.execute("UPDATE carpetas SET propietario_id = ? WHERE id = ?", (nuevo, carpeta_id))
        guardar_permiso(base, nuevo, carpeta_id, secreto)


def cambiar_secreto_contrasena(carpeta_id, secreto_contrasena):
    with conectar() as base:
        base.execute("UPDATE carpetas SET secreto_contrasena = ? WHERE id = ?",
                     (json.dumps(secreto_contrasena), carpeta_id))


def leer_permiso(carpeta_id, nombre):
    with conectar() as base:
        return base.execute(
            "SELECT permisos.* FROM permisos JOIN personas ON personas.id = persona_id"
            " WHERE carpeta_id = ? AND nombre = ?", (carpeta_id, nombre)).fetchone()


def secreto_por_cara(carpeta_id, nombre, propietario=False):
    """Quien llama debe reconocer antes la cara de esa persona."""
    fila = leer_permiso(carpeta_id, nombre)
    if fila is None:
        raise boveda.ErrorBoveda(f"{nombre} no tiene permiso")
    datos = boveda.descifrar_windows(fila["secreto_cara"])
    if (datos["persona"], datos["carpeta"]) != (fila["persona_id"], carpeta_id):
        raise boveda.ErrorBoveda("El permiso guardado es de otra persona o carpeta")
    if propietario and not datos["propietario"]:
        raise boveda.ErrorBoveda(f"{nombre} no es el propietario")
    return datos["secreto"]


def secreto_personal(carpeta_id, nombre, contrasena):
    fila = leer_permiso(carpeta_id, nombre)
    if fila is None or fila["secreto_personal"] is None:
        # El mismo mensaje, para no revelar quien esta autorizado.
        raise boveda.ErrorBoveda("Contrasena incorrecta")
    return boveda.descifrar_con_contrasena(json.loads(fila["secreto_personal"]), contrasena)


def es_su_contrasena(nombre, contrasena):
    """Dice si es una contrasena personal suya o la de una carpeta de su propiedad."""
    with conectar() as base:
        persona_id = id_persona(base, nombre)
        filas = base.execute(
            "SELECT secreto_personal FROM permisos"
            " WHERE persona_id = ? AND secreto_personal IS NOT NULL"
            " UNION ALL SELECT secreto_contrasena FROM carpetas WHERE propietario_id = ?",
            (persona_id, persona_id)).fetchall()
    for (cifrado,) in filas:
        try:
            boveda.descifrar_con_contrasena(json.loads(cifrado), contrasena)
            return True
        except boveda.ErrorBoveda:
            pass
    return False
