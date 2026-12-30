"""Da de alta a una persona: nombre, captura guiada y guardado.

    python -m cara.alta                    registra a una persona nueva
    python -m cara.alta repetir NOMBRE     repite su captura y conserva sus permisos
"""

import sys
from getpass import getpass

from cara import captura_guiada
from cara import reconocer_en_directo
from cara import reconocimiento as rc
from datos import permisos
from datos import personas as pe
from datos.base import limpiar_nombre


def capturar(modelo):
    """Devuelve las caras medias. Lanza ValueError si la captura no se termina."""
    capturas = captura_guiada.main()
    for fotos in capturas.values():
        if len(fotos) < captura_guiada.FOTOGRAMAS_POR_POSTURA:
            raise ValueError("La captura no se ha terminado: no se ha guardado nada")
    return rc.registrar(modelo, capturas)


def registrar_persona(nombre, modelo):
    """Devuelve el nombre guardado. Lanza ValueError si no se ha podido registrar."""
    nombre = limpiar_nombre(nombre)
    if not nombre:
        raise ValueError("Falta el nombre")
    if pe.existe(nombre):
        raise ValueError(f"Ya hay una persona llamada {nombre}")

    pe.guardar_persona(nombre, capturar(modelo))
    return nombre


def repetir_captura(nombre):
    """Antes comprueba que es ella: si no, otro podria poner su cara y usar sus permisos."""
    nombre = limpiar_nombre(nombre)
    if not pe.existe(nombre):
        raise ValueError(f"No hay ninguna persona llamada {nombre}")
    reconocida = None
    personas = pe.cargar_personas()
    if nombre in personas:
        reconocida, _ = reconocer_en_directo.main({nombre: personas[nombre]}, para_abrir=True)
    if not reconocida and not permisos.es_su_contrasena(
            nombre, getpass(f"Contrasena personal de {nombre} o de una carpeta suya: ")):
        raise ValueError("No se ha podido comprobar que eres esa persona")
    pe.cambiar_caras(nombre, capturar(rc.cargar_modelo()))


def pedir_nombre():
    """Pregunta hasta tener un nombre libre. Devuelve '' si se cancela."""
    while True:
        nombre = limpiar_nombre(input("Nombre (vacio para cancelar): "))
        if not pe.existe(nombre):
            return nombre
        print(f"Ya hay una persona llamada {nombre}, elige otro nombre")


def main():
    nombre = pedir_nombre()
    if not nombre:
        print("Alta cancelada")
        return
    try:
        registrar_persona(nombre, rc.cargar_modelo())
        print(f"{nombre} se ha registrado")
    except ValueError as error:
        print(error)


if __name__ == "__main__":
    if sys.argv[1:2] == ["repetir"]:
        try:
            repetir_captura(" ".join(sys.argv[2:]))
            print("Captura cambiada")
        except ValueError as error:
            raise SystemExit(f"Error: {error}") from None
    else:
        main()
