"""Menu de Cerberus: python app.py"""

import os
import sqlite3
import sys

from boveda import boveda, carpetas
from cara import alta


def leer_ruta(texto):
    texto = texto.strip().strip("\"'").strip()
    if not texto:
        raise ValueError("Falta la ruta de la carpeta")
    return boveda.absoluta(texto)


def limpiar_pantalla():
    if "ipykernel" in sys.modules:
        from IPython.display import clear_output
        clear_output()
    else:
        os.system("cls")
        print("\033[3J", end="", flush=True)  # tambien lo que queda mas arriba


def proteger(ruta):
    """Crea la carpeta ya protegida o, si existe, la cifra."""
    accion = boveda.crear
    if ruta.exists():
        accion = boveda.proteger
        if input(f"Se va a cifrar {ruta} y a borrar los originales. Escribe SI: ") != "SI":
            print("Cancelado: no se ha tocado nada")
            return
    carpetas.nueva(accion, ruta)
    try:
        while input("Copia la clave: no se vuelve a mostrar. Escribe COPIADA: ") != "COPIADA":
            pass
    finally:
        limpiar_pantalla()
    print(f"Carpeta protegida y bloqueada: {ruta}")


def usar(ruta):
    """Para el cuaderno: protege la carpeta o, si ya lo esta, la abre."""
    boveda.cerrar_todo_al_salir()
    ruta = leer_ruta(str(ruta))
    if boveda.ruta_boveda(ruta).exists():
        carpetas.abrir(ruta)
    else:
        proteger(ruta)


def pedir_ruta():
    return leer_ruta(input("Ruta de la carpeta: "))


def dar_permiso():
    carpetas.autorizar(pedir_ruta(), input("Nombre de la persona: "))


OPCIONES = {
    "1": ("Registrar mi cara", alta.main),
    "2": ("Proteger una carpeta", lambda: proteger(pedir_ruta())),
    "3": ("Abrir una carpeta", lambda: carpetas.abrir(pedir_ruta())),
    "4": ("Dar permiso a otra persona", dar_permiso),
}


def main():
    boveda.cerrar_todo_al_salir()
    while True:
        print("\nCERBERUS")
        for numero, (texto, _) in OPCIONES.items():
            print(f"{numero}. {texto}")
        print("0. Salir")
        opcion = input("Elige: ").strip()
        if opcion == "0":
            return
        if opcion not in OPCIONES:
            print("Esa opcion no existe")
            continue
        try:
            OPCIONES[opcion][1]()
        except KeyboardInterrupt:
            print("\nCancelado")
        except (boveda.ErrorBoveda, ValueError, OSError, sqlite3.Error, SystemExit) as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
