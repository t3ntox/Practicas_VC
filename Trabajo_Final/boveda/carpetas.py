"""Carpetas que solo se abren con la cara o con su contrasena.

    python -m boveda.carpetas registrar        guarda tu cara (solo hace falta una vez)
    python -m boveda.carpetas crear RUTA       crea una carpeta nueva ya protegida
    python -m boveda.carpetas proteger RUTA    cifra una carpeta existente en su misma ruta
    python -m boveda.carpetas abrir RUTA       la abre hasta que pulses Intro
    python -m boveda.carpetas mostrar RUTA     deja ver la boveda cifrada, para copiarla

Una carpeta se abre con la cara registrada cuando se protegio, aunque despues se
registre otra.
"""

import argparse
from getpass import getpass
from pathlib import Path

from boveda import boveda

CARA = Path.home() / ".carpetas_protegidas" / "cara.bin"
INTENTOS = 3


def registrar_cara():
    # Se importan aqui porque cargan los modelos, y la contrasena no los necesita.
    from cara import captura_guiada
    from cara import reconocimiento as rc

    try:
        caras_medias = rc.registrar(rc.cargar_modelo(), captura_guiada.main())
    except ValueError as error:
        raise boveda.ErrorBoveda(str(error)) from None
    CARA.parent.mkdir(exist_ok=True)
    CARA.write_bytes(boveda.cifrar_caras(caras_medias))
    return caras_medias


def pedir_contrasena_nueva():
    contrasena = getpass("Contrasena para la carpeta: ")
    if getpass("Repitela: ") != contrasena:
        raise boveda.ErrorBoveda("Las contrasenas no coinciden")
    return contrasena


def nueva(funcion, ruta):
    """Crea o protege la carpeta y ensena la clave de recuperacion."""
    if CARA.is_file():
        _, caras_medias = boveda.descifrar_caras(CARA.read_bytes())
    else:
        caras_medias = registrar_cara()
    contrasena = pedir_contrasena_nueva()
    print("Cifrando; no cierres el programa...")
    clave = funcion(ruta, contrasena, caras_medias)
    print(f"Carpeta protegida: {ruta}\n\n"
          f"CLAVE DE RECUPERACION: {clave}\n"
          "Guardala fuera de este equipo. Si fallan la cara y la contrasena,\n"
          "ejecuta 'python -m boveda.carpetas mostrar' con la ruta de la carpeta y abre\n"
          f"{boveda.ruta_boveda(ruta)} con la aplicacion Cryptomator y esta clave.")


def pedir_secreto(ruta):
    """Prueba con la cara y, si no la reconoce, pide la contrasena."""
    from cara import reconocer_en_directo

    try:
        secreto, caras_medias = boveda.secreto_y_caras(ruta)
        if reconocer_en_directo.main(caras_medias, para_abrir=True):
            return secreto
        print("Cara no reconocida.")
    except (boveda.ErrorBoveda, SystemExit) as error:  # SystemExit: sin camara o modelos
        print(error)
    for _ in range(INTENTOS):
        try:
            return boveda.secreto_con_contrasena(ruta, getpass("Contrasena de la carpeta: "))
        except boveda.ErrorBoveda as error:
            print(error)
    raise boveda.ErrorBoveda("Demasiados intentos")


def abrir(ruta):
    boveda.leer_acceso(ruta)  # si no es una boveda, falla antes de encender la camara
    proceso = boveda.abrir(ruta, pedir_secreto(ruta))
    try:
        print(f"Abierta: {ruta}")
        input("Pulsa Intro para bloquearla. ")
        while abiertos := boveda.cerrar(ruta, proceso):
            print("Hay archivos abiertos:", *abiertos, sep="\n  ")
            respuesta = input("Cierralos y pulsa Intro, o escribe FORZAR (puedes perder cambios): ")
            if respuesta == "FORZAR":
                break
    finally:
        boveda.cerrar(ruta, proceso, forzar=True)  # si ya esta cerrada, no hace nada
    print("Bloqueada.")


def main():
    argumentos = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("accion", choices=["registrar", "crear", "proteger", "abrir", "mostrar"])
    argumentos.add_argument("ruta", nargs="?", type=Path)
    opciones = argumentos.parse_args()
    if opciones.accion != "registrar" and opciones.ruta is None:
        argumentos.error("falta la ruta de la carpeta")
    boveda.cerrar_todo_al_salir()
    try:
        if opciones.accion == "registrar":
            registrar_cara()
            print("Cara registrada.")
            return
        ruta = boveda.absoluta(opciones.ruta)
        if opciones.accion == "abrir":
            abrir(ruta)
        elif opciones.accion == "mostrar":
            boveda.mostrar(ruta)
            print(f"A la vista hasta que la abras y la bloquees: {boveda.ruta_boveda(ruta)}")
        else:
            nueva(getattr(boveda, opciones.accion), ruta)
    except boveda.ErrorBoveda as error:
        raise SystemExit(f"Error: {error}") from None


if __name__ == "__main__":
    main()
