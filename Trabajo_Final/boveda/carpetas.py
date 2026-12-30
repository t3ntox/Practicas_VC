"""Carpetas que solo abren las personas autorizadas, con la cara o con contrasena.

    python -m boveda.carpetas registrar               registra a una persona
    python -m boveda.carpetas crear RUTA              crea una carpeta nueva ya protegida
    python -m boveda.carpetas proteger RUTA           cifra una carpeta en su misma ruta
    python -m boveda.carpetas abrir RUTA              la abre hasta que pulses Intro
    python -m boveda.carpetas autorizar RUTA NOMBRE   deja que la abra otra persona
    python -m boveda.carpetas quitar RUTA NOMBRE      le quita el permiso
    python -m boveda.carpetas ceder RUTA NOMBRE       cambia el propietario
    python -m boveda.carpetas contrasena RUTA         cambia la contrasena de la carpeta
    python -m boveda.carpetas mostrar RUTA            deja ver la boveda, para copiarla

Quien crea o protege una carpeta es su propietario: el unico que puede autorizar,
quitar, ceder y cambiar la contrasena. Los demas entran con su cara o su contrasena personal.
"""

import argparse
import os
import sqlite3
import uuid
from getpass import getpass
from pathlib import Path

from boveda import boveda
from datos import accesos, permisos
from datos.base import conectar, id_persona, limpiar_nombre

INTENTOS = 3


def pedir_contrasena_nueva(texto="Contrasena para la carpeta"):
    contrasena = getpass(f"{texto}: ")
    if getpass("Repitela: ") != contrasena:
        raise boveda.ErrorBoveda("Las contrasenas no coinciden")
    return contrasena


def comprobar_persona(nombre):
    """Devuelve el nombre como esta guardado; falla si no esta registrada."""
    nombre = limpiar_nombre(nombre)
    with conectar() as base:
        id_persona(base, nombre)
    return nombre


def registrar_si_falta(nombre):
    """Devuelve el nombre como esta guardado; si no esta registrada, ofrece hacerlo."""
    from cara import alta  # aqui porque carga los modelos
    from datos import personas

    nombre = limpiar_nombre(nombre)
    if not nombre:
        raise boveda.ErrorBoveda("Falta el nombre: no se ha tocado la carpeta")
    if not personas.existe(nombre):
        # Se pregunta por si es un error al escribir el nombre de alguien ya registrado.
        if input(f"{nombre} no esta registrado. Escribe SI para registrarlo ahora: ") != "SI":
            raise boveda.ErrorBoveda("Cancelado: no se ha tocado la carpeta")
        alta.registrar_persona(nombre, alta.rc.cargar_modelo())
    return nombre


def elegir_propietario():
    """Quien este ante la camara; si no se le reconoce, pide el nombre y puede registrarlo."""
    with conectar() as base:
        hay_personas = base.execute("SELECT 1 FROM personas").fetchone() is not None
    nombre = None
    if hay_personas:
        print("Mira a la camara: quien crea la carpeta es su propietario")
        nombre, _ = reconocer(None, con_retos=False)
    if nombre is None:
        nombre = registrar_si_falta(input("Nombre del propietario: "))
    print(f"Propietario: {nombre}")
    return nombre


def nueva(funcion, ruta):
    """Crea o protege la carpeta y ensena la clave de recuperacion."""
    propietario = elegir_propietario()
    contrasena = pedir_contrasena_nueva()
    print("Cifrando; no cierres el programa...")
    clave = funcion(ruta, contrasena)
    print(f"Carpeta protegida: {ruta}\n\n"
          f"CLAVE DE RECUPERACION: {clave}\n"
          "Guardala fuera de este equipo. Si fallan la cara y la contrasena, sirve en su\n"
          "lugar. Y sin este programa, ejecuta antes 'python -m boveda.carpetas mostrar' con\n"
          f"la ruta y abre {boveda.ruta_boveda(ruta)} con la aplicacion Cryptomator.")
    try:
        acceso = boveda.leer_acceso(ruta)
        permisos.registrar_carpeta(acceso["id"], ruta, propietario, acceso["contrasena"], clave)
    except (sqlite3.Error, OSError, ValueError, boveda.ErrorBoveda) as error:
        print(f"AVISO: solo se abre con la contrasena, porque no se ha podido registrar "
              f"({error}). Usa 'autorizar' para arreglarlo")


def buscar(ruta):
    """Devuelve el id de la carpeta y sus datos; None en lugar de lo que no haya."""
    carpeta_id = boveda.leer_acceso(ruta).get("id")
    if carpeta_id is None:  # creada antes de que hubiera permisos
        return None, None
    try:
        return carpeta_id, permisos.buscar_carpeta(carpeta_id, ruta)
    except sqlite3.Error as error:  # sin base de datos queda la contrasena
        print(f"AVISO: falla la base de datos: {error}")
        return carpeta_id, None


def reconocer(carpeta_id, solo=None, con_retos=True):
    """Busca a los autorizados (a todos los registrados si carpeta_id es None) o solo a uno.

    Devuelve el nombre y la foto, si los hay.
    """
    try:
        # Se importan aqui porque cargan los modelos, y la contrasena no los necesita.
        from cara import reconocer_en_directo
        from cara.verificar import verificar
        from datos import personas

        autorizados = personas.cargar_personas(carpeta_id)
        if solo is not None:
            autorizados = {nombre: caras for nombre, caras in autorizados.items()
                           if nombre == solo}
        if con_retos:
            nombre, foto = verificar(autorizados)
        else:
            nombre, foto = reconocer_en_directo.main(autorizados, para_abrir=True)
    except (SystemExit, sqlite3.Error) as error:  # SystemExit: sin camara o modelos
        print(error)
        return None, None
    if nombre is None:
        print("Cara no reconocida.")
    return nombre, foto


def secreto_de_carpeta(ruta, carpeta, contrasena):
    """Admite la contrasena de la carpeta y la clave de recuperacion."""
    acceso = boveda.leer_acceso(ruta)
    if boveda.huella(contrasena.strip()) == acceso.get("huella"):
        return contrasena.strip()
    # Si la base de datos se ha perdido, vale la copia de la boveda.
    partes = carpeta["secreto_contrasena"] if carpeta else acceso["contrasena"]
    return boveda.descifrar_con_contrasena(partes, contrasena)


def anotar(carpeta_id, nombre, metodo, resultado, foto=None):
    """Un fallo del registro no debe impedir abrir la carpeta."""
    try:
        accesos.registrar(carpeta_id, nombre, metodo, resultado, foto)
    except (sqlite3.Error, OSError, boveda.ErrorBoveda) as error:
        print(f"AVISO: no se ha anotado el acceso: {error}")


def pedir_secreto(ruta):
    """Prueba con la cara y, si no la reconoce, pide la contrasena. Anota el resultado."""
    carpeta_id, carpeta = buscar(ruta)
    registrada = carpeta_id if carpeta else None
    metodo, foto = "cara", None
    try:
        if carpeta:
            nombre, foto = reconocer(carpeta_id)
            if nombre:
                try:
                    secreto = permisos.secreto_por_cara(carpeta_id, nombre)
                    anotar(registrada, nombre, metodo, "permitido")
                    return secreto
                except boveda.ErrorBoveda as error:
                    print(error)
        for _ in range(INTENTOS):
            nombre = None
            if carpeta:
                nombre = limpiar_nombre(input("Tu nombre (vacio si eres el propietario): "))
            try:
                if nombre and nombre != carpeta["propietario"]:
                    metodo = "contrasena personal"
                    secreto = permisos.secreto_personal(
                        carpeta_id, nombre, getpass("Tu contrasena personal: "))
                else:
                    nombre = None  # la puede saber alguien mas que el propietario
                    metodo = "contrasena de la carpeta"
                    secreto = secreto_de_carpeta(ruta, carpeta, getpass(
                        "Contrasena de la carpeta o clave de recuperacion: "))
            except boveda.ErrorBoveda as error:
                print(error)
                continue
            anotar(registrada, nombre, metodo, "permitido")
            return secreto
        raise boveda.ErrorBoveda("Demasiados intentos")
    except BaseException:  # tambien si se corta con Ctrl+C
        anotar(registrada, None, metodo, "denegado", foto)
        raise


def secreto_de_propietario(ruta, carpeta_id, carpeta, solo_clave=False):
    """Comprueba que es el propietario: con su cara y, si falla, con la contrasena.

    Con solo_clave, en vez de la contrasena vale solo la clave de recuperacion.
    """
    if carpeta:
        print(f"Tiene que mirar a la camara {carpeta['propietario']}")
        nombre, _ = reconocer(carpeta_id, carpeta["propietario"])
        if nombre:
            try:
                return permisos.secreto_por_cara(carpeta_id, nombre, propietario=True)
            except boveda.ErrorBoveda as error:
                print(error)
    texto = "Clave de recuperacion: " if solo_clave else "Contrasena de la carpeta: "
    for _ in range(INTENTOS):
        try:
            escrito = getpass(texto)
            secreto = secreto_de_carpeta(ruta, carpeta, escrito)
            if solo_clave and secreto != escrito.strip():
                raise boveda.ErrorBoveda("Eso es la contrasena, no la clave de recuperacion")
            return secreto
        except boveda.ErrorBoveda as error:
            print(error)
    raise boveda.ErrorBoveda("Demasiados intentos")


def autorizar(ruta, nombre):
    """Primero el propietario demuestra que lo es y despues se registra al invitado."""
    nombre = limpiar_nombre(nombre)
    carpeta_id, carpeta = buscar(ruta)
    if carpeta and nombre == carpeta["propietario"]:
        raise boveda.ErrorBoveda(f"{nombre} ya es el propietario")
    secreto = secreto_de_propietario(ruta, carpeta_id, carpeta)
    nombre = registrar_si_falta(nombre)
    if carpeta is None:
        # Es de antes de los permisos, o se ha perdido la base de datos.
        carpeta_id = carpeta_id or str(uuid.uuid4())
        boveda.cambiar_acceso(ruta, id=carpeta_id, huella=boveda.huella(secreto), cara=None)
        permisos.registrar_carpeta(carpeta_id, ruta, nombre,
                                   boveda.leer_acceso(ruta)["contrasena"], secreto)
        print(f"La carpeta no estaba registrada: {nombre} es ahora su propietario")
        return
    contrasena = pedir_contrasena_nueva(f"Contrasena personal para {nombre}")
    permisos.autorizar(carpeta_id, nombre, secreto, contrasena)
    print(f"{nombre} ya puede abrir {ruta}")


def buscar_registrada(ruta):
    carpeta_id, carpeta = buscar(ruta)
    if carpeta is None:
        raise boveda.ErrorBoveda("La carpeta no esta registrada: usa antes 'autorizar'")
    return carpeta_id, carpeta


def quitar(ruta, nombre):
    nombre = comprobar_persona(nombre)
    carpeta_id, carpeta = buscar_registrada(ruta)
    if nombre == carpeta["propietario"]:
        raise boveda.ErrorBoveda(f"{nombre} es el propietario: usa 'ceder'")
    secreto_de_propietario(ruta, carpeta_id, carpeta)
    permisos.quitar(carpeta_id, nombre)
    print(f"{nombre} ya no puede abrir {ruta}\n"
          "Si conocia la contrasena de la carpeta, cambiala con 'contrasena'")


def guardar_contrasena(ruta, carpeta_id, secreto, contrasena):
    partes = boveda.cifrar_con_contrasena(secreto, contrasena)
    boveda.cambiar_acceso(ruta, contrasena=partes)
    permisos.cambiar_secreto_contrasena(carpeta_id, partes)


def ceder(ruta, nombre):
    nombre = comprobar_persona(nombre)
    carpeta_id, carpeta = buscar_registrada(ruta)
    if nombre == carpeta["propietario"]:
        raise boveda.ErrorBoveda(f"{nombre} ya es el propietario")
    secreto = secreto_de_propietario(ruta, carpeta_id, carpeta)
    # El anterior propietario conoce la contrasena: la elige el nuevo.
    contrasena = pedir_contrasena_nueva(f"Contrasena de la carpeta, que elige {nombre}")
    guardar_contrasena(ruta, carpeta_id, secreto, contrasena)
    permisos.ceder(carpeta_id, nombre, secreto)
    print(f"{nombre} es el propietario. {carpeta['propietario']} ya no puede abrirla: "
          "usa 'autorizar' si debe seguir entrando")


def cambiar_contrasena(ruta):
    carpeta_id, carpeta = buscar_registrada(ruta)
    secreto = secreto_de_propietario(ruta, carpeta_id, carpeta, solo_clave=True)
    guardar_contrasena(ruta, carpeta_id, secreto, pedir_contrasena_nueva())
    print("Contrasena cambiada. La clave de recuperacion sigue siendo la misma")


def abrir(ruta):
    proceso = boveda.abrir(ruta, pedir_secreto(ruta))
    try:
        print(f"Abierta: {ruta}")
        os.startfile(ruta)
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
    con_nombre = {"autorizar": autorizar, "quitar": quitar, "ceder": ceder}
    argumentos = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("accion", choices=["registrar", "crear", "proteger", "abrir",
                                               *con_nombre, "contrasena", "mostrar"])
    argumentos.add_argument("ruta", nargs="?", type=Path)
    argumentos.add_argument("nombre", nargs="?")
    opciones = argumentos.parse_args()
    accion = opciones.accion
    if accion == "registrar":
        from cara import alta
        alta.main()
        return
    if opciones.ruta is None:
        argumentos.error("falta la ruta de la carpeta")
    if opciones.nombre is None and accion in con_nombre:
        argumentos.error("falta el nombre de la persona")
    boveda.cerrar_todo_al_salir()
    try:
        ruta = boveda.absoluta(opciones.ruta)
        if accion == "abrir":
            abrir(ruta)
        elif accion == "contrasena":
            cambiar_contrasena(ruta)
        elif accion == "mostrar":
            boveda.mostrar(ruta)
            print(f"A la vista hasta que la abras y la bloquees: {boveda.ruta_boveda(ruta)}")
        elif accion in con_nombre:
            con_nombre[accion](ruta, opciones.nombre)
        else:
            nueva(getattr(boveda, accion), ruta)
    except (boveda.ErrorBoveda, ValueError, sqlite3.Error) as error:
        raise SystemExit(f"Error: {error}") from None


if __name__ == "__main__":
    main()
