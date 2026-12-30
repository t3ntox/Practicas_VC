"""Da de alta a una persona: nombre, captura guiada y guardado."""

from cara import captura_guiada
from cara import reconocimiento as rc
from datos import personas as pe


def limpiar_nombre(nombre):
    """Quita espacios sobrantes y pone mayusculas: ' ana  maria ' pasa a 'Ana Maria'."""
    return " ".join(nombre.split()).title()


def registrar_persona(nombre, modelo):
    """Devuelve el nombre guardado. Lanza ValueError si no se ha podido registrar."""
    nombre = limpiar_nombre(nombre)
    if not nombre:
        raise ValueError("Falta el nombre")
    if pe.existe(nombre):
        raise ValueError(f"Ya hay una persona llamada {nombre}")

    capturas = captura_guiada.main()
    for fotos in capturas.values():
        if len(fotos) < captura_guiada.FOTOGRAMAS_POR_POSTURA:
            raise ValueError("La captura no se ha terminado: no se ha guardado nada")

    pe.guardar_persona(nombre, rc.registrar(modelo, capturas))
    return nombre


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
    main()
