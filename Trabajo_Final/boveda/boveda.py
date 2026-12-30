"""Protege carpetas con bovedas de Cryptomator, sin cambiar su ruta.

Para una carpeta 'fotos' puede haber, una al lado de otra:
    fotos           solo con la boveda abierta: los archivos, legibles
    fotos.boveda    la boveda cifrada y acceso.json, con el secreto cifrado
    fotos.original  solo mientras se protege: los archivos sin cifrar

El secreto es la contrasena de la boveda. Es aleatorio y es tambien la clave de
recuperacion. acceso.json lo guarda cifrado con la contrasena de la carpeta, por si se
pierde la base de datos, que es donde estan los permisos (datos/permisos.py).
Bloqueada, la boveda queda oculta y sin permiso de lectura; evita miradas y borrados
por descuido, pero quien use la cuenta puede quitarlo.
No depende de la camara: eso esta en carpetas.py.

Necesita WinFsp y Cryptomator CLI (https://github.com/cryptomator/cli, AGPL-3.0).
"""

import base64
import ctypes
import filecmp
import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from ctypes import wintypes
from hashlib import scrypt, sha256
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

CLI = Path(__file__).parent / "herramientas" / "cryptomator-cli" / "cryptomator-cli.exe"
# "WinFsp (Local Drive)": el unico que monta en una carpeta y no solo en una letra.
MONTADOR = "org.cryptomator.frontend.fuse.mount.WinFspMountProvider"
VARIABLE = "SECRETO_BOVEDA"
SEGUNDOS_MONTAR = 30
SEGUNDOS_DESMONTAR = 10
LARGO_MINIMO = 8  # caracteres de la contrasena

ENLACES = (stat.IO_REPARSE_TAG_SYMLINK, stat.IO_REPARSE_TAG_MOUNT_POINT)
TODOS = "*S-1-1-0"  # el grupo Todos, igual en cualquier idioma de Windows
OCULTA, NORMAL = 0x2, 0x80  # atributos de archivo
ADMITE_MONTAR = 0x80  # FILE_SUPPORTS_REPARSE_POINTS: NTFS si, exFAT no

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                 wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                 wintypes.HANDLE]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.LocalFree.argtypes = [wintypes.LPVOID]


class ErrorBoveda(Exception):
    """Algo impide seguir; el mensaje es para el usuario."""


def absoluta(carpeta):
    """Como Path.resolve(), que falla en Windows si la carpeta es una boveda abierta."""
    carpeta = Path(os.path.abspath(carpeta))
    return carpeta.parent.resolve() / carpeta.name


def ruta_boveda(carpeta):
    return carpeta.with_name(carpeta.name + ".boveda")


def ruta_original(carpeta):
    return carpeta.with_name(carpeta.name + ".original")


# --- Ocultar -----------------------------------------------------------------

def permisos(ruta, *opciones):
    resultado = subprocess.run(["icacls", ruta, *opciones], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    if resultado.returncode:
        raise ErrorBoveda(f"No se pueden cambiar los permisos de {ruta}")


def impedir_lectura(carpeta):
    """Prohibe leer y borrar la boveda, sus ficheros de configuracion y la carpeta d."""
    # La boveda va la ultima: sin poder listarla no se llega a lo de dentro.
    for ruta in ruta_boveda(carpeta) / "*", ruta_boveda(carpeta):
        permisos(ruta, "/deny", f"{TODOS}:(RD,DE)")


def permitir_lectura(carpeta):
    for ruta in ruta_boveda(carpeta), ruta_boveda(carpeta) / "*":
        permisos(ruta, "/remove:d", TODOS)


def bloqueada(carpeta):
    try:
        os.listdir(ruta_boveda(carpeta))
    except PermissionError:
        return True
    return False


def ocultar(carpeta):
    """Si falla solo avisa: los datos estan cifrados igualmente."""
    if bloqueada(carpeta):
        return
    try:
        impedir_lectura(carpeta)
    except ErrorBoveda as error:
        print(f"AVISO: {error}")
    kernel32.SetFileAttributesW(str(ruta_boveda(carpeta)), OCULTA)


def mostrar(carpeta):
    """Deja la boveda a la vista, para copiarla o abrirla con la aplicacion Cryptomator."""
    carpeta = absoluta(carpeta)
    if not ruta_boveda(carpeta).is_dir():
        raise ErrorBoveda(f"No es una carpeta protegida: {carpeta}")
    permitir_lectura(carpeta)
    kernel32.SetFileAttributesW(str(ruta_boveda(carpeta)), NORMAL)


# --- Secreto -----------------------------------------------------------------

class Bloque(ctypes.Structure):
    _fields_ = [("largo", wintypes.DWORD), ("datos", ctypes.POINTER(ctypes.c_char))]


def dpapi(funcion, datos):
    """Cifra o descifra con la cuenta de Windows del usuario (DPAPI)."""
    entrada = Bloque(len(datos), ctypes.create_string_buffer(datos, len(datos)))
    salida = Bloque()
    if not funcion(ctypes.byref(entrada), None, None, None, None, 0, ctypes.byref(salida)):
        raise ErrorBoveda("Windows no puede descifrar los datos: usa la contrasena")
    try:
        return ctypes.string_at(salida.datos, salida.largo)
    finally:
        kernel32.LocalFree(salida.datos)


def cifrar_windows(datos):
    """Cifra un diccionario; solo se puede descifrar en este equipo y con esta cuenta."""
    return dpapi(crypt32.CryptProtectData, json.dumps(datos).encode())


def descifrar_windows(cifrado):
    return json.loads(dpapi(crypt32.CryptUnprotectData, cifrado))


def cifrador(contrasena, sal):
    # scrypt es lento a proposito, para frenar a quien pruebe contrasenas.
    return AESGCM(scrypt(contrasena.encode(), salt=sal, n=2**17, r=8, p=1,
                         maxmem=2**28, dklen=32))


def cifrar_con_contrasena(secreto, contrasena):
    """Devuelve [sal, nonce, secreto cifrado] en base64."""
    if len(contrasena) < LARGO_MINIMO:
        raise ErrorBoveda(f"La contrasena debe tener al menos {LARGO_MINIMO} caracteres")
    sal, nonce = os.urandom(16), os.urandom(12)
    partes = sal, nonce, cifrador(contrasena, sal).encrypt(nonce, secreto.encode(), None)
    return [base64.b64encode(parte).decode() for parte in partes]


def descifrar_con_contrasena(partes, contrasena):
    sal, nonce, cifrado = (base64.b64decode(parte) for parte in partes)
    try:
        return cifrador(contrasena, sal).decrypt(nonce, cifrado, None).decode()
    except InvalidTag:
        raise ErrorBoveda("Contrasena incorrecta") from None


def huella(secreto):
    # El secreto son 256 bits aleatorios: no se puede adivinar a partir de su huella.
    return sha256(secreto.encode()).hexdigest()


def leer_acceso(carpeta):
    fichero = ruta_boveda(carpeta) / "acceso.json"
    if not fichero.is_file():
        raise ErrorBoveda(f"No es una carpeta protegida: {carpeta}")
    try:
        return json.loads(fichero.read_text())
    except PermissionError:  # bloqueada: se permite solo mientras se lee
        permitir_lectura(carpeta)
        try:
            return json.loads(fichero.read_text())
        finally:
            impedir_lectura(carpeta)


def guardar_acceso(carpeta, acceso):
    """Escribe aparte y sustituye, para que un corte no lo deje a medias."""
    fichero = ruta_boveda(carpeta) / "acceso.json"
    temporal = fichero.with_suffix(".tmp")
    with temporal.open("w") as archivo:
        json.dump(acceso, archivo)
        archivo.flush()
        os.fsync(archivo.fileno())
    os.replace(temporal, fichero)


def cambiar_acceso(carpeta, **cambios):
    """Cambia datos de acceso.json (None quita el dato) y deja la boveda como estaba."""
    acceso = {**leer_acceso(carpeta), **cambios}
    acceso = {dato: valor for dato, valor in acceso.items() if valor is not None}
    estaba_bloqueada = bloqueada(carpeta)
    if estaba_bloqueada:
        permitir_lectura(carpeta)
    try:
        guardar_acceso(carpeta, acceso)
    finally:
        if estaba_bloqueada:
            impedir_lectura(carpeta)


# --- Cryptomator -------------------------------------------------------------

def crear_boveda(carpeta, contrasena, completa):
    """Crea la boveda vacia y devuelve su secreto."""
    secreto = secrets.token_urlsafe(32)
    acceso = {
        "id": str(uuid.uuid4()),  # el de la tabla carpetas; no cambia al moverla
        "completa": completa,  # False: los originales aun no se pueden borrar
        "contrasena": cifrar_con_contrasena(secreto, contrasena),
        "huella": huella(secreto),  # para reconocer la clave de recuperacion
    }
    resultado = subprocess.run(
        [CLI, "create", "--password:env", VARIABLE, ruta_boveda(carpeta)],
        env={**os.environ, VARIABLE: secreto}, stdin=subprocess.DEVNULL,
        capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    if resultado.returncode:
        raise ErrorBoveda("Cryptomator no ha podido crear la boveda:\n"
                          + resultado.stdout.decode(errors="replace")[-500:])
    guardar_acceso(carpeta, acceso)
    return secreto


def montar(carpeta, secreto):
    """Muestra la boveda en la ruta de la carpeta. Devuelve el proceso que la mantiene."""
    if os.path.lexists(carpeta):
        raise ErrorBoveda(f"Ya existe {carpeta}: o esta abierta, o hay que quitarla de ahi")
    # Windows hereda "ignorar Ctrl+C", y es lo que se usa para desmontar.
    kernel32.SetConsoleCtrlHandler(None, False)
    with tempfile.TemporaryFile() as registro:
        proceso = subprocess.Popen(
            [CLI, "unlock", "--password:env", VARIABLE, "--mounter", MONTADOR,
             "--mountPoint", carpeta, ruta_boveda(carpeta)],
            env={**os.environ, VARIABLE: secreto}, stdin=subprocess.DEVNULL,
            stdout=registro, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
        limite = time.monotonic() + SEGUNDOS_MONTAR
        while time.monotonic() < limite:
            terminado = proceso.poll() is not None
            if not terminado and os.path.isdir(carpeta):
                return proceso
            if terminado:
                break
            time.sleep(0.1)
        matar(proceso)
        registro.seek(0)
        raise ErrorBoveda("Cryptomator no ha podido abrir la boveda:\n"
                          + registro.read().decode(errors="replace")[-500:])


def matar(proceso):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proceso.pid)],
                   capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    proceso.wait()


# Se une a la consola oculta de Cryptomator y pulsa Ctrl+C. Va en otro proceso
# porque un programa solo puede tener una consola.
PULSAR_CTRL_C = """
import ctypes, sys, time
k = ctypes.windll.kernel32
k.FreeConsole()
unido = k.AttachConsole(int(sys.argv[1]))
k.SetConsoleCtrlHandler(None, True)
if unido:
    k.GenerateConsoleCtrlEvent(0, 0)
    time.sleep(0.3)
"""


def esperar_cierre(carpeta):
    """Espera a que la carpeta desaparezca; dice si lo ha hecho a tiempo."""
    limite = time.monotonic() + SEGUNDOS_DESMONTAR
    while time.monotonic() < limite:
        try:
            os.lstat(carpeta)
        except FileNotFoundError:
            return True
        except OSError:
            pass  # a medio desmontar; os.path.exists() diria que ya no esta
        time.sleep(0.1)
    return False


def desmontar(carpeta, proceso):
    subprocess.run([sys.executable, "-c", PULSAR_CTRL_C, str(proceso.pid)],
                   creationflags=subprocess.CREATE_NO_WINDOW)
    esperar_cierre(carpeta)
    # El CLI 0.7.1 desmonta con Ctrl+C, pero su proceso no termina solo.
    matar(proceso)
    if not esperar_cierre(carpeta):
        raise ErrorBoveda(f"No se ha podido cerrar {carpeta}")


def cerrar_todo_al_salir():
    """Si este programa se cierra o se cae, Windows cierra tambien Cryptomator."""
    class Limites(ctypes.Structure):
        _fields_ = [("tiempos", ctypes.c_int64 * 2), ("opciones", wintypes.DWORD),
                    ("memoria", ctypes.c_size_t * 2), ("procesos", wintypes.DWORD),
                    ("afinidad", ctypes.c_size_t), ("prioridad", wintypes.DWORD),
                    ("planificacion", wintypes.DWORD), ("es", ctypes.c_uint64 * 6),
                    ("maximos", ctypes.c_size_t * 4)]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                 wintypes.LPVOID, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    trabajo = kernel32.CreateJobObjectW(None, None)  # se cierra al acabar el programa
    limites = Limites(opciones=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (kernel32.SetInformationJobObject(trabajo, 9, ctypes.byref(limites),
                                             ctypes.sizeof(limites))
            and kernel32.AssignProcessToJobObject(trabajo, kernel32.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())


# --- Carpetas ----------------------------------------------------------------

def contenido(carpeta):
    """Rutas relativas de todo lo que hay dentro; falla si algo no se puede leer."""
    def fallar(error):
        raise error  # os.walk se salta por defecto lo que no puede leer

    rutas = set()
    if not os.listdir(carpeta):  # os.walk falla en una boveda abierta y vacia
        return rutas
    for actual, subcarpetas, nombres in os.walk(carpeta, onerror=fallar):
        for nombre in subcarpetas + nombres:
            ruta = Path(actual, nombre)
            if ruta.lstat().st_reparse_tag in ENLACES:
                raise ErrorBoveda(f"No se admiten enlaces dentro de la carpeta: {ruta}")
            rutas.add(ruta.relative_to(carpeta))
    return rutas


def copia_correcta(original, copia, rutas):
    """Compara byte a byte."""
    for ruta in rutas:
        uno, otro = original / ruta, copia / ruta
        if uno.is_dir():
            if not otro.is_dir():
                return False
        elif not otro.is_file() or not filecmp.cmp(uno, otro, shallow=False):
            return False
    return True


def en_uso(carpeta):
    """Archivos de la carpeta que tiene abiertos algun programa."""
    abiertos = []
    for ruta in contenido(carpeta):
        if (carpeta / ruta).is_dir():
            continue
        # Pide leerlo en exclusiva, algo que Windows niega si otro lo tiene abierto.
        manejador = kernel32.CreateFileW(str(carpeta / ruta), 0x80000000, 0, None, 3, 0, None)
        if manejador == wintypes.HANDLE(-1).value:
            if ctypes.get_last_error() == 32:  # ERROR_SHARING_VIOLATION
                abiertos.append(ruta)
        else:
            kernel32.CloseHandle(manejador)
    return abiertos


def borrar(carpeta):
    def quitar_solo_lectura(funcion, ruta, _):
        os.chmod(ruta, stat.S_IWRITE)
        funcion(ruta)

    shutil.rmtree(carpeta, onerror=quitar_solo_lectura)


def comprobar_sitio(carpeta):
    """Falla si en esa ruta no se puede o no se debe proteger una carpeta."""
    if not CLI.is_file():
        raise ErrorBoveda(f"Falta Cryptomator CLI: {CLI}")
    if not carpeta.parent.is_dir() or carpeta == carpeta.parent:
        raise ErrorBoveda(f"Ruta no valida: {carpeta}")
    sistema = [Path(os.environ[v]) for v in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)")]
    for especial in sistema + [Path.home(), Path(__file__).resolve().parent.parent]:
        if especial.is_relative_to(carpeta) or (especial in sistema
                                                and carpeta.is_relative_to(especial)):
            raise ErrorBoveda(f"No se puede proteger una carpeta del sistema: {carpeta}")
    opciones = wintypes.DWORD()
    if not kernel32.GetVolumeInformationW(carpeta.anchor, None, 0, None, None,
                                          ctypes.byref(opciones), None, 0):
        raise ErrorBoveda(f"No se puede leer el disco {carpeta.anchor}")
    if not opciones.value & ADMITE_MONTAR:
        raise ErrorBoveda(f"El disco {carpeta.anchor} no permite abrir la boveda en la misma "
                          "ruta: tiene que ser NTFS")
    for ruta in ruta_boveda(carpeta), ruta_original(carpeta):
        if os.path.lexists(ruta):
            raise ErrorBoveda(f"Ya existe {ruta}")


def crear(carpeta, contrasena):
    """Crea una carpeta nueva ya protegida. Devuelve la clave de recuperacion."""
    carpeta = absoluta(carpeta)
    comprobar_sitio(carpeta)
    if carpeta.exists():
        raise ErrorBoveda(f"Ya existe {carpeta}: usa proteger")
    secreto = crear_boveda(carpeta, contrasena, completa=True)
    ocultar(carpeta)
    return secreto


def proteger(carpeta, contrasena):
    """Cifra una carpeta existente. Devuelve la clave de recuperacion.

    Los originales solo se borran despues de comparar la copia cifrada con ellos.
    """
    carpeta = absoluta(carpeta)
    if not carpeta.is_dir():
        raise ErrorBoveda(f"No existe la carpeta {carpeta}")
    if carpeta.lstat().st_reparse_tag in ENLACES:
        raise ErrorBoveda(f"Es un enlace o ya esta abierta: {carpeta}")
    if (ruta_boveda(carpeta) / "acceso.json").is_file():
        deshacer_si_incompleta(carpeta)
    comprobar_sitio(carpeta)
    rutas = contenido(carpeta)
    ocupa = sum((carpeta / ruta).stat().st_size for ruta in rutas)
    if shutil.disk_usage(carpeta.parent).free < ocupa * 1.1:
        raise ErrorBoveda("No hay espacio libre para la copia cifrada")

    original = ruta_original(carpeta)
    proceso = None
    secreto = crear_boveda(carpeta, contrasena, completa=False)
    try:
        try:
            carpeta.rename(original)  # desde aqui nadie cambia los originales
        except PermissionError:
            raise ErrorBoveda("Hay archivos de la carpeta en uso: cierralos") from None
        proceso = montar(carpeta, secreto)
        shutil.copytree(original, carpeta, dirs_exist_ok=True)
        # Se cierra y se abre para comparar con lo escrito en disco, no en memoria.
        desmontar(carpeta, proceso)
        proceso = montar(carpeta, secreto)
        rutas = contenido(original)
        if contenido(carpeta) != rutas or not copia_correcta(original, carpeta, rutas):
            raise ErrorBoveda("La copia cifrada no coincide con los originales")
        desmontar(carpeta, proceso)
        proceso = None
        guardar_acceso(carpeta, {**leer_acceso(carpeta), "completa": True})
    except BaseException:
        if proceso is not None and proceso.poll() is None:
            desmontar(carpeta, proceso)
        deshacer_si_incompleta(carpeta)
        raise
    ocultar(carpeta)
    try:
        borrar(original)
    except OSError as error:
        raise ErrorBoveda(f"La carpeta esta protegida, pero quedan originales SIN CIFRAR en "
                          f"{original}. Se borraran al abrirla. ({error})") from None
    return secreto


def deshacer_si_incompleta(carpeta):
    """Si proteger() se quedo a medias, devuelve los originales a su sitio."""
    if leer_acceso(carpeta)["completa"]:
        return False
    original = ruta_original(carpeta)
    if original.exists():
        original.rename(carpeta)
    if not carpeta.is_dir():
        raise ErrorBoveda(f"No se encuentran los originales de {carpeta}; no se borra nada")
    borrar(ruta_boveda(carpeta))
    return True


def abrir(carpeta, secreto):
    """Abre la carpeta en su ruta. Devuelve el proceso, que necesita cerrar()."""
    carpeta = absoluta(carpeta)
    if deshacer_si_incompleta(carpeta):
        raise ErrorBoveda("La proteccion se interrumpio: la carpeta vuelve a estar como "
                          "antes, SIN CIFRAR. Protegela otra vez")
    permitir_lectura(carpeta)  # Cryptomator la necesita mientras este abierta
    try:
        proceso = montar(carpeta, secreto)
    except BaseException:
        ocultar(carpeta)
        raise
    original = ruta_original(carpeta)
    if original.exists():  # se interrumpio el borrado de los originales
        try:
            if not copia_correcta(original, carpeta, contenido(original)):
                raise ErrorBoveda("no coincide con la boveda")
            borrar(original)
        except (OSError, ErrorBoveda) as error:
            print(f"AVISO: hay archivos SIN CIFRAR en {original}: {error}")
    return proceso


def cerrar(carpeta, proceso, forzar=False):
    """Vuelve a bloquear la carpeta. Si hay archivos abiertos, no la cierra y los devuelve."""
    carpeta = absoluta(carpeta)
    if proceso.poll() is None:
        abiertos = [] if forzar else en_uso(carpeta)
        if abiertos:
            return abiertos
        desmontar(carpeta, proceso)
    ocultar(carpeta)
    return []
