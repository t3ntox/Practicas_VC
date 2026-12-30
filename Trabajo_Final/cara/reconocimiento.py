"""Convierte cada cara en 512 numeros con GhostFaceNet y calcula las caras medias.

La cara media es la media de los numeros de varias fotos, no una foto.

Modelo GhostFaceNetV1-1.3-1 (A), convertido a ONNX, con licencia MIT:
https://github.com/HamadYA/GhostFaceNets
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from cara.detectar_caras import medir_calidad

MODELO = Path(__file__).parent.parent / "modelos" / "ghostfacenet_v1_1.3_1.onnx"
LADO_CARA = 112

# Donde deben quedar los ojos, la nariz y la boca en el recorte de 112x112.
PLANTILLA = np.array([
    [38.2946, 51.6963],  # ojo de la izquierda de la imagen
    [73.5318, 51.5014],  # ojo de la derecha
    [56.0252, 71.7366],  # nariz
    [41.5493, 92.3655],  # boca, lado izquierdo
    [70.7299, 92.2041],  # boca, lado derecho
])

# PROVISIONAL: una foto que se parece menos que esto a la media es rara y se quita.
PARECIDO_MINIMO = 0.4

# PROVISIONAL: desde este parecido se considera que es esa persona.
LIMITE = 0.70


def cargar_modelo():
    if not MODELO.is_file():
        raise SystemExit(f"Falta el modelo: {MODELO}")
    opciones = onnxruntime.SessionOptions()
    opciones.intra_op_num_threads = 2  # para dejar procesador a los demas modelos
    # Se pasa el contenido y no la ruta, por las tildes de esta carpeta.
    return onnxruntime.InferenceSession(
        MODELO.read_bytes(), opciones, providers=["CPUExecutionProvider"]
    )


def normalizar(vector):
    """Deja el vector con longitud 1, para poder comparar unos con otros."""
    return vector / np.linalg.norm(vector)


def alinear(imagen, cara):
    """Endereza y recorta la cara a 112x112."""
    puntos = cara[4:14].reshape(5, 2)
    # Con un margen de error grande se usan siempre los 5 puntos. Con el normal,
    # en una cara girada podria descartar la nariz.
    matriz, _ = cv2.estimateAffinePartial2D(
        puntos, PLANTILLA, ransacReprojThreshold=1000
    )
    return cv2.warpAffine(imagen, matriz, (LADO_CARA, LADO_CARA))


def calcular_vector(modelo, imagen, cara):
    """Devuelve los 512 numeros que describen la cara."""
    recorte = alinear(imagen, cara)
    recorte = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
    # El modelo se entreno con valores entre -1 y 1, no entre 0 y 255.
    entrada = (recorte.astype(np.float32) - 127.5) * 0.0078125
    entrada = entrada.reshape(1, LADO_CARA, LADO_CARA, 3)
    salida = modelo.run(None, {"entrada": entrada})[0]
    return normalizar(salida[0])


def cara_media(vectores, pesos):
    """Media de los vectores: las fotos con mas peso cuentan mas."""
    media_inicial = normalizar(np.mean(vectores, axis=0))

    vectores_buenos = []
    pesos_buenos = []
    for vector, peso in zip(vectores, pesos):
        if np.dot(vector, media_inicial) >= PARECIDO_MINIMO:
            vectores_buenos.append(vector)
            pesos_buenos.append(peso)

    if not vectores_buenos:  # si todas parecen raras, no se quita ninguna
        vectores_buenos = vectores
        pesos_buenos = pesos
    return normalizar(np.average(vectores_buenos, axis=0, weights=pesos_buenos))


def registrar(modelo, capturas):
    """Recibe lo que devuelve captura_guiada.main() y calcula una cara media por postura."""
    caras_medias = {}
    for postura, fotos in capturas.items():
        if not fotos:
            raise ValueError(f"Falta la postura '{postura}': repite la captura")
        vectores = []
        pesos = []
        for imagen, cara in fotos:
            vectores.append(calcular_vector(modelo, imagen, cara))
            pesos.append(medir_calidad(imagen, cara)["nitidez"])
        caras_medias[postura] = cara_media(vectores, pesos)
    return caras_medias


def parecido(vector, caras_medias):
    """Compara con todas las posturas. Devuelve el mayor parecido y su postura.

    1 es identico y cerca de 0 es otra persona.
    """
    mejor_parecido = -1.0
    mejor_postura = None
    for postura, media in caras_medias.items():
        valor = float(np.dot(vector, media))
        if valor > mejor_parecido:
            mejor_parecido = valor
            mejor_postura = postura
    return mejor_parecido, mejor_postura


def identificar(vector, personas):
    """Devuelve el nombre de la persona mas parecida (None si no es nadie) y su parecido."""
    mejor_nombre = None
    mejor_valor = -1.0
    for nombre, caras_medias in personas.items():
        valor, _ = parecido(vector, caras_medias)
        if valor > mejor_valor:
            mejor_nombre = nombre
            mejor_valor = valor
    if mejor_valor < LIMITE:
        mejor_nombre = None
    return mejor_nombre, mejor_valor
