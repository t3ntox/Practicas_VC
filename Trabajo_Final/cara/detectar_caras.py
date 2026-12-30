"""Detecta con YuNet la cara que ve la webcam y mide su calidad.

Se cierra con 'q' o Esc.
"""

from pathlib import Path

import cv2
import numpy as np

from cara.antisuplantacion import NUM_FOTOGRAMAS, UMBRAL_REAL, AntiSuplantacion

CAMARA = 0
MODELO = Path(__file__).parent.parent / "modelos" / "face_detection_yunet_2026may.onnx"
CONFIANZA_MINIMA = 0.8
VENTANA = "Deteccion de caras"

TAMANO_MINIMO = 80  # px, lado menor de la cara
# Por calibrar con la webcam. Con None se mide y se muestra, pero no se descarta.
NITIDEZ_MINIMA = 78
BRILLO_MINIMO = 50
BRILLO_MAXIMO = 190
EXTREMOS_MAXIMO = 15  # % de pixeles casi negros o quemados

LADO_MEDIDA = 112  # la cara se mide siempre a este tamano, para poder comparar
CASI_NEGRO = 10
QUEMADO = 245

VERDE = (0, 255, 0)
ROJO = (0, 0, 255)


def crear_detector():
    if not MODELO.is_file():
        raise SystemExit(f"Falta el modelo: {MODELO}")
    # Se pasa el contenido y no la ruta: OpenCV puede fallar en Windows con
    # rutas que llevan caracteres como la 'º' de esta carpeta.
    datos = np.frombuffer(MODELO.read_bytes(), dtype=np.uint8)
    sin_config = np.empty(0, dtype=np.uint8)
    return cv2.FaceDetectorYN.create(
        "onnx", datos, sin_config, (320, 320), score_threshold=CONFIANZA_MINIMA
    )


def detectar(detector, fotograma):
    alto, ancho = fotograma.shape[:2]
    detector.setInputSize((ancho, alto))
    _, caras = detector.detect(fotograma)
    return [] if caras is None else caras


def medir_calidad(fotograma, cara):
    """Mide la parte de la cara que queda dentro del fotograma."""
    alto_img, ancho_img = fotograma.shape[:2]
    x, y, ancho, alto = cara[:4].astype(int).tolist()
    x0, y0 = min(max(x, 0), ancho_img - 1), min(max(y, 0), alto_img - 1)
    x1 = max(min(x + ancho, ancho_img), x0 + 1)
    y1 = max(min(y + alto, alto_img), y0 + 1)

    gris = cv2.cvtColor(fotograma[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, (LADO_MEDIDA, LADO_MEDIDA), interpolation=cv2.INTER_AREA)
    extremos = (gris <= CASI_NEGRO) | (gris >= QUEMADO)
    return {
        "tamano": min(x1 - x0, y1 - y0),
        "nitidez": float(cv2.Laplacian(gris, cv2.CV_64F).var()),
        "brillo": float(gris.mean()),
        "extremos": float(extremos.mean() * 100),
    }


def motivos_rechazo(calidad):
    """Devuelve por que no sirve la cara; lista vacia si pasa los filtros activos."""
    motivos = []
    if calidad["tamano"] < TAMANO_MINIMO:
        motivos.append("Acercate a la camara")
    if NITIDEZ_MINIMA is not None and calidad["nitidez"] < NITIDEZ_MINIMA:
        motivos.append("Imagen borrosa")
    if BRILLO_MINIMO is not None and calidad["brillo"] < BRILLO_MINIMO:
        motivos.append("Falta luz")
    if BRILLO_MAXIMO is not None and calidad["brillo"] > BRILLO_MAXIMO:
        motivos.append("Demasiada luz")
    if EXTREMOS_MAXIMO is not None and calidad["extremos"] > EXTREMOS_MAXIMO:
        motivos.append("Zonas quemadas o muy oscuras")
    return motivos


def medir_giro(cara):
    """Giro aproximado de la cabeza: 0 de frente, positivo hacia la derecha de la imagen.

    Se mide a lo largo de la linea de los ojos, y no en horizontal, para que
    ladear la cabeza no cuente como giro.
    """
    ojo_1, ojo_2, nariz = cara[4:10].reshape(3, 2)
    linea_ojos = ojo_2 - ojo_1
    desvio_nariz = nariz - (ojo_1 + ojo_2) / 2
    return float(desvio_nariz @ linea_ojos) / max(float(linea_ojos @ linea_ojos), 1.0)


def dibujar_cara(fotograma, cara, color):
    # Cada fila: x, y, ancho, alto, 5 puntos (x, y) y confianza.
    x, y, ancho, alto = cara[:4].astype(int).tolist()
    cv2.rectangle(fotograma, (x, y), (x + ancho, y + alto), color, 2)
    for punto in cara[4:14].reshape(5, 2).astype(int).tolist():
        cv2.circle(fotograma, punto, 2, ROJO, -1)
    cv2.putText(fotograma, f"{cara[14]:.2f}", (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def escribir(fotograma, lineas, color):
    for i, linea in enumerate(lineas):
        cv2.putText(fotograma, linea, (10, 25 + 25 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def comprobar_suplantacion(antisuplantacion, fotograma, cara):
    """Devuelve el texto con la puntuacion y los motivos de rechazo."""
    media = antisuplantacion.actualizar(fotograma, cara)
    texto = f"Real: {media:.2f} ({len(antisuplantacion.puntuaciones)}/{NUM_FOTOGRAMAS})"
    if UMBRAL_REAL is None:
        return texto, []
    if not antisuplantacion.completa:
        return texto, ["Comprobando..."]
    return texto, ["Posible suplantacion"] if media < UMBRAL_REAL else []


def procesar(detector, antisuplantacion, fotograma):
    """Analiza el fotograma y dibuja encima el resultado."""
    caras = detectar(detector, fotograma)
    if len(caras) != 1:
        antisuplantacion.reiniciar()
        escribir(fotograma, ["Debe haber en pantalla 1 cara."], ROJO)
        return
    # Se mide antes de dibujar para que las lineas no alteren los valores.
    calidad = medir_calidad(fotograma, caras[0])
    motivos = motivos_rechazo(calidad)
    texto_real = "Real: sin evaluar"
    if motivos:
        # La media de 10 debe salir de fotogramas seguidos, todos con calidad.
        antisuplantacion.reiniciar()
    else:
        texto_real, motivos = comprobar_suplantacion(antisuplantacion, fotograma, caras[0])
    color =ROJO if motivos else VERDE
    dibujar_cara(fotograma, caras[0], color)
    escribir(fotograma, [
        f"Tamano: {calidad['tamano']} px",
        f"Nitidez: {calidad['nitidez']:.0f}",
        f"Brillo: {calidad['brillo']:.0f}",
        f"Extremos: {calidad['extremos']:.1f} %",
        f"Giro: {medir_giro(caras[0]):+.2f}",
        texto_real,
        *motivos,
    ], color)


def main():
    detector = crear_detector()
    antisuplantacion = AntiSuplantacion()
    camara = cv2.VideoCapture(CAMARA)
    try:
        if not camara.isOpened():
            raise SystemExit(f"No se puede abrir la camara {CAMARA}")
        while True:
            leido, fotograma = camara.read()
            if not leido:
                raise SystemExit("La camara ha dejado de enviar imagen")
            fotograma = cv2.flip(fotograma, 1) 
            procesar(detector, antisuplantacion, fotograma)
            cv2.imshow(VENTANA, fotograma)
            tecla = cv2.waitKey(1) & 0xFF
            cerrada = cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1
            if tecla in (ord("q"), 27) or cerrada:
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
