"""Pruebas con bovedas reales en carpetas temporales. No usan la camara.

    python -m unittest boveda.test_boveda
"""

import base64
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from boveda import boveda

CLAVE = "clave de prueba ñ"
CARAS = {"frente": np.array([0.6, 0.8]), "derecha": np.array([1.0, 0.0])}
ARCHIVOS = {"ana/foto ñ.jpg": b"\xff\xd8" + b"contenido legible " * 9000,
            "vacio.txt": b"", "solo_lectura.txt": b"no tocar"}


class Pruebas(unittest.TestCase):
    def setUp(self):
        temporal = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporal.cleanup)
        self.carpeta = Path(temporal.name).resolve() / "fotos"
        self.addCleanup(self.dejar_borrar)

    def dejar_borrar(self):
        if boveda.ruta_boveda(self.carpeta).exists():
            boveda.mostrar(self.carpeta)

    def llenar(self):
        (self.carpeta / "ana").mkdir(parents=True)
        (self.carpeta / "sin nada").mkdir()
        for ruta, datos in ARCHIVOS.items():
            (self.carpeta / ruta).write_bytes(datos)
        os.chmod(self.carpeta / "solo_lectura.txt", stat.S_IREAD)

    def comprobar_archivos(self):
        for ruta, datos in ARCHIVOS.items():
            self.assertEqual((self.carpeta / ruta).read_bytes(), datos)
        self.assertTrue((self.carpeta / "sin nada").is_dir())

    def abrir(self, secreto):
        proceso = boveda.abrir(self.carpeta, secreto)
        self.addCleanup(boveda.cerrar, self.carpeta, proceso, forzar=True)
        return proceso

    def comprobar_sin_cambios(self):
        self.comprobar_archivos()
        self.assertEqual([r.name for r in self.carpeta.parent.iterdir()], ["fotos"])

    def test_crear_y_abrir(self):
        with self.assertRaises(boveda.ErrorBoveda):
            boveda.crear(self.carpeta, "corta", CARAS)
        clave = boveda.crear(self.carpeta, CLAVE, CARAS)
        self.assertFalse(self.carpeta.exists())
        secreto, caras = boveda.secreto_y_caras(self.carpeta)
        self.assertEqual(secreto, clave)
        np.testing.assert_array_equal(caras["frente"], CARAS["frente"])
        with self.assertRaises(boveda.ErrorBoveda):
            boveda.secreto_con_contrasena(self.carpeta, "otra clave")
        with self.assertRaises(boveda.ErrorBoveda):
            boveda.abrir(self.carpeta, "secreto malo")

        proceso = self.abrir(secreto)
        (self.carpeta / "nota.txt").write_text("hola")
        with (self.carpeta / "nota.txt").open():
            self.assertEqual(boveda.cerrar(self.carpeta, proceso), [Path("nota.txt")])
        self.assertEqual(boveda.cerrar(self.carpeta, proceso), [])
        self.assertFalse(self.carpeta.exists())

        self.abrir(boveda.secreto_con_contrasena(self.carpeta, CLAVE))
        self.assertEqual((self.carpeta / "nota.txt").read_text(), "hola")

    def test_proteger(self):
        self.llenar()
        fecha = (self.carpeta / "vacio.txt").stat().st_mtime
        secreto = boveda.proteger(self.carpeta, CLAVE, CARAS)
        self.assertEqual([r.name for r in self.carpeta.parent.iterdir()], ["fotos.boveda"])
        boveda.mostrar(self.carpeta)
        for ruta in boveda.ruta_boveda(self.carpeta).rglob("*"):
            self.assertNotIn("foto", ruta.name)
            if ruta.is_file():
                datos = ruta.read_bytes()
                self.assertNotIn(b"legible", datos)
                self.assertNotIn(secreto.encode(), datos)
        self.abrir(secreto)
        with self.assertRaisesRegex(boveda.ErrorBoveda, "ya esta abierta"):
            boveda.proteger(self.carpeta, CLAVE, CARAS)
        self.comprobar_archivos()
        self.assertAlmostEqual((self.carpeta / "vacio.txt").stat().st_mtime, fecha, delta=2)

    def comprobar_oculta(self):
        cifrada = boveda.ruta_boveda(self.carpeta)
        self.assertTrue(cifrada.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN)
        for nombre in "acceso.json", "masterkey.cryptomator", "vault.cryptomator":
            with self.assertRaises(PermissionError):
                (cifrada / nombre).read_bytes()
        for ruta in cifrada, cifrada / "d":
            with self.assertRaises(PermissionError):
                os.listdir(ruta)
        with self.assertRaises(PermissionError):
            boveda.shutil.rmtree(cifrada)

    def test_bloqueada_no_se_puede_leer(self):
        secreto = boveda.crear(self.carpeta, CLAVE, CARAS)
        self.comprobar_oculta()
        self.assertEqual(boveda.secreto_con_contrasena(self.carpeta, CLAVE), secreto)
        self.comprobar_oculta()
        with self.assertRaises(boveda.ErrorBoveda):
            boveda.abrir(self.carpeta, "secreto malo")
        self.comprobar_oculta()
        boveda.cerrar(self.carpeta, self.abrir(secreto))
        self.comprobar_oculta()
        boveda.mostrar(self.carpeta)
        self.assertIn("acceso.json", os.listdir(boveda.ruta_boveda(self.carpeta)))

    def test_vacia(self):
        self.carpeta.mkdir()
        proceso = self.abrir(boveda.proteger(self.carpeta, CLAVE, CARAS))
        self.assertEqual(boveda.cerrar(self.carpeta, proceso), [])
        self.assertFalse(self.carpeta.exists())

    def test_archivo_en_uso(self):
        self.llenar()
        with (self.carpeta / "vacio.txt").open():
            with self.assertRaisesRegex(boveda.ErrorBoveda, "en uso"):
                boveda.proteger(self.carpeta, CLAVE, CARAS)
        self.comprobar_sin_cambios()

    def test_copia_mala(self):
        self.llenar()
        copiar = boveda.shutil.copytree

        def copiar_mal(origen, destino, *resto, **opciones):
            copiar(origen, destino, *resto, **opciones)
            if destino == self.carpeta:  # copytree se llama a si misma
                (destino / "vacio.txt").write_bytes(b"x")

        with mock.patch.object(boveda.shutil, "copytree", copiar_mal):
            with self.assertRaisesRegex(boveda.ErrorBoveda, "no coincide"):
                boveda.proteger(self.carpeta, CLAVE, CARAS)
        self.comprobar_sin_cambios()

    def test_apagon_antes_de_verificar(self):
        self.llenar()
        secreto = boveda.crear_boveda(self.carpeta, CLAVE, CARAS, completa=False)
        self.carpeta.rename(boveda.ruta_original(self.carpeta))
        with self.assertRaisesRegex(boveda.ErrorBoveda, "SIN CIFRAR"):
            boveda.abrir(self.carpeta, secreto)
        self.comprobar_sin_cambios()

    def test_apagon_al_borrar_originales(self):
        self.llenar()
        original = boveda.ruta_original(self.carpeta)
        with mock.patch.object(boveda, "borrar", side_effect=OSError("apagon")):
            with self.assertRaisesRegex(boveda.ErrorBoveda, "SIN CIFRAR"):
                boveda.proteger(self.carpeta, CLAVE, CARAS)
        (original / "vacio.txt").unlink()  # se habia borrado una parte
        proceso = self.abrir(boveda.secreto_con_contrasena(self.carpeta, CLAVE))
        self.assertFalse(original.exists())
        self.comprobar_archivos()
        boveda.cerrar(self.carpeta, proceso)

        # Si lo que queda no esta en la boveda, no se borra.
        original.mkdir()
        (original / "nuevo.txt").write_text("importante")
        self.abrir(boveda.secreto_con_contrasena(self.carpeta, CLAVE))
        self.assertEqual((original / "nuevo.txt").read_text(), "importante")

    def test_si_el_programa_cae_se_bloquea(self):
        secreto = boveda.crear(self.carpeta, CLAVE, CARAS)
        codigo = ("from boveda import boveda; import sys, os; boveda.cerrar_todo_al_salir();"
                  "boveda.abrir(sys.argv[1], sys.argv[2]);"
                  "print(os.path.isdir(sys.argv[1]), flush=True); os._exit(1)")
        salida = subprocess.run([sys.executable, "-c", codigo, self.carpeta, secreto],
                                cwd=Path(boveda.__file__).parent.parent, stdout=subprocess.PIPE)
        self.assertEqual(salida.stdout.strip(), b"True")
        self.assertTrue(boveda.esperar_cierre(self.carpeta))

    def test_sitios_no_validos(self):
        for ruta in (Path("C:/"), Path.home(), Path(os.environ["SystemRoot"], "Temp"),
                     Path(boveda.__file__).parent.parent):
            with self.assertRaises(boveda.ErrorBoveda):
                boveda.comprobar_sitio(ruta)

    def test_datos_de_la_cara_alterados(self):
        with self.assertRaises(boveda.ErrorBoveda):
            boveda.descifrar_caras(base64.b64decode("AAAA"))


class PruebaReconocer(unittest.TestCase):
    """Con camara y modelos falsos: cuantos aciertos hacen falta para abrir."""

    def reconocer(self, resultados, motivos=()):
        from cara import reconocer_en_directo as rd
        resultados = iter(resultados)
        cara = np.zeros(15, np.float32)
        camara = mock.Mock()
        camara.read.return_value = True, np.zeros((100, 100, 3), np.uint8)
        with mock.patch.multiple(rd.cv2, VideoCapture=lambda _: camara, imshow=mock.DEFAULT,
                                 waitKey=lambda _: 0, getWindowProperty=lambda *_: 1,
                                 destroyAllWindows=mock.DEFAULT), \
                mock.patch.multiple(rd.rc, cargar_modelo=mock.DEFAULT,
                                    calcular_vector=mock.DEFAULT,
                                    identificar=lambda *_: (
                                        "Reconocido" if next(resultados, False) else None, 0.5)), \
                mock.patch.multiple(rd, AntiSuplantacion=mock.DEFAULT,
                                    SEGUNDOS_PARA_ABRIR=0.5), \
                mock.patch.object(rd.dc, "crear_detector"), \
                mock.patch.object(rd.captura_guiada, "analizar",
                                  return_value=(cara, list(motivos))):
            return bool(rd.main({"frente": cara}, para_abrir=True))

    def test_decision(self):
        self.assertTrue(self.reconocer([True, False, True, False, True]))
        self.assertFalse(self.reconocer([True, False, False, True, False, False]))
        self.assertFalse(self.reconocer([True] * 9, motivos=["Posible suplantacion"]))


if __name__ == "__main__":
    unittest.main()
