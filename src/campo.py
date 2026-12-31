"""Paso de pixeles a metros: homografia y movimiento de camara."""
import json

import cv2
import numpy as np

def cargar_homografia(ruta="inputs/homografia.json"):
    """Matriz 3x3 que lleva pixeles del primer fotograma a metros."""
    with open(ruta) as f:
        return np.array(json.load(f))


def movimiento_camara(antes, ahora, cajas):
    """Homografia que lleva el fotograma anterior al actual, ignorando personas."""
    mascara = np.full(antes.shape, 255, np.uint8)
    for x1, y1, x2, y2 in cajas:
        mascara[max(y1 - 5, 0):y2 + 5, max(x1 - 5, 0):x2 + 5] = 0
    p0 = cv2.goodFeaturesToTrack(antes, 600, 0.01, 12, mask=mascara)
    if p0 is None:
        return None
    p1, ok, _ = cv2.calcOpticalFlowPyrLK(antes, ahora, p0, None, winSize=(31, 31), maxLevel=4)
    buenos = ok.ravel() == 1
    if buenos.sum() < 8:
        return None
    M, _ = cv2.findHomography(p0[buenos], p1[buenos], cv2.RANSAC, 2.0)
    return M


def actualizar_homografia(H, M):
    """Corrige H con el movimiento de camara M (si no se pudo medir, no cambia)."""
    if M is None:
        return H
    H = H @ np.linalg.inv(M)
    return H / H[2, 2]


def a_metros(H, x1, x2, y2):
    """Posicion en el campo del centro inferior de la caja (los pies)."""
    pie = np.float32([[[(x1 + x2) / 2, y2]]])
    x, y = cv2.perspectiveTransform(pie, H)[0, 0]
    return float(x), float(y)


def dentro_del_campo(x, y, margen=2):
    """El campo mide 105 x 68 m; se deja un margen alrededor."""
    return -margen <= x <= 105 + margen and -margen <= y <= 68 + margen

class Campo:
    """Mantiene la homografia al dia mientras se mueve la camara."""

    def __init__(self, ruta="inputs/homografia.json"):
        self.H = cargar_homografia(ruta)
        self.gris_antes, self.cajas_antes = None, []

    def actualizar(self, frame, cajas):
        """Llamar una vez por fotograma, antes de dibujar nada sobre el."""
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.gris_antes is not None:
            M = movimiento_camara(self.gris_antes, gris, self.cajas_antes)
            self.H = actualizar_homografia(self.H, M)
        self.gris_antes, self.cajas_antes = gris, cajas

    def posicion(self, caja):
        """Metros (x, y) de los pies de una caja (x1, y1, x2, y2)."""
        x1, _, x2, y2 = caja
        return a_metros(self.H, x1, x2, y2)
