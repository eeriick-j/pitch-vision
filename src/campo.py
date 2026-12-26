"""Paso de pixeles a metros: homografia y movimiento de camara."""
import json

import cv2
import numpy as np

def cargar_homografia(ruta="homografia.json"):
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