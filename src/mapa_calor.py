"""Mapa de calor de cada equipo a partir de outputs/posiciones.csv.
Genera outputs/mapa_calor_equipo0.png y ..._equipo1.png
"""
import csv
import os

import cv2
import numpy as np

from src.minimapa import ESCALA, campo_vacio


def leer_posiciones(equipo, ruta="outputs/posiciones.csv"):
    with open(ruta, newline="") as f:
        return [(float(r["x_m"]), float(r["y_m"]))
                for r in csv.DictReader(f) if r["equipo"] == str(equipo)]


def mapa_calor(posiciones):
    campo = campo_vacio()
    alto, ancho = campo.shape[:2]
    calor = np.zeros((alto, ancho), np.float32)
    for x, y in posiciones:  # cuantas veces se pisa cada pixel
        px = int(np.clip(x * ESCALA, 0, ancho - 1))
        py = int(np.clip(y * ESCALA, 0, alto - 1))
        calor[py, px] += 1
    calor = cv2.GaussianBlur(calor, (0, 0), 2 * ESCALA)  # suaviza: unos 2 m
    if calor.max() > 0:
        calor /= calor.max()
    colores = cv2.applyColorMap((calor * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alfa = np.minimum(calor * 3, 0.8)[..., None]  # donde no hay nadie se ve el campo
    return (campo * (1 - alfa) + colores * alfa).astype(np.uint8)


def guardar_mapas(ruta="outputs/posiciones.csv"):
    os.makedirs("outputs", exist_ok=True)
    for equipo in (0, 1):
        imagen = mapa_calor(leer_posiciones(equipo, ruta))
        imagen = cv2.resize(imagen, None, fx=2, fy=2)
        cv2.imwrite(f"outputs/mapa_calor_equipo{equipo}.png", imagen)
