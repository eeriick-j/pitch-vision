"""Equipo de cada jugador segun el color de la camiseta (Lab + k-means)."""
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

OTRO = -1  # arbitros, portero... colores lejos de los dos equipos


def color_camiseta(frame, x1, y1, x2, y2):
    """Color medio (Lab) del torso, descartando el cesped."""
    h, w = y2 - y1, x2 - x1
    torso = frame[y1 + int(0.2 * h):y1 + int(0.5 * h), x1 + int(0.25 * w):x2 - int(0.25 * w)]
    if torso.size == 0:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    no_cesped = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255)) == 0
    if no_cesped.sum() < 10:  # camiseta verde o recorte diminuto
        return None
    return cv2.cvtColor(torso, cv2.COLOR_BGR2LAB)[no_cesped].mean(axis=0).astype(np.float32)


class Equipos:
    def __init__(self, memoria, n_muestras=200):
        self.n_muestras = n_muestras  # muestras para aprender los 2 colores
        self.umbral = None            # distancia maxima a un equipo: se calcula al aprender
        self.muestras, self.centros = [], None
        # id -> ultimos votos. Solo los recientes: si el ID salta a otro jugador, se corrige solo
        self.votos = defaultdict(lambda: deque(maxlen=memoria))

    def clasificar(self, frame, tid, caja):
        """Devuelve 0, 1, OTRO o None (todavia no se sabe)."""
        color = color_camiseta(frame, *caja)
        if color is not None:
            if self.centros is None:
                self._aprender(color)
            else:
                distancias = np.linalg.norm(self.centros - color, axis=1)
                equipo = int(distancias.argmin()) if distancias.min() <= self.umbral else OTRO
                self.votos[tid].append(equipo)
        if not self.votos[tid]:
            return None
        return Counter(self.votos[tid]).most_common(1)[0][0]  # gana la mayoria

    def _aprender(self, color):
        self.muestras.append(color)
        if len(self.muestras) >= self.n_muestras:
            criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, _, self.centros = cv2.kmeans(np.array(self.muestras), 2, None, criterio, 5,
                                            cv2.KMEANS_PP_CENTERS)
            # Lo "normal" se mide en este video: distancia de cada muestra a su equipo.
            # Mediana + 4 MAD es un criterio robusto de valor atipico (los arbitros no lo inflan)
            d = np.linalg.norm(np.array(self.muestras)[:, None] - self.centros[None], axis=2).min(axis=1)
            self.umbral = np.median(d) + 4 * np.median(np.abs(d - np.median(d)))
