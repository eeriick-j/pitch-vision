"""Vista cenital del campo (105 x 68 m) pegada sobre el video."""
import cv2
import numpy as np

ESCALA = 4  # pixeles del minimapa por metro

def _punto(x, y):
    return int(x * ESCALA), int(y * ESCALA)

def campo_vacio():
    m = np.full((68 * ESCALA, 105 * ESCALA, 3), (40, 120, 40), np.uint8)
    blanco = (255, 255, 255)
    cv2.rectangle(m, _punto(0, 0), (m.shape[1] - 1, m.shape[0] - 1), blanco, 1)
    cv2.line(m, _punto(52.5, 0), _punto(52.5, 68), blanco, 1)
    cv2.circle(m, _punto(52.5, 34), int(9.15 * ESCALA), blanco, 1)
    cv2.rectangle(m, _punto(0, 13.84), _punto(16.5, 54.16), blanco, 1)
    cv2.rectangle(m, _punto(88.5, 13.84), _punto(105, 54.16), blanco, 1)
    return m

def dibujar_punto(mapa, x, y, color, radio=6):
    """x, y en metros."""
    cv2.circle(mapa, _punto(x, y), radio, color, -1)

def pegar_minimapa(frame, mapa):
    """Abajo en el centro, reducido si el video es pequeno."""
    alto, ancho = frame.shape[:2]
    k = min(1.0, ancho * 0.4 / mapa.shape[1])
    mini = cv2.resize(mapa, None, fx=k, fy=k)
    mh, mw = mini.shape[:2]
    x0 = (ancho - mw) // 2
    frame[alto - mh:alto, x0:x0 + mw] = mini