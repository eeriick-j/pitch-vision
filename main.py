"""Deteccion + seguimiento + equipos + minimapa sobre un video de futbol.
Uso: python main.py inputs/clip.mp4 [pesos.pt]
Genera en outputs/: salida.mp4, posiciones.csv y los mapas de calor
"""
import csv
import os
import sys

import cv2

from src.campo import Campo, dentro_del_campo
from src.deteccion import cargar_modelo, detectar
from src.equipos import Equipos
from src.mapa_calor import guardar_mapas
from src.minimapa import campo_vacio, dibujar_punto, pegar_minimapa

COLORES = {0: (0, 0, 255), 1: (255, 0, 0)}  # equipo 0 y equipo 1 (BGR)
GRIS = (200, 200, 200)  # otro color o todavia sin decidir
AMARILLO = (0, 255, 255)  # balon


def dibujar_caja(frame, caja, tid, color):
    x1, y1, x2, y2 = caja
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if tid >= 0:
        cv2.putText(frame, str(tid), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def procesar(frame, modelo, clases, campo, equipos, mapa):
    """Anota el fotograma y el minimapa. Devuelve las filas para el CSV."""
    r = detectar(modelo, frame, clases)
    limpio = frame.copy()  # sin cajas dibujadas, para medir colores
    cajas = r.boxes.xyxy.int().tolist()
    tipos = r.boxes.cls.int().tolist()
    ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(cajas)
    campo.actualizar(limpio, cajas)

    filas = []
    for caja, c, tid in zip(cajas, tipos, ids):
        x, y = campo.posicion(caja)
        if not dentro_del_campo(x, y):
            continue  # publico, banquillo...
        clase = modelo.names[c]
        es_balon = "ball" in clase
        equipo = None
        if not es_balon and tid >= 0:
            equipo = equipos.clasificar(limpio, tid, caja)
        color = AMARILLO if es_balon else COLORES.get(equipo, GRIS)

        dibujar_caja(frame, caja, tid, color)
        dibujar_punto(mapa, x, y, color, 3 if es_balon else 6)
        filas.append([tid, clase, "" if equipo is None else equipo, round(x, 2), round(y, 2)])
    return filas


def main(video, pesos="pesos/yolo11s.pt"):
    modelo, clases = cargar_modelo(pesos)
    campo = Campo()
    base = campo_vacio()

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    ancho, alto = int(cap.get(3)), int(cap.get(4))
    os.makedirs("outputs", exist_ok=True)
    salida = cv2.VideoWriter("outputs/salida.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
    equipos = Equipos(memoria=round(fps))  # recuerda 1 segundo

    with open("outputs/posiciones.csv", "w", newline="") as archivo:
        tabla = csv.writer(archivo)
        tabla.writerow(["frame", "id", "clase", "equipo", "x_m", "y_m"])
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mapa = base.copy()
            for fila in procesar(frame, modelo, clases, campo, equipos, mapa):
                tabla.writerow([n, *fila])
            pegar_minimapa(frame, mapa)
            salida.write(frame)
            n += 1
            if n % 25 == 0:
                print(f"{n} fotogramas...", flush=True)
    cap.release()
    salida.release()
    guardar_mapas()
    print(f"{n} fotogramas procesados -> outputs/")


if __name__ == "__main__":
    main(*sys.argv[1:3])
