"""Marca puntos del campo en el primer fotograma y guarda la homografia.
Uso: python calibrar.py inputs/clip.mp4
"""
import json
import sys

import cv2
import numpy as np

# Coordenadas en metros en un campo de 105 x 68 (origen: esquina superior izquierda)
PUNTOS = {
    "corner sup izq": (0, 0), "corner inf izq": (0, 68),
    "area izq: sup en linea de fondo": (0, 13.84), "area izq: inf en linea de fondo": (0, 54.16),
    "area izq: sup exterior": (16.5, 13.84), "area izq: inf exterior": (16.5, 54.16),
    "medio campo: sup": (52.5, 0), "medio campo: inf": (52.5, 68),
    "circulo central: sup": (52.5, 24.85), "circulo central: inf": (52.5, 43.15),
    "circulo central: extremo izq (aprox.)": (43.35, 34), "circulo central: extremo der (aprox.)": (61.65, 34),
    "area pequena izq: sup exterior": (5.5, 24.84), "area pequena izq: inf exterior": (5.5, 43.16),
    "area pequena der: sup exterior": (99.5, 24.84), "area pequena der: inf exterior": (99.5, 43.16),
    "punto de penalti izq": (11, 34), "punto de penalti der": (94, 34),
    "area der: sup exterior": (88.5, 13.84), "area der: inf exterior": (88.5, 54.16),
    "area der: sup en linea de fondo": (105, 13.84), "area der: inf en linea de fondo": (105, 54.16),
    "corner sup der": (105, 0), "corner inf der": (105, 68),
}


def main(video):
    ok, frame = cv2.VideoCapture(video).read()
    if not ok:
        sys.exit(f"No puedo leer {video}")

    imagen, campo, clic = [], [], []
    cv2.namedWindow("calibrar", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calibrar", lambda e, x, y, *_: e == cv2.EVENT_LBUTTONDOWN and clic.append((x, y)))

    for nombre, metros in PUNTOS.items():
        clic.clear()
        while not clic:
            vista = frame.copy()
            for p in imagen:
                cv2.circle(vista, p, 6, (0, 0, 255), -1)
            cv2.putText(vista, f"Clic en: {nombre}  (s = no se ve, q = terminar)",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow("calibrar", vista)
            tecla = cv2.waitKey(20) & 0xFF
            if tecla in (ord("s"), ord("q")):
                break
        if clic:
            imagen.append(clic[0])
            campo.append(metros)
        elif tecla == ord("q"):
            break
    cv2.destroyAllWindows()

    if len(imagen) < 4:
        sys.exit("Hacen falta al menos 4 puntos (y que no esten en la misma linea)")
    H, _ = cv2.findHomography(np.float32(imagen), np.float32(campo), cv2.RANSAC, 2.0)
    if H is None:
        sys.exit("No sale la homografia: revisa los puntos")
    with open("inputs/homografia.json", "w") as f:
        json.dump(H.tolist(), f)
    print(f"Guardado inputs/homografia.json con {len(imagen)} puntos")


if __name__ == "__main__":
    main(sys.argv[1])
