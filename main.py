import sys
import cv2

from src.campo import (a_metros, actualizar_homografia, cargar_homografia,
                       dentro_del_campo, movimiento_camara)
from src.deteccion import cargar_modelo, detectar
from src.equipos import Equipos

COLORES = {0: (0, 0, 255), 1: (255, 0, 0)}  # equipo 0 y equipo 1 (BGR)

def main(video, pesos="yolo11s.pt"):
    modelo, clases = cargar_modelo(pesos)
    H = cargar_homografia()
    gris_antes, cajas_antes = None, []

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    equipos = Equipos(memoria=round(fps))  # recuerda 1 segundo
    ancho, alto = int(cap.get(3)), int(cap.get(4))
    salida = cv2.VideoWriter("salida.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok: break

        r = detectar(modelo, frame, clases)
        limpio = frame.copy()  # sin cajas dibujadas, para medir colores
        cajas = r.boxes
        # H se calibro en el primer fotograma: se actualiza con el movimiento de camara.
        # El gris se calcula antes de dibujar, para no seguir puntos de las cajas pintadas.
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gris_antes is not None:
            H = actualizar_homografia(H, movimiento_camara(gris_antes, gris, cajas_antes))
        gris_antes, cajas_antes = gris, cajas.xyxy.int().tolist()
        ids = cajas.id.int().tolist() if cajas.id is not None else [-1] * len(cajas)
        for (x1, y1, x2, y2), c, tid in zip(cajas.xyxy.int().tolist(), cajas.cls.int().tolist(), ids):
            if not dentro_del_campo(*a_metros(H, x1, x2, y2)):
                continue  # publico, banquillo...
            es_balon = "ball" in modelo.names[c]
            equipo = None
            if not es_balon and tid >= 0:
                equipo = equipos.clasificar(limpio, tid, (x1, y1, x2, y2))
            # gris: otro color o todavia sin decidir
            pintura = (0, 255, 255) if es_balon else COLORES.get(equipo, (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), pintura, 2)
            if tid >= 0:
                cv2.putText(frame, str(tid), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, pintura, 2)
        salida.write(frame)
        n += 1
        if n % 25 == 0:
            print(f"{n} fotogramas...", flush=True)
    cap.release()
    salida.release()
    print(f"{n} fotogramas procesados -> salida.mp4")


if __name__ == "__main__":
    main(*sys.argv[1:3])