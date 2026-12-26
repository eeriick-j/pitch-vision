import sys
import cv2

from src.deteccion import cargar_modelo, detectar

def main(video, pesos="yolo11s.pt"):
    modelo, clases = cargar_modelo(pesos)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    ancho, alto = int(cap.get(3)), int(cap.get(4))
    salida = cv2.VideoWriter("salida.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok: break

        r = detectar(modelo, frame, clases)
        cajas = r.boxes
        ids = cajas.id.int().tolist() if cajas.id is not None else [-1] * len(cajas)
        for (x1, y1, x2, y2), c, tid in zip(cajas.xyxy.int().tolist(), cajas.cls.int().tolist(), ids):
            es_balon = "ball" in modelo.names[c]
            pintura = (0, 255, 255) if es_balon else (200, 200, 200)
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