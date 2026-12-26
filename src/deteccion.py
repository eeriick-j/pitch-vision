"""Deteccion y seguimiento de jugadores y balon (YOLO + BoT-SORT)."""
from ultralytics import YOLO


def cargar_modelo(pesos):
    """Carga el modelo y devuelve tambien las clases que interesan."""
    modelo = YOLO(pesos)
    # Valen los pesos genericos (COCO) y los especificos de futbol
    quiero = {"person", "player", "goalkeeper", "referee", "ball", "sports ball"}
    clases = [i for i, n in modelo.names.items() if n in quiero]
    return modelo, clases


def detectar(modelo, frame, clases):
    """Detecta y sigue en un fotograma. persist=True mantiene los ID entre fotogramas."""
    return modelo.track(frame, persist=True, tracker="botsort.yaml",
                        classes=clases, imgsz=1280, conf=0.1, verbose=False)[0]
