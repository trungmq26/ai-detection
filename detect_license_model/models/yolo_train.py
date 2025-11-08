from ultralytics import YOLO
import torch
import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()
    print("CUDA available:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    model = YOLO("yolo11n.pt")  # load small model

    results = model.train(
        data="data.yaml",
        epochs=100,
        imgsz=416,     # smaller images
        batch=2,       # reduce batch size
        device=0,      # GPU
        workers=0      # Windows-safe
    )
