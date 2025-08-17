# train_yolo12x.py

from ultralytics import YOLO
import torch

def main():
    # Check if CUDA is available
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        for i in range(num_gpus):
            print(f"✅ GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("⚠️ CUDA not available. Training will run on CPU.")

    # Load YOLOv12x model
    model = YOLO("yolo12x.pt")

    # Train the model
    model.train(
        data="/home/umusa/JMODT/data.yaml",
        epochs=100,
        imgsz=640,
        device="0,1",  # Use both GPUs
        #batch=16,      # Optional: Set batch size if needed
        #amp=True       # Enable Automatic Mixed Precision for faster & memory-efficient training
    )

if __name__ == "__main__":
    main()
