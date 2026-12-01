import torch
from ultralytics import YOLO

def loadModel(modelPath,verbose=False):
    # -------------------------- 1. 加载YOLOv8m模型 --------------------------
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # model = YOLO('yolov11m.pt')  # 自动下载或加载本地权重（确保网络通畅）
    model=YOLO(modelPath)
    model = model.to(device)
    model.eval()  # 推理模式（禁用Dropout、固定BN）
    return model

