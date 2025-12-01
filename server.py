
import re
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile
from pydantic import BaseModel
import torch
import torchvision.transforms.v2 as v2
from PIL import Image
from torchvision import models
from torch import nn
import cv2
import numpy as np
import os

app = FastAPI()
UPLOAD_DIR = "uploaded"
os.makedirs(UPLOAD_DIR, exist_ok=True)
device = "cpu"
if torch.cuda.is_available() or torch.backends.mps.is_available():
    device = "cuda" if torch.cuda.is_available() else "mps"

def load_model(model_path, device='cpu'):
    """加载模型和类别映射"""
    checkpoint = torch.load(model_path, map_location=device)
    # 创建模型
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, checkpoint['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model, checkpoint['class_to_idx']

def predict_image(cv_image, model, class_to_idx, device='cpu'):
    """预测单张图像"""
    # 创建索引到类名的反向映射
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    transform = v2.Compose([
        v2.Resize((224, 224)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    # image = Image.open(image_path).convert('RGB')
    input_tensor = transform(cv_image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(input_tensor.to(device))
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        predicted_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_idx].item()

    predicted_class = idx_to_class[predicted_idx]
    return predicted_class, confidence

classify_model, class_to_idx = load_model("out/model_for_inference.pth", device)

class ClassifyResult(BaseModel):
    class_name: str
    confidence: float


@app.get("/health")
async def root():
    return {"status": 200}

@app.post("/classify")
async def ocr(image: UploadFile) -> Dict[str, Any]:
    contents = await image.read()
    cv_image = cv2.imdecode(
        np.frombuffer(contents, np.uint8),
        cv2.IMREAD_COLOR)

    if cv_image is None:
        raise ValueError("无法解码图像文件")

    class_name, confidence = predict_image(cv_image, classify_model, class_to_idx, device)
    print(f"预测结果: {class_name}, 置信度: {confidence:.4f}")

    file_path = os.path.join(UPLOAD_DIR,class_name)
    os.makedirs(file_path, exist_ok=True)
    file_name = os.path.join(file_path, image.filename)
    print("class_name:", class_name)
    print("file_path:", file_path)
    with open(file_name, "wb") as f:
        f.write(contents)

    return ClassifyResult(class_name=class_name,confidence=confidence).model_dump()



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8501)