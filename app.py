import io
import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
from rembg import new_session, remove
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import requests

# Khởi tạo FastAPI hiệu năng cao
app = FastAPI(title="KaThoDe High-Performance AI Service")

# Tận dụng toàn bộ nhân CPU của máy tính
num_threads = os.cpu_count() or 4
torch.set_num_threads(num_threads)
torch.set_grad_enabled(False)

print(f"=== ĐANG NẠP MÔ HÌNH AI (Sử dụng {num_threads} CPU threads) ===", flush=True)

rembg_session = new_session("u2netp", providers=["CPUExecutionProvider"])
resnet_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet_model.fc = nn.Identity()
resnet_model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
print("=== HOÀN TẤT NẠP MÔ HÌNH, SẴN SÀNG TỐC ĐỘ CAO ===", flush=True)

def extract_vector_from_pil_image(img: Image.Image):
    img.thumbnail((512, 512), Image.Resampling.BILINEAR)
    img_nobg = remove(img, session=rembg_session, alpha_matting=False)

    if img_nobg.mode == 'RGBA':
        bg = Image.new("RGB", img_nobg.size, (255, 255, 255))
        bg.paste(img_nobg, mask=img_nobg.split()[3])
        img_nobg = bg
    else:
        img_nobg = img_nobg.convert('RGB')

    input_tensor = preprocess(img_nobg).unsqueeze(0)
    with torch.no_grad():
        features = resnet_model(input_tensor)

    return features.squeeze().numpy().astype('float32').tolist()

class VectorUrlRequest(BaseModel):
    image_url: str

@app.get("/")
@app.get("/api/ai")
def health_check():
    return {"status": "ok", "message": "High-performance AI service is running locally!"}

@app.post("/api/ai/extract-vector")
@app.post("/extract-vector")
def extract_vector_from_url(data: VectorUrlRequest):
    try:
        res = requests.get(data.image_url, timeout=10)
        res.raise_for_status()
        with Image.open(io.BytesIO(res.content)) as img:
            vector_list = extract_vector_from_pil_image(img)
        return {"success": True, "vector": vector_list}
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.post("/api/ai/extract-vector-file")
@app.post("/extract-vector-file")
def extract_vector_from_file(file: UploadFile = File(...)):
    try:
        contents = file.file.read()
        with Image.open(io.BytesIO(contents)) as img:
            vector_list = extract_vector_from_pil_image(img)
        return {"success": True, "vector": vector_list}
    except Exception as e:
        return {"success": False, "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)