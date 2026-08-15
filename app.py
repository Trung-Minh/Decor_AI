import gradio as gr
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import shutil
import os
import uuid
import gc
import requests
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
from rembg import new_session, remove

# Khởi tạo FastAPI
app = FastAPI(title="KaThoDe AI Feature Extractor Service")

print("=== ĐANG NẠP MÔ HÌNH AI ===")
torch.set_num_threads(2)
torch.set_grad_enabled(False)

# Nạp model tách nền và trích xuất vector TRỰC TIẾP TỪ MẠNG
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
print("=== HOÀN TẤT NẠP MÔ HÌNH ===")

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

    vector_list = features.squeeze().numpy().astype('float32').tolist()

    del input_tensor, features, img_nobg, img
    gc.collect()

    return vector_list

class VectorUrlRequest(BaseModel):
    image_url: str

# API Kiểm tra
@app.get("/api/ai")
@app.get("/")
def health_check():
    return {"status": "ok", "message": "HuggingFace AI Service is healthy!"}

# API Trích xuất qua URL
@app.post("/api/ai/extract-vector")
@app.post("/extract-vector")
def extract_vector_from_url(data: VectorUrlRequest):
    unique_id = uuid.uuid4().hex
    filename = os.path.basename(data.image_url.split('?')[0]) or "temp.png"
    temp_path = f"temp_{unique_id}_{filename}"
    try:
        res = requests.get(data.image_url, stream=True, timeout=10)
        with open(temp_path, 'wb') as f:
            for chunk in res.iter_content(1024):
                f.write(chunk)
        with Image.open(temp_path) as img:
            vector_list = extract_vector_from_pil_image(img.copy())
        os.remove(temp_path)
        return {"success": True, "vector": vector_list}
    except Exception as e:
        if os.path.exists(temp_path): os.remove(temp_path)
        return {"success": False, "message": str(e)}

# API Trích xuất qua File Upload
@app.post("/api/ai/extract-vector-file")
@app.post("/extract-vector-file")
def extract_vector_from_file(file: UploadFile = File(...)):
    unique_id = uuid.uuid4().hex
    temp_path = f"temp_{unique_id}_{file.filename}"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        with Image.open(temp_path) as img:
            vector_list = extract_vector_from_pil_image(img.copy())
        os.remove(temp_path)
        return {"success": True, "vector": vector_list}
    except Exception as e:
        if os.path.exists(temp_path): os.remove(temp_path)
        return {"success": False, "message": str(e)}

# Gắn FastAPI vào Gradio để chạy
demo = gr.Blocks()

if __name__ == "__main__":
    import uvicorn
    gr.mount_gradio_app(app, demo, path="/gradio")
    uvicorn.run(app, host="0.0.0.0", port=7860)