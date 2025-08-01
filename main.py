from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image
from io import BytesIO
import os
from utils import remove_background

app = FastAPI(
    title="Image Background Removal API",
    description="API for removing backgrounds from images",
    version="1.0.0"
)


@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/")
async def root():
    return {"message": "Image Background Removal API is running"}

@app.post("/remove-background")
async def rmbg_api(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    model_path = "model/model_q4.onnx"
    if not os.path.exists(model_path):
        raise HTTPException(status_code=500, detail="Model file not found")
    
    try:
        
        image = Image.open(file.file)
        result = remove_background(image)
        
        buffer = BytesIO()
        result.save(buffer, format="PNG")
        buffer.seek(0)
        
        return StreamingResponse(
            buffer, 
            media_type="image/png",
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)