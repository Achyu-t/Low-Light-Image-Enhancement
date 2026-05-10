import os
import tempfile
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np


from enhance import ImageEnhancer

MODEL_UNET = "models/Unet models/best_model.keras"
MODEL_SR = "models/Superresolution models/best_psnr.keras"
STATIC_DIR = "user interface"


enhancer = ImageEnhancer(MODEL_UNET, MODEL_SR)

# FastAPI App
app = FastAPI(title="Low Light Enhancement API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    
    @app.get("/")
    async def serve_index():
        index_path = os.path.join(STATIC_DIR, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        raise HTTPException(status_code=404, detail="index.html not found")
else:
    print(f"Warning: Static directory {STATIC_DIR} not found")


@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):
    """Accepts an image file, enhances it, returns the result as PNG."""
    if not file:
        raise HTTPException(status_code=400, detail="No file provided")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        
        result = enhancer.enhance(tmp_path)

        final_bgr = result["final"] 

        success, encoded = cv2.imencode(".png", final_bgr)
        if not success:
            raise RuntimeError("Could not encode image to PNG")

        return Response(content=encoded.tobytes(), media_type="image/png")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhancement failed: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)