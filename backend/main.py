
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.audio import router as audio_router
from app.api.vision import router as vision_router
from app.api.video import router as video_router
from app.api.realtime import router as realtime_router


app = FastAPI(
    title="Voxia AI",
    description="Multimodal AI for observable expression analysis",
    version="1.0.0"
)


# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Enregistrement des routes API
app.include_router(audio_router)
app.include_router(vision_router)
app.include_router(video_router)
app.include_router(realtime_router)


@app.get("/")
def home():
    return {
        "application": "Voxia AI",
        "message": "Welcome to Voxia!",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "backend": "online"
    }
