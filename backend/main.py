import os
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware

load_dotenv() 

from app.api.endpoints import router as api_router
from app.services.precedent_service import precedent_service
from app.services.outcome_service import outcome_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    precedent_service._load()
    outcome_service.load_model()
    yield

app = FastAPI(
    title="NyayaPredict Backend API",
    description="Judicial Decision Support System for Indian Court Jurisprudence",
    version="1.0.0",
    lifespan=lifespan
)

extra_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        *extra_origins,
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    uvicorn.run(app, host=host, port=port)
