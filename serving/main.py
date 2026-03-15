from fastapi import FastAPI, HTTPException, APIRouter
from contextlib import asynccontextmanager
import sys
import os

# Ensure the 'src' directory is in the path so we can import inference
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.inference import GameRecommender

# Global recommender instance
recommender = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global recommender
    # Initialize the recommender once when the app starts
    try:
        recommender = GameRecommender()
        yield
    finally:
        # Shutdown Spark gracefully
        if recommender:
            recommender.stop()

app = FastAPI(title="Steam Recommendation API", lifespan=lifespan)
router = APIRouter()

@router.get("/recommend/{user_id}")
async def recommend(user_id: int):
    if not recommender:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = recommender.get_recommendations(user_id)
        if not results:
            return {"user_id": user_id, "recommendations": [], "message": "No recommendations found for this user."}
        return {"user_id": user_id, "recommendations": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

app.include_router(router, prefix="/api/v1")

@app.get("/")
async def health():
    return {"status": "healthy", "service": "Game Recommendation System"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
