import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import aiohttp
import numpy as np
from scipy.spatial.distance import cosine

app = FastAPI()

class VideoJob(BaseModel):
    videos_source: List[str]
    videos_target: List[str]

# Dummy function to simulate HuggingFace video model inference.
# In a real scenario, replace this with your actual model inference code.
async def get_video_embedding(video_bytes: bytes) -> np.ndarray:
    # Simulate processing delay (e.g., model inference time)
    await asyncio.sleep(1)
    # Return a random embedding vector of dimension 512
    return np.random.rand(512)

# Asynchronous function to fetch video content from a URL.
# For Instagram, you might need to handle authentication, rate limits, and API changes.
async def fetch_video(url: str) -> bytes:
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            if response.status != 200:
                raise HTTPException(status_code=404, detail=f"Video not found: {url}")
            return await response.read()

# Compare two video embeddings using cosine similarity.
def compare_embeddings(embed1: np.ndarray, embed2: np.ndarray) -> float:
    return 1 - cosine(embed1, embed2)

@app.post("/compare_videos")
async def compare_videos(job: VideoJob):
    source_embeddings = []
    target_embeddings = []
    errors = []

    # Process source videos.
    for url in job.videos_source:
        try:
            video_bytes = await fetch_video(url)
            embedding = await get_video_embedding(video_bytes)
            source_embeddings.append(embedding)
        except HTTPException as e:
            errors.append({"url": url, "error": e.detail})

    # Process target videos.
    for url in job.videos_target:
        try:
            video_bytes = await fetch_video(url)
            embedding = await get_video_embedding(video_bytes)
            target_embeddings.append(embedding)
        except HTTPException as e:
            errors.append({"url": url, "error": e.detail})

    comparisons = []
    # Compare each source video with each target video.
    for i, src_emb in enumerate(source_embeddings):
        for j, tgt_emb in enumerate(target_embeddings):
            sim = compare_embeddings(src_emb, tgt_emb)
            comparisons.append({
                "source_index": i,
                "target_index": j,
                "similarity": sim
            })

    return {"comparisons": comparisons, "errors": errors}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
