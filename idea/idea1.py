import os
import cv2
import aiohttp
import asyncio
import torch
import faiss
import json
from pathlib import Path
from transformers import CLIPProcessor, CLIPModel

# ========== CONFIGURATION ========== #
TMP_FOLDER = "tmp/"
INSTAGRAM_VIDEO_URL = "https://www.instagram.com/p/{}/?__a=1"
BATCH_SIZE = 10  # Number of watched videos to process at a time
FAISS_INDEX_FILE = "faiss_index.idx"
RESULTS_FILE = "results.json"

# Ensure tmp directory exists
os.makedirs(TMP_FOLDER, exist_ok=True)

# Load Hugging Face CLIP Model
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").cuda()
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# ========== ASYNC VIDEO FETCHING ========== #
async def fetch_video(session, shortcode):
    """Download an Instagram video given a shortcode."""
    video_path = Path(f"{TMP_FOLDER}/{shortcode}.mp4")
    if video_path.exists():
        return video_path  # Skip if already downloaded

    url = f"https://www.instagram.com/reel/{shortcode}/"
    try:
        async with session.get(url) as response:
            if response.status == 200:
                with open(video_path, "wb") as f:
                    f.write(await response.read())
                return video_path
            else:
                print(f"Error fetching {shortcode}: {response.status}")
    except Exception as e:
        print(f"Failed to fetch {shortcode}: {e}")
    return None

async def download_videos(shortcodes):
    """Download videos asynchronously."""
    async with aiohttp.ClientSession() as session:
        return await asyncio.gather(*(fetch_video(session, sc) for sc in shortcodes))

# ========== FEATURE EXTRACTION ========== #
def extract_embedding(video_path):
    """Extract feature embedding from a video using CLIP."""
    try:
        # Dummy feature extraction: Load first frame (can improve with FFmpeg preprocessing)
        inputs = processor(images=[video_path], return_tensors="pt").to("cuda")
        with torch.no_grad():
            embedding = model.get_image_features(**inputs)
        return embedding.cpu().numpy().flatten()
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return None

# ========== FAISS INDEXING & SEARCH ========== #
def initialize_faiss(d):
    """Create a FAISS index for fast similarity search."""
    index = faiss.IndexFlatL2(d)
    return faiss.index_cpu_to_all_gpus(faiss.StandardGpuResources(), 0, index)

def store_faiss_index(index, filename):
    """Save FAISS index to file."""
    faiss.write_index(index, filename)

def load_faiss_index(filename, d):
    """Load FAISS index from file."""
    if os.path.exists(filename):
        return faiss.read_index(filename)
    return initialize_faiss(d)

def extract_embedding(video_path):
    """Extract feature embedding from a video using CLIP."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        success, frame = cap.read()  # Read the first frame
        cap.release()
        
        if not success:
            raise ValueError(f"Could not extract frames from {video_path}")
        
        inputs = processor(images=frame, return_tensors="pt").to("cuda")
        with torch.no_grad():
            embedding = model.get_image_features(**inputs)
        
        return embedding.cpu().numpy().flatten()
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return None

# ========== MAIN PIPELINE ========== #
async def main(monitored_shortcodes, watched_shortcodes):
    print("Starting video fetching...")
    monitored_videos = await download_videos(monitored_shortcodes)
    watched_videos = await download_videos(watched_shortcodes)
    
    print("Extracting embeddings for monitored content...")
    monitored_embeddings = [extract_embedding(v) for v in monitored_videos if v]
    
    d = 512  # CLIP embedding size
    index = load_faiss_index(FAISS_INDEX_FILE, d)
    
    print("Indexing monitored content...")
    for emb in monitored_embeddings:
        index.add(emb.reshape(1, -1))
    store_faiss_index(index, FAISS_INDEX_FILE)
    
    print("Processing watched content in batches...")
    results = []
    for i in range(0, len(watched_videos), BATCH_SIZE):
        batch = watched_videos[i:i+BATCH_SIZE]
        batch_embeddings = [extract_embedding(v) for v in batch if v]
        
        for emb, video in zip(batch_embeddings, batch):
            if emb is not None:
                D, I = index.search(emb.reshape(1, -1), k=5)  # Find top-5 matches
                results.append({
                    "video": str(video),
                    "matches": I.tolist(),
                    "distances": D.tolist()
                })
    
    print("Storing results...")
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print("Completed!")

# Example usage
monitored_content = ["C_x0t11MdRc", "CyQjuArMlpi", "CvsLW_rKS_s"]
watched_content = ["C9eyHGERXqs", "C9nFY4UPaOa", "C_oA419Ahaw", "C0HNtWzI1lU", "Cvu1GBpKt4N"]
asyncio.run(main(monitored_content, watched_content))
