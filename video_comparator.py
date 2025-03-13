import os
import cv2
import torch
import open_clip
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

# Paths
MONITORED_DIR = "tmp/monitored"
WATCHED_DIR = "tmp/watched"
RESULTS_CSV = "results.csv"

def extract_keyframes(video_path, interval=1):
    """Extract keyframes from a video every `interval` second(s)."""
    print(f"Extracting keyframes from: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}, skipping...")
        return []
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_interval = fps * interval
    frames = []
    count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            frames.append(cv2.resize(frame, (224, 224)))  # Resize for CLIP
        count += 1
    
    cap.release()
    print(f"Extracted {len(frames)} keyframes from {video_path}")
    return frames

def extract_clip_embeddings(frames, model, preprocess, device):
    """
    Convert keyframes to embeddings using CLIP.
    Returns an array of embeddings (one per keyframe) rather than an averaged vector.
    """
    if not frames:
        print("Warning: No keyframes extracted, skipping embedding generation.")
        return None
    embeddings = []
    for i, frame in enumerate(frames):
        try:
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img_tensor = preprocess(pil_image).unsqueeze(0).to(device)
            with torch.no_grad():
                embed = model.encode_image(img_tensor).cpu().numpy().flatten()
            embeddings.append(embed)
        except Exception as e:
            print(f"Error generating embedding for frame {i}: {e}")
    
    if not embeddings:
        print("Warning: No embeddings generated!")
        return None
    
    print(f"Generated {len(embeddings)} embeddings for the video")
    return np.stack(embeddings)  # Return all keyframe embeddings

def process_videos(video_folder, model, preprocess, device):
    """
    Extract embeddings from all videos in a folder.
    Returns a dictionary mapping video filenames to their keyframe embeddings.
    """
    video_embeddings = {}
    
    def process_video(video):
        video_path = os.path.join(video_folder, video)
        print(f"Processing video: {video}")
        frames = extract_keyframes(video_path)
        embeds = extract_clip_embeddings(frames, model, preprocess, device)
        if embeds is not None:
            video_embeddings[video] = embeds
    
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        executor.map(process_video, os.listdir(video_folder))
    
    print(f"Processed {len(video_embeddings)} videos from {video_folder}")
    return video_embeddings

def compute_video_similarity(embeds_a, embeds_b):
    """
    Compute similarity between two videos based on their keyframe embeddings.
    We normalize each keyframe embedding and compute the cosine similarity matrix.
    The maximum similarity among all keyframe pairs is used as the video similarity score.
    """
    # Normalize embeddings for video A and B
    norm_a = np.linalg.norm(embeds_a, axis=1, keepdims=True) + 1e-8
    norm_b = np.linalg.norm(embeds_b, axis=1, keepdims=True) + 1e-8
    embeds_a_norm = embeds_a / norm_a
    embeds_b_norm = embeds_b / norm_b
    # Compute cosine similarity matrix
    sim_matrix = np.dot(embeds_a_norm, embeds_b_norm.T)
    return np.max(sim_matrix)

def compare_videos(monitored_embeds, watched_embeds):
    """
    Compute pairwise video similarities using keyframe-level comparisons.
    Returns a list of tuples (monitored_video, watched_video, similarity %).
    """
    results = []
    for mon_video, mon_embeds in monitored_embeds.items():
        for watched_video, watched_embeds_arr in watched_embeds.items():
            sim = compute_video_similarity(mon_embeds, watched_embeds_arr)
            # Convert cosine similarity (range [-1,1]) to percentage [0,100]
            sim_percent = ((sim + 1) / 2) * 100
            results.append((mon_video, watched_video, sim_percent))
    # Sort by highest similarity
    results.sort(key=lambda x: x[2], reverse=True)
    return results

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model, preprocess, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model.to(device)
    model.eval()  # Ensure the model is in evaluation mode

    print("Processing monitored videos...")
    monitored_embeddings = process_videos(MONITORED_DIR, model, preprocess, device)
    print("Processing watched videos...")
    watched_embeddings = process_videos(WATCHED_DIR, model, preprocess, device)
    
    print("Comparing videos...")
    results = compare_videos(monitored_embeddings, watched_embeddings)
    
    df = pd.DataFrame(results, columns=["Monitored Video", "Matched Watched Video", "Similarity (%)"])
    df.to_csv(RESULTS_CSV, index=False)
    print(f"Results saved to {RESULTS_CSV}")

if __name__ == "__main__":
    main()
