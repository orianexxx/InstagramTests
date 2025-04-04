import cv2
import torch
import numpy as np
from sscd.models.model import Model  # Import the Model class

def sample_frames(video_path, sample_rate=1):
    """
    Sample one frame per 'sample_rate' second(s) from a video.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25  # default fallback value if FPS is unknown
    frame_interval = int(fps * sample_rate)
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            # Resize frame to model expected input size (e.g., 224x224)
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
        count += 1
    cap.release()
    return frames

def preprocess_frames(frames):
    """
    Convert a list of frames (NumPy arrays) into a PyTorch tensor,
    including normalization.
    """
    frames = np.stack(frames)  # shape: (N, H, W, C)
    # Convert to tensor and rearrange dimensions to (N, C, H, W)
    frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    # Normalize to [0,1]
    frames_tensor = frames_tensor / 255.0
    # Normalize using ImageNet mean and std
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    frames_tensor = (frames_tensor - mean) / std
    return frames_tensor

def extract_video_embedding(video_path, model):
    """
    Extract a video-level embedding by averaging frame embeddings.
    """
    frames = sample_frames(video_path, sample_rate=1)  # one frame per second
    if not frames:
        return None
    frames_tensor = preprocess_frames(frames)
    with torch.no_grad():
        # Assuming the model processes batches of frames and returns embeddings of shape (N, D)
        frame_embeddings = model(frames_tensor)
    # Aggregate frame embeddings (e.g., average pooling)
    video_embedding = frame_embeddings.mean(dim=0)
    return video_embedding

def compute_cosine_similarity(embedding1, embedding2):
    """
    Compute cosine similarity between two embeddings.
    """
    return torch.nn.functional.cosine_similarity(embedding1.unsqueeze(0), embedding2.unsqueeze(0)).item()

def main():
    # Instantiate the model using the Model class.
    # "CV_RESNET50", 512, 3.0 are parameters expected by the model constructor.
    model = Model("CV_RESNET50", 512, 3.0)
    
    # Load the pre-trained weights.
    # Replace the path below with the actual path to your model weight file, e.g., "sscd_disc_mixup.classy.pt"
    weights_path = 'sscd_disc_mixup.classy.pt'
    weights = torch.load(weights_path, map_location=torch.device('cpu'))
    model.load_state_dict(weights)
    model.eval()

    monitored_video_path = 'monitored/CvsLW_rKS_s.mp4'
    watched_videos = [
        'watched/C_We99hNrMZ.mp4',
        'watched/Cvu1GBpKt4N.mp4',
    ]

    monitored_embedding = extract_video_embedding(monitored_video_path, model)
    if monitored_embedding is None:
        print("Failed to extract frames from the monitored video.")
        return

    # Compare the monitored video against each watched video
    for video_path in watched_videos:
        watched_embedding = extract_video_embedding(video_path, model)
        if watched_embedding is None:
            print(f"Failed to extract frames from {video_path}")
            continue
        similarity = compute_cosine_similarity(monitored_embedding, watched_embedding)
        print(f"Similarity between monitored video and {video_path}: {similarity:.4f}")

if __name__ == "__main__":
    main()
