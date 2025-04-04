# SSCD (Self-Supervised Copy Detection – Meta AI)

- Strengths:


Speed & Scalability: Generates compact embeddings (512 dimensions) per image and can process hundreds of frames per second using a GPU.


Robustness: Trained with strong augmentations to handle modifications like cropping, color changes, overlays, and more.


Ease of Use: Pre-trained and ready to integrate into existing pipelines.


- Weakness:


Granularity: Being a global descriptor, it might miss very small or localized copied segments within a frame.


Ideal For: Large-scale, fast indexing where overall robustness is key.

