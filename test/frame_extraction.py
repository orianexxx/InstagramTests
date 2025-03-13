import cv2

video_path = "tmp/monitored/DAGK8Y_yOTD.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Cannot open video {video_path}")
else:
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"FPS: {fps}")
    
    success, frame = cap.read()
    if success:
        cv2.imwrite("test_keyframe.jpg", frame)
        print("Keyframe extracted successfully!")
    else:
        print("Failed to extract keyframe.")

cap.release()
