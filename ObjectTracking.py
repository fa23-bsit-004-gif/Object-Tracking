import cv2
import time
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Video writer setup (save output)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output.avi", fourcc, 20.0, (640, 480))

# FPS calculation
prev_time = 0

# Object counting dictionary
object_count = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    # YOLO tracking
    results = model.track(frame, persist=True)

    annotated_frame = results[0].plot()

    # ---------------- FPS CALCULATION ----------------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(annotated_frame, f"FPS: {int(fps)}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ---------------- OBJECT COUNTING ----------------
    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        object_count.clear()

        for cls in classes:
            name = model.names[cls]
            object_count[name] = object_count.get(name, 0) + 1

        y = 60
        for obj, count in object_count.items():
            cv2.putText(annotated_frame, f"{obj}: {count}",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 0, 0), 2)
            y += 25

    # Show output
    cv2.imshow("Advanced Object Detection & Tracking", annotated_frame)

    # Save video
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()