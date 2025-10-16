# vehicle_detector.py
# Real-time vehicle detection using ultralytics YOLOv8
from ultralytics import YOLO
import cv2
import time
import numpy as np

# YOLO class IDs of interest (COCO): car=2, motorbike=3, bus=5, truck=7
VEHICLE_CLASS_IDS = {2, 3, 5, 7}

class VehicleDetector:
    def __init__(self, model_path="yolov8n.pt", source=0, conf=0.35, show=True):
        """
        model_path: path to YOLO model or model name
        source: 0 for webcam or video file path string
        conf: confidence threshold
        show: whether to show annotated frames in OpenCV window
        """
        self.model = YOLO(model_path)
        self.source = source
        self.conf = conf
        self.show = show

    def run_detection(self):
        """
        Generator that yields (frame, results_dict)
        results_dict contains:
            - boxes: list of boxes (x1,y1,x2,y2)
            - classes: list of class ids
            - confidences: list of confidences
        """
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")

        fps_time = time.time()
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # YOLOv8 inference (returns Results object)
            results = self.model(frame, imgsz=640, conf=self.conf)
            # process results[0]
            r = results[0]

            boxes = []
            classes = []
            confidences = []

            if r.boxes is not None:
                for box in r.boxes:
                    cls = int(box.cls.cpu().numpy()[0])
                    conf = float(box.conf.cpu().numpy()[0])
                    # coords are (x1,y1,x2,y2)
                    xyxy = box.xyxy.cpu().numpy()[0].astype(int).tolist()
                    if cls in VEHICLE_CLASS_IDS:
                        boxes.append(xyxy)
                        classes.append(cls)
                        confidences.append(conf)

            # Annotate frame
            annotated = frame.copy()
            for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confidences):
                label = f"{self.model.model.names[cls]} {conf:.2f}"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(annotated, label, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            # FPS display
            fps = 1.0 / (time.time() - fps_time + 1e-8)
            fps_time = time.time()
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

            results_dict = {
                "boxes": boxes,
                "classes": classes,
                "confidences": confidences,
                "frame": frame,
                "annotated": annotated
            }

            if self.show:
                cv2.imshow("Traffic Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

            yield frame, results_dict

        cap.release()
        if self.show:
            cv2.destroyAllWindows()
