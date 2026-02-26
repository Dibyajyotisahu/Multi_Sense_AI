from app.utils.logger import get_logger

log = get_logger("yolo")

class DetectorYOLO:
    """
    Optional YOLO object detection.
    Uses ultralytics if ENABLE_YOLO=1.
    """

    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def _lazy_load(self):
        if self.model is None and self.settings.enable_yolo:
            try:
                from ultralytics import YOLO
                self.model = YOLO("yolov8n.pt")  # Lightweight version
                log.info("YOLO loaded successfully.")
            except Exception as e:
                log.warning(f"YOLO failed to load: {e}")
                self.model = None

    def detect(self, image):
        self._lazy_load()

        if not image or not self.model:
            return []

        results = self.model.predict(image, verbose=False)[0]
        detections = []

        if results.boxes:
            for box in results.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                bbox = [float(x) for x in box.xyxy[0].tolist()]
                label = self.model.names.get(cls_id, str(cls_id))
                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": bbox
                })

        return detections