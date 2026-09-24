"""Tracker adapters behind `bfcv.interfaces.Tracker`.

The thesis tracker (ByteTrack) runs inside ``YOLO.track`` and is ported in
``bfcv.detection.UltralyticsTracker``, so Ultralytics stays in one module. Trackers
that run on their own detections (e.g. the A2 ball Kalman tracker) go here.
"""
