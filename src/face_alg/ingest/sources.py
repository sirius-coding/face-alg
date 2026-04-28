from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from face_alg.schemas import StreamType


@dataclass(slots=True)
class Frame:
    timestamp: float
    frame_idx: int
    payload: Any


class BaseSource:
    def __init__(self, source: str, stream_type: StreamType, width: int = 1280, height: int = 720, target_fps: int = 25) -> None:
        self.source = source
        self.stream_type = stream_type
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.frame_idx = 0

    def open(self) -> None:
        return

    def close(self) -> None:
        return

    def read(self) -> Frame:
        import cv2  # type: ignore
        import numpy as np

        self.frame_idx += 1
        payload = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cv2.putText(
            payload,
            f"SYNTHETIC {self.stream_type.value} src={self.source} frame={self.frame_idx}",
            (16, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return Frame(timestamp=time.time(), frame_idx=self.frame_idx, payload=payload)


class OpenCVSource(BaseSource):
    def __init__(self, source: str, stream_type: StreamType, width: int = 1280, height: int = 720, target_fps: int = 25) -> None:
        super().__init__(source=source, stream_type=stream_type, width=width, height=height, target_fps=target_fps)
        self._cv2 = None
        self._cap = None

    def open(self) -> None:
        try:
            import cv2  # type: ignore
        except Exception:
            self._cv2 = None
            self._cap = None
            return

        self._cv2 = cv2
        if self.stream_type == StreamType.usb:
            cam_idx = int(self.source)
            self._cap = cv2.VideoCapture(cam_idx)
        else:
            self._cap = cv2.VideoCapture(self.source)
        if self._cap is not None and self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
            self._cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
        else:
            # Fall back to synthetic source if device/url is unavailable.
            self._cap = None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def read(self) -> Frame:
        if self._cap is None:
            return super().read()

        ok, img = self._cap.read()
        if not ok:
            raise RuntimeError("frame read failed")

        self.frame_idx += 1
        return Frame(timestamp=time.time(), frame_idx=self.frame_idx, payload=img)


def probe_usb_cameras(max_devices: int = 10) -> list[dict[str, str | int]]:
    try:
        import cv2  # type: ignore
    except Exception:
        return []

    devices: list[dict[str, str | int]] = []
    for idx in range(max_devices):
        cap = cv2.VideoCapture(idx)
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            continue
        ok, _ = cap.read()
        cap.release()
        if not ok:
            continue
        devices.append(
            {
                "id": idx,
                "name": f"USB摄像头#{idx}",
                "source": str(idx),
            }
        )
    return devices
