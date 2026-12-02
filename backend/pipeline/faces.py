"""
backend/pipeline/faces.py — Phase P1.2, Tasks 1.2.2 & 1.2.3

WHAT: Find the face in a frame, cut it out with a 1.3x margin, resize to 299x299.
WHY:  Rössler et al. (ICCV 2019) measured Xception at 99.26% on face crops vs
      82.01% on full frames — a ~17 point gap. Cropping removes background the
      model could latch onto spuriously and forces it to look at the face.

DETECTION vs RECOGNITION (Gate P1.2 question):
    detection    = "WHERE is a face?"     → a box (x, y, w, h)   ← what we do
    recognition  = "WHO is this face?"    → an identity name      ← what we do NOT do
    We never identify people. We only locate faces to crop them.

THE 1.3x MARGIN (Gate P1.2 question):
    The detector's box hugs the face tightly — often cutting off the chin, hairline
    or forehead. Those regions carry real signal about blending artefacts, so we
    grow the box by 30% (1.3x) to keep them. Grow too little and we lose evidence;
    grow too much and we drag background back in.

USAGE
    from backend.pipeline.faces import FaceCropper
    cropper = FaceCropper()                     # loads YuNet
    result  = cropper.process(frame, frame_index=0)
    result.status      # "ok" | "no_face"
    result.crop        # 299x299x3 uint8, or None
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Xception's expected input size (plan T5).
MODEL_INPUT_SIZE = 299

# Default detector model. Download it with:
#   curl -L -o models/face_detection_yunet_2023mar.onnx ^
#     https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "face_detection_yunet_2023mar.onnx"
)

# YuNet reports a confidence per face; below this we treat it as noise.
DEFAULT_SCORE_THRESHOLD = 0.6

# How much to grow the detected box on each side (plan: 1.3x total area scale).
DEFAULT_MARGIN = 1.3


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class FaceBox:
    """An axis-aligned face box. x,y = top-left; w,h = size (OpenCV convention)."""

    x: int
    y: int
    w: int
    h: int
    score: float = 0.0

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class FaceResult:
    """Outcome of processing ONE frame (Task 1.2.3 decision logic)."""

    frame_index: int
    status: str                       # "ok" | "no_face"
    num_faces: int = 0                # how many were detected (before we pick one)
    chosen: FaceBox | None = None     # the box we actually cropped
    crop: np.ndarray | None = None    # 299x299x3 uint8, None when no_face
    reason: str = ""                  # human-readable explanation

    @property
    def has_face(self) -> bool:
        return self.status == "ok" and self.crop is not None


@dataclass
class DetectionStats:
    """Counters so no-face frames are COUNTED, never silently dropped (T2)."""

    total_frames: int = 0
    frames_with_face: int = 0
    frames_without_face: int = 0
    total_faces_seen: int = 0
    multi_face_frames: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def detection_rate(self) -> float:
        """Fraction of frames where at least one face was found."""
        if self.total_frames == 0:
            return 0.0
        return self.frames_with_face / self.total_frames

    def summary(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "frames_with_face": self.frames_with_face,
            "frames_without_face": self.frames_without_face,
            "detection_rate": round(self.detection_rate, 4),
            "total_faces_seen": self.total_faces_seen,
            "multi_face_frames": self.multi_face_frames,
            "failures": list(self.failures),
        }


# --------------------------------------------------------------------------- #
# Pure geometry — kept separate so T3 can test it with plain arithmetic
# --------------------------------------------------------------------------- #
def expand_box(
    box: FaceBox,
    margin: float = DEFAULT_MARGIN,
    frame_w: int | None = None,
    frame_h: int | None = None,
) -> FaceBox:
    """Grow a box by `margin` (1.3 = +30%) about its centre, then clip to frame.

    Pixel arithmetic (plan test T3), for a box at (100, 100, 50, 50) with
    margin 1.3 inside a 1000x1000 frame:
        new_w = round(50 * 1.3) = 65
        dx    = (65 - 50) // 2 = 7            (growth split around the centre)
        new_x = 100 - 7 = 93
    We grow by exactly 15 px in width — 30% of 50 — anchored so the face centre
    stays put.
    """
    if margin <= 0:
        raise ValueError(f"margin must be > 0, got {margin}")

    new_w = int(round(box.w * margin))
    new_h = int(round(box.h * margin))

    # centre-preserving offset: the extra pixels are split evenly around the box
    dx = (new_w - box.w) // 2
    dy = (new_h - box.h) // 2

    new_x = box.x - dx
    new_y = box.y - dy

    # clip to the frame so we never read outside the image
    if frame_w is not None:
        new_x = max(0, min(new_x, frame_w - 1))
        new_w = min(new_w, frame_w - new_x)
    if frame_h is not None:
        new_y = max(0, min(new_y, frame_h - 1))
        new_h = min(new_h, frame_h - new_y)

    if new_w <= 0 or new_h <= 0:
        raise ValueError(f"expanded box has non-positive size: {new_w}x{new_h}")

    return FaceBox(x=new_x, y=new_y, w=new_w, h=new_h, score=box.score)


def resize_preserve_aspect(image: np.ndarray, size: int = MODEL_INPUT_SIZE) -> np.ndarray:
    """Resize to exactly (size, size) WITHOUT distorting the face (plan T5).

    Strategy: pad to a square with the image's mean colour, then resize.
    Aspect ratio is preserved because we never squeeze one axis harder than
    the other — the padding absorbs the difference.
    """
    if image is None or image.size == 0:
        raise ValueError("cannot resize an empty image")

    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"invalid image shape: {image.shape}")

    side = max(h, w)
    pad_y = (side - h) // 2
    pad_x = (side - w) // 2

    # mean colour of the image keeps the pad from introducing a hard black edge
    mean_colour = tuple(int(c) for c in image.reshape(-1, image.shape[2]).mean(axis=0))
    padded = cv2.copyMakeBorder(
        image, pad_y, side - h - pad_y, pad_x, side - w - pad_x,
        cv2.BORDER_CONSTANT, value=mean_colour,
    )

    # INTER_AREA is the right filter when shrinking (avoids aliasing)
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(padded, (size, size), interpolation=interpolation)


# --------------------------------------------------------------------------- #
# The cropper
# --------------------------------------------------------------------------- #
class FaceCropper:
    """Loads YuNet once and turns frames into 299x299 face crops."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        margin: float = DEFAULT_MARGIN,
        input_size: int = MODEL_INPUT_SIZE,
    ):
        self.model_path = Path(model_path)
        self.score_threshold = score_threshold
        self.margin = margin
        self.input_size = input_size

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {self.model_path}\n"
                f"Download it with:\n"
                f"  curl -L -o {self.model_path.as_posix()} "
                f"https://github.com/opencv/opencv_zoo/raw/main/"
                f"models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
            )

        # YuNet needs the frame size up front so it can place its anchors.
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),   # placeholder; updated per-frame in detect()
            self.score_threshold,
            0.3,          # NMS threshold — suppresses overlapping duplicates
            5000,         # top-K faces to keep before NMS
        )

    # ---------------------------- detection ------------------------------- #
    def detect(self, frame: np.ndarray) -> list[FaceBox]:
        """Return every face found in `frame`, best-confidence first."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        self._detector.setInputSize((w, h))

        ok, faces = self._detector.detect(frame)
        if not ok or faces is None:
            return []

        boxes: list[FaceBox] = []
        for row in faces:
            x, y, bw, bh = (int(v) for v in row[:4])
            score = float(row[-1])
            if bw <= 0 or bh <= 0:
                continue  # degenerate box — skip rather than crash downstream
            boxes.append(FaceBox(x=x, y=y, w=bw, h=bh, score=score))

        boxes.sort(key=lambda b: b.score, reverse=True)
        return boxes

    @staticmethod
    def pick_largest(boxes: list[FaceBox]) -> FaceBox | None:
        """Task 1.2.3: with several faces, crop the largest one.

        Rationale: in FF++ and in real uploads the subject speaking to camera is
        the largest face; background bystanders are smaller and less relevant.
        Largest = biggest pixel area, tie-broken by detection confidence.
        """
        if not boxes:
            return None
        return max(boxes, key=lambda b: (b.area, b.score))

    # ----------------------------- cropping ------------------------------ #
    def crop(
        self, frame: np.ndarray, box: FaceBox
    ) -> np.ndarray:
        """Expand by the margin, cut from the frame, resize to 299x299."""
        h, w = frame.shape[:2]
        grown = expand_box(box, margin=self.margin, frame_w=w, frame_h=h)

        x1, y1 = max(0, grown.x), max(0, grown.y)
        x2, y1_ = min(w, grown.right), min(h, grown.bottom)
        if x2 <= x1 or y1_ <= y1:
            raise ValueError(
                f"crop region out of bounds: box={grown.as_tuple()} frame={w}x{h}"
            )

        face = frame[y1:y1_, x1:x2]
        if face.size == 0:
            raise ValueError("crop produced an empty image")

        return resize_preserve_aspect(face, self.input_size)

    # --------------------------- whole frame ----------------------------- #
    def process(self, frame: np.ndarray, frame_index: int = 0) -> FaceResult:
        """Detect + crop one frame. Never raises for 'no face' — it records it."""
        if frame is None or frame.size == 0:
            return FaceResult(
                frame_index=frame_index, status="no_face",
                reason="empty frame",
            )

        try:
            boxes = self.detect(frame)
        except Exception as exc:  # cv2 can throw on exotic/corrupt frames
            return FaceResult(
                frame_index=frame_index, status="no_face",
                reason=f"detection failed: {exc}",
            )

        # ---- Task 1.2.3: no-face path is COUNTED, not dropped (T2) -------- #
        if not boxes:
            return FaceResult(
                frame_index=frame_index, status="no_face", num_faces=0,
                reason="no face detected above score threshold",
            )

        chosen = self.pick_largest(boxes)
        try:
            crop = self.crop(frame, chosen)
        except ValueError as exc:
            return FaceResult(
                frame_index=frame_index, status="no_face",
                num_faces=len(boxes), reason=str(exc),
            )

        return FaceResult(
            frame_index=frame_index,
            status="ok",
            num_faces=len(boxes),
            chosen=chosen,
            crop=crop,
            reason="",
        )


# --------------------------------------------------------------------------- #
# Batch helper used by the detection-rate report (Task 1.2.4)
# --------------------------------------------------------------------------- #
def process_folder(
    image_paths: list[Path],
    cropper: FaceCropper | None = None,
) -> tuple[DetectionStats, list[FaceResult]]:
    """Run the cropper over many images and accumulate counters (T2)."""
    cropper = cropper or FaceCropper()
    stats = DetectionStats()
    results: list[FaceResult] = []

    for i, p in enumerate(image_paths):
        img = cv2.imread(str(p))
        if img is None:
            stats.total_frames += 1
            # An unreadable frame is still a frame we processed and got NO face
            # from — it must be counted on the no-face side too, or the two
            # counters would not add up to total_frames (plan test T2).
            stats.frames_without_face += 1
            stats.failures.append(f"unreadable: {p.name}")
            results.append(FaceResult(
                frame_index=i, status="no_face", reason=f"unreadable: {p.name}",
            ))
            continue

        res = cropper.process(img, frame_index=i)
        results.append(res)

        stats.total_frames += 1
        stats.total_faces_seen += res.num_faces
        if res.has_face:
            stats.frames_with_face += 1
        else:
            stats.frames_without_face += 1
            if res.reason:
                stats.failures.append(f"{p.name}: {res.reason}")
        if res.num_faces > 1:
            stats.multi_face_frames += 1

    return stats, results
