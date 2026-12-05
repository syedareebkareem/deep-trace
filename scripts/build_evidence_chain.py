"""
scripts/build_evidence_chain.py — walk one video through the whole pipeline
and keep every intermediate, so a supervisor can be shown the actual journey.

For each test-kit video it produces:

    evidence/chains/<stem>/<version>/
      00-original-video/    the source file, copied + checksummed
      01-sampled-frames/    P1.1  frame extraction
      02-face-crops/        P1.2  YuNet detection + 1.3x crop
      03-model-scores.json  P1.3  per-frame P(fake)
      04-video-verdict.json P1.4  aggregate + three-tier verdict
      provenance.json       every stage, timestamped, with the git commit

NOTHING IS EVER DELETED OR OVERWRITTEN:
  - if the target version folder exists, the script refuses
  - re-running creates a NEW version folder (v2, v3, ...) so the earlier
    state stays side by side — that is how you map previous and future states

If a trained checkpoint exists under models/ it is used and recorded.
Otherwise an explicitly UNTRAINED predictor is used and the resulting files
say so loudly — random scores are plumbing output, not detections.

Run:  .venv\\Scripts\\python.exe scripts\\build_evidence_chain.py
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.archive import (  # noqa: E402
    describe,
    git_commit,
    now_utc,
    record_stage,
    tool_versions,
)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from backend.pipeline.aggregate import analyze_scores  # noqa: E402
from backend.pipeline.faces import FaceCropper  # noqa: E402
from backend.pipeline.infer import (  # noqa: E402
    FramePredictor,
    default_checkpoint,
    load_predictor,
)

TESTKIT = ROOT / "data" / "testkit"
EVIDENCE = ROOT / "evidence" / "chains"
MODELS = ROOT / "models"

STAGES = [
    ("00-original-video", "P1.0", "source video preserved untouched"),
    ("01-sampled-frames", "P1.1", "every Nth frame written as JPEG"),
    ("02-face-crops",     "P1.2", "YuNet detects face, 1.3x margin, 299x299"),
    ("03-model-scores",   "P1.3", "one P(fake) per face crop"),
    ("04-video-verdict",  "P1.4", "aggregate frame scores -> three-tier verdict"),
]


def find_checkpoint() -> Path | None:
    """The checkpoint the chain builder should score with.

    Uses the SAME precedence as the API (infer.default_checkpoint()):
    $DEEPTRACE_CHECKPOINT, then models/deeptrace_xception_v1.pt, else None.

    The earlier naive version globbed models/*.pt sorted and returned the
    first hit - which is deeptrace_xception_smoke.pt, the B5 PLUMBING
    checkpoint from a 5-minute smoke run. A chain built on that would have
    been labelled "trained" while scoring with a near-useless model.
    Never sort-and-grab: ask the one resolver the serving path uses.
    """
    return default_checkpoint()


def next_version_dir(chain_dir: Path, label: str) -> Path:
    """v1, v2, ... — each run keeps its own folder; old ones are kept."""
    n = 1
    while True:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        cand = chain_dir / f"v{n}-{stamp}-{label}"
        if not cand.exists():
            return cand
        n += 1


def stage_dir(version_dir: Path, name: str) -> Path:
    d = version_dir / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def process_video(
    video: Path,
    predictor: FramePredictor,
    model_label: str,
    sample_every: int = 15,
    progress: bool = True,
) -> Path:
    cropper = FaceCropper()

    chain_dir = EVIDENCE / video.stem
    chain_dir.mkdir(parents=True, exist_ok=True)
    label = "trained" if predictor.is_trained else "untrained"
    version_dir = next_version_dir(chain_dir, label)
    version_dir.mkdir(parents=True)

    def say(msg: str) -> None:
        if progress:
            print(f"    {msg}", flush=True)

    # ---------------- 00 original ---------------------------------------- #
    say("00 original video")
    d0 = stage_dir(version_dir, "00-original-video")
    copied = d0 / video.name
    shutil.copy2(video, copied)          # copy2 preserves the original mtime
    record_stage(
        d0, phase="P1.0", task="1.1.4", title="source video preserved",
        inputs=[video], outputs=[copied],
        params={"copied_from": str(video.relative_to(ROOT))},
        note="Byte-for-byte copy of the test-kit video. This is the input "
             "every later stage was derived from.",
        root=ROOT,
    )

    # ---------------- 01 frames ------------------------------------------ #
    say("01 sampling frames")
    from extract_frames import extract_frames
    d1 = stage_dir(version_dir, "01-sampled-frames")
    frames = extract_frames(video, d1, sample_every=sample_every)
    record_stage(
        d1, phase="P1.1", task="1.1.2", title="frame sampling",
        inputs=[copied], outputs=frames,
        params={"sample_every": sample_every, "image_format": "jpg",
                "jpeg_quality": 95, "n_frames": len(frames)},
        note=f"Kept every {sample_every}th frame -> {len(frames)} images. "
             f"Video identity lives in the PARENT folder name, not the "
             f"frame filename.",
        root=ROOT,
    )

    # ---------------- 02 crops ------------------------------------------- #
    say("02 detecting + cropping faces")
    d2 = stage_dir(version_dir, "02-face-crops")
    crops: list[Path] = []
    scored_indices: list[int] = []
    no_face: list[int] = []
    detection_scores: list[float] = []

    for i, fp in enumerate(frames):
        img = cv2.imread(str(fp))
        if img is None:
            no_face.append(i)
            continue
        res = cropper.process(img, frame_index=i)
        if res.status != "ok" or res.crop is None:
            no_face.append(i)
            continue
        out = d2 / f"crop_{i:04d}.jpg"
        cv2.imwrite(str(out), res.crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        crops.append(out)
        scored_indices.append(i)
        if res.chosen is not None:
            detection_scores.append(res.chosen.score)

    record_stage(
        d2, phase="P1.2", task="1.2.1", title="face detection + cropping",
        inputs=frames, outputs=crops,
        params={
            "detector": "YuNet (face_detection_yunet_2023mar.onnx)",
            "margin": cropper.margin,
            "output_size": cropper.input_size,
            "score_threshold": cropper.score_threshold,
            "frames_with_face": len(crops),
            "frames_without_face": len(no_face),
            "mean_detector_confidence": (
                round(float(np.mean(detection_scores)), 4)
                if detection_scores else None
            ),
        },
        note=f"{len(crops)}/{len(frames)} sampled frames yielded a face crop. "
             f"Frames with no face are COUNTED, never silently dropped "
             f"(P1.2 contract: with_face + without_face == total).",
        root=ROOT,
    )

    if not crops:
        raise RuntimeError(f"{video.name}: no face detected in any frame")

    # ---------------- 03 scores ------------------------------------------ #
    say(f"03 scoring {len(crops)} face crops ({model_label})")
    d3 = stage_dir(version_dir, "03-model-scores")
    scores = predictor.predict_batch([cv2.imread(str(c)) for c in crops])
    scores_payload = {
        "video": video.name,
        "model": model_label,
        "model_is_trained": predictor.is_trained,
        "warning": predictor.warning,
        "label_convention": "probs[1] == P(fake)",
        "n_frames_scored": len(scores),
        "frames_without_face": no_face,
        "per_frame": [
            {"frame_file": crops[i].name,
             "source_frame_index": scored_indices[i],
             "p_fake": round(float(scores[i]), 6)}
            for i in range(len(scores))
        ],
    }
    sp = d3 / "scores.json"
    sp.write_text(json.dumps(scores_payload, indent=2), encoding="utf-8")
    record_stage(
        d3, phase="P1.3", task="1.3.1", title="per-frame P(fake)",
        inputs=crops, outputs=[sp],
        params={"model": model_label, "is_trained": predictor.is_trained,
                "n": len(scores)},
        note=predictor.warning or
             "Scores produced by a DeepTrace-trained checkpoint.",
        root=ROOT,
        extra={"min": round(min(scores), 4), "max": round(max(scores), 4),
               "mean": round(float(np.mean(scores)), 4)},
    )

    # ---------------- 04 verdict ----------------------------------------- #
    say("04 aggregating to a video verdict")
    d4 = stage_dir(version_dir, "04-video-verdict")
    result = analyze_scores(
        scores, method="mean",
        no_face_count=len(no_face),
        warning=predictor.warning,
        video_path=str(video.relative_to(ROOT)),
    )
    vp = d4 / "verdict.json"
    vp.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    record_stage(
        d4, phase="P1.4", task="1.4.1", title="video-level verdict",
        inputs=[sp], outputs=[vp],
        params={"method": result.method, "thresholds": result.thresholds},
        note=f"verdict = {result.verdict!r} at score "
             f"{result.video_score:.4f}. Thresholds "
             f"{'PROVISIONAL (task 1.4.4 not run)' if result.thresholds.get('provisional') else 'calibrated'}.",
        root=ROOT,
    )

    # ---------------- chain-level provenance ----------------------------- #
    chain_record = {
        "video": video.name,
        "stem": video.stem,
        "version_dir": version_dir.name,
        "recorded_at_utc": now_utc(),
        "model_label": model_label,
        "model_is_trained": predictor.is_trained,
        "warning": predictor.warning,
        "git": git_commit(),
        "tools": tool_versions(),
        "stages": [
            {"stage": name, "phase": ph, "note": note,
             "recorded_at_utc": json.loads(
                 (version_dir / name / "provenance.json").read_text(
                     encoding="utf-8"))["recorded_at_utc"]}
            for name, ph, note in STAGES
        ],
        "result": result.to_dict(),
    }
    (version_dir / "provenance.json").write_text(
        json.dumps(chain_record, indent=2, sort_keys=True), encoding="utf-8")

    # LATEST pointer — how you map a chain to its current state
    (chain_dir / "LATEST.txt").write_text(
        f"{version_dir.name}\nrecorded {now_utc()}\n", encoding="utf-8")

    return version_dir


def main() -> int:
    print("DeepTrace evidence chain builder", flush=True)
    print(f"  repo root: {ROOT}", flush=True)

    videos = sorted(p for p in TESTKIT.glob("*.mp4"))
    if not videos:
        print(f"  no test-kit videos found in {TESTKIT}", file=sys.stderr)
        return 1

    ckpt = find_checkpoint()
    if ckpt:
        predictor = FramePredictor.from_checkpoint(ckpt)
        model_label = f"trained:{ckpt.name}"
    else:
        predictor = FramePredictor.random()
        model_label = "UNTRAINED (no checkpoint yet — P2.1 pending)"
        print("  no trained checkpoint found -> using an UNTRAINED model;\n"
              "  scores are plumbing output and are labelled as such.",
              flush=True)

    print(f"  model: {model_label}", flush=True)
    print(f"  videos: {len(videos)}", flush=True)

    made = []
    for v in videos:
        print(f"\n  {v.name}", flush=True)
        made.append(process_video(v, predictor, model_label))

    print(f"\nDone. {len(made)} chains written under {EVIDENCE}")
    for d in made:
        print(f"  {d.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
