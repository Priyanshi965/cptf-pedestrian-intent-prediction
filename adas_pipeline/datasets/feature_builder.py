"""
feature_builder.py — Dataset-agnostic core for intent feature timelines.

Shared by the JAAD and PIE offline builders so the featurisation + caching logic
lives in exactly one place (windowing itself already lives in intent_features).
A caller supplies the three things that actually differ between datasets:

  * tracks       — List[PedTrack] from jaad_loader or pie_loader
  * frame_reader — callable(video_id, frame_idxs) -> {idx: BGR ndarray}
                   (JAAD seeks the mp4; PIE reads pre-extracted PNGs)
  * cache_dir / dims / stride

Everything downstream — kinematics, pose crop, body-language features, the aux
channels, and the per-frame cross label — is identical across datasets and is
defined here so the two builders can never drift apart. Output layout matches the
canonical 20-dim vector in intent_features (KIN | POSE | AUX); OBD ego-motion
fusion is a separate, later change and is deliberately NOT wired in here.
"""

import hashlib
import json
import logging
import os
import pickle
from typing import Callable, Dict, List, Optional

import numpy as np

import config
from modules import body_language as bl
from modules import intent_features as ifeat

logger = logging.getLogger("feature_builder")

FrameReader = Callable[[str, List[int]], Dict[int, "np.ndarray"]]


def sanitize_video_id(video_id: str) -> str:
    """PIE video ids contain a set separator ('set01/video_0001'); make them
    safe to embed in a cache filename."""
    return video_id.replace("/", "_").replace("\\", "_")


def build_track(track, pose_est, with_pose: bool, fw: int, fh: int,
                stride: int, frame_reader: FrameReader) -> Optional[Dict]:
    """Featurise one pedestrian track into a timeline dict, or None if unusable."""
    if stride < 1:
        raise ValueError("stride must be positive")
    pts = [p for p in track.frames if p.frame % stride == 0]
    if len(pts) < config.INTENT_OBS_LEN + config.INTENT_TTE:
        return None
    mirror = False

    bbox_seq = [p.bbox for p in pts]
    kin = ifeat.compute_kinematics(bbox_seq, fw, fh, [p.frame for p in pts], stride)     # (T, 8)

    frame_ids = [p.frame for p in pts]
    if with_pose and hasattr(frame_reader, "iter_frames"):
        image_iter = iter(frame_reader.iter_frames(track.video_id, frame_ids))
    elif with_pose:
        images = frame_reader(track.video_id, frame_ids)
        image_iter = iter((i, images.get(i)) for i in frame_ids)
    else:
        image_iter = iter(())

    T = len(pts)
    full = np.zeros((T, ifeat.FULL_DIM), dtype=np.float32)
    cross = np.full(T, -1, dtype=np.int64)

    coverage = {"requested": 0, "returned": 0, "valid_keypoints": 0, "total_keypoints": 0, "missing_frames": 0}
    for i, p in enumerate(pts):
        full[i, ifeat.KIN_SLICE] = kin[i]
        if with_pose:
            coverage["requested"] += 1
            fid, image = next(image_iter, (None, None))
            if fid != p.frame or image is None:
                raise FileNotFoundError(f"Missing source frame {track.video_id}:{p.frame}")
            res = pose_est.estimate_crop(image, p.bbox)
            if res is not None:
                coverage["returned"] += 1
                scores = np.asarray(res["kpt_conf"])
                coverage["valid_keypoints"] += int(np.sum(scores > config.POSE_KPT_CONF_THR))
                coverage["total_keypoints"] += int(scores.size)
                feats = bl.compute_pose_features(
                    res["keypoints"], res["kpt_conf"], p.bbox,
                    mirror=mirror, conf_thr=config.POSE_KPT_CONF_THR,
                )
                full[i, ifeat.POSE_SLICE] = bl.features_to_vector(feats)
        full[i, ifeat.AUX_SLICE] = [p.look, p.action]
        if p.cross is not None:
            cross[i] = p.cross

    return {
        "ped_id": track.ped_id,
        "video_id": track.video_id,
        "feats": full,
        "cross": cross,
        "mirror": mirror,
        "frame_ids": np.array([p.frame for p in pts], dtype=np.int64),
        "timeline_stride": stride,
        "pose_coverage": coverage,
    }


def build_from_tracks(
    tracks: List,
    frame_reader: FrameReader,
    cache_dir: str,
    pose_est,
    with_pose: bool,
    fw: int,
    fh: int,
    stride: int,
    force: bool = False,
) -> List[Dict]:
    """
    Featurise a list of PedTracks, caching per video id.

    Tracks are grouped by their video_id so caches stay per-video (incremental
    re-runs), exactly like the original JAAD builder. Returns all featurised
    track dicts across the given tracks.
    """
    os.makedirs(cache_dir, exist_ok=True)
    backend = getattr(pose_est, "backend", "unknown") if with_pose else "none"
    tag = f"causal_v3_{backend}_{fw}x{fh}_s{stride}"

    by_vid: Dict[str, List] = {}
    for t in tracks:
        by_vid.setdefault(t.video_id, []).append(t)

    all_built: List[Dict] = []
    for n, (vid, vts) in enumerate(sorted(by_vid.items()), 1):
        signature = hashlib.sha256()
        signature.update(json.dumps([tag, ifeat.FULL_FEATURE_NAMES,
                                     config.POSE_KPT_CONF_THR, config.POSE_CROP_PAD,
                                     config.POSE_MODEL_PATH if backend == "yolo" else config.POSE_RTMPOSE_ONNX],
                                    sort_keys=True).encode())
        for track in sorted(vts, key=lambda t: t.ped_id):
            signature.update(json.dumps([track.ped_id, [(p.frame, p.bbox, p.cross, p.look, p.action)
                                                        for p in track.frames]], default=float).encode())
        cache = os.path.join(cache_dir, f"{sanitize_video_id(vid)}_{tag}_{signature.hexdigest()[:16]}.pkl")
        if os.path.exists(cache) and not force:
            with open(cache, "rb") as f:
                all_built.extend(pickle.load(f))
            continue
        built = []
        for t in vts:
            d = build_track(t, pose_est, with_pose, fw, fh, stride, frame_reader)
            if d is not None:
                built.append(d)
        with open(cache, "wb") as f:
            pickle.dump(built, f)
        logger.info("  %s: %d tracks featurised → %s", vid, len(built), os.path.basename(cache))
        all_built.extend(built)

    logger.info("Dataset: %d tracks from %d videos (pose=%s)",
                len(all_built), len(by_vid), "on" if with_pose else "off")
    return all_built
