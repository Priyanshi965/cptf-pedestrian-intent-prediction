"""Build new causal feature caches from source frames. Never reads legacy feature caches."""
import argparse, os, sys, logging, time
os.environ["OMP_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
import torch, cv2
torch.set_num_threads(2)
cv2.setNumThreads(1)
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"adas_pipeline"))
import config
from datasets import jaad_loader as jl, pie_loader as pl, feature_builder as fb
from datasets import build_jaad_features as ja, build_pie_features as pi
from modules.pose_estimator import PoseEstimator
p=argparse.ArgumentParser()
p.add_argument("--dataset",choices=["jaad","pie"],required=True)
p.add_argument("--backend",choices=["yolo","rtmpose","none"],required=True)
p.add_argument("--base", default=os.environ.get("CPTF_DATA_ROOT", str(ROOT / "data")))
a=p.parse_args()
logging.basicConfig(level=logging.INFO)
base=Path(a.base)
config.POSE_BACKEND=a.backend
config.POSE_MODEL_PATH=str(base/"Pedistrian_intent_detection"/"yolo11n-pose.pt")
rtm=Path(os.environ.get("CPTF_RTMPOSE_ONNX", str(Path.home()/".cache"/"rtmlib"/"hub"/"checkpoints"/"rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx")))
if a.backend=="rtmpose":
    if not rtm.is_file(): raise FileNotFoundError(rtm)
    config.POSE_RTMPOSE_ONNX=str(rtm)
if a.dataset=="jaad":
    root=base/"Pedistrian_intent_detection"/"JAAD"
    ids=jl.available_video_ids(str(root/"annotations"))[:150]
    if len(ids)!=150: raise RuntimeError(f"Expected 150 JAAD videos, got {len(ids)}")
    tracks=jl.load_tracks(str(root/"annotations"),ids)
    reader=ja.make_frame_reader(str(root/"JAAD_clips"))
else:
    root=base/"PIE_data"
    tracks=pl.load_pie_tracks(str(root),str(base/"PIE"/"utilities"),["set01","set02","set05"])
    reader=pi.make_frame_reader(str(root/"images"))
if a.backend=="rtmpose":
    import onnxruntime as ort
    original_session=ort.InferenceSession
    def limited_session(*args,**kwargs):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        opts.inter_op_num_threads=1
        kwargs["sess_options"]=opts
        return original_session(*args,**kwargs)
    ort.InferenceSession=limited_session
pose=PoseEstimator() if a.backend!="none" else None
# Build one video at a time to bound memory and allow resumption.
from collections import defaultdict
groups=defaultdict(list)
for t in tracks: groups[t.video_id].append(t)
cache=Path(os.environ.get("CPTF_RESULTS_DIR", str(ROOT/"CPTF_VALIDATED_RESULTS"))).resolve()/"feature_cache"/a.dataset
cache.mkdir(parents=True,exist_ok=True)
print(f"START {a.dataset} {a.backend}: {len(groups)} videos {len(tracks)} tracks",flush=True)
if a.dataset=="pie":
    for n,t in enumerate(tracks,1):
        fb.build_from_tracks([t],reader,str(cache),pose,pose is not None,1920,1080,3)
        print(f"PROGRESS {n}/{len(tracks)} {t.ped_id}",flush=True)
    sys.exit(0)
for n,(vid,ts) in enumerate(sorted(groups.items()),1):
    fb.build_from_tracks(ts,reader,str(cache),pose,pose is not None,1920,1080,3)
    print(f"PROGRESS {n}/{len(groups)} {vid}",flush=True)
