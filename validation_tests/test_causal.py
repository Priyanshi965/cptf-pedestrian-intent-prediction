import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adas_pipeline"))
import numpy as np
from datasets.jaad_loader import PedFrame, PedTrack
from datasets.feature_builder import build_track, build_from_tracks
from modules import intent_features as f
from train_intent import split_tracks
from modules.intent_predictor import IntentPredictor

class Pose:
    backend = "synthetic"
    def estimate_crop(self, image, bbox):
        x,y,w,h = bbox
        k=np.array([[x+w*(.2+.035*i),y+h*(.08+.045*i)] for i in range(17)],np.float32)
        return {"keypoints":k,"kpt_conf":np.ones(17,np.float32)}

def track(direction):
    frames = []
    for i in range(120):
        x = 100 + i * .1 if i < 48 else 104.8 + direction * (i - 48)
        frames.append(PedFrame(i, [x, 100, 20, 40], int(i >= 75), 0, 0, 0))
    return PedTrack("p", "v", frames)

def build(d):
    return build_track(track(d), Pose(), True, 1920, 1080, 3, lambda _, ids: {i: 1 for i in ids})

def test_future_independence_all_18_features():
    a, b = build(1), build(-1)
    assert not a["mirror"] and not b["mirror"]
    assert a["feats"].shape[1] == f.FULL_DIM
    assert np.any(a["feats"][:16, 8:18] != 0)
    np.testing.assert_array_equal(a["feats"][:16, :18], b["feats"][:16, :18])

def test_complete_known_horizon_and_target():
    x = np.zeros((10, f.FULL_DIM), np.float32)
    y = np.array([0,0,0,0,1,1,0,-1,0,0])
    _, labels, ends = f.make_windows(x,y,3,2)
    assert ends == [2,3]
    assert labels == [1,1]

def test_gaps_rejected():
    x = np.zeros((8, f.FULL_DIM), np.float32)
    _, _, ends = f.make_windows(x,np.zeros(8),3,2,frame_ids=[0,3,6,12,15,18,21,24],timeline_stride=3)
    assert ends == [5]

def test_track_split_disjoint():
    a,b,c = split_tracks([{} for _ in range(100)],42)
    assert len(set(a)|set(b)|set(c)) == 100
    assert not (set(a)&set(b) or set(a)&set(c) or set(b)&set(c))

def test_dimensions_and_temporal_sampling():
    assert [f.active_dim(k,p) for k,p in [(1,0),(0,1),(1,1)]] == [8,10,18]
    a = build(1)
    np.testing.assert_array_equal(np.diff(a["frame_ids"]),3)
    _, _, ends = f.make_windows(a["feats"],a["cross"],16,15,2,a["frame_ids"],3)
    assert all(b-a == 2 for a,b in zip(ends,ends[1:]))

def test_training_inference_window():
    a=build(1)["feats"]
    p=IntentPredictor.__new__(IntentPredictor)
    p.obs_len=16; p.cols=np.arange(18); p.mean=np.zeros(18); p.std=np.ones(18)
    np.testing.assert_array_equal(p._prep_window(a,15),a[:16,:18])

def test_cache_backend_separation(tmp_path):
    t=[track(1)]
    for backend in ["yolo","rtmpose"]:
        pose=Pose(); pose.backend=backend
        build_from_tracks(t,lambda _, ids: {i: 1 for i in ids},str(tmp_path),pose,True,1920,1080,3)
    assert len(list(tmp_path.glob("*.pkl"))) == 2

def test_kinematics_causal():
    a=build(1)["feats"][:16,:8]; b=build(-1)["feats"][:16,:8]
    np.testing.assert_array_equal(a,b)




def test_cache_input_change_invalidates(tmp_path):
    t=track(1)
    reader=lambda _, ids: {i: 1 for i in ids}
    build_from_tracks([t],reader,str(tmp_path),Pose(),True,1920,1080,3)
    t.frames[0].bbox[0]+=10
    build_from_tracks([t],reader,str(tmp_path),Pose(),True,1920,1080,3)
    assert len(list(tmp_path.glob("*.pkl")))==2

def test_unknown_and_truncated_horizons_excluded():
    x=np.zeros((8,f.FULL_DIM),np.float32)
    _,_,ends=f.make_windows(x,np.array([0,0,0,-1,0,0,0,0]),3,3)
    assert ends==[4]

def test_gap_resets_derivatives():
    boxes=[[0,0,10,10],[3,0,10,10],[90,0,10,10]]
    k=f.compute_kinematics(boxes,100,100,[0,3,12],3)
    assert k[1,4] != 0
    np.testing.assert_array_equal(k[2,4:],np.zeros(4))

def test_offline_live_timeline_equivalence(monkeypatch):
    from modules import intent_predictor as live, body_language as bl
    t=track(1)
    pose=Pose()
    offline=build(1)["feats"]
    records=[]
    for p in t.frames:
        z=pose.estimate_crop(None,p.bbox)
        pf=bl.compute_pose_features(z["keypoints"],z["kpt_conf"],p.bbox,mirror=False)
        records.append(dict(frame_id=p.frame,source_frame=p.frame,video_id="v",
                            detections=[dict(label="pedestrian",track_id=0,bbox=p.bbox,pose_features=pf)]))
    class Capture:
        threshold=.5
        def predict_timeline(self,timeline):
            self.timeline=timeline
            return [None]*len(timeline)
    capture=Capture()
    monkeypatch.setattr(live,"_get",lambda: capture)
    live.run(dict(frame_records=records,width=1920,height=1080))
    np.testing.assert_allclose(capture.timeline[:,:18],offline[:,:18],atol=1e-6)
