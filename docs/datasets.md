# Datasets and preparation

## JAAD

JAAD provides annotated pedestrian tracks and video clips. The corrected extraction selected the first 150 available video IDs in sorted order. The resulting evaluation contains 1,919 windows, 138 tracks and 78 videos with usable windows. There are 554 positive windows. The source clips do not all share a frame rate, so a fixed frame stride gives different elapsed times.

## PIE

The corrected subset uses sets 01, 02 and 05. Evaluation contains 11,251 windows, 217 tracks and 9 videos with usable windows, including 605 positives. PIE annotations marked crossing-irrelevant are excluded from supervised windows. The external PIE utility parser is used by the loader. The validated pose run uses RTMPose; JAAD uses YOLO-pose.

## Local layout

Keep datasets outside version control and obtain access under the dataset terms. The extraction script accepts a base directory with the following layout.

```text
base/
  Pedistrian_intent_detection/JAAD/
    annotations/
    JAAD_clips/
  PIE_data/
    images/
  PIE/utilities/
```

PIE's own parser expects its complete annotation layout under `PIE_data`. Set `CPTF_RTMPOSE_ONNX` to a local RTMPose ONNX file for the validated RTMPose extractor. The YOLO extractor expects `Pedistrian_intent_detection/yolo11n-pose.pt` under the base.

The legacy CLI also accepts `CPTF_JAAD_ROOT`, `CPTF_PIE_ROOT` and `CPTF_PIE_INTERFACE_DIR`. Dataset names and paths follow the existing code's spelling for compatibility.

## References

- A. Rasouli, I. Kotseruba and J. K. Tsotsos, “Are They Going to Cross? A Benchmark Dataset and Baseline for Pedestrian Crosswalk Behavior,” ICCV Workshops, 2017.
- A. Rasouli et al., “PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction,” ICCV, 2019.
- Y. Jiang et al., “RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose,” 2023.

Dataset licences and access terms remain with their providers. Do not commit raw annotations, videos or model weights without checking redistribution rights.
