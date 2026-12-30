# Methodology

## Target and timing

At sampled index t, the model observes 16 steps ending at t. A window is retained only when the current label is non-crossing and the next 15 steps have known binary labels. Its target is one if any future step is crossing. Windows containing timeline gaps across observation or horizon are excluded. With stride 3 on approximately 30 fps footage, the observation covers about 1.6 seconds and the horizon about 1.5 seconds. Actual duration varies with frame rate.

```text
[ t-15 ........ t ] [ t+1 ........ t+15 ]
   observation          target horizon
```

Samples advance by two timeline steps. Overlap creates dependent windows.

## Features

For box (x,y,w,h) in an image of width W and height H, the normalized center is ((x+w/2)/W, (y+h/2)/H). Width and height are normalized by W and H. Velocity is the backward difference of normalized center and acceleration the backward difference of velocity. Derivatives reset at discontinuities. These are differences per sampled step, not physical velocities.

Pose features are torso lean, head turn, head pitch, body frontalness, stance width, step extension, leg lift, knee bend, arm extension and lower-body visibility. Low-confidence joints are masked; unavailable dependent features can become zero. The validated extraction disables direction-based mirroring because a whole-track direction could reveal future motion. This leaves image-coordinate signs.

## Model and fitting

The network uses a two-layer LSTM and linear output. The corrected cross-validation runner uses hidden size 96, at most 150 epochs, seed 42 and early stopping on validation ROC-AUC. Feature mean and standard deviation are fitted on training windows. Training uses focal-weighted binary cross-entropy, a weighted sampler, Adam and gradient clipping. Validation selects the threshold by maximizing F1 subject to a recall target where feasible.

Five stratified folds group by track. Within each training partition, 15% of tracks form a validation partition. Track grouping keeps windows from the same track together but does not isolate videos. Single-split runs use a different configuration and must be reported separately.

## Metrics

ROC-AUC ranks positive scores above negative scores across thresholds. Average precision summarizes precision over recall increments and is sensitive to prevalence. Thresholded predictions use each fold's validation-selected threshold. Balanced accuracy is (recall + specificity)/2. Pooled metrics combine held-out windows; fold means weight folds equally and can differ.

See [experiments](experiments.md) for uncertainty and evidence.
