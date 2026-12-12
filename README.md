# Aragog

Hand-gesture control for a mobile robot. A webcam feed goes through MediaPipe hand
landmark detection, the landmarks are classified by a small MLP into one of seven
gestures, and the resulting command is sent to the robot.

## Attribution

The vision scaffold here is adapted from
[hand-gesture-recognition-using-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe)
by Kazuhito Takahashi and Nikita Kiselov, used under the Apache 2.0 licence. The landmark
extraction pipeline and the training notebook structure are theirs.

Mine: the gesture vocabulary, the dataset, the trained classifier, and the robot control
layer.

## The gesture vocabulary

Seven classes, chosen for driving a robot rather than for a demo:

| Gesture | Effect |
|---|---|
| Front | Drive forward |
| Back | Drive backward |
| Left | Turn left |
| Right | Turn right |
| Stop | Halt |
| Spider | Address the robot — commands are accepted |
| Banned From Spider | Ignore this hand |

The last two matter more than the movement classes. Without an activation gesture the
robot responds to any hand in frame, which fails immediately in a room with more than one
person in it. `Spider` gates command acceptance and `Banned From Spider` is an explicit
reject, so the control loop has a notion of who it is listening to.

## The dataset

Around 1,837 labelled samples across the seven classes, recorded from scratch. The
upstream project ships a demo set for generic hand signs, none of which maps to robot
control.

## How it works

```
webcam frame
  → MediaPipe Hands  (21 hand landmarks)
  → normalise to wrist-relative, scale-invariant coordinates
  → MLP classifier   (7 classes, TFLite)
  → activation gate  (Spider / Banned From Spider)
  → command          → robot
```

Normalising landmarks relative to the wrist and rescaling is what lets the classifier work
at varying distances from the camera; raw pixel coordinates don't generalise past the
distance they were recorded at.

## Running it

```bash
pip install -r requirements.txt
python Gesture.py
```

| Flag | Default | Meaning |
|---|---|---|
| `--device` | 0 | Camera device number |
| `--width` | 960 | Capture width |
| `--height` | 540 | Capture height |
| `--min_detection_confidence` | 0.5 | MediaPipe detection threshold |
| `--min_tracking_confidence` | 0.5 | MediaPipe tracking threshold |

To add training data, run in logging mode and press the number key for the class being
recorded; samples append to `model/keypoint_classifier/keypoint.csv`. Retrain with
`keypoint_classification_EN.ipynb`.

## Layout

```
Gesture.py                          inference loop
communication.py                    robot control layer
keypoint_classification_EN.ipynb    classifier training
point_history_classification.ipynb  finger-gesture training (upstream, unused here)
model/keypoint_classifier/          dataset, labels, trained model
utils/cvfpscalc.py                  frame rate measurement (upstream)
DOCS/                               architecture notes
```

## Licence

Apache 2.0, inherited from the upstream project. See `LICENSE`.
