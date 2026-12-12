# Aragog

Hand-gesture control for a mobile robot. A webcam feed goes through MediaPipe hand
landmark detection, the landmarks are classified by a small MLP into one of seven
gestures, and the resulting command is sent to the robot over a serial link.

The point of the project was not the gesture recognition itself, which is a solved
problem, but making it reliable enough to actually drive a robot in a room with other
people in it — including a deliberate "ignore this person" class so the robot doesn't
respond to everyone who happens to be waving.

## Attribution

The vision scaffold in this repository is adapted from
[hand-gesture-recognition-using-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe)
by Kazuhito Takahashi and Nikita Kiselov, used under the Apache 2.0 licence. The
landmark extraction pipeline and the training notebook structure are theirs.

What is mine: the gesture vocabulary, the dataset, the trained classifier, and the
robot control layer. Details below.

## What I built

**The dataset.** Roughly 1,837 labelled samples across seven classes, collected by hand.
The upstream project ships a demo dataset for generic hand signs; none of it was usable
for robot control, so the whole set was recorded from scratch with the gesture vocabulary
the robot actually needed.

**The gesture vocabulary.** Seven classes, chosen for a robot rather than for a demo:

| Gesture | Effect |
|---|---|
| Front | Drive forward |
| Back | Drive backward |
| Left | Turn left |
| Right | Turn right |
| Stop | Halt |
| Spider | Address the robot — commands are accepted |
| Banned From Spider | Ignore this hand entirely |

The last two are the part worth explaining. Without them the robot responds to any hand
in frame, which fails immediately in a room with more than one person in it. `Spider`
acts as an activation gesture and `Banned From Spider` as an explicit reject, so the
control loop has a notion of who it is listening to rather than reacting to every
detected hand.

**The classifier.** An MLP over the normalised 21-point hand landmark vector, trained on
the dataset above and exported to TFLite for inference at camera frame rate.
`keypoint_classification_EN.ipynb` is the training script.

**The control layer.** `communication.py` maps a predicted class to a movement command
and sends it to the robot over [FILL: serial / Wi-Fi / Bluetooth — describe the actual
transport]. `Gesture.py` is the inference loop that ties the camera, the classifier and
the control layer together.

## How it works

```
webcam frame
  → MediaPipe Hands  (21 hand landmarks)
  → normalise to wrist-relative coordinates, scale-invariant
  → MLP classifier   (7 classes, TFLite)
  → activation gate  (Spider / Banned From Spider)
  → command          → robot
```

Normalising the landmarks relative to the wrist and rescaling them is what makes the
classifier work at varying distances from the camera. Raw pixel coordinates do not
generalise past the distance they were recorded at.

## Hardware

Robot chassis driven by [FILL: ESP8266 / ESP32 — confirm which board this was]. The
vision side runs on a laptop; only the resulting command crosses to the robot.

## Running it

```bash
pip install -r requirements.txt
python Gesture.py
```

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--device` | 0 | Camera device number |
| `--width` | 960 | Capture width |
| `--height` | 540 | Capture height |
| `--min_detection_confidence` | 0.5 | MediaPipe detection threshold |
| `--min_tracking_confidence` | 0.5 | MediaPipe tracking threshold |

To collect more training data, run `Gesture.py` in logging mode and press the number key
for the class being recorded; samples append to `model/keypoint_classifier/keypoint.csv`.
Retrain with `keypoint_classification_EN.ipynb`.

## Results

[FILL: classifier accuracy on a held-out split, and anything you remember about which
classes got confused with each other — Left/Right confusion is the usual one. If you
don't have the numbers, say so plainly rather than estimating.]

## Repository layout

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
