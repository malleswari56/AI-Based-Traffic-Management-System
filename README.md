# AI-Based Traffic Management System — Updated Run Package

This folder preserves the supplied YOLO model, test images, vehicle sprites, intersection assets,
and original Pygame simulation. The output pipeline has been organized so that the main
documentation outputs can be generated from one command.

## 1. Ubuntu setup

Open a terminal in this folder:

```bash
cd AI-based-Traffic-Management-System-main
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `venv` is not available:

```bash
sudo apt update
sudo apt install python3-venv python3-pip
```

## 2. Generate the outputs

```bash
python3 run_all.py
```

The pipeline:
1. Runs YOLO vehicle detection on all images in `test_images/`.
2. Saves annotated images and vehicle counts.
3. Calculates adaptive lane-wise signal timings.
4. Generates signal phase, initial traffic and multi-lane simulation visuals.
5. Saves signal transition logs and intersection timing JSON.

Generated files are saved in `output_images/`:

- `detected_*.jpg` — YOLO annotated test images (green bounding boxes and labels)
- `vehicle_counts.json` — per-image vehicle counts by class
- `fig_6_1_signal_phase.jpg` — traffic signal phase visual
- `fig_6_2_yolo_vehicle_detection.jpg` — four-image YOLO detection montage
- `fig_6_3_initial_conditions.jpg` — initial traffic condition visual
- `signal_state_transition_log.txt` — green/yellow/red transition log
- `intersection_signal_timings.json` — intersection timing packet
- `lane_density_signal_allocation.txt` — lane-wise timing allocation
- `fig_6_7_multi_lane.jpg` — multi-lane traffic optimization visual

The generated intersection visuals are deterministic **software simulations** for report
demonstration, not photographs of a live road. If YOLO cannot load the supplied model or
OpenCV is unavailable, the pipeline reports the issue and still creates the simulation
outputs using clearly identified built-in demonstration lane counts. Install the dependencies
and rerun to obtain actual model-derived counts.

## 3. Run modules separately

```bash
python3 vehicle_detection.py
python3 signal_time.py
python3 signal_time.py --counts output_images/vehicle_counts.json
python3 generate_outputs.py
```

## 4. Original interactive Pygame simulation

The original interactive simulation is retained in `simulation.py`. Install Pygame and run:

```bash
python3 simulation.py
```

It opens a graphical four-way intersection and spawns vehicle sprites. Close the window
to stop it. This interactive module is separate from `run_all.py`.

## Notes

- YOLO inference requires `yolov7.cfg`, `yolov7.weights`, and `coco.names` in this folder.
- Test images are read from `test_images/`.
- Do not move the `images/` directory or the YOLO model files away from this folder.
- Output images and reports are reproducible by rerunning `python3 run_all.py`.


## Emergency vehicle priority (interactive demo)

Run `python3 simulation.py` to open the Pygame intersection. Press:
- `1` — request ambulance priority for signal 1 / North
- `2` — request ambulance priority for signal 2 / East
- `3` — request ambulance priority for signal 3 / South
- `4` — request ambulance priority for signal 4 / West

The current green phase completes its safe yellow clearance, then the requested
approach receives a 20-second green phase. The window displays an emergency
priority banner and the terminal records the event.

**Important limitation:** this is a manual emergency-request simulation. The
existing YOLO model is trained for common COCO vehicle classes and does not
reliably identify ambulances as a distinct emergency class. Automatic ambulance
recognition requires a labelled ambulance dataset and a model trained/fine-tuned
for that class. The generated `fig_6_8_emergency_priority.jpg` is a deterministic
demonstration visual, not proof of automatic ambulance detection.


## Automatic ambulance detection (custom model required)

The interactive simulator supports manual requests (keys 1-4). An automatic
detector has also been added in `emergency_vehicle_detection.py`. It requires
a separately trained YOLO Darknet model with an `ambulance` class; the bundled
COCO model does not contain a reliable ambulance class and is not used to
pretend otherwise.

1. Put `ambulance.cfg`, `ambulance.weights`, and `ambulance.names` in `models/`.
2. Edit `emergency_rois.json` so each normalized rectangle matches one approach
   in your own camera/video view. Lane numbers 1-4 mean North, East, South, West.
3. Start the traffic simulator in terminal 1: `python3 simulation.py`.
4. Start the detector in terminal 2:
   `python3 emergency_vehicle_detection.py --video path/to/traffic.mp4`
   or `python3 emergency_vehicle_detection.py --camera 0`.
5. When a model detects an ambulance inside a configured ROI, it writes an
   emergency request; the running simulator reads it and schedules that
   approach for the next safe green phase after yellow clearance.

For the automatic detector to work, the model must be trained/fine-tuned with
labelled ambulance images. A class label alone is not enough; the weights must
actually learn that class. The default ROIs are generic placeholders and must
be calibrated to the camera view. This feature is not verified against a real
ambulance model because none was included in the uploaded project.


## Train the ambulance model (YOLOv8)

The project now includes `train_ambulance.py` and supports Ultralytics `.pt`
weights in `emergency_vehicle_detection.py`.

1. Download an object-detection dataset in YOLOv8 format. It must contain
   bounding-box labels and a class exactly named `ambulance`.
2. Install training packages: `pip install -r requirements-train.txt`.
3. Train: `python3 train_ambulance.py --data /path/to/dataset/data.yaml --epochs 50`.
4. Copy `runs/ambulance/yolov8n/weights/best.pt` to `models/best.pt`.
5. Start `python3 simulation.py`, then in another terminal run
   `python3 emergency_vehicle_detection.py --video path/to/traffic.mp4`
   or `--camera 0`.

Training has not been run inside this package because no labelled ambulance
dataset was supplied and the current session has no guaranteed GPU/training
runtime. Use a separate validation/test split and inspect false positives
before any demonstration. Camera lane ROIs must be calibrated. This software
is a student simulation prototype, not a certified real-world traffic controller.
