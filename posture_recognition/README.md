# Human Static Posture Recognition with the Head Camera

This directory was migrated from
[`USTC-WrightEagle-AI/27-WrightEagle.Human-static-posture-recognition-by-pzy`](https://github.com/USTC-WrightEagle-AI/27-WrightEagle.Human-static-posture-recognition-by-pzy).
The original project used ROS 1 Noetic and a different D455; this version supports this machine's ROS 2 Humble
and head D455.

The system uses YOLOv8-Pose to extract body boxes and COCO17 skeletons, then uses head D455 aligned depth
to back-project 3D skeletons and body positions. A ResNet18 trained on POLAR performs posture classification:
RGB crops from each body box are classified as standing, sitting, squatting, lying, or bending. The current configuration processes
all people in the frame, with a single YOLO-Pose detection and ByteTrack tracking pipeline.

Since 2026-11-10, the default ROS node uses ResNet18 in place of TCN. Skeletons, global face association,
3D localization, ROS topics, and external fields retain the existing pipeline. The classifier uses only the current body crop;
posture can still be reported with invalid depth, while coordinates are omitted under the existing rules. Classification never fabricates 3D points.

This version also uses ByteTrack to maintain a `person_id` for each person. The face subprocess runs
InsightFace once per full frame, then uses YOLOv8-Pose ear, eye, nose, and shoulder
keypoints to generate a virtual face box for each body. Real and virtual face boxes are scored using IoU, modified IoU,
center distance, and scale consistency, then assigned globally one-to-one with the Hungarian algorithm and bound to
ByteTrack IDs. Names still require confirmation across multiple frames for the same ID; depth position, name, and posture
share the same ByteTrack ID.

Face/body association thresholds are in the `face_recognition` section of `config/pose_3d_config.yaml`.
`keypoint_confidence` is the keypoint confidence threshold for generating virtual face boxes;
`min_assignment_iou` and `min_assignment_score` are the minimum IoU and combined
score for candidate pairs. Lower thresholds improve long-distance recall but increase identity mix-up risk in crowds.

## Local Camera Configuration

- Camera: Head-mounted Intel RealSense D455
- Serial number: `260722304986`
- Stream profile: `640x480@15`
- RGB: `/head/camera/color/image_raw`
- Aligned depth: `/head/camera/aligned_depth_to_color/image_raw`
- Intrinsics: `/head/camera/color/camera_info`
- Calibration snapshot: `../calibration/head_d455/`

Combined recognition uses face detector input size `1280`, matching standalone enrollment and recognition; body pose model input remains `640`.

At startup, the node checks the serial number and RGB/depth profiles through the camera parameter service and compares live
`CameraInfo` with factory intrinsics for the configured stream. Any device, resolution, frame rate, or intrinsics
mismatch prevents startup.

`camera.down_axis` was measured on 2026-10-16 by collecting 5 seconds of D455 IMU data with the robot stationary
and transforming it through the device's internal IMU-to-color-optical-frame extrinsics:
`[-0.004230, 0.997762, 0.066737]`. It differs from the ideal image-down direction
`[0, 1, 0]` by approximately `3.83 deg`, mainly from camera pitch. This gravity axis does not use
the unvalidated left arm extrinsics in `handeye_candidate_v3.json`; after changing the head camera mounting orientation,
measure it again.

## Running

The posture process requires compatible PyTorch/TorchVision versions; retain the robot's existing CUDA versions where possible.
`posture_recognition/requirements.txt` lists runtime dependencies and constrains NumPy to 1.x for compatibility with
Humble's `cv_bridge`. The startup script checks TorchVision; model retraining is unnecessary.

Start robot bringup, verify that head RGB and aligned depth topics exist, then run:

```bash
cd /home/rpp/Robocup/PersonRecognition-v2
./posture_recognition/scripts/start_3d.sh
```

The existing local `foundationpose` Conda environment is used by default. To disable visualization image output:

```bash
./posture_recognition/scripts/start_3d.sh --no-image
```

Skip some input frames to reduce GPU usage, for example process every other frame:

```bash
./posture_recognition/scripts/start_3d.sh --frame-skip 1
```

## ROS 2 Outputs

- `/pose_classifier_3d/results`: Complete posture, ID, name, and coordinate JSON
- `/person_identity_locations`: Compact ID, name, and coordinate JSON
- `/pose_classifier_3d/image`: `sensor_msgs/msg/Image` with skeleton and posture visualization

Full results retain the existing `person_id`, `bbox`, `name`, `name_known`, `face_score`, `pose`, `pose_cn`,
`conf`, `distance_m`, `camera_xyz_m`, `left_base_xyz_m`, and `left_base_transform_validated` field names,
types, and coordinate conventions, along with timestamp and optional-coordinate rules. `pose` class strings are unchanged;
the legacy `pose_cn` field now also contains English labels, such as `sitting`. Image classification results bind directly to detected ByteTrack IDs.

`conf` is now the maximum ResNet18 softmax score smoothed per ID, not a calibrated probability of correctness.
`features` retains diagnostic fields `track_id`, `history_size`, `warmup`, `stale_feature`, and `stale_count`;
history length now counts valid RGB crops, while `stale_feature/stale_count` indicate invalid crops and their consecutive count,
rather than depth feature failures. With `--debug` enabled and valid 3D skeletons, geometric diagnostics such as knee angles are still reported,
but do not affect posture classification. The TCN-specific forced deep-squat correction is no longer applied.

View results:

```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /pose_classifier_3d/results
ros2 topic echo /person_identity_locations
./posture_recognition/scripts/view_image.sh
```

Example compact output:

```json
{
  "camera_coordinate_frame": "head_camera_color_optical_frame",
  "camera_coordinate_convention": "+X right, +Y down, +Z forward",
  "left_base_transform_validated": false,
  "persons": [
    {
      "person_id": 1,
      "name": "John",
      "name_known": true,
      "face_score": 0.71,
      "camera_xyz_m": [0.10, 0.42, 2.27],
      "left_base_xyz_m": [2.39, 0.21, -0.20],
      "left_base_transform_validated": false
    }
  ]
}
```

`camera_xyz_m` is the trusted primary output in the camera optical frame: `+X` right, `+Y` down,
and `+Z` forward. `left_base_xyz_m` comes from the previous day's candidate hand-eye extrinsics. Because those extrinsics failed rotation
validation, `left_base_transform_validated` is always `false`; these coordinates must not be used directly for robot-arm
grasping or safety-related actions.

Names come from this project's `date/faces.npz`. A name is bound to a ByteTrack ID only when the face is clearly visible and passes the threshold twice consecutively;
otherwise, the output is `Unknown`. To enroll or update a person, continue using:

```bash
cd /home/rpp/Robocup/PersonRecognition-v2
/home/rpp/miniconda3/envs/robot-face/bin/python remember_person.py John --replace
```

Do not run `ros2 run rqt_image_view ...` directly in the current Conda `base` environment: its
`python3` is 3.14, while ROS 2 Humble's `rclpy` extension was built for system Python 3.10.
The viewer script explicitly uses `/usr/bin/python3`, independent of the active Conda environment. Equivalent command:

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 /opt/ros/humble/lib/rqt_image_view/rqt_image_view \
  /pose_classifier_3d/image
```

## RGB Classification Parameters

The `classifier` section in `config/pose_3d_config.yaml` controls ResNet18:

- `crop_margin: 0.05`: Expand each side of the body box by 5% and clip to the image. Convert BGR to RGB, resize proportionally,
  and pad to 224×224 using the RGB padding value from the training weights, without center cropping or stretching the body.
- `batch_size: 16`: Classify multiple people in batches, preserving original body detection order and IDs.
- `smoothing_alpha: 0.6`: Apply EMA to five-class probabilities independently per ByteTrack ID; set `1.0`
  to disable history influence. Invalid crops immediately output `unknown` and clear the ID's previous class probabilities.
- `min_history: 1`: Classify from the first valid crop without TCN temporal input; increase this value
  to delay the first valid result. `max_track_age: 15` clears departed tracks' classification state by processed frame count.
- `confidence_threshold: 0.0`: Disable low-confidence rejection by default; the unknown class remains `unknown`.
  If rejection is needed, choose a threshold using a D455 on-site validation set rather than reusing the TCN's `0.4`.

Downstream consumers can continue parsing the existing JSON, but logic relying on `conf` values, classification warmup duration, or diagnostic field meanings
must be validated against the semantics above. Identity, 3D geometry, and posture classification share the same `person_id`.

## Models

- `models/yolov8n-pose.pt`: Portable source model and PyTorch fallback
- `models/yolov8n-pose-local-fp16.engine`: Optional FP16 engine built for the local GPU and TensorRT version
- `models/resnet18_polar5.pth`: Current classifier, from POLAR training run
  `resnet18_polar5_20261108_01/best_model.pth`, selected at epoch 25 using the validation set.
- `models/pose_tcn_ntu_fukinect.pth`: Retained upstream TCN weights for historical regression tests; not loaded by the default node
- `models/yolov8n-pose.engine`: Retained upstream Jetson TensorRT file, unused on this machine


### Local TensorRT engine

Install the optional engine dependencies into the existing detection environment and build on the deployment GPU:

```bash
cd /home/rpp/Robocup/PersonRecognition-v2
/home/rpp/miniconda3/envs/foundationpose/bin/python -m pip install -r posture_recognition/requirements-tensorrt.txt
/home/rpp/miniconda3/envs/foundationpose/bin/python posture_recognition/scripts/export_yolo_engine.py
```

The node prefers `model.engine_path` when that file and TensorRT are present on a GPU run;
otherwise it uses `model.weights_path` (PyTorch). Remove `engine_path` to force PyTorch.
The local engine and its `.engine.json` build metadata are ignored by Git. Rebuild when the GPU
or TensorRT version changes; the existing Jetson engine is not used or overwritten.

Compare tracking latency and keypoint agreement using the same test image:

```bash
/home/rpp/miniconda3/envs/foundationpose/bin/python posture_recognition/scripts/benchmark_yolo_engine.py \
  --image /path/to/test-image.jpg --output /tmp/yolo-engine-benchmark.json
```

This benchmark includes preprocessing, YOLO, postprocessing and ByteTrack with CUDA synchronization.
It excludes capture, ROS, face recognition, posture classification and drawing. The matched-square
comparison measures keypoint agreement on that image, not dataset accuracy. The normal PyTorch
path can use a rectangular input, whereas the local engine uses a fixed 640x640 input.

Local validation on 2026-12-11 (RTX 4090 Laptop, TensorRT 10.13.3.9): on the Ultralytics bus
sample resized to 1280x720, tracking median latency was 4.90 ms for the normal PyTorch path
and 3.02 ms for FP16 TensorRT. With matched 640x640 inputs both detected three people;
mean box IoU was 0.9978 and median visible-keypoint difference was 0.12 pixels.
This is a single-image consistency check. Numerical reports are in `reports/`.

Verify models:

```bash
cd /home/rpp/Robocup/PersonRecognition-v2/posture_recognition/models
sha256sum -c SHA256SUMS
```

See `models/resnet18_polar5.json` for ResNet18 provenance, preprocessing, and verification details. On a conservatively cleaned
POLAR holdout set of 466 body crops, accuracy is 96.57% and macro F1 is 96.41%. These are not D455 hardware
or full detection/tracking pipeline accuracy figures; long distance, occlusion, and overhead views still need independent on-site validation.

Checkpoint metadata uses English labels and translated historical training paths. Tensor values are unchanged; `SHA256SUMS` verifies the updated files.

Posture labels are published in English, including the legacy `pose_cn` field.

## Tests

```bash
cd /home/rpp/Robocup/PersonRecognition-v2
source /opt/ros/humble/setup.bash
export PYTHONPATH=/home/rpp/Robocup/PersonRecognition-v2/posture_recognition/src:$PYTHONPATH
/home/rpp/miniconda3/envs/foundationpose/bin/python \
  -m unittest discover -s posture_recognition/tests -v
```

Tests cover loading actual POLAR weights, training preprocessing consistency, multi-person ID reordering, invalid crops,
state expiration, missing depth, and existing ROS output fields. ROS pipeline tests use transport stubs and call actual
node processing methods; they do not replace joint D455, DDS, and face subprocess testing on the robot.

The three-person timing comparison script is `scripts/benchmark_pose_classifiers.py`. It reads the original TCN version's
Git node code and configuration and alternates tests with the current ResNet18 node in the same CUDA environment:

```bash
python posture_recognition/scripts/benchmark_pose_classifiers.py \
  --video rgb_posture_recognition/examples/input_multi.avi \
  --frame-indices 2,3,4,7,8,9 \
  --output runs/three_person_classifier_benchmark
```

The input above is a locally synthesized video. All three people have valid torso keypoints in selected frames so the TCN
also classifies all three on every pass. Each round warms up for 60 frames; the main pipeline is measured for 4×300 frames per approach. Classifier
segment timing and callbacks with drawing are separately measured for 2×150 frames. FPS is total frames divided by total elapsed time.
The script checks three-person IDs, valid TCN history, and actual model batch sizes, saving per-frame CSV, environment
information, and weight checksums. Depth is synthetic and fixed at 2 m. Face networks, global face association, camera capture,
ROS communication, and `cv_bridge` copies are excluded from timing; these figures do not represent on-robot frame rate or accuracy.
