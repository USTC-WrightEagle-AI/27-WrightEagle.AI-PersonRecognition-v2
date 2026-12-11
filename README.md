# 27-WrightEagle.PersonRecognition-v2

Version using ResNet18 for posture recognition

## One-Command Scripts

The repository path on the robot is `/home/rpp/Robocup/PersonRecognition-v2`. The enrollment script automatically
manages the head D455's temporary resolution, without manually killing or restarting camera processes.

- If `/head/camera` already exists, save the original RGB/depth profiles, stream enablement, depth alignment state, and launch arguments,
  stop only the head camera process, and restart it with the fixed enrollment profile `640,480,15`.
  The local RealSense driver may block during dynamic profile changes, so a controlled restart is the default.
- Before starting the application, verify fresh image dimensions and RGB-D timestamp pairing; restore the original configuration and exit if profiles mismatch or no new images arrive.
- After enrollment, application errors, `Ctrl+C`, `SIGTERM`, or terminal closure, stop the application first, restore the original parameters,
  and check for fresh images at the original resolution. An original profile of `640,480,15` is restored as-is rather than replaced with a hard-coded default.
- If no head camera node existed, launch one temporarily and shut it down afterward, restoring the original stopped state.

During switching, all head camera subscribers briefly lose the stream and observe resolution changes.
Only one automatic camera session is allowed per ROS domain at a time; finish enrollment before starting detection.
If the camera node came from existing bringup, the robot's main launcher and left/right cameras remain running;
the manager monitors the original launcher for the replacement head camera and closes it when the launcher exits, preventing stale device ownership.

`kill -9` and power loss prevent exit cleanup. If an incomplete restore record remains, the next run requests recovery first:

```bash
./scripts/restore_camera.sh
```

Restore records are stored in the user's private `/tmp/person-recognition-camera-UID-domain-DOMAIN/`
and include camera parameters, the original launch command, original launcher identity, and camera process environment; no images or face information are included.
Restart-based recovery requires the original robot launcher to remain running; records may be absent after a system reboot or `/tmp` cleanup.
For manual camera management during enrollment, disable automatic switching with
`PERSON_CAMERA_AUTO=0 ./scripts/enroll_face.sh`.

One-command face enrollment: Enter the person's name when prompted (entries with the same name are overwritten automatically).
After checking ROS and `robot-face`, the script calls `remember_person.py`:

```bash
./scripts/enroll_face.sh
```

Head face enrollment is fixed to **640x480 at 15 FPS**, using `calibration/head_d455`.
The launcher passes that profile explicitly, and direct `remember_person.py` enrollment uses the same defaults.
An existing SDK stream is reused only when it matches this calibration; a mismatched stream is rejected
instead of silently adopting a different resolution or frame rate.

The enrollment entry point loads ROS Humble and the robot workspace `/home/rpp/rpp_ws/install/setup.bash`
to use the workspace's RealSense driver. Set `PERSON_ROBOT_SETUP` to select another workspace setup file.
If the desktop launcher does not set `ROS_LOCALHOST_ONLY`, the entry points default it to `1` to match the robot driver;
explicit caller values are preserved. If a camera process exists but is invisible on the current ROS network, the script fails instead of starting a duplicate.
New cameras wait for full parameter initialization (up to 30 seconds) before profile checks; the appearance of the parameter service alone does not mean initialization is complete.

Extra arguments pass unchanged to `remember_person.py`, for example:

```bash
./scripts/enroll_face.sh --no-depth-filter
./scripts/enroll_face.sh --head-backend sdk   # First stop the ROS camera using the head D455
```

`--no-depth-filter` requires only RGB and intrinsics, without checking or changing the depth stream.
Automatic ROS camera management is disabled when `--camera` selects another camera or `--head-backend sdk` is used;
SDK mode still requires releasing the device first. `--help` displays arguments without requesting a name or starting the camera.

Combined detection (face identity, posture classification and 3D position) uses separate camera and model controls:

```bash
source scripts/ros_environment.sh
./scripts/camera.sh start
./scripts/model.sh start
bash posture_recognition/scripts/view_image.sh  # Open the live detection viewer
```

Both services run in the background. Closing the viewer leaves detection running.
The default SDK camera profile is configured in `posture_recognition/config/pose_3d_config.yaml`.
Stop the camera stream to release USB stream bandwidth while keeping models loaded;
reopening the stream resumes detection. Stop each service explicitly when finished:

```bash
./scripts/model.sh status
./scripts/camera.sh status
./scripts/model.sh stop
./scripts/camera.sh stop
```

`model.sh start` accepts detection arguments such as `--no-image`, `--frame-skip 1`
and `--task-session`. Stop the model before restarting it with different arguments.

Query current coordinates by enrolled name while the camera and detector are running:

```bash
./scripts/person_location.sh                 # Prompt for a name
./scripts/person_location.sh "Alice" --timeout 20
```

The query prints one JSON record and exits. `camera_xyz_m` is `[x, y, z]` in meters
in the camera optical frame (+X right, +Y down, +Z forward). The output includes
the name, track ID, observation timestamp and coordinate frame. When available,
`left_base_xyz_m` and `left_base_transform_validated` are included; the latter
must be true for a validated transform. Names match exactly. Defaults are a
10-second timeout and a 2-second maximum observation age (`--max-age`). Unknown
identities or invalid depth keep waiting; timeout or ambiguous duplicate names
return exit code 1, success returns 0. The query does not start the camera or model.

Result topics are `/pose_classifier_3d/results` and `/person_identity_locations`;
see `posture_recognition/README.md` for field definitions. If `date/faces.npz` does not exist,
detection still runs but all names are `Unknown`; enroll faces with the enrollment script first.


After enrollment reports `Saved ...`, the running detector automatically reloads the persistent
face database on its next face-recognition request. Database changes also clear previous name
bindings so that new results are confirmed again. Restarting detection after each enrollment is unnecessary.

## Face Enrollment

Run from the repository root, after starting the head D455 ROS camera:

```bash
source /opt/ros/humble/setup.bash
/home/rpp/miniconda3/envs/robot-face/bin/python remember_person.py PERSON_NAME --replace
```

The camera serial must be `260722304986`, with both RGB and depth using `640,480,15`,
and aligned depth enabled. Run only one `/head/camera` node. Replace `PERSON_NAME` with the person's name;
`--replace` overwrites an entry with that name. Face databases and captured data under `date/` remain local and are not committed to Git.

The nearest person is selected by depth by default. RGB and depth are paired using bounded queues with a maximum timestamp gap of
50 ms; frames queued for more than 0.5 seconds are dropped. On pairing failure, errors separately report
RGB and depth frame counts, time since each stream's last frame, the latest inter-stream timestamp gap, and validation status for intrinsics and
camera parameters. Buffered pairing handles brief differences in arrival order but cannot fix a stopped camera
stream or depth lag lasting several seconds.

When enrolling just one person, explicitly disable depth filtering and keep only that person in view:

```bash
/home/rpp/miniconda3/envs/robot-face/bin/python remember_person.py PERSON_NAME --replace --no-depth-filter
```

Alternatively, stop the ROS camera using the head D455 and capture RGB-D directly through the SDK:

```bash
/home/rpp/miniconda3/envs/robot-face/bin/python remember_person.py PERSON_NAME --replace --head-backend sdk
```

Enrollment is saved only when `Saved 'PERSON_NAME' ...` appears with the actual name. Pairing regression tests:

```bash
python -m unittest discover -s tests -v
```

Simulated camera session validation in an isolated ROS domain (no physical camera or face enrollment):

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 tests/ros_camera_session_smoke.py
```

Hardware validation on 2026-11-18 included automatic switching from `640x480@15`, started with the original low-resolution script,
to `1280x720@30`, reading 8 consecutive RGB-D pairs through the enrollment path, and restoring low resolution after normal exit and an actual SIGINT.
Cold startup without a head camera node was also validated: 3 HD detection images and 5 results with advancing timestamps arrived,
the viewer subscribed to images, and the temporary camera stopped on exit (no people were detected at the time). No faces were enrolled or saved during testing.
Dynamic parameter changes previously blocked in the physical driver, so restart mode is the default, with a
2-second delay for USB/sensor release before reopening the device.
