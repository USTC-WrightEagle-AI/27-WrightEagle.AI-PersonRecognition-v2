# Task seating interface

`src/task_seating.py` owns depth clearance, occupancy, multi-frame seated identity verification,
and stationary LiDAR chair estimation. API_VERSION is `task_seating_v1`.
`SeatObservations(seats, ros, observe_people, journal)` exports `observe_seats`, `verify_seated`,
and `reidentify`. `seat_visible(ros, seat)` reads depth/calibration/TF through the provided port.
`lidar_seat_center(ros, pose, timeout)` acquires ROS clouds, verifies the stopped base and map,
and returns a map chair center plus split-sample agreement. `SkillError` prevents task advancement.
The module has no dependency on the agent. NumPy and ROS imports are lazy; pure identity/occupancy
tests do not load a model or start a camera.

No-motion verification: `/usr/bin/python3 -m unittest discover -s tests -p test_task_seating.py -v`.
