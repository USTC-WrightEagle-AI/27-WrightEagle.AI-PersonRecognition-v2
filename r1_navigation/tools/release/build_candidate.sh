#!/bin/bash
# Build-only. Never source this candidate into a running robot or launch nodes.
set -eo pipefail
navigation_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# != 1 || "$1" != /* ]]; then
  echo "Usage: bash build_candidate.sh /absolute/new-candidate-directory" >&2
  exit 2
fi
candidate_root="$1"
if [[ -e "${candidate_root}" ]]; then
  echo "Refusing to reuse existing candidate directory: ${candidate_root}" >&2
  exit 2
fi
if [[ -n "$(git -C "${navigation_repo}" status --porcelain --untracked-files=normal)" ]]; then
  echo "Refusing candidate build from a dirty source tree" >&2
  exit 2
fi
mkdir -p "${candidate_root}"
git -C "${navigation_repo}" rev-parse HEAD > "${candidate_root}/source-sha.txt"
# Explicit isolated output roots; no symlink-install, so installed artifacts do
# not follow subsequent source/build edits in the development tree.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH LD_LIBRARY_PATH PYTHONPATH
export PATH=/usr/bin:/bin:/opt/ros/humble/bin
source /opt/ros/humble/setup.bash
source /home/rpp/rpp_ws/install/local_setup.bash
# Build the corrected lattice plugin into this release's overlay.
smac_source="/home/rpp/rpp_ws/src/navigation/navigation2/nav2_smac_planner"
smac_build_input="${candidate_root}/build-input/nav2_smac_planner"
mkdir -p "${smac_build_input}"
cp -a "${smac_source}/." "${smac_build_input}/"
patch --batch --forward -d "${smac_build_input}" -p1 \
  -i "${navigation_repo}/tools/release/patches/nav2-smac-lattice-motion-costs.patch"
colcon --log-base "${candidate_root}/log" build \
  --base-paths "${navigation_repo}/packages" "${smac_build_input}" \
  --build-base "${candidate_root}/build" \
  --install-base "${candidate_root}/install" \
  --parallel-workers 2 \
  --packages-select r1_neupan_runtime nav2_controller nav2_velocity_smoother navigation_neupan_bridge \
    r1_collision_guard r1_neupan_integration neupan_ros2 navigation_2d r1_lidar_preprocess nav2_smac_planner \
  --allow-overriding nav2_controller nav2_velocity_smoother navigation_neupan_bridge r1_collision_guard \
    r1_neupan_integration neupan_ros2 navigation_2d r1_lidar_preprocess nav2_smac_planner \
  --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DPython3_EXECUTABLE=/usr/bin/python3 \
    -Dfmt_DIR=/usr/lib/x86_64-linux-gnu/cmake/fmt
# A changed source snapshot during the build makes the candidate ambiguous.
[[ "$(git -C "${navigation_repo}" rev-parse HEAD)" == "$(cat "${candidate_root}/source-sha.txt")" ]]
[[ -z "$(git -C "${navigation_repo}" status --porcelain --untracked-files=normal)" ]]
/usr/bin/python3 "${navigation_repo}/tools/release/inventory_candidate.py" "${candidate_root}"
echo "BUILD ONLY: candidate requires compatibility and acceptance; no deployment is performed."
