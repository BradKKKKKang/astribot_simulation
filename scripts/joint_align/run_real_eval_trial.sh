#!/usr/bin/env bash
# Run inside the prepared simulation/Atlas container. Each trial owns its simulator.
set -eo pipefail
sim_root=$(cd "$(dirname "$0")/../.." && pwd)
atlas_root=$(cd "$sim_root/../astribot_atlas" && pwd)
input=$(realpath "$1")
profile=$2
out=$(realpath -m "$3")
domain=$4
steps=${5:-4000}
mkdir "$out"
export ROBOT_TYPE=S1 ROS_DOMAIN_ID="$domain" ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$sim_root/../astribot_sdk_ros2/config/fastdds_loopback.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
test -r "$FASTRTPS_DEFAULT_PROFILES_FILE"
script="$sim_root/scripts/joint_align/real_eval_trial.py"
(
  unset DISPLAY
  cd "$sim_root"
  source .venv/activate-astribot.bash >/dev/null
  export ROS_DOMAIN_ID="$domain"
  export FASTRTPS_DEFAULT_PROFILES_FILE="$sim_root/../astribot_sdk_ros2/config/fastdds_loopback.xml"
  export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
  python "$script" configure "$input" "$out" --profile "$profile" --steps "$steps" || exit
  server=(astribot_simulation_integrate.py)
  if [[ -f "$input/checkpoint.json" ]]; then
    server=(scripts/joint_align/gripper_contact_replay.py launch "$input/checkpoint.json")
  fi
  exec python "${server[@]}" --managed-evaluation --headless --no-viewer --config "$out/experiment.yaml"
) >"$out/simulator.log" 2>&1 &
sim_pid=$!
finish() {
  kill -TERM "$sim_pid" 2>/dev/null || true
  wait "$sim_pid" 2>/dev/null || true
}
trap finish EXIT
cd "$atlas_root"
source packaging/sdk/environment.sh "$atlas_root/src/sdk" /opt/ros/humble/setup.bash /
source env.sh
for ((i=0;i<120;i++)); do
  kill -0 "$sim_pid" || { tail -25 "$out/simulator.log"; exit 1; }
  if grep -q 'Isaac Lab environment initialized successfully' "$out/simulator.log"; then break; fi
  sleep 1
done
timeout 1400 runtime/envs/atlas/bin/python "$script" replay "$input" "$out" --profile "$profile" --image-stride "${6:-50}" >"$out/atlas.log" 2>&1
