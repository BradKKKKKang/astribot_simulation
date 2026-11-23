"""Manual environment loading without ROS nodes or simulator startup."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def checkout(tmp_path):
    shutil.copyfile(ROOT / 'env.sh', tmp_path / 'env.sh')
    messages = tmp_path / 'messages'
    messages.mkdir()
    for shell in ('bash', 'zsh'):
        (messages / f'setup.{shell}').write_text('# test message overlay\n')
    activation = tmp_path / '.venv' / 'activate-astribot.bash'
    activation.parent.mkdir()
    activation.write_text(
        'export ROS_VERSION=2\n'
        'export ASTRIBOT_MSGS_INSTALL="$ASTRIBOT_SIMU_ROOT/messages"\n'
        'export TEST_ACTIVATION_LOADED=1\n'
        'source "$ASTRIBOT_SIMU_ROOT/env.sh"\n')
    return tmp_path


@pytest.mark.parametrize('shell', ['bash', 'zsh'])
def test_fresh_source_loads_local_activation_and_loopback(checkout, shell):
    result = subprocess.run(
        [shell, '-c', 'source "$1/env.sh" || exit; '
         'test "$TEST_ACTIVATION_LOADED:$ROS_VERSION:$ROS_DOMAIN_ID:$ROS_LOCALHOST_ONLY" = 1:2:197:1 '
         '&& test "$FASTRTPS_DEFAULT_PROFILES_FILE" = "$1/config/ros2/loopback.xml"',
         'env-test', str(checkout)],
        env={'PATH': os.defpath}, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('shell', ['bash', 'zsh'])
def test_explicit_ros_environment_and_network_are_preserved(checkout, shell):
    result = subprocess.run(
        [shell, '-c', 'source "$1/env.sh" || exit; '
         'test -z "${TEST_ACTIVATION_LOADED:-}" '
         '&& test "$ROS_DOMAIN_ID:$ROS_LOCALHOST_ONLY:$FASTRTPS_DEFAULT_PROFILES_FILE" = 42:0:/custom/dds.xml',
         'env-test', str(checkout)],
        env={'PATH': os.defpath, 'ROS_VERSION': '2', 'ROS_DOMAIN_ID': '42',
             'ROS_LOCALHOST_ONLY': '0', 'FASTRTPS_DEFAULT_PROFILES_FILE': '/custom/dds.xml',
             'ASTRIBOT_MSGS_INSTALL': str(checkout / 'messages')},
        capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
