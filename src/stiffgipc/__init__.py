"""Native StiffGIPC cloth coupling for Isaac Lab Newton scenes."""
from contextlib import chdir, contextmanager
from tempfile import TemporaryDirectory

managed_workdir = None


@contextmanager
def managed_native_directory():
    """Select the native timing output cwd before starting the ROS executor."""
    global managed_workdir
    with TemporaryDirectory(prefix="stiffgipc-managed-") as directory, chdir(directory):
        managed_workdir = directory
        try:
            yield
        finally:
            managed_workdir = None
