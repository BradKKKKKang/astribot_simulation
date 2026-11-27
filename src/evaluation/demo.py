"""Synchronous three-camera recording at the nearest completed 100 Hz step."""
from pathlib import Path

import cv2

STREAMS = (
    ('head', 'head_rgbd'),
    ('left_wrist', 'left_wrist_rgbd'),
    ('right_wrist', 'right_wrist_rgbd'),
)
FPS = 30


def sample_due(step):
    return step % 10 in (0, 3, 7)


class EpisodeDemo:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.paths = {name: self.directory / f'{name}.mp4' for name, _ in STREAMS}
        self.writers = {}
        self.sizes = {}
        self.count = 0
        self.last_step = None
        self.error = None
        self.closed = False

    def append(self, step, read_rgb):
        if self.closed or self.error or self.last_step == step:
            return
        try:
            # Read all three cameras before writing so a read failure never desynchronizes streams.
            frames = [(name, read_rgb(camera)) for name, camera in STREAMS]
            for name, image in frames:
                if name not in self.writers:
                    size = (max(2, image.shape[1] // 2 * 2), max(2, image.shape[0] // 2 * 2))
                    writer = cv2.VideoWriter(str(self.paths[name]), cv2.VideoWriter_fourcc(*'mp4v'), FPS, size)
                    if not writer.isOpened():
                        writer.release()
                        raise RuntimeError(f'could not open {name} video encoder')
                    self.sizes[name] = size
                    self.writers[name] = writer
                size = self.sizes[name]
                if (image.shape[1], image.shape[0]) != size:
                    image = cv2.resize(image, size)
                self.writers[name].write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            self.last_step = step
            self.count += 1
        except Exception as error:
            self.error = str(error)

    def finish(self):
        if not self.closed:
            self.closed = True
            for writer in self.writers.values():
                try:
                    writer.release()
                except Exception as error:
                    if not self.error:
                        self.error = str(error)
            if not self.error:
                for name, path in self.paths.items():
                    cap = cv2.VideoCapture(str(path))
                    try:
                        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        if count != self.count or not count or cap.get(cv2.CAP_PROP_FPS) != FPS:
                            raise RuntimeError(f'{name} video frame count or fps mismatch')
                        cap.set(cv2.CAP_PROP_POS_FRAMES, count - 1)
                        if not cap.read()[0]:
                            raise RuntimeError(f'{name} video final frame could not be decoded')
                    except Exception as error:
                        self.error = str(error)
                        break
                    finally:
                        cap.release()
        return {
            'paths': {name: str(path) for name, path in self.paths.items()},
            'fps': FPS,
            'frame_count': self.count,
            'start_step': 0 if self.count else None,
            'end_step': self.last_step,
            'error': self.error,
        }
