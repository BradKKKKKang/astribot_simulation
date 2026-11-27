"""Append-only evidence at the managed command/physics boundary."""
import json
from pathlib import Path

from .run_naming import allocate_run_dir_name, extract_model_name, is_valid_run_dir_name


class EpisodeTrace:
    def __init__(self, root, run_id, episode_id, metadata, *, run_dir=None):
        if run_dir is not None:
            if not is_valid_run_dir_name(run_dir):
                raise ValueError(f'invalid run directory name: {run_dir!r}')
            run = run_dir
        else:
            resolved = metadata.get('resolved_config') if isinstance(metadata, dict) else None
            run = allocate_run_dir_name(run_id, model=extract_model_name(resolved=resolved), roots=[root])
        self.run_dir = run
        self.directory = Path(root).expanduser().resolve() / run / f'episode-{episode_id:06d}'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'steps.jsonl'
        # Never mix a restarted process with an earlier episode's evidence.
        with self.path.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps({'event': 'metadata', 'schema_version': 1,
                                     'run_id': run_id, 'episode_id': episode_id,
                                     **metadata}, allow_nan=False) + '\n')

    @property
    def artifacts(self):
        return {'steps': str(self.path), 'directory': str(self.directory)}

    def append(self, event, **data):
        # Close after every record: aborts retain all completed boundaries.
        # A command without a matching state means execution is unconfirmed.
        line = json.dumps({'event': event, **data}, ensure_ascii=False, allow_nan=False)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
