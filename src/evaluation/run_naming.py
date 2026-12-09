"""Human-readable, path-safe run directory naming for managed evaluation."""
from datetime import datetime
from pathlib import Path
import re

MAX_MODEL_LENGTH = 48
RUN_DIR_PATTERN = re.compile(
    r'^(?P<model>[A-Za-z0-9][A-Za-z0-9_.-]{0,47})_(?P<date>\d{8})_(?P<time>\d{6})_(?P<index>\d{3,})$'
)


def sanitize_model_name(name, default='run'):
    if not isinstance(name, str):
        return default
    cleaned = re.sub(r'[^A-Za-z0-9_.-]+', '_', name.strip())
    while '..' in cleaned:
        cleaned = cleaned.replace('..', '_')
    cleaned = cleaned.strip('_.-')
    if len(cleaned) > MAX_MODEL_LENGTH:
        cleaned = cleaned[:MAX_MODEL_LENGTH].rstrip('_.-')
    if not cleaned or not cleaned[0].isalnum():
        cleaned = re.sub(r'^[^A-Za-z0-9]+', '', cleaned)
    return cleaned or default


def _model_from_path(path_value):
    if not path_value:
        return None
    parts = [part for part in Path(str(path_value)).parts if part not in ('', '/', '.')]
    if not parts:
        return None
    eval_index = None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == 'evaluation':
            eval_index = idx
            break
    if eval_index is not None:
        tail = parts[eval_index + 1:]
        if len(tail) >= 3:
            return sanitize_model_name(tail[-2])
        if len(tail) == 2:
            stem = Path(tail[-1]).stem
            if stem == 'batch' or stem.isdigit():
                return sanitize_model_name(tail[0])
            return sanitize_model_name(stem)
        if len(tail) == 1:
            return sanitize_model_name(Path(tail[0]).stem)
        return None
    stem = Path(parts[-1]).stem
    if stem and stem != 'batch' and not stem.isdigit():
        return sanitize_model_name(stem)
    return None


def extract_model_name(experiment_path=None, *, resolved=None, fallback='run'):
    candidate = _model_from_path(experiment_path)
    if candidate:
        return candidate
    if isinstance(resolved, dict):
        members = resolved.get('members') or []
        if members and isinstance(members[0], dict):
            member_root = members[0].get('sections', {}).get('output', {}).get('root')
            if member_root:
                parts = [part for part in Path(str(member_root)).parts if part not in ('', '/', '.')]
                for idx in range(len(parts) - 1, -1, -1):
                    if parts[idx] == 'evaluation':
                        tail = parts[idx + 1:]
                        if len(tail) >= 3:
                            return sanitize_model_name(tail[-2])
                        break
        sections = resolved.get('sections') or {}
        output_root = sections.get('output', {}).get('root')
        if output_root:
            parts = [part for part in Path(str(output_root)).parts if part not in ('', '/', '.')]
            for idx in range(len(parts) - 1, -1, -1):
                if parts[idx] == 'evaluation':
                    tail = parts[idx + 1:]
                    if len(tail) >= 2 and tail[-1] != 'batch':
                        return sanitize_model_name(tail[-1])
                    break
        name = sections.get('name')
        if isinstance(name, str) and name.strip():
            return sanitize_model_name(name)
    return sanitize_model_name(fallback)


def is_valid_run_dir_name(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        return False
    if '/' in value or '\\' in value or '\x00' in value or '..' in value:
        return False
    return RUN_DIR_PATTERN.fullmatch(value) is not None


def model_from_run_dir_name(run_dir_name):
    if not is_valid_run_dir_name(run_dir_name):
        return None
    match = RUN_DIR_PATTERN.fullmatch(run_dir_name)
    return match.group('model') if match is not None else None


def resolve_member_output_root(root, *, run_dir_name=None, experiment_model=None):
    path = Path(root)
    run_model = model_from_run_dir_name(run_dir_name)
    if not run_model:
        return path
    parts = list(path.parts)
    eval_index = None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == 'evaluation':
            eval_index = idx
            break
    if eval_index is None:
        return path
    tail = parts[eval_index + 1:]
    if len(tail) != 3:
        return path
    _task, policy, layout = tail
    if policy == 'batch' or not layout.isdigit():
        return path
    if experiment_model and policy != sanitize_model_name(experiment_model):
        return path
    if policy == run_model:
        return path
    parts[eval_index + 2] = run_model
    return Path(*parts)


def next_run_index(model, roots):
    model = sanitize_model_name(model)
    pattern = re.compile(rf'^{re.escape(model)}_\d{{8}}_\d{{6}}_(\d+)$')
    highest = 0
    for root in roots:
        if not root:
            continue
        directory = Path(root).expanduser()
        if not directory.is_dir():
            continue
        try:
            entries = list(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            match = pattern.fullmatch(entry.name)
            if match is not None:
                highest = max(highest, int(match.group(1)))
    return highest + 1


def allocate_run_dir_name(run_id, *, model='run', roots=(), now=None):
    resolved_roots = []
    for root in roots:
        if root:
            resolved_roots.append(Path(root).expanduser().resolve())
    if is_valid_run_dir_name(run_id):
        if not any((root / run_id).exists() for root in resolved_roots):
            return run_id
        match = RUN_DIR_PATTERN.fullmatch(run_id)
        selected_model = match.group('model')
        stamp = f"{match.group('date')}_{match.group('time')}"
        index = max(int(match.group('index')) + 1, next_run_index(selected_model, resolved_roots))
    else:
        selected_model = sanitize_model_name(model)
        stamp = (now or datetime.now()).strftime('%Y%m%d_%H%M%S')
        index = next_run_index(selected_model, resolved_roots)
    candidate = f'{selected_model}_{stamp}_{index:03d}'
    while any((root / candidate).exists() for root in resolved_roots):
        index += 1
        candidate = f'{selected_model}_{stamp}_{index:03d}'
    return candidate
