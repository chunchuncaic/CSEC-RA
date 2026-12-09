"""Experiment filesystem utilities; no model or dataset changes."""
import csv
import datetime
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def jsonable(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'detach'):
        return jsonable(value.detach().cpu().tolist())
    if hasattr(value, 'tolist'):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    raise TypeError('Cannot serialize configuration/prediction value: ' + type(value).__name__)


def atomic_json(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(jsonable(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    os.replace(temporary, path)


def allocate_experiment(root, name):
    if not name or name in ('.', '..') or '/' in name or '\\' in name:
        raise ValueError('exp_name must be a single nonempty directory name')
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    candidate = root / name
    counter = 0
    while True:
        try:
            candidate.mkdir(exist_ok=False)
            break
        except FileExistsError:
            counter += 1
            suffix = stamp if counter == 1 else stamp + '_' + str(counter)
            candidate = root / (name + '_' + suffix)
    for child in ('checkpoints', 'logs', 'predictions'):
        (candidate / child).mkdir()
    return candidate


def setup_experiment(args):
    import torch.distributed as dist
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    payload = [None]
    if rank == 0:
        try:
            directory = allocate_experiment(args.output_root, args.exp_name)
            payload[0] = {'path': str(directory)}
        except Exception as error:
            payload[0] = {'error': str(error)}
    if distributed:
        dist.broadcast_object_list(payload, src=0)
    if 'error' in payload[0]:
        raise RuntimeError(payload[0]['error'])
    old_output = getattr(args, 'output_dir', '')
    args.legacy_output_dir = old_output
    args.output_dir = payload[0]['path']
    args.experiment_dir = args.output_dir
    args.checkpoints_dir = str(Path(args.output_dir) / 'checkpoints')
    args.logs_dir = str(Path(args.output_dir) / 'logs')
    args.predictions_dir = str(Path(args.output_dir) / 'predictions')
    if rank == 0:
        if old_output:
            print('[EXPERIMENT] --output_dir is superseded by --output_root/--exp_name:', old_output)
        save_config(args)
        print('[EXPERIMENT]', args.output_dir)
    return Path(args.output_dir)


def save_config(args):
    atomic_json(vars(args), Path(args.output_dir) / 'config.json')


def flatten_metrics(value, prefix=''):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = prefix + '_' + str(key) if prefix else str(key)
            result.update(flatten_metrics(item, child))
    elif value is None or isinstance(value, (int, float)):
        result[prefix] = jsonable(value)
    elif hasattr(value, 'numel') and value.numel() == 1:
        result[prefix] = jsonable(value.item())
    elif hasattr(value, 'item') and not isinstance(value, (list, tuple)):
        result[prefix] = jsonable(value.item())
    return result


def append_metrics(path, row):
    """Append rows; expand the header atomically only if new real metric keys appear."""
    path = Path(path)
    if not path.exists():
        with path.open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        old_rows = list(reader)
    extra = [key for key in row if key not in fields]
    if not extra:
        with path.open('a', newline='', encoding='utf-8') as handle:
            csv.DictWriter(handle, fieldnames=fields).writerow(row)
        return
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + extra)
        writer.writeheader()
        writer.writerows(old_rows)
        writer.writerow(row)
    os.replace(temporary, path)


STEP_FIELDS = (
    'epoch', 'step_in_epoch', 'global_step', 'loss', 'lr',
    'grad_norm_before_clip', 'weighted_losses_json', 'unscaled_losses_json',
)


def append_step_metrics(path, row):
    """Fixed schema: append and flush each update, without rereading historical rows."""
    path = Path(path)
    if set(row) != set(STEP_FIELDS):
        raise ValueError('Step log fields do not match the expected schema')
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline='', encoding='utf-8') as handle:
            if next(csv.reader(handle), None) != list(STEP_FIELDS):
                raise ValueError('Existing step log header does not match')
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=STEP_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
