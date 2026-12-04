import math
from pathlib import Path
import json
from util.experiment import jsonable, flatten_metrics, append_metrics, append_step_metrics
import os
import sys
from typing import Iterable
import numpy as np
import copy
import itertools

import torch
import pdb
import pickle

import util.misc as utils
from models.dsgg.evaluate_dsgg import BasicSceneGraphEvaluator
import torchvision.transforms as T

from tqdm import tqdm
import time
import torch.nn.functional as F



def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler,
                    device: torch.device, epoch: int, max_norm: float = 0, 
                    args=None, writer = None, checkpoint_callback=None, start_step=0):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    if hasattr(criterion, 'loss_labels'):
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    elif 'obj_labels' in criterion.losses:
        metric_logger.add_meter('obj_class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10
    
    maxIter = len(data_loader)
    cur_iter = epoch * (len(data_loader.dataset) // args.batch_size) + start_step
    total_loss_list = []
    epoch_loss_sum = getattr(args, 'resume_loss_sum', 0.0)
    epoch_loss_count = getattr(args, 'resume_loss_count', 0)

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        if type(targets[0]) == dict:
            targets = [{k: v.to(device) for k, v in t.items() if k != 'filename'} for t in targets]
        else:
            targets = [{k: v.to(device) for k, v in t.items() if k != 'filename'} for target in targets for t in target]
        in_targets = targets if (args.dsgg_task != 'sgdet' or args.use_matched_query) else None
        if 'cur_idx' in targets[0].keys():
            cur_idx = targets[0]['cur_idx'].item()
            outputs = model(samples, targets=in_targets, cur_idx=cur_idx)
        else:
            outputs = model(samples, targets=in_targets)
        if len(targets) > 1 and args.dsgg_task == 'sgdet' and args.dataset_file == 'multi':
            # pdb.set_trace()
            targets = [targets[0]]
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
        
        # # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        optimizer.zero_grad()
        losses.backward()
        # Infinite max_norm measures the norm without clipping when clipping is disabled.
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm if max_norm > 0 else float('inf'))
        grad_norm_before_clip = float(norm)
        if not math.isfinite(grad_norm_before_clip):
            raise RuntimeError('Non-finite gradient norm; optimizer update was not executed')
        optimizer.step()
        args.global_step = int(getattr(args, 'global_step', 0)) + 1

        if hasattr(model, 'module'):
            torch.clamp_(model.module.logit_scale.data, max=np.log(100))
        else:
            torch.clamp_(model.logit_scale.data, max=np.log(100))


        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if hasattr(criterion, 'loss_labels'):
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        elif 'obj_class_error' in loss_dict_reduced.keys():
            metric_logger.update(obj_class_error=loss_dict_reduced['obj_class_error'])
        if 'sub_pointer_error' in loss_dict_reduced.keys():
            metric_logger.update(sub_pointer_error=loss_dict_reduced['sub_pointer_error'])
        if 'obj_pointer_error' in loss_dict_reduced.keys():
            metric_logger.update(obj_pointer_error=loss_dict_reduced['obj_pointer_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer is not None:
            writer.add_scalar('loss/total_loss', loss_value, cur_iter)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar('loss/{}'.format(k), v, cur_iter)
        cur_iter += 1
        total_loss_list.append(loss_value)
        epoch_loss_sum += loss_value
        epoch_loss_count += 1

        # Periodic checkpoint callback after optimizer update.
        completed_step = start_step + len(total_loss_list)
        if utils.is_main_process():
            append_step_metrics(Path(args.logs_dir) / 'steps_log.csv', {
                'epoch': epoch + 1,
                'step_in_epoch': completed_step,
                'global_step': args.global_step,
                'loss': loss_value,
                'lr': optimizer.param_groups[0]['lr'],
                'grad_norm_before_clip': grad_norm_before_clip,
                'weighted_losses_json': json.dumps(jsonable(loss_dict_reduced_scaled), allow_nan=False),
                'unscaled_losses_json': json.dumps(jsonable(loss_dict_reduced_unscaled), allow_nan=False),
            })
        save_steps = getattr(args, 'save_steps', 0)

        if (checkpoint_callback is not None
                and save_steps > 0
                and args.global_step % save_steps == 0):
            checkpoint_callback(
                epoch, completed_step,
                epoch_loss_sum, epoch_loss_count
            )

        # Optional step limit for short training tests.
        max_train_steps = getattr(args, 'max_train_steps', 0)
        if max_train_steps > 0 and len(total_loss_list) >= max_train_steps:
            print(f"[UNO DEBUG] Reached {max_train_steps} training steps.")
            break

    epoch_complete = len(total_loss_list) >= maxIter
    args.epoch_loss_sum = epoch_loss_sum
    args.epoch_loss_count = epoch_loss_count
    if epoch_complete:
        if args.lr_drop != 0:
            scheduler.step()
        else:
            scheduler.step(epoch_loss_sum / max(epoch_loss_count, 1))


    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats['_epoch_complete'] = epoch_complete
    stats['_completed_step'] = start_step + len(total_loss_list)
    return stats




def log_epoch_metrics(args, epoch, train_stats=None, validation_stats=None,
                      phase='train', epoch_complete=True):
    """Called by main after training AND optional validation are available."""
    if not utils.is_main_process():
        return
    row = {
        'epoch': epoch + 1,
        'phase': phase,
        'epoch_complete': bool(epoch_complete),
        'evaluated': validation_stats is not None,
        'train_loss': None,
        'val_AP': None,
        'val_F1': None,
    }
    row.update(flatten_metrics(train_stats or {}, 'train'))
    row.update(flatten_metrics(validation_stats or {}, 'val'))
    append_metrics(Path(args.logs_dir) / 'metrics_log.csv', row)


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _collect_evaluator_metrics(evaluator):
    printed = evaluator.print_stats()
    if isinstance(printed, dict) and flatten_metrics(printed):
        return printed
    # Some UNO evaluators print recalls and return None. Recover only real recall lists.
    result = {}
    for key, value in getattr(evaluator, 'result_dict', {}).items():
        if 'recall' not in str(key).lower() or not isinstance(value, dict):
            continue
        for k, samples in value.items():
            if isinstance(samples, (list, tuple, np.ndarray)):
                result['R@' + str(k)] = float(np.mean(samples)) if len(samples) else None
    if not result:
        print('[EXPERIMENT] Evaluator supplied no numeric metrics; CSV validation fields remain empty.')
    return result


@torch.no_grad()
def evaluate_dsgg(dataset_file, model, epoch, postprocessors, data_loader, device, args):
    model.eval()
    logger = utils.MetricLogger(delimiter='  ')
    records = []
    sampler_indices = list(data_loader.sampler)
    sample_position = 0
    for samples, targets in logger.log_every(data_loader, 10, 'Test:'):
        samples = samples.to(device)
        if type(targets[0]) == list:
            targets = [{k: v.to(device) if type(v) == torch.tensor else v
                        for k, v in t.items() if k != 'filename'}
                       for target in targets for t in target]
        in_targets = targets if (args.dsgg_task != 'sgdet' or args.use_matched_query) else None
        if 'cur_idx' in targets[0]:
            outputs = model(samples, targets=in_targets, cur_idx=targets[0]['cur_idx'].item())
        else:
            outputs = model(samples, targets=in_targets)
        if len(targets) > 1 and args.dsgg_task == 'sgdet' and args.dataset_file == 'multi':
            targets = [targets[0]]
        orig_target_sizes = torch.stack([t['orig_size'] for t in targets], dim=0)
        if args.dsgg_task == 'sgdet':
            results = postprocessors['dsgg'](outputs, orig_target_sizes)
        else:
            cur_idx = 0
            if args.dataset_file == 'multi':
                cur_idx = targets[0]['cur_idx']
                targets = [targets[cur_idx]]
            if args.seq_sort:
                results = postprocessors['dsgg'](outputs, targets, cur_idx)
            else:
                results = postprocessors['dsgg'](outputs, targets)
        if len(results) != len(targets):
            raise ValueError('Prediction/target count mismatch; refusing to save misassociated predictions')
        for target, prediction in zip(targets, results):
            if 'img_path' in target:
                identity = ('img_path', json.dumps(jsonable(target['img_path']), sort_keys=True))
            elif 'image_id' in target:
                identity = ('image_id', json.dumps(jsonable(target['image_id']), sort_keys=True))
            elif sample_position < len(sampler_indices):
                identity = ('dataset_index', str(sampler_indices[sample_position]))
            else:
                raise ValueError('Cannot reliably identify evaluation sample')
            records.append((identity, _cpu_tree(target), _cpu_tree(prediction)))
            sample_position += 1
    logger.synchronize_between_processes()
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    if distributed:
        gathered = [None] * torch.distributed.get_world_size() if utils.is_main_process() else None
        torch.distributed.gather_object(records, gathered, dst=0)
    else:
        gathered = [records]
    del records
    payload = [None]
    if utils.is_main_process():
        try:
            directory = Path(args.logs_dir)
            log_file = str(directory / f'epoch_{epoch + 1}_{args.dsgg_task}_eval.txt')
            evaluators = {
                constraint: BasicSceneGraphEvaluator(
                    args=args, mode=args.dsgg_task, iou_threshold=0.5,
                    model_version=args.pretrained, save_file=log_file,
                    constraint=constraint, nms_filter=args.use_nms_filter)
                for constraint in ('with', 'no')
            }
            destination = Path(args.predictions_dir) / f'predictions_epoch_{epoch + 1}.json'
            if destination.exists():
                raise FileExistsError('Predictions for this epoch already exist: ' + str(destination))
            temporary = destination.with_name(destination.name + '.tmp')
            seen = set()
            count = 0
            with temporary.open('w', encoding='utf-8') as handle:
                handle.write('{"epoch": ' + str(epoch + 1) + ', "task": ' + json.dumps(args.dsgg_task) + ', "predictions": [\n')
                for rank_records in gathered:
                    for identity, target, prediction in rank_records:
                        if identity in seen:
                            continue  # DistributedSampler pads its tail with duplicate samples.
                        seen.add(identity)
                        for evaluator in evaluators.values():
                            evaluator.evaluate_scene_graph([target], [prediction])
                        record = {'sample_key': list(identity), 'prediction': jsonable(prediction)}
                        for key in ('image_id', 'img_path', 'orig_size'):
                            if key in target:
                                record[key] = jsonable(target[key])
                        if count:
                            handle.write(',\n')
                        json.dump(record, handle, ensure_ascii=False, allow_nan=False)
                        count += 1
                handle.write('\n]}\n')
            os.replace(temporary, destination)
            stats = {constraint: _collect_evaluator_metrics(evaluator)
                     for constraint, evaluator in evaluators.items()}
            payload[0] = {'stats': stats}
            print('[EXPERIMENT] Saved predictions:', destination, 'samples=', count)
        except Exception as error:
            payload[0] = {'error': type(error).__name__ + ': ' + str(error)}
    if distributed:
        torch.distributed.broadcast_object_list(payload, src=0)
    if 'error' in payload[0]:
        raise RuntimeError(payload[0]['error'])
    return payload[0]['stats']
