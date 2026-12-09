import argparse
import time
import datetime
import random
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

import datasets
from datasets import build_dataset
from models import build_model
import os
import pdb
from tqdm import tqdm

import util.misc as utils

from torch.utils.tensorboard import SummaryWriter


from util.arg_parser import get_dsgg_args_parser
from engine import train_one_epoch, evaluate_dsgg, log_epoch_metrics
from util.experiment import setup_experiment, save_config


def main(args):
    start_time = time.time()    
    if not args.dataset_file == 'single' or args.dataset_file == 'multi':
        AssertionError('No support for this dataset')

    utils.init_distributed_mode(args)
    args.global_step = 0
    args.global_step_origin = 'new_run'
    setup_experiment(args)
    if args.eval_epoch <= 0:
        raise ValueError("eval_epoch must be positive")
    print("git:\n  {}\n".format(utils.get_sha()))
    print(args)

    assert args.dsgg_task in ['sgdet', 'sgcls', 'predcls']

    device = torch.device(args.device)

    # TODO random
    random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


    model, criterion, postprocessors = build_model(args)
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n_parameters = sum(p.numel() for p in model.parameters())
    param_dicts = [
        {"params": [p for n, p in model_without_ddp.named_parameters() if p.requires_grad]},
        
    ]

    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    if args.lr_drop != 0:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    else:
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=1, factor=0.1, threshold=1e-1, threshold_mode="abs", min_lr=1e-4)

    dataset_train = build_dataset(image_set='train', args=args)
    dataset_val = build_dataset(image_set='val', args=args)

    if args.distributed:
        sampler_train = DistributedSampler(dataset_train)
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
    else:
        from util.resumable_sampler import ResumableRandomSampler
        sampler_train = ResumableRandomSampler(
            dataset_train, seed=args.seed
        )
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)

    data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn, num_workers=args.num_workers, pin_memory=False)
    data_loader_val = DataLoader(dataset_val, args.batch_size, sampler=sampler_val,
                                 drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers, pin_memory=False)
    current_epoch = 0
    output_dir = Path(args.output_dir)
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            args.resume = os.path.join(args.output_path, args.resume)
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        if not args.eval:
            args.global_step = int(checkpoint.get('global_step', 0))
            args.global_step_origin = ('restored' if 'global_step' in checkpoint
                                       else 'legacy_checkpoint_prior_updates_unknown')
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
         
            if 'step_in_epoch' in checkpoint:
                args.start_epoch = checkpoint['epoch']
                args.resume_step = checkpoint['step_in_epoch']
                args.resume_loss_sum = checkpoint.get('epoch_loss_sum', 0.0)
                args.resume_loss_count = checkpoint.get('epoch_loss_count', 0)
                print(
                    f"[UNO RESUME] Step checkpoint detected: "
                    f"epoch={args.start_epoch}, step={args.resume_step}"
                )
            else:
                args.start_epoch = checkpoint['epoch'] + 1
                args.resume_step = 0
            # if args.start_epoch >= args.lr_drop:
            # optimizer.param_groups[0]['lr'] *= 0.1 # TODO: mannual learning rate drop
            # optimizer.param_groups[1]['lr'] *= 0.1

    elif args.pretrained:
        args.pretrained = os.path.join(args.output_path, args.pretrained)
        checkpoint = torch.load(args.pretrained, map_location='cpu')
        if args.eval:
            current_epoch = checkpoint.get('epoch', 0)
            model_without_ddp.load_state_dict(checkpoint['model'], strict=False)

    if utils.is_main_process():
        save_config(args)
    if args.eval:
        if not (args.resume or args.pretrained):
            raise ValueError("Evaluation requires --resume or --pretrained")
        if args.resume:
            current_epoch = checkpoint.get('epoch', 0)
        test_stats = evaluate_dsgg(
            args.dataset_file, model, current_epoch, postprocessors,
            data_loader_val, device, args)
        log_epoch_metrics(args, current_epoch, validation_stats=test_stats, phase='eval')
        return

    writer = SummaryWriter(str(Path(args.logs_dir) / 'tensorboard')) if utils.is_main_process() else None
    def save_step_checkpoint(epoch, completed_step, epoch_loss_sum, epoch_loss_count):
        # Save checkpoint after a completed optimizer update.
        checkpoint_path = Path(args.checkpoints_dir) / 'checkpoint_latest.pth'
        temporary_path = Path(args.checkpoints_dir) / 'checkpoint_latest.pth.tmp'

        checkpoint = {
            'model': model_without_ddp.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'epoch': epoch,
            'step_in_epoch': completed_step,
            'global_step': args.global_step,
            'epoch_loss_sum': epoch_loss_sum,
            'epoch_loss_count': epoch_loss_count,
            'args': args,
        }

        if utils.is_main_process():
            numbered = Path(args.checkpoints_dir) / f'checkpoint_step_{args.global_step:09d}.pth'
            if numbered.exists():
                raise FileExistsError('Step checkpoint already exists: ' + str(numbered))
            numbered_tmp = numbered.with_name(numbered.name + '.tmp')
            torch.save(checkpoint, numbered_tmp)
            os.replace(numbered_tmp, numbered)
            # Reuse the serialized bytes, avoiding a second model serialization.
            import shutil
            shutil.copyfile(numbered, temporary_path)
            os.replace(temporary_path, checkpoint_path)
            print(f"[UNO CHECKPOINT] Saved global_step={args.global_step}, "
                  f"epoch={epoch + 1}, step_in_epoch={completed_step}")

    for epoch in range(args.start_epoch, args.epochs):
        current_epoch = epoch
        sampler_train.set_epoch(epoch)

        # Resume from the saved position within the current epoch.
        resume_step = getattr(args, 'resume_step', 0) if epoch == args.start_epoch else 0

        if resume_step > 0:
            if args.distributed:
                raise RuntimeError(
                    "Step-level resume currently supports single GPU only"
                )

            start_index = resume_step * args.batch_size
            sampler_train.set_start_index(start_index)

            print(
                f"[UNO RESUME] Epoch {epoch}: "
                f"skip {resume_step} batches ({start_index} samples)"
            )

        if epoch != args.start_epoch:
            args.resume_loss_sum = 0.0
            args.resume_loss_count = 0

        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, lr_scheduler, device, epoch,
            args.clip_max_norm, args, writer,
            checkpoint_callback=save_step_checkpoint,
            start_step=resume_step)
        
        epoch_complete = bool(train_stats.pop('_epoch_complete', True))
        completed_step = int(train_stats.pop('_completed_step', 0))
        if not epoch_complete:
            already_saved = (Path(args.checkpoints_dir)
                             / f'checkpoint_step_{args.global_step:09d}.pth').exists()
            if not already_saved:
                save_step_checkpoint(epoch, completed_step,
                                     args.epoch_loss_sum, args.epoch_loss_count)
        elif utils.is_main_process():
            checkpoint = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'epoch': epoch,
                'epoch_number': epoch + 1,
                'global_step': args.global_step,
                'args': args,
            }
            # Epoch names are 1-based; the stored epoch remains 0-based for resume.
            for name in (f'checkpoint_epoch_{epoch + 1}.pth', 'checkpoint_latest.pth'):
                destination = Path(args.checkpoints_dir) / name
                temporary = destination.with_name(destination.name + '.tmp')
                torch.save(checkpoint, temporary)
                os.replace(temporary, destination)

        test_stats = None
        if epoch_complete and (epoch + 1) % args.eval_epoch == 0:
            test_stats = evaluate_dsgg(
                args.dataset_file, model, current_epoch, postprocessors,
                data_loader_val, device, args)
        log_epoch_metrics(args, epoch, train_stats, test_stats,
                          phase='train' if epoch_complete else 'train_partial',
                          epoch_complete=epoch_complete)

        log_stats = {'epoch': epoch,
                    'n_parameters': n_parameters,
                    'total_n_parameters': total_n_parameters,
                    **{f'train_{k}': v for k, v in train_stats.items()},
                     # **{f'test_with_{k}': v for k, v in test_with_stats.items()},
                     # **{f'test_semi_{k}': v for k, v in test_semi_stats.items()},
                     # **{f'test_no_{k}': v for k, v in test_no_stats.items()},
                    }

        if utils.is_main_process():
            with (Path(args.logs_dir) / f"{args.dsgg_task}_training_log.jsonl").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

        if not epoch_complete:
            print('[EXPERIMENT] Partial epoch saved; stopping without marking it complete.')
            break

    if writer is not None:
        writer.close()
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
    parser = argparse.ArgumentParser('OCDSG training and evaluation script', parents=[get_dsgg_args_parser()])
    parser.add_argument('--exp_name', default='final_train_AG_table1')
    parser.add_argument('--output_root', default='outputs')
    # Default validation is once per epoch; --eval_epoch N remains available.
    parser.set_defaults(eval_epoch=1)
    args = parser.parse_args()
    main(args)
