import argparse
import csv
import json
import logging
import math
from pathlib import Path
import random
import shutil
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from models.metrics import SSIM, NMI
from data.video_dataset import VideoDataset
from models.lmmca_model import LMMCAModel
ROOT = Path(__file__).resolve().parents[1]

def evaluate(model, loader, max_batches=None):
    model.eval()
    rows = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            model.set_input(batch)
            pred = model.forward().cpu().numpy()[0]
            target = model.video.cpu().numpy()[0]
            mse = float(np.mean((pred - target) ** 2))
            ssim_metric, nmi_metric = (SSIM(model.opt).to(model.device), NMI(model.opt).to(model.device))
            for j in range(model.video.shape[1]):
                a, b = (model.video_pred[:, j:j + 1], model.video[:, j:j + 1])
                ssim_metric.update(a, b)
                nmi_metric.update(a, b)
            ssim, nmi = (float(ssim_metric.compute()), float(nmi_metric.compute()))
            rows.append({'sample': str(batch['video_path'][0]), 'mse': mse, 'ssim': ssim, 'nmi': nmi})
            if max_batches and i + 1 >= max_batches:
                break
    result = {k: float(np.mean([x[k] for x in rows])) for k in ['mse', 'ssim', 'nmi']}
    result['psnr_m'] = -10 * math.log10(max(result['mse'], 1e-15))
    return (result, rows)

def run(phase):
    p = argparse.ArgumentParser(description='LMMCA ' + phase)
    p.add_argument('--config', default=str(ROOT / 'configs/standard.json'))
    p.add_argument('--data_dirname', required=True)
    p.add_argument('--results_dirname', default='results')
    p.add_argument('--name', default='LMMCA')
    p.add_argument('--secondary_dirname', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--random_seed', type=int, default=3402)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--stop_epoch', type=int, default=None)
    p.add_argument('--save_epoch_freq', type=int, default=10)
    p.add_argument('--load_epoch', default='best')
    p.add_argument('--max_batches', type=int, default=None)
    p.add_argument('--no_augmentation', action='store_true')
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    config.update(vars(args))
    config.update(is_train=phase == 'train', phase=phase, current_iteration=0, current_epoch=0)
    opt = SimpleNamespace(**config)
    if opt.grad_accum < 1 or args.save_epoch_freq < 1:
        raise ValueError('Positive grad_accum and save_epoch_freq required')
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_seed)
    logging.basicConfig(level=logging.INFO)
    run_dir = Path(args.results_dirname) / args.name / args.secondary_dirname
    ckpts = run_dir / 'train/checkpoints'
    output = run_dir / phase
    output.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(VideoDataset(args.data_dirname, phase == 'train' and (not args.no_augmentation)), batch_size=1, shuffle=phase == 'train', num_workers=args.num_workers)
    opt.iters_per_epoch = len(loader)
    opt.warmup_iters = int(opt.epochs_num * len(loader) * opt.warmup_percentage)
    model = LMMCAModel(opt)
    if phase == 'train':
        if ckpts.exists() and any(ckpts.glob('*.pth')):
            raise FileExistsError('Choose a new secondary_dirname')
        (run_dir / 'config.json').write_text(json.dumps(vars(opt), indent=2))
        model.set_optimizers()
        model.train()
        end = opt.epochs_num - 1 if args.stop_epoch is None else min(args.stop_epoch, opt.epochs_num - 1)
        for epoch in range(end + 1):
            opt.current_epoch = epoch
            for i, batch in enumerate(loader):
                opt.current_iteration += 1
                model.set_input(batch)
                model.optimize_parameters()
                print(json.dumps({'epoch': epoch, 'iteration': opt.current_iteration, 'loss': float(model.loss_main), 'basis_ready': bool(model.net_basis.ready.item())}), flush=True)
                if args.max_batches and i + 1 >= args.max_batches:
                    break
            if epoch % args.save_epoch_freq == 0:
                model.save(ckpts / (str(epoch) + '.pth'))
        if opt.current_iteration % opt.grad_accum:
            model.step()
        saved = model.save(ckpts / 'last.pth')
        if not saved:
            logging.warning('No checkpoint saved: Oja bootstrap has not collected enough valid samples yet.')
    elif phase == 'val':
        paths = sorted([x for x in ckpts.glob('*.pth') if x.stem != 'best'])
        if not paths:
            raise FileNotFoundError('No trained checkpoints in ' + str(ckpts))
        records = []
        for path in paths:
            model.load(path)
            metrics, _ = evaluate(model, loader, args.max_batches)
            records.append({'checkpoint': path.name, **metrics})
            print(records[-1], flush=True)
        with (output / 'metrics.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
        best = max(records, key=lambda row: row['ssim'])
        shutil.copy2(ckpts / best['checkpoint'], ckpts / 'best.pth')
        (output / 'best.json').write_text(json.dumps(best, indent=2))
    else:
        model.load(ckpts / (args.load_epoch + '.pth'))
        metrics, rows = evaluate(model, loader, args.max_batches)
        (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        with (output / 'per_sample.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(json.dumps(metrics, indent=2))
