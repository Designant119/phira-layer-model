"""Shared, restartable optimizer state for local, trusted training checkpoints."""

import os
from numbers import Integral
from pathlib import Path
import random
import tempfile
import warnings

import numpy as np
import torch


def read_resume(path, steps, finetune=False):
    if steps <= 0:
        raise ValueError('steps must be positive')
    if path is None:
        if finetune:
            raise ValueError('fine-tuning requires a checkpoint')
        return None
    if not Path(path).is_file():
        raise FileNotFoundError(f'resume checkpoint not found: {path}')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(ck, dict) or not {'state', 'ema', 'step'} <= ck.keys():
        raise ValueError('expected a training checkpoint with state, ema and step')
    if any(not isinstance(ck[k], dict) for k in ('state', 'ema')):
        raise ValueError('expected model and EMA state dictionaries')
    if isinstance(ck['step'], bool) or not isinstance(ck['step'], Integral):
        raise ValueError('checkpoint start_step must be an integer')
    start = int(ck['step'])
    if start < 0 or steps <= start:
        raise ValueError(f'steps ({steps}) must exceed start_step ({start})')
    if 'training' in ck and not finetune:
        fields = {'optimizer', 'scheduler', 'best', 'config', 'numpy_rng', 'python_rng', 'torch_rng', 'cuda_rng'}
        state = ck['training']
        if not isinstance(state, dict) or any(state.get(key) is None for key in fields):
            raise ValueError('incomplete restart state, use an explicit warm start')
        if (not isinstance(state['config'], dict) or not isinstance(state['optimizer'], dict)
                or not {'state', 'param_groups'} <= state['optimizer'].keys()
                or not isinstance(state['scheduler'], dict)
                or not {'T_max', 'last_epoch', 'eta_min'} <= state['scheduler'].keys()):
            raise ValueError('invalid restart metadata, use an explicit warm start')
    if 'training' not in ck and not finetune:
        warnings.warn(
            'Legacy checkpoint has no optimizer/RNG state. Warm-starting weights '
            'and EMA with a fresh optimizer and cosine schedule.',
            stacklevel=2,
        )
    return ck


def optimizer_state(opt, sched, best, config):
    return dict(
        optimizer=opt.state_dict(),
        scheduler=sched.state_dict(),
        best=best,
        config=config,
        python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_training(state, opt, sched, steps, start, config):
    if state['config'] != config:
        changed = sorted(
            k for k in state['config'].keys() | config.keys() if state['config'].get(k) != config.get(k)
        )
        raise ValueError(f'resume configuration changed: {changed}. Use a warm start for a new run.')
    opt.load_state_dict(state['optimizer'])
    sched.load_state_dict(state['scheduler'])
    # Keep the exact saved schedule on interruption. For an extension, keep
    # the current LR and start a new decay from there, never cycle past eta_min.
    if steps - start > sched.T_max - sched.last_epoch:
        for group in opt.param_groups:
            group['initial_lr'] = group['lr']
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps - start, eta_min=sched.eta_min)
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return sched, state['best']


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
