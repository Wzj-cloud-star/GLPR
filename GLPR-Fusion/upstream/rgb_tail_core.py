import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

import evaluate_rgb_coord as old


PARAMS = {'batch_size': 4, 'head_lr': 1e-3, 'tail_lr': 1e-5,
          'weight_decay': 1e-3, 'dropout': 0.5,
          'max_epochs': 40, 'patience': 8, 'min_epochs': 8, 'seed': 42}
CACHE_NAME = 'rgb_layer3_v1'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def checkpoint_path(root):
    return root / 'models/torch_hub/checkpoints/r2plus1d_18-91a641e6.pth'


def pretrained(root):
    path = checkpoint_path(root)
    if not path.is_file():
        raise FileNotFoundError(f'Pretrained checkpoint missing: {path}')
    model = r2plus1d_18(weights=None)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model


def context(root):
    meta, arrays, splits, hashes, _, _ = old.load_inputs(root)
    folds_path = root / 'dataset/metadata/folds.csv'
    rows = pd.read_csv(folds_path, dtype={'sample_id': str})
    if rows.sample_id.duplicated().any() or set(rows.sample_id) != set(meta.sample_id):
        raise ValueError('folds.csv sample IDs mismatch')
    rows = rows.set_index('sample_id').loc[meta.sample_id].reset_index()
    for key in ['label', 'fold']:
        values = pd.to_numeric(rows[key], errors='raise')
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f'Non-integer folds.csv field: {key}')
        rows[key] = values.astype(int)
    if not np.array_equal(rows.label, meta.label) or not np.array_equal(rows.fold, meta.fold):
        raise ValueError('folds.csv labels/folds mismatch')
    if rows.video_path.isna().any() or not all(Path(p).is_file() for p in rows.video_path):
        raise FileNotFoundError('Original video path is missing')
    audit = pd.read_csv(root / 'dataset/features/rgb_coord_v1/input_audit.csv',
                        dtype={'sample_id': str}).set_index('sample_id')
    if audit.index.duplicated().any() or set(audit.index) != set(meta.sample_id):
        raise ValueError('RGB source audit IDs mismatch')
    hashes.update(folds_sha256=old.sha256(folds_path), checkpoint_sha256=old.sha256(checkpoint_path(root)))
    return meta, rows, arrays['rgb'], splits, hashes, audit


def cache_spec(hashes):
    spec = {'version': CACHE_NAME, **hashes, 'prefix': 'stem,layer1,layer2,layer3',
            'prefix_dtype': 'float32', 'indices': 'saved RGB NPZ indices; unchanged',
            'transform': str(R2Plus1D_18_Weights.KINETICS400_V1.transforms()),
            'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
            'replay_max_abs': 0.005, 'replay_max_relative_l2': 0.001}
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return spec, signature


def selected_frames(path, indices, expected_frames, expected_fps):
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    selected, needed, number = {}, set(indices.ravel().tolist()), 0
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open video: {path}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if number in needed:
                selected[number] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            number += 1
    finally:
        cap.release()
    if number != expected_frames or not np.isclose(fps, expected_fps) or set(selected) != needed:
        raise ValueError(f'Video frame count/FPS changed: {path.name}')
    return selected


def validate_arrays(prefix, embeddings, reference, spec):
    if (prefix.shape != (len(reference), 256, 4, 14, 14)
            or prefix.dtype != np.float32 or embeddings.shape != reference.shape
            or not np.isfinite(prefix).all() or not np.isfinite(embeddings).all()):
        raise ValueError('Invalid prefix cache shapes/dtypes/values')
    delta = embeddings.astype(float) - reference.astype(float)
    absolute = float(np.abs(delta).max())
    relative = float((np.linalg.norm(delta, axis=1) /
                      np.maximum(np.linalg.norm(reference.astype(float), axis=1), 1e-12)).max())
    if absolute > spec['replay_max_abs'] or relative > spec['replay_max_relative_l2']:
        raise ValueError(f'RGB feature replay failed: abs={absolute:.6g}, relative={relative:.6g}')
    return absolute, relative


def prepare(root, device):
    meta, rows, means, _, hashes, audit = context(root)
    spec, signature = cache_spec(hashes)
    directory = root / 'dataset/features' / CACHE_NAME
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'config.json'
    expected_config = {**spec, 'signature': signature}
    if config_path.exists():
        if old.read_json(config_path) != expected_config:
            raise ValueError('Existing prefix cache configuration differs')
    else:
        if any(directory.glob('*.npz')):
            raise ValueError('Prefix files exist without a cache configuration')
        old.write_json(config_path, expected_config)
    seed_all(PARAMS['seed'])
    model = pretrained(root).eval().to(device)
    prefix_net = nn.Sequential(model.stem, model.layer1, model.layer2, model.layer3).eval()
    tail = nn.Sequential(model.layer4, model.avgpool, nn.Flatten(1)).eval()
    transform = R2Plus1D_18_Weights.KINETICS400_V1.transforms()
    records = []
    for i, row in enumerate(rows.itertuples(index=False)):
        source = root / 'dataset/features/rgb_r2plus1d18' / f'{row.sample_id}.npz'
        digest = old.sha256(source)
        if digest != audit.loc[row.sample_id, 'rgb_sha256']:
            raise ValueError(f'Original RGB cache changed: {row.sample_id}')
        with np.load(source, allow_pickle=False) as z:
            if (str(z['sample_id'].item()) != row.sample_id or int(z['label']) != int(row.label)
                    or int(z['fold']) != int(row.fold) or not np.array_equal(z['video_feature'], means[i])):
                raise ValueError('Original RGB identities/means mismatch')
            indices, reference = z['sample_frame_indices'].astype(np.int64), z['clip_features'].astype(np.float32)
            frame_count, fps = int(z['decoded_frames']), float(z['fps'])
        if (indices.shape != (len(reference), 16) or not 1 <= len(indices) <= 5
                or indices.min() < 0 or indices.max() >= frame_count or reference.shape != (len(indices), 512)):
            raise ValueError('Invalid saved frame indices/features')
        video_stat = Path(row.video_path).stat()
        path = directory / f'{row.sample_id}.npz'
        reused = path.is_file()
        if reused:
            with np.load(path, allow_pickle=False) as z:
                if (z['signature'].item() != signature or z['source_sha256'].item() != digest
                        or z['sample_id'].item() != row.sample_id or int(z['label']) != int(row.label)
                        or int(z['fold']) != int(row.fold) or not np.array_equal(z['indices'], indices)
                        or int(z['video_size']) != video_stat.st_size or int(z['video_mtime_ns']) != video_stat.st_mtime_ns):
                    raise ValueError(f'Existing prefix cache source mismatch: {row.sample_id}')
                prefix, embeddings = z['prefix'], z['embeddings']
        else:
            frames = selected_frames(row.video_path, indices, frame_count, fps)
            pp, ee = [], []
            with torch.inference_mode():
                for start in range(0, len(indices), 2):
                    clips = [transform(torch.from_numpy(np.stack([frames[int(j)] for j in ix])).permute(0, 3, 1, 2))
                             for ix in indices[start:start + 2]]
                    p = prefix_net(torch.stack(clips).to(device))
                    e = tail(p)
                    pp.append(p.cpu().numpy().copy())
                    ee.append(e.cpu().numpy().copy())
            del frames
            prefix, embeddings = np.concatenate(pp), np.concatenate(ee)
            validate_arrays(prefix, embeddings, reference, spec)
            temporary = path.with_suffix('.npz.tmp')
            with temporary.open('wb') as f:
                np.savez_compressed(f, prefix=prefix, embeddings=embeddings, signature=signature,
                                    source_sha256=digest, sample_id=row.sample_id, label=int(row.label),
                                    fold=int(row.fold), indices=indices, video_size=video_stat.st_size,
                                    video_mtime_ns=video_stat.st_mtime_ns)
            temporary.replace(path)
        absolute, relative = validate_arrays(prefix, embeddings, reference, spec)
        records.append({'sample_id': row.sample_id, 'label': int(row.label), 'fold': int(row.fold),
                        'clips': len(indices), 'cache_sha256': old.sha256(path),
                        'max_absolute_error': absolute, 'max_relative_l2_error': relative})
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f'PREFIX {i + 1}/{len(rows)}: {row.sample_id}; reused={reused}', flush=True)
    pd.DataFrame(records).to_csv(directory / 'index.csv', index=False)
    shutil.copy2(Path(__file__).resolve(), directory / 'source_snapshot.py')
    old.write_json(directory / 'complete.json', {'complete': True, 'samples': len(meta),
                                                'index_sha256': old.sha256(directory / 'index.csv')})
    print('PREFIX CACHE COMPLETE:', directory, flush=True)
    print('Max feature absolute error:', max(r['max_absolute_error'] for r in records), flush=True)
    print('Max feature relative L2 error:', max(r['max_relative_l2_error'] for r in records), flush=True)


def load_cache(root):
    meta, rows, _, splits, hashes, _ = context(root)
    directory = root / 'dataset/features' / CACHE_NAME
    spec, signature = cache_spec(hashes)
    if old.read_json(directory / 'config.json') != {**spec, 'signature': signature}:
        raise ValueError('Prefix cache configuration changed')
    complete = old.read_json(directory / 'complete.json')
    if not complete.get('complete') or complete['index_sha256'] != old.sha256(directory / 'index.csv'):
        raise ValueError('Prefix cache is incomplete or index changed')
    index = pd.read_csv(directory / 'index.csv', dtype={'sample_id': str})
    if (index.sample_id.duplicated().any() or not np.array_equal(index.sample_id, meta.sample_id)
            or not np.array_equal(index.label, meta.label) or not np.array_equal(index.fold, meta.fold)):
        raise ValueError('Prefix cache index IDs mismatch')
    cache = []
    for row in index.itertuples(index=False):
        path = directory / f'{row.sample_id}.npz'
        if old.sha256(path) != row.cache_sha256:
            raise ValueError(f'Prefix file changed: {row.sample_id}')
        with np.load(path, allow_pickle=False) as z:
            if (z['signature'].item() != signature or z['sample_id'].item() != row.sample_id
                    or int(z['label']) != int(row.label) or int(z['fold']) != int(row.fold)):
                raise ValueError('Prefix cache metadata mismatch')
            cache.append((torch.from_numpy(z['prefix']), torch.from_numpy(z['embeddings'])))
    return meta, cache, splits, {**hashes, 'prefix_signature': signature, 'prefix_index_sha256': complete['index_sha256']}


class TailNet(nn.Module):
    def __init__(self, root, variant):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(PARAMS['dropout']), nn.Linear(512, 3))
        self.layer4 = pretrained(root).layer4 if variant == 'layer4' else None
        self.pool = nn.AdaptiveAvgPool3d(1)

    def train(self, mode=True):
        super().train(mode)
        if self.layer4 is not None:
            for m in self.layer4.modules():
                if isinstance(m, nn.BatchNorm3d):
                    m.eval()
        return self

    def forward(self, x, counts):
        if self.layer4 is not None:
            x = self.pool(self.layer4(x)).flatten(1)
        vectors = torch.stack([part.mean(0) for part in x.split(counts, dim=0)])
        return self.head(vectors)


class PatientDataset(Dataset):
    def __init__(self, cache, labels, indices, variant):
        self.cache, self.labels, self.indices = cache, labels, list(indices)
        self.branch = 0 if variant == 'layer4' else 1

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = self.indices[item]
        return self.cache[i][self.branch], int(self.labels[i])


def collate(batch):
    return (torch.cat([x for x, _ in batch]), [len(x) for x, _ in batch],
            torch.tensor([y for _, y in batch], dtype=torch.long))


def loader(cache, labels, indices, variant, device, shuffle=False, seed=42):
    return DataLoader(PatientDataset(cache, labels, indices, variant), batch_size=PARAMS['batch_size'],
                      shuffle=shuffle, num_workers=0, collate_fn=collate,
                      pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(seed))


def new_model(root, variant, device, seed):
    seed_all(seed)
    model = TailNet(root, variant).to(device)
    seed_all(seed + 1)
    return model


def optimizer(model):
    groups = [{'params': model.head.parameters(), 'lr': PARAMS['head_lr']}]
    if model.layer4 is not None:
        groups.append({'params': model.layer4.parameters(), 'lr': PARAMS['tail_lr']})
    return torch.optim.AdamW(groups, weight_decay=PARAMS['weight_decay'])


def weights(labels, indices, device):
    count = np.bincount(labels[indices], minlength=3)
    if (count == 0).any():
        raise ValueError('Training subset is missing a class')
    return torch.tensor(len(indices) / (3 * count), dtype=torch.float32, device=device)


def train_epoch(model, batches, opt, class_weights, device):
    model.train()
    total, denominator = 0.0, 0.0
    for x, counts, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        logits = model(x, counts)
        loss = nn.functional.cross_entropy(logits, y, weight=class_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        weight = float(class_weights[y].sum().item())
        total += float(loss.item()) * weight
        denominator += weight
    return total / denominator


@torch.no_grad()
def evaluate(model, batches, class_weights, device):
    model.eval()
    labels, probabilities, total, denominator = [], [], 0.0, 0.0
    for x, counts, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x, counts)
        probs = logits.softmax(1)
        if not torch.isfinite(probs).all():
            raise FloatingPointError('Non-finite validation probabilities')
        total += float(nn.functional.cross_entropy(logits, y, weight=class_weights, reduction='sum').item())
        denominator += float(class_weights[y].sum().item())
        labels.extend(y.cpu().tolist())
        probabilities.extend(probs.cpu().tolist())
    probs = np.asarray(probabilities)
    result = old.metrics(np.asarray(labels), probs.argmax(1))
    result['loss'] = total / denominator
    return result, probs


def smoke(root, device):
    meta, cache, splits, hashes = load_cache(root)
    labels = meta.label.to_numpy()
    tr, va = splits[0, 0]
    print(f'SMOKE: train={len(tr)}, val={len(va)}; outer fold 0 excluded from training/validation', flush=True)
    out = root / 'results/rgb_tail_v1' / ('smoke_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__).resolve(), out / 'source_snapshot.py')
    shutil.copy2(Path(old.__file__).resolve(), out / 'evaluation_helper_snapshot.py')
    old.write_json(out / 'config.json', {**hashes, 'params': PARAMS,
                                        'train_ids': meta.iloc[tr].sample_id.tolist(),
                                        'val_ids': meta.iloc[va].sample_id.tolist(),
                                        'outer_test_evaluated': False})
    a = new_model(root, 'frozen', device, 42).eval()
    b = new_model(root, 'layer4', device, 42).eval()
    counts = [1, len(cache[tr[1]][0])]
    with torch.no_grad():
        pa = a(torch.cat([cache[tr[0]][1][:1], cache[tr[1]][1]]).to(device), counts)
        pb = b(torch.cat([cache[tr[0]][0][:1], cache[tr[1]][0]]).to(device), counts)
    if not torch.allclose(pa, pb, rtol=2e-4, atol=2e-4):
        raise ValueError('Frozen/layer4 initial outputs mismatch')
    print('PASS initial outputs: same head, single/multiple clips agree', flush=True)
    del a, b
    history = []
    for variant in ['frozen', 'layer4']:
        model = new_model(root, variant, device, 42)
        opt = optimizer(model)
        w = weights(labels, tr, device)
        train_batches = loader(cache, labels, tr, variant, device, True, 44)
        val_batches = loader(cache, labels, va, variant, device)
        head_before = model.head[-1].weight.detach().clone()
        bn_before = {n: v.detach().clone() for n, v in model.named_buffers()}
        tail_before = next(model.layer4.parameters()).detach().clone() if model.layer4 is not None else None
        for epoch in range(1, 3):
            loss = train_epoch(model, train_batches, opt, w, device)
            result, _ = evaluate(model, val_batches, w, device)
            history.append({'variant': variant, 'epoch': epoch, 'train_loss': loss, **result})
            print(f'{variant} epoch={epoch}: loss={loss:.4f} val_F1={result["macro_f1"]:.4f} '
                  f'val_acc={result["accuracy"]:.4f} pred={result["predicted_counts"]}', flush=True)
        if torch.equal(head_before, model.head[-1].weight):
            raise ValueError('Scoring head did not update')
        if any(not torch.equal(bn_before[n], v) for n, v in model.named_buffers()):
            raise ValueError('BatchNorm running statistics changed')
        if tail_before is not None and torch.equal(tail_before, next(model.layer4.parameters())):
            raise ValueError('Layer4 did not update')
        print(f'PASS {variant}: finite loss/gradients, parameter updates, frozen BN statistics', flush=True)
        del model, opt
    old.write_json(out / 'smoke_history.json', history)
    old.write_json(out / 'complete.json', {'complete': True, 'outer_test_evaluated': False})
    print('SMOKE COMPLETE: inner training/validation only. Output:', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=old.ROOT)
    parser.add_argument('--stage', choices=['prepare', 'smoke', 'prepare_smoke'], default='prepare_smoke')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    torch.set_num_threads(4)
    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    print('Device:', device, torch.cuda.get_device_name(0) if device.type == 'cuda' else '', flush=True)
    if args.stage in ['prepare', 'prepare_smoke']:
        prepare(args.root, device)
    if args.stage in ['smoke', 'prepare_smoke']:
        smoke(args.root, device)