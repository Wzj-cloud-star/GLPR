import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import os
import shutil

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score,
    confusion_matrix, f1_score, mean_absolute_error,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = (Path(os.environ.get("GLPR_CODE_ROOT", str(Path(__file__).resolve().parents[2]))).expanduser().resolve() / 'Parkinson_Gait_Second')
RUNS = {
    'rgb': 'rgb_20261104_144629_133427',
    'rgb_coord': 'rgb_coord_20261104_144637_174458',
    'rgb_qcoord': 'rgb_qcoord_20261104_145252_505235',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def gamma_value(value):
    return 'scale' if str(value) == 'scale' else float(value)


def params(row):
    return float(row['alpha']), float(row['C']), gamma_value(row['gamma'])


def load_inputs(root):
    manifest = root / 'dataset/metadata/quality_gait_v1_manifest.csv'
    feature = root / 'dataset/features/rgb_coord_v1/features.npz'
    split = root / 'results/rgb_pose_inner3/inner_cv_splits.csv'
    meta = pd.read_csv(manifest, dtype={'sample_id': str})
    if len(meta) != 211 or meta.sample_id.isna().any() or meta.sample_id.duplicated().any():
        raise ValueError('Expected 211 unique sample IDs')
    for key, allowed in [('label', {0, 1, 2}), ('fold', set(range(5)))]:
        if meta[key].isna().any() or set(meta[key]) != allowed:
            raise ValueError(f'Invalid {key}')
        meta[key] = meta[key].astype(int)
    if meta.label.value_counts().sort_index().tolist() != [42, 80, 89]:
        raise ValueError('Class counts changed')
    meta = meta.sort_values('sample_id').reset_index(drop=True)
    config = read_json(feature.parent / 'config.json')
    hashes = {'manifest_sha256': sha256(manifest),
              'features_sha256': sha256(feature), 'inner_splits_sha256': sha256(split)}
    if config['manifest_sha256'] != hashes['manifest_sha256']:
        raise ValueError('Manifest changed since feature preparation')
    with np.load(feature, allow_pickle=False) as z:
        if (not np.array_equal(z['sample_id'].astype(str), meta.sample_id.to_numpy())
                or not np.array_equal(z['label'], meta.label.to_numpy())
                or not np.array_equal(z['fold'], meta.fold.to_numpy())
                or z['config_sha256'].item() != config['config_sha256']):
            raise ValueError('Feature identities/configuration mismatch')
        arrays = {key: z[key].astype(float) for key in ['rgb', 'coord', 'qcoord']}
    for key, width in [('rgb', 512), ('coord', 90), ('qcoord', 90)]:
        x = arrays[key]
        if x.shape != (211, width) or np.isinf(x).any():
            raise ValueError(f'Invalid feature array: {key}')
    if not np.isfinite(arrays['rgb']).all():
        raise ValueError('RGB features contain missing values')
    table = pd.read_csv(split, dtype={'sample_id': str})
    if (table.duplicated(['outer_fold', 'inner_fold', 'sample_id']).any()
            or set(table.role) != {'train', 'val'}
            or set(table.outer_fold) != set(range(5))
            or set(table.inner_fold) != set(range(3))):
        raise ValueError('Invalid inner split table')
    index = {sid: i for i, sid in enumerate(meta.sample_id)}
    labels = dict(zip(meta.sample_id, meta.label))
    splits = {}
    for outer in range(5):
        pool = set(meta.loc[meta.fold != outer, 'sample_id'])
        validation_ids = []
        for inner in range(3):
            part = table[(table.outer_fold == outer) & (table.inner_fold == inner)]
            if set(part.sample_id) != pool or not all(
                    labels.get(r.sample_id) == r.label for r in part.itertuples()):
                raise ValueError('Inner split membership/labels changed')
            ids = [sorted(part.loc[part.role == role, 'sample_id']) for role in ['train', 'val']]
            if not all(ids) or set(ids[0]) & set(ids[1]):
                raise ValueError('Invalid train/validation split')
            splits[outer, inner] = [np.array([index[s] for s in group]) for group in ids]
            validation_ids.extend(ids[1])
        if len(validation_ids) != len(pool) or set(validation_ids) != pool:
            raise ValueError('Each outer training sample must be validated exactly once')
    return meta, arrays, splits, hashes, manifest, split


def load_selections(root, mode, hashes):
    directory = root / 'results/rgb_coord_inner_study' / RUNS[mode]
    config = read_json(directory / 'config.json')
    if not read_json(directory / 'completion.json').get('complete'):
        raise ValueError(f'Incomplete inner study: {mode}')
    if config['mode'] != mode or config['class_weight'] != 'balanced' or config['kernel'] != 'rbf':
        raise ValueError('Unexpected inner study configuration')
    for key, value in hashes.items():
        if config[key] != value:
            raise ValueError(f'{mode}: input changed: {key}')
    choices = read_json(directory / 'selected_by_outer.json')
    if len(choices) != 5 or sorted(r['outer'] for r in choices) != list(range(5)):
        raise ValueError('Expected one selected configuration per outer fold')
    scores = pd.read_csv(directory / 'all_inner_scores.csv')
    for selected in choices:
        rows = scores.loc[scores.outer == selected['outer']].to_dict('records')
        def rank(row):
            a, c, g = params(row)
            return (round(float(row['mean_inner_F1']), 12),
                    round(float(row['mean_inner_acc']), 12),
                    -a, -c, -config['gammas'].index(g))
        best = max(rows, key=rank)
        if params(best) != params(selected) or not np.allclose(
                [best['mean_inner_F1'], best['mean_inner_acc']],
                [selected['mean_inner_F1'], selected['mean_inner_acc']], rtol=0, atol=1e-10):
            raise ValueError(f'{mode}: saved selection is inconsistent')
    return sorted(choices, key=lambda r: r['outer']), directory


def fit_predict(rgb, pose, y, train, test, choice):
    alpha, c, gamma = params(choice)
    scaler = StandardScaler().fit(rgb[train])
    xtr, xte = scaler.transform(rgb[train]), scaler.transform(rgb[test])
    bundle = {'rgb_scaler': scaler, 'pose_medians': None, 'pose_scaler': None, 'pose_factor': 0.0}
    if alpha > 0:
        if pose is None:
            raise ValueError('Nonzero pose weight without pose features')
        medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any()
                            else 0.0 for col in pose[train].T])
        def fill(x):
            missing = ~np.isfinite(x)
            return np.concatenate([np.where(missing, medians, x), missing.astype(float)], axis=1)
        ptr, pte = fill(pose[train]), fill(pose[test])
        pscaler = StandardScaler().fit(ptr)
        factor = alpha * np.sqrt(xtr.shape[1] / ptr.shape[1])
        xtr = np.concatenate([xtr, factor * pscaler.transform(ptr)], axis=1)
        xte = np.concatenate([xte, factor * pscaler.transform(pte)], axis=1)
        bundle.update(pose_medians=medians, pose_scaler=pscaler, pose_factor=float(factor))
    model = SVC(C=c, gamma=gamma, kernel='rbf', class_weight='balanced', cache_size=512)
    model.fit(xtr, y[train])
    if not np.array_equal(model.classes_, [0, 1, 2]):
        raise ValueError('Training split is missing a class')
    bundle.update(model=model, selected=choice)
    return model.predict(xte).astype(int), bundle


def metrics(y, pred):
    return {'n': len(y), 'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=[0, 1, 2], average='macro', zero_division=0)),
            'mae_discrete': float(mean_absolute_error(y, pred)),
            'qwk': float(cohen_kappa_score(y, pred, labels=[0, 1, 2], weights='quadratic')),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
            'predicted_counts': np.bincount(pred, minlength=3).tolist()}


def evaluate(root):
    meta, arrays, splits, hashes, manifest, split = load_inputs(root)
    selections, directories = {}, {}
    for mode in RUNS:
        selections[mode], directories[mode] = load_selections(root, mode, hashes)
    source_hashes = {sha256(d / 'source_snapshot.py') for d in directories.values()}
    if len(source_hashes) != 1:
        raise ValueError('The three inner studies used different source versions')
    out = root / 'results/rgb_coord_outer_evaluation' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__).resolve(), out / 'evaluation_source.py')
    shutil.copy2(manifest, out / 'manifest_snapshot.csv')
    shutil.copy2(split, out / 'inner_cv_splits.csv')
    for mode, directory in directories.items():
        shutil.copytree(directory, out / 'inner_records' / mode)
    write_json(out / 'frozen_selection.json', selections)
    write_json(out / 'config.json', {
        **hashes, 'inner_source_sha256': next(iter(source_hashes)),
        'sklearn_version': sklearn.__version__,
        'protocol': 'exploratory comparison on existing fixed outer folds; no outer-based selection',
        'selection_rule': 'saved per-outer inner selection, unchanged',
        'inner_directories': {k: str(v) for k, v in directories.items()},
    })
    print('Output:', out, flush=True)
    y, folds = meta.label.to_numpy(), meta.fold.to_numpy()
    pose_arrays = {'rgb': None, 'rgb_coord': arrays['coord'], 'rgb_qcoord': arrays['qcoord']}
    replay = []

    for mode, choices in selections.items():
        for choice in choices:
            values = []
            for inner in range(3):
                train, val = splits[choice['outer'], inner]
                pred, _ = fit_predict(arrays['rgb'], pose_arrays[mode], y, train, val, choice)
                f1 = float(f1_score(y[val], pred, labels=[0, 1, 2], average='macro', zero_division=0))
                acc = float(accuracy_score(y[val], pred))
                values.append([f1, acc])
                replay.append({'mode': mode, 'outer': choice['outer'], 'inner': inner,
                               'macro_f1': f1, 'accuracy': acc})
            if not np.allclose(np.mean(values, axis=0),
                               [choice['mean_inner_F1'], choice['mean_inner_acc']], rtol=0, atol=1e-9):
                raise ValueError(f'{mode} outer={choice["outer"]}: inner replay mismatch; stopped before outer testing')
        print(f'INNER REPLAY PASSED: {mode}', flush=True)
    pd.DataFrame(replay).to_csv(out / 'inner_replay.csv', index=False)
    comparison, predictions = [], {}
    for mode, choices in selections.items():
        directory = out / mode
        directory.mkdir()
        pred = np.full(len(meta), -1, dtype=int)
        fold_rows = []
        for choice in choices:
            outer = choice['outer']
            train, test = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
            p, bundle = fit_predict(arrays['rgb'], pose_arrays[mode], y, train, test, choice)
            pred[test] = p
            bundle.update(mode=mode, hashes=hashes,
                          train_ids=meta.iloc[train].sample_id.tolist(),
                          test_ids=meta.iloc[test].sample_id.tolist())
            joblib.dump(bundle, directory / f'outer_{outer}.joblib', compress=3)
            result = metrics(y[test], p)
            fold_rows.append({'outer': outer, **result})
            print(f'{mode} OUTER {outer}: accuracy={result["accuracy"]:.4f} '
                  f'macro_F1={result["macro_f1"]:.4f} pred={result["predicted_counts"]}', flush=True)
        if (pred < 0).any():
            raise ValueError('Incomplete OOF predictions')
        summary = metrics(y, pred)
        summary['complete_five_fold'] = True
        summary['fold_mean_std'] = {
            key: {'mean': float(np.mean([r[key] for r in fold_rows])),
                  'std': float(np.std([r[key] for r in fold_rows], ddof=1))}
            for key in ['accuracy', 'balanced_accuracy', 'macro_f1', 'mae_discrete', 'qwk']
        }
        write_json(directory / 'summary.json', summary)
        write_json(directory / 'fold_metrics.json', fold_rows)
        frame = meta[['sample_id', 'label', 'fold']].copy()
        frame['prediction'] = pred
        frame.to_csv(directory / 'oof_predictions.csv', index=False)
        predictions[mode] = pred
        comparison.append({'mode': mode, **{k: summary[k] for k in
                           ['accuracy', 'balanced_accuracy', 'macro_f1', 'mae_discrete', 'qwk']}})
        print(f'\n{mode} FINAL OOF SUMMARY\n{json.dumps(summary, ensure_ascii=False, indent=2)}', flush=True)
    paired = meta[['sample_id', 'label', 'fold']].copy()
    for mode, pred in predictions.items():
        paired[mode] = pred
    paired.to_csv(out / 'paired_oof_predictions.csv', index=False)
    rgb_correct = predictions['rgb'] == y
    for row in comparison:
        correct = predictions[row['mode']] == y
        row['correct_count'] = int(correct.sum())
        row['correct_when_rgb_wrong'] = int((correct & ~rgb_correct).sum())
        row['wrong_when_rgb_correct'] = int((~correct & rgb_correct).sum())
    table = pd.DataFrame(comparison)
    table.to_csv(out / 'comparison.csv', index=False)
    write_json(out / 'completion.json', {'complete': True, 'samples': len(meta),
                                        'modes': list(RUNS), 'outer_test_evaluated': True})
    print('\nTHREE-MODE OUTER COMPARISON', flush=True)
    print(table.to_string(index=False), flush=True)
    print('每人仅有一条OOF预测；三组参数均来自各自的内层记录。', flush=True)
    print('Output:', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    evaluate(parser.parse_args().root)