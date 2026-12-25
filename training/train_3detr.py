#!/usr/bin/env python3
"""Train and evaluate SLAM3R + 3DETR on the dataset made by arkit_dataset.py. Normally started by train.sh.

Restartable: progress is saved to <out>/last.pt; starting again with the same --out continues from there.
Outputs in <out>: log.csv, model.pt (final weights), results.json, RESULTS.md, per_class.csv, curves.png, predictions.png
"""
import argparse, csv, json, math, os, pickle, random, signal, sys, tarfile, time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'dataset_prep')]        # the slam3r package and arkit_dataset.py
from arkit_dataset import ARKIT_CLASSES, CLS2IDX, IMG_SIZE, NUM_CLASSES
from arkit_eval import evaluate_detections, evaluate_scenes
from slam3r_3detr import DEPTH_GRID, DetectionLoss, Detector, box_corners, flip_batch, load_slam3r

MAX_OBJ = 32
MODES = ('poses', 'images', 'lidar')                       # 'poses' is the headline: ARKit always provides them
stop = {'now': False}


# ---------------------------------------------------------------- data
class TarFiles:
    """Random access to the files of an uncompressed tar without unpacking it."""

    def __init__(self, path, cache_dir):
        self.path, st = str(path), os.stat(path)
        cache, key = Path(cache_dir) / f'{Path(path).stem}.index.pkl', (st.st_size, int(st.st_mtime))
        saved = pickle.load(open(cache, 'rb')) if cache.exists() else (None, None)
        if saved[0] == key:
            self.index = saved[1]
        else:
            with tarfile.open(path) as t:
                self.index = {m.name: (m.offset_data, m.size) for m in t}
            with open(f'{cache}.part', 'wb') as f:
                pickle.dump((key, self.index), f)
            os.replace(f'{cache}.part', cache)
        self.fd = {}

    def read(self, name):
        pid = os.getpid()
        if pid not in self.fd:
            self.fd[pid] = os.open(self.path, os.O_RDONLY)
        off, size = self.index[name]
        return np.frombuffer(os.pread(self.fd[pid], size, off), np.uint8)


def colour_jitter(ims, rng):
    """Same random brightness / contrast / saturation / tint for the 3 frames; sometimes greyscale or blur."""
    x = ims.astype(np.float32)
    if rng.random() < 0.8:
        x *= rng.uniform(0.6, 1.4)
        x = (x - x.mean()) * rng.uniform(0.6, 1.4) + x.mean()
        g = x @ np.array([0.299, 0.587, 0.114], np.float32)
        x = g[..., None] + (x - g[..., None]) * rng.uniform(0.6, 1.4)
        x *= np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    if rng.random() < 0.1:
        x = np.repeat((x @ np.array([0.299, 0.587, 0.114], np.float32))[..., None], 3, -1)
    if rng.random() < 0.1:
        s = rng.uniform(0.3, 1.2)
        x = np.stack([cv2.GaussianBlur(i, (0, 0), s) for i in x])
    return np.clip(x, 0, 255).astype(np.uint8)


class Triplets(Dataset):
    def __init__(self, data, split, cache_dir, train):
        with open(Path(data) / f'{split}.jsonl') as f:
            ents = [json.loads(l) for l in f]
        if 'T_ref_src' not in ents[0]:
            sys.exit('This dataset was built with the older scripts (no LiDAR depth / neighbour poses). '
                     "Run 'bash dataset_prep/arkit.sh build' again; nothing needs to be downloaded again.")
        self.train, self.files, N = train, TarFiles(Path(data) / f'images_{split}.tar', cache_dir), len(ents)
        # compact arrays instead of dicts: loader processes share them without copying
        self.paths = np.array([e['images'] + [e['depth']] for e in ents], dtype='S')
        self.geo = {k: np.array([e[k] for e in ents], np.float32) for k in ('K', 'K_src', 'T_ref_src', 'R_gc')}
        self.labels, self.box7 = np.full((N, MAX_OBJ), -1, np.int64), np.ones((N, MAX_OBJ, 7), np.float32)
        for i, e in enumerate(ents):
            for j, a in enumerate(e['3d_annotations'][:MAX_OBJ]):
                self.labels[i, j], self.box7[i, j] = CLS2IDX[a['class_name']], a['box7']
        self.entries = None if train else ents

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        names = [n.decode() for n in self.paths[i]]
        ims = np.stack([cv2.imdecode(self.files.read(n), cv2.IMREAD_COLOR)[:, :, ::-1] for n in names[:3]])
        if self.train:
            ims = colour_jitter(ims, random)
        depth = cv2.imdecode(self.files.read(names[3]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        d = {k: torch.from_numpy(v[i]) for k, v in self.geo.items()}
        return dict(d, images=torch.from_numpy(ims.copy()).permute(0, 3, 1, 2), depth=torch.from_numpy(depth),
                    labels=torch.from_numpy(self.labels[i]), box7=torch.from_numpy(self.box7[i]), index=i)

    def ground_truth(self):
        out = []
        for e in self.entries:
            R, an = np.array(e['R_gc']), e['3d_annotations']
            out.append(dict(labels=np.array([CLS2IDX[a['class_name']] for a in an], np.int64),
                            corners=np.array([np.array(a['corners_cam']) @ R.T for a in an]).reshape(-1, 8, 3),
                            box7=np.array([a['box7'] for a in an], np.float64).reshape(-1, 7)))
        return out


def repeat_factors(labels, t=0.08, cap=3.0):
    """Images with rare classes are shown more often (LVIS repeat-factor sampling): mAP counts every class equally."""
    has = np.stack([(labels == c).any(1) for c in range(NUM_CLASSES)], 1)
    r = np.where(has.any(0), np.clip(np.sqrt(t / np.maximum(has.mean(0), 1e-6)), 1, cap), 1)
    return np.maximum((has * r).max(1), 1), {ARKIT_CLASSES[c]: round(float(r[c]), 2) for c in range(NUM_CLASSES) if r[c] > 1}


class Stream:
    """Endless shuffled batches of indices; `start` samples are skipped, so training resumes mid-epoch."""

    def __init__(self, factors, batch, seed, start=0):
        self.f, self.batch, self.seed, self.start = factors, batch, seed, start

    def __iter__(self):
        epoch, skip = 0, self.start
        while True:
            rng = np.random.default_rng([self.seed, epoch])
            n = np.floor(self.f + rng.random(len(self.f))).astype(int)
            idx = rng.permutation(np.repeat(np.arange(len(self.f)), n))
            epoch += 1
            if skip >= len(idx):
                skip -= len(idx)
                continue
            idx, skip = idx[skip:], 0
            for i in range(0, len(idx) - self.batch + 1, self.batch):
                yield idx[i:i + self.batch].tolist()


def seed_worker(_):
    cv2.setNumThreads(0)
    random.seed(torch.initial_seed() % 2 ** 32)


def to_device(b, dev):
    b = {k: (v.to(dev, non_blocking=dev == 'cuda') if torch.is_tensor(v) else v) for k, v in b.items()}
    b['images'] = b['images'].float() / 127.5 - 1
    return b


# ---------------------------------------------------------------- model + optimiser
def build_model(a, dev):
    if a.tiny:                                             # small random networks, only for testing the code without a GPU
        from slam3r.models import Image2PointsModel
        from slam3r_3detr import patch_slam3r
        patch_slam3r()
        inf = float('inf')
        i2p = Image2PointsModel(img_size=[224, 224], enc_embed_dim=1024, enc_depth=1, enc_num_heads=16, dec_embed_dim=768, dec_depth=3,
                                dec_num_heads=12, head_type='linear', output_mode='pts3d', depth_mode=['exp', -inf, inf],
                                conf_mode=['exp', 1, inf], pos_embed='RoPE100', enc_minibatch=11,
                                mv_dec1='MultiviewDecoderBlock_max', mv_dec2='MultiviewDecoderBlock_max')
    else:
        i2p = load_slam3r(Path(a.weights) / 'slam3r_i2p')
    dino = None
    if a.config == 'full':
        from transformers import AutoConfig, AutoModel
        if a.tiny:
            from transformers import Dinov2Config
            dino = AutoModel.from_config(Dinov2Config(hidden_size=96, num_hidden_layers=2, num_attention_heads=3, patch_size=14, image_size=518))
        else:
            dino = AutoModel.from_pretrained(Path(a.weights) / 'dinov2', local_files_only=True)
        dino.embeddings.requires_grad_(False)
    kw = dict(d=128, heads=4, ffn=256, n_enc=1, n_dec=3) if a.tiny else {}
    return Detector(i2p, dino, NUM_CLASSES, n_tune=2 if a.tiny else 4, **kw).to(dev)


def param_groups(model, a):
    """New layers: --lr. Pretrained layers: --lr-pretrained, in DINOv2 decaying towards the input. No decay on biases/norms."""
    groups = {}
    n_dino = len(model.dino.encoder.layer) if model.dino is not None else 0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = a.lr if n.startswith('head.') else a.lr_pretrained
        if n.startswith('dino.encoder.layer.'):
            lr *= 0.85 ** (n_dino - 1 - int(n.split('.')[3]))
        wd = 0.0 if p.ndim < 2 or n in ('head.scale_q', 'head.q0') else a.wd
        groups.setdefault((lr, wd), []).append(p)
    return [dict(params=ps, lr=lr, base=lr, weight_decay=wd) for (lr, wd), ps in groups.items()]


class EMA:
    def __init__(self, model, decay):
        self.p = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.shadow, self.decay, self.n = [p.detach().clone() for _, p in self.p], decay, 0

    @torch.no_grad()
    def update(self):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_mul_(self.shadow, d)
        torch._foreach_add_(self.shadow, [p.detach() for _, p in self.p], alpha=1 - d)

    @torch.no_grad()
    def swap(self):
        """Exchange live and averaged weights (call again to undo)."""
        for s, (_, p) in zip(self.shadow, self.p):
            t = p.detach().clone()
            p.copy_(s)
            s.copy_(t)

    def state(self):
        return {n: s for (n, _), s in zip(self.p, self.shadow)}

    def load(self, st, n):
        for s, (k, _) in zip(self.shadow, self.p):
            s.copy_(st[k])
        self.n = n


def trainable_state(model):
    return {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, st):
    own = trainable_state(model)
    assert own.keys() == st.keys(), 'checkpoint belongs to a different model configuration'
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(st[n])


def save(path, obj):
    torch.save(obj, f'{path}.part')
    os.replace(f'{path}.part', path)


# ---------------------------------------------------------------- evaluation
def decode(main, topk=50):
    """Last decoder layer -> for each image dict(labels, scores, corners, box7) in its gravity frame, best score first."""
    p, box = main['logits'][-1].float().sigmoid(), main['box'][-1].float()
    B, Q, C = p.shape
    s, flat = p.flatten(1).topk(min(topk, Q * C), dim=1)
    box = box.gather(1, (flat // C)[..., None].expand(-1, -1, 7))
    cor = box_corners(box).cpu().double().numpy()
    s, c, box = s.cpu().numpy(), (flat % C).cpu().numpy(), box.cpu().double().numpy()
    return [dict(labels=c[j], scores=s[j], corners=cor[j], box7=box[j]) for j in range(B)]


@torch.no_grad()
def predict(model, data, idx, a, dev, amp, modes):
    model.eval()
    dl = DataLoader(torch.utils.data.Subset(data, list(idx)), batch_size=a.eval_batch, num_workers=a.workers, worker_init_fn=seed_worker,
                    pin_memory=dev == 'cuda')
    out, t0 = {m: [] for m in modes}, time.time()
    for k, b in enumerate(dl):
        b = to_device(b, dev)
        with amp():
            f = model.features(b)
        for m in modes:
            with amp():
                o = model.detect(f, b['R_gc'], m)['main']
            out[m] += decode(o)
        if len(dl) > 100 and k % 100 == 99:
            print(f'  predicting {k + 1}/{len(dl)} batches, {time.time() - t0:.0f}s', flush=True)
        if stop['now']:
            return None
    return out


# ---------------------------------------------------------------- report
def report(a, out, data, preds, gts, info):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from arkit_dataset import box7_corners, draw_boxes, gravity_to_cam
    scene_gt = json.load(open(Path(a.data) / 'scene_gt.json'))
    names = dict(images='RGB + camera tilt', poses='RGB + ARKit camera poses', lidar='RGB + ARKit camera poses + LiDAR scale')
    res = {m: dict(frame=evaluate_detections(preds[m], gts), scene=evaluate_scenes(preds[m], data.entries, scene_gt)) for m in MODES}
    json.dump(dict(info, results=res), open(out / 'results.json', 'w'), indent=1, default=float)
    rows = [f"| {names[m]} | {r['frame']['mAP@0.25']:.3f} | {r['frame']['mAP@0.5']:.3f} | {r['scene']['mAP@0.25']:.3f} | {r['scene']['mAP@0.5']:.3f} |"
            for m, r in res.items()]
    f, s = res['poses']['frame'], res['poses']['scene']
    pc = [(c, f['per_class'].get(c, {}), s['per_class'].get(c, {})) for c in ARKIT_CLASSES]
    get = lambda d, k: f"{d[k]:.3f}" if k in d else '-'
    with open(out / 'per_class.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['class', 'frame_AP25', 'frame_AP50', 'scene_AP25', 'scene_AP50'])
        w.writerows([c, get(x, 'AP@0.25'), get(x, 'AP@0.5'), get(y, 'AP@0.25'), get(y, 'AP@0.5')] for c, x, y in pc)
    txt = f"""# SLAM3R + 3DETR on ARKitScenes ({a.config})

Validation: {len(gts)} frames from {s['scenes']} scenes. Trained for {info['steps']} steps on {info['train_triplets']} triplets.

| Model input | per frame mAP@0.25 | mAP@0.5 | per scene mAP@0.25 | mAP@0.5 |
|---|---|---|---|---|
{chr(10).join(rows)}

Per scene = detections of all frames of a video merged with the camera poses, scored against every annotated box of the scene.
Every row uses the camera tilt (which way is down) from ARKit, and ARKit poses to pick the neighbouring frames and merge the scene.
Correct per-frame detections (RGB + poses): median centre error {f.get('center_err_cm', float('nan')):.0f} cm, size error {100 * f.get('size_rel_err', float('nan')):.0f}%, yaw error {f.get('yaw_err_deg', float('nan')):.0f} degrees.

| Class | frame AP@0.25 | frame AP@0.5 | scene AP@0.25 | scene AP@0.5 |
|---|---|---|---|---|
{chr(10).join(f"| {c} | {get(x, 'AP@0.25')} | {get(x, 'AP@0.5')} | {get(y, 'AP@0.25')} | {get(y, 'AP@0.5')} |" for c, x, y in pc)}
"""
    (out / 'RESULTS.md').write_text(txt)
    print('\n' + txt, flush=True)

    log = list(csv.DictReader(open(out / 'log.csv')))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ax[0].plot([int(r['step']) for r in log], [float(r['loss']) for r in log])
    ax[0].set(title='training loss', xlabel='step')
    ev = [(int(r['step']), float(r['mAP25']), float(r['mAP50'])) for r in log if r['mAP25']]
    if ev:
        ax[1].plot([e[0] for e in ev], [e[1] for e in ev], marker='o', label='mAP@0.25')
        ax[1].plot([e[0] for e in ev], [e[2] for e in ev], marker='o', label='mAP@0.5')
        ax[1].legend()
    ax[1].set(title='per-frame validation mAP during training (subset)', xlabel='step')
    plt.tight_layout(); plt.savefig(out / 'curves.png', dpi=110); plt.close(fig)

    pick = random.Random(0).sample([i for i, g in enumerate(gts) if len(g['labels'])], min(12, sum(len(g['labels']) > 0 for g in gts)))
    fig, ax = plt.subplots(3, 4, figsize=(16, 12.5))
    for x in ax.flat:
        x.axis('off')
    for x, i in zip(ax.flat, pick):
        e, p = data.entries[i], preds['poses'][i]
        K, R = np.array(e['K']), np.array(e['R_gc'])
        im = cv2.imdecode(data.files.read(e['images'][1]), cv2.IMREAD_COLOR)[:, :, ::-1]
        im = draw_boxes(im, [gravity_to_cam(c, R) for c in gts[i]['corners']], K, color=(0, 255, 0))
        k = p['scores'] >= 0.35
        im = draw_boxes(im, [gravity_to_cam(c, R) for c in p['corners'][k]], K, color=(255, 60, 60),
                        labels=[f'{ARKIT_CLASSES[l]} {s_:.2f}' for l, s_ in zip(p['labels'][k], p['scores'][k])])
        x.imshow(im)
    fig.suptitle('green = ground truth, red = predictions with score >= 0.35')
    plt.tight_layout(); plt.savefig(out / 'predictions.png', dpi=90); plt.close(fig)


# ---------------------------------------------------------------- main
def pick_micro_batch(model, crit, data, a, dev, amp):
    """Largest micro-batch that fits this GPU (Amarel has several GPU types). Gradients are accumulated to --batch."""
    if a.micro:
        return a.micro
    if dev != 'cuda':
        return min(4, a.batch)
    i = int((data.labels >= 0).sum(1).argmax())            # the image with the most objects
    one = torch.utils.data.default_collate([data[i]])
    for mb in (64, 32, 16, 8, 4, 2):
        if mb > a.batch:
            continue
        try:
            torch.cuda.reset_peak_memory_stats()
            b = to_device({k: v.expand(mb, *v.shape[1:]).clone() for k, v in one.items()}, dev)
            with amp():
                out, gs = model(b)
            crit(out, b, gs)[0].backward()
            peak = torch.cuda.max_memory_reserved() / torch.cuda.get_device_properties(0).total_memory
            model.zero_grad(set_to_none=True)
            if peak < 0.85:                                # the optimiser state still needs room
                print(f'micro-batch {mb} (x{a.batch // mb} accumulation), {peak:.0%} of GPU memory', flush=True)
                return mb
        except torch.cuda.OutOfMemoryError:
            pass
        model.zero_grad(set_to_none=True)
        out = b = None
        torch.cuda.empty_cache()
    sys.exit('this GPU has too little memory (needs about 12 GB or more)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--config', choices=['full', 'slam3r_only'], default='full', help='full = SLAM3R + DINOv2 features')
    p.add_argument('--epochs', type=float, default=14)
    p.add_argument('--steps', type=int, default=0, help='overrides --epochs')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--micro', type=int, default=0)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--lr-pretrained', type=float, default=2e-5)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--ema', type=float, default=0.9995)
    p.add_argument('--evals', type=int, default=12, help='validation checks during training')
    p.add_argument('--eval-frames', type=int, default=3000)
    p.add_argument('--final-frames', type=int, default=0, help='0 = all validation frames')
    p.add_argument('--eval-batch', type=int, default=32)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 2)))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--project', default='', help='train.jsonl of the full dataset: estimate how long full training takes')
    p.add_argument('--tiny', action='store_true', help='tiny random networks on CPU: tests the code only')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cpu' and not a.tiny:
        sys.exit('no GPU visible: run this through train.sh')
    if (out / 'results.json').exists():
        print(f'already finished: {out / "RESULTS.md"}')
        return
    for s in (signal.SIGTERM, signal.SIGUSR1):             # preempted or out of time: save, then leave
        signal.signal(s, lambda *_: stop.update(now=True))
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    bf16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8        # older GPUs: fp16 with loss scaling
    amp = lambda: torch.autocast(dev, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=dev == 'cuda')
    scaler = torch.amp.GradScaler(dev, enabled=dev == 'cuda' and not bf16)
    if dev == 'cuda':
        g = torch.cuda.get_device_properties(0)
        print(f'GPU: {g.name}, {g.total_memory / 1e9:.0f} GB, {"bf16" if bf16 else "fp16"}')

    train, val = Triplets(a.data, 'train', out, True), Triplets(a.data, 'val', out, False)
    factors, boosted = repeat_factors(train.labels)
    print(f'train {len(train)} triplets, val {len(val)} | shown more often: {boosted}')
    model, crit = build_model(a, dev), DetectionLoss()
    count = lambda m, f: sum(p.numel() for p in m.parameters() if f(p)) / 1e6
    print(f'{a.config}: {count(model, lambda p: p.requires_grad):.0f}M trained parameters '
          f'(3DETR {count(model.head, lambda p: True):.0f}M), {count(model, lambda p: not p.requires_grad):.0f}M frozen')
    opt = torch.optim.AdamW(param_groups(model, a), betas=(0.9, 0.999), fused=dev == 'cuda')
    ema, total = EMA(model, a.ema), a.steps or int(a.epochs * factors.sum() / a.batch)
    step, log, fields = 0, [], ['step', 'loss', 'centre', 'shape', 'iou', 'cls', 'scale_err', 'lr', 'triplets_per_s', 'data_wait', 'mAP25', 'mAP50']
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        load_trainable(model, ck['model'])
        opt.load_state_dict(ck['opt'])
        if ck['scaler']:                                   # empty if saved on a bf16 GPU; the job may resume on an older one
            scaler.load_state_dict(ck['scaler'])
        ema.load(ck['ema'], ck['ema_n'])
        step, log = ck['step'], ck['log']
        assert ck['total'] == total and ck['config'] == a.config, 'settings changed since the checkpoint: use a new --out folder'
        print(f'resuming at step {step}/{total}')
        del ck

    def checkpoint():
        save(out / 'last.pt', dict(model=trainable_state(model), ema=ema.state(), ema_n=ema.n, opt=opt.state_dict(), scaler=scaler.state_dict(),
                                   step=step, total=total, config=a.config, log=log))
        with open(out / 'log.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(log)

    gts, warm = val.ground_truth(), min(1000, total // 10 + 1)
    sub = np.unique(np.linspace(0, len(val) - 1, min(a.eval_frames, len(val))).astype(int))
    every = max(1, total // max(a.evals, 1))
    if step < total:
        model.train()
        mb = pick_micro_batch(model, crit, train, a, dev, amp)
        accum = max(1, a.batch // mb)
        dl = iter(DataLoader(train, batch_sampler=Stream(factors, mb, a.seed, step * accum * mb), num_workers=a.workers, worker_init_fn=seed_worker,
                             pin_memory=dev == 'cuda', persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None))
        print(f'training: steps {step} -> {total}, batch {mb * accum}, warm-up {warm}', flush=True)
    params = [p for g in opt.param_groups for p in g['params']]
    acc, n_acc, t0, wait, bad, speeds = {}, 0, time.time(), 0.0, 0, []
    while step < total and not stop['now']:
        f = (step + 1) / warm if step < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g in opt.param_groups:
            g['lr'] = g['base'] * f
        for _ in range(accum):
            t = time.time()
            b = to_device(next(dl), dev)
            wait += time.time() - t
            b = flip_batch(b, torch.rand(mb, device=dev) < 0.5)
            with amp():
                o, gs = model(b)
            loss, parts = crit(o, b, gs)
            scaler.scale(loss / accum).backward()
            for k, v in dict(parts, loss=loss.detach()).items():
                acc[k] = acc.get(k, 0) + v
            n_acc += 1
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(norm) or scaler.is_enabled():    # with loss scaling, the scaler itself skips bad steps
            scaler.step(opt)
            ema.update()
            bad = 0
        else:
            bad += 1
            assert bad < 20, 'loss is not finite for 20 steps in a row'
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        do_eval = step % every == 0 and step < total
        if step % a.log_every == 0 or step == total or do_eval:
            m, el = {k: float(v) / n_acc for k, v in acc.items()}, time.time() - t0
            speed = n_acc * mb / el
            speeds.append(speed)
            row = dict(step=step, loss=m['loss'], scale_err=m['scale_err'], lr=a.lr * f, triplets_per_s=speed, data_wait=wait / el,
                       **{k: m.get(f'loss_{k}', 0) for k in ('centre', 'shape', 'iou', 'cls')}, mAP25='', mAP50='')
            print(f"step {step}/{total} | loss {row['loss']:.2f} (centre {row['centre']:.2f} shape {row['shape']:.2f} iou {row['iou']:.2f} "
                  f"cls {row['cls']:.2f}) | scale error {100 * row['scale_err']:.1f}% | {speed:.0f} triplets/s, waiting for data {wait / el:.0%} | "
                  f"~{(total - step) * accum * mb / speed / 3600:.1f} h left", flush=True)
            if do_eval:
                ema.swap()
                pr = predict(model, val, sub, a, dev, amp, ('poses',))
                ema.swap()
                model.train()
                if pr is not None:
                    r = evaluate_detections(pr['poses'], [gts[i] for i in sub])
                    row['mAP25'], row['mAP50'] = r['mAP@0.25'], r['mAP@0.5']
                    print(f"  validation ({len(sub)} frames): mAP@0.25 {r['mAP@0.25']:.3f}, mAP@0.5 {r['mAP@0.5']:.3f}", flush=True)
            log.append(row)
            acc, n_acc, t0, wait = {}, 0, time.time(), 0.0
        if step % a.save_every == 0 or step == total:
            checkpoint()
    if stop['now']:
        checkpoint()
        print(f'stopped by the scheduler at step {step}; progress saved', flush=True)
        sys.exit(99)

    if a.project and speeds:
        n_full = sum(1 for _ in open(a.project)) if Path(a.project).exists() else 135000
        print(f'\nSPEED: {np.median(speeds):.0f} triplets/s. Full training ({p.get_default("epochs")} epochs of {n_full} triplets, rare classes repeated) '
              f'would take about {p.get_default("epochs") * n_full * 1.3 / np.median(speeds) / 3600:.0f} hours on this GPU\n', flush=True)
    dl = None
    ema.swap()                                             # the averaged weights are the final model
    save(out / 'model.pt', dict(model={k: v.half() for k, v in trainable_state(model).items()}, config=a.config, classes=ARKIT_CLASSES, step=step))
    n = min(a.final_frames, len(val)) if a.final_frames else len(val)
    idx = np.arange(n)
    print(f'final evaluation on {n} validation frames', flush=True)
    preds = predict(model, val, idx, a, dev, amp, MODES)
    if preds is None:
        print('stopped during the final evaluation; it runs again on restart', flush=True)
        sys.exit(99)
    val.entries = val.entries[:n]
    # scores, classes and boxes of every frame, in the order of val.jsonl: later analysis needs no GPU
    np.savez_compressed(out / 'predictions.npz', **{f'{m}_{k}': np.stack([x[k] for x in ps]).astype(t) for m, ps in preds.items()
                                                    for k, t in (('labels', np.int8), ('scores', np.float32), ('box7', np.float32))})
    report(a, out, val, preds, gts[:n], dict(config=a.config, steps=total, train_triplets=len(train), args=vars(a)))
    print(f'TRAINING DONE: {out}')


if __name__ == '__main__':
    main()
