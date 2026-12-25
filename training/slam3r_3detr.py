"""SLAM3R + 3DETR: 3D box detection from three RGB frames.

  3 frames -> SLAM3R (pretrained; geometry frozen, a copy of its last decoder blocks fine-tuned for detection)
           -> tokens + a dense 3D point map of the reference frame
           -> metric scale (SLAM3R's points have no fixed unit; measured 0.41-0.65 m per unit on one ARKit scene)
           -> 3DETR: transformer encoder over 576 tokens that each sit on a 3D point; decoder queries start at the most
              object-like points and refine their box layer by layer, attending relative to the box (as in V-DETR)
           -> class scores + upright 3D boxes [cx,cy,cz, sx,sy,sz, yaw] in the gravity-aligned camera frame, metres.
Optionally adds DINOv2 features of the reference frame (fine-tuned) for recognising object categories.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

IMG = 224                       # SLAM3R input size
SLAM_GRID = 14                  # SLAM3R tokens per side (patch 16)
GRID = 24                       # memory tokens per side (= DINOv2 at 336 px, patch 14)
SUB = 4                         # 3D points per token and side
DEPTH_GRID = 28                 # LiDAR depth lattice stored in the dataset
DINO_RES = 336


def lattice(n):
    """Pixel index of the centres of an n x n lattice over the image."""
    return ((torch.arange(n) + 0.5) * IMG / n).long()


# ---------------------------------------------------------------- SLAM3R
def patch_slam3r():
    """Same maths, faster: PyTorch's fused attention instead of explicit softmax attention, and a RoPE table sized by
    the token count instead of int(positions.max()) (a GPU->CPU sync in every block)."""
    import slam3r.blocks.basic_blocks as bb
    import slam3r.blocks.multiview_blocks as mb
    import slam3r.pos_embed.pos_embed as pe

    def self_attn(self, x, xpos):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        if self.rope is not None:
            q, k = self.rope(q, xpos), self.rope(k, xpos)
        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    def cross_attn(self, xs, ys, xposes, yposes, rel_ids, M):
        ca, (Vx, B, Nx, C), (Vy, _, Ny, _) = self.cross_attn, xs.shape, ys.shape
        H = ca.num_heads
        xn, yn = self.norm2(xs), self.norm_y(ys)
        split = lambda t, V, N: t.reshape(V * B, N, H, C // H).transpose(1, 2)
        q, k, v = split(ca.projq(xn), Vx, Nx), split(ca.projk(yn), Vy, Ny), split(ca.projv(yn), Vy, Ny)
        if ca.rope is not None:
            q, k = ca.rope(q, xposes), ca.rope(k, yposes)
        pick = lambda t: t.reshape(Vy, B, H, Ny, C // H).index_select(0, rel_ids).reshape(Vx * M * B, H, Ny, C // H)
        q = q.reshape(Vx, 1, B, H, Nx, C // H).expand(-1, M, -1, -1, -1, -1).reshape(Vx * M * B, H, Nx, C // H)
        x = F.scaled_dot_product_attention(q, pick(k), pick(v)).transpose(1, 2).reshape(Vx, M, B, Nx, C)
        return ca.proj_drop(ca.proj(x))

    def rope(self, tokens, positions):
        # table computed in fp32 (the original casts the angles to half precision first)
        cos, sin = (t.to(tokens.dtype) for t in self.get_cos_sin(tokens.size(3) // 2, positions.shape[1], tokens.device, torch.float32))
        y, x = tokens.chunk(2, dim=-1)
        return torch.cat((self.apply_rope1d(y, positions[:, :, 0], cos, sin),
                          self.apply_rope1d(x, positions[:, :, 1], cos, sin)), dim=-1)

    if not mb.XFORMERS_AVALIABLE:
        bb.Attention.forward = self_attn
        mb.MultiviewDecoderBlock_max.batched_cross_attn = cross_attn
    if hasattr(pe.RoPE2D, 'get_cos_sin'):
        pe.RoPE2D.forward = rope


def load_slam3r(weights_dir):
    """Official SLAM3R image-to-points model (siyan824/slam3r_i2p) from a local folder."""
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    from slam3r.models import Image2PointsModel
    patch_slam3r()
    m = Image2PointsModel(**json.load(open(Path(weights_dir) / 'config.json')))
    missing, unexpected = nn.Module.load_state_dict(m, load_file(str(Path(weights_dir) / 'model.safetensors')), strict=False)
    assert not missing and not unexpected, f'SLAM3R weights do not match: missing {missing[:3]}, unexpected {unexpected[:3]}'
    return m


class Slam3rBackbone(nn.Module):
    """The pretrained model stays frozen and provides the 3D points. Detection tokens come from a trainable copy of the
    last `n_tune` decoder blocks, so adapting them to detection cannot damage the geometry."""

    def __init__(self, i2p, n_tune=4):
        super().__init__()
        self.m = i2p.eval().requires_grad_(False)
        D = len(i2p.mv_dec_blocks1)
        self.split = D - n_tune
        self.ref_blocks = copy.deepcopy(i2p.mv_dec_blocks1[self.split:]).requires_grad_(True)
        self.src_blocks = copy.deepcopy(i2p.mv_dec_blocks2[self.split:D - 1]).requires_grad_(True)
        self.norm = copy.deepcopy(i2p.dec_norm).requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.m.eval()
        return self

    @staticmethod
    def _rel(n_src, device):
        return torch.arange(n_src, device=device), torch.zeros(n_src, dtype=torch.long, device=device)

    @torch.no_grad()
    def geometry(self, images):
        """images (B,3,3,H,W) in [-1,1], reference frame in the middle."""
        m, B = self.m, images.shape[0]
        x = images[:, [1, 0, 2]].transpose(0, 1).flatten(0, 1)                      # ref, previous, next
        shape = torch.tensor([[IMG, IMG]]).repeat(3 * B, 1)
        tok, pos, _ = m._encode_image(x, shape)
        S = tok.shape[1]
        tok, pos = tok.reshape(3, B, S, -1), pos.reshape(3, B, S, 2)
        r, s = m.decoder_embed(tok[:1]), m.decoder_embed(tok[1:])
        rr, rs = self._rel(2, x.device)
        for i, (b1, b2) in enumerate(zip(m.mv_dec_blocks1, m.mv_dec_blocks2)):
            if i == self.split:
                state = (r, s)
            r, s = b1(r, s, pos[:1], pos[1:], rr, 2), b2(s, r, pos[1:], pos[:1], rs, 1)
        with torch.autocast(x.device.type, enabled=False):
            dt = next(m.downstream_head1.parameters()).dtype
            o1 = m.downstream_head1([m.dec_norm(r.to(dt))[0]], (IMG, IMG))      # cast BEFORE the norm: CUDA refuses mixed dtypes
            o2 = m.downstream_head2([m.dec_norm(s.to(dt)).flatten(0, 1)], (IMG, IMG))
        p1, fine, mid = o1['pts3d'].float(), lattice(GRID * SUB).to(x.device), lattice(DEPTH_GRID).to(x.device)
        at = lambda t, i: t[:, i][:, :, i]
        return dict(enc=tok[0], state=state, pos=pos,
                    pts=at(p1, fine).reshape(B, GRID, SUB, GRID, SUB, 3).permute(0, 1, 3, 2, 4, 5).flatten(1, 2).flatten(2, 3),
                    centre=at(p1, lattice(GRID).to(x.device)).flatten(1, 2),
                    conf=at(o1['conf'].float(), fine),                               # (B,96,96), only used to draw the room
                    z=at(p1, mid)[..., 2],
                    src_pts=at(o2['pts3d'].float(), mid).reshape(2, B, DEPTH_GRID, DEPTH_GRID, 3).transpose(0, 1),
                    src_conf=at(o2['conf'].float(), mid).reshape(2, B, DEPTH_GRID, DEPTH_GRID).transpose(0, 1))

    def tokens(self, g):
        (r, s), pos = g['state'], g['pos']
        rr, rs = self._rel(2, r.device)
        for i, b1 in enumerate(self.ref_blocks):
            nr = b1(r, s, pos[:1], pos[1:], rr, 2)
            if i < len(self.src_blocks):
                s = self.src_blocks[i](s, r, pos[1:], pos[:1], rs, 1)
            r = nr
        return self.norm(r)[0]                                                       # (B, 196, 768)


# ---------------------------------------------------------------- metric scale
def lidar_scale(z, depth):
    """Metres per SLAM3R unit = median of LiDAR depth / predicted depth. Returns (log scale (B,), valid (B,))."""
    ok = (depth > 0.1) & (z > 1e-3)
    r = torch.where(ok, (depth.clamp(min=1e-3) / z.clamp(min=1e-3)).log(), torch.full_like(z, float('nan')))
    med = r.flatten(1).nanmedian(1).values
    valid = ok.flatten(1).sum(1) >= 50
    return torch.where(valid, med, torch.zeros_like(med)), valid


def pose_scale(src_pts, src_conf, K_src, T_ref_src):
    """Scale from the metric camera motion (ARKit poses), closed form. A neighbour-frame pixel with ray d (rotated into the
    reference frame) and predicted point p satisfies s*p = depth*d + t, hence s*(d x p) = d x t: least squares over all
    pixels of both neighbours. Returns features (B,4): log scale, log relative residual, baseline (m), valid."""
    c = lattice(DEPTH_GRID).to(src_pts)
    v, u = torch.meshgrid(c, c, indexing='ij')
    k = lambda i, j: K_src[..., i, j][..., None, None]
    ray = torch.stack([(u - k(0, 2)) / k(0, 0), (v - k(1, 2)) / k(1, 1), torch.ones_like(u).expand(*K_src.shape[:2], -1, -1)], -1)
    ray = F.normalize(torch.einsum('bnij,bnhwj->bnhwi', T_ref_src[..., :3], ray), dim=-1)
    t = T_ref_src[..., 3][:, :, None, None].expand_as(ray)
    a, b, w = torch.linalg.cross(ray, src_pts), torch.linalg.cross(ray, t), src_conf.clamp(min=1).log()[..., None] + 1e-3
    s = (w * a * b).flatten(1).sum(1) / (w * a * a).flatten(1).sum(1).clamp(min=1e-9)
    res = (w * (s[:, None, None, None, None] * a - b) ** 2).flatten(1).sum(1)
    rel = (res / (w * b * b).flatten(1).sum(1).clamp(min=1e-9)).clamp(1e-4, 1e2).log() / 2
    ok = (s > 0.1) & (s < 3)
    base = T_ref_src[..., 3].norm(dim=-1).mean(1)
    return torch.stack([torch.where(ok, s.clamp(0.1, 3).log(), torch.zeros_like(s)), rel, base, torch.ones_like(s)], -1) * ok[:, None]


# ---------------------------------------------------------------- boxes
_SIGNS = torch.tensor([[1 - 2 * ((i >> 2) & 1), 1 - 2 * ((i >> 1) & 1), 1 - 2 * (i & 1)] for i in range(8)]).float() * 0.5
_FLIP = [i ^ 5 for i in range(8)]                            # corner order after a 180 degree turn


def box_corners(b):
    """(...,7) -> (...,8,3)."""
    l = _SIGNS.to(b) * b[..., None, 3:6]
    c, s = torch.cos(b[..., 6])[..., None], torch.sin(b[..., 6])[..., None]
    return torch.stack([c * l[..., 0] + s * l[..., 2], l[..., 1], -s * l[..., 0] + c * l[..., 2]], -1) + b[..., None, :3]


def corner_dist(p, t):
    """Mean L1 distance between corner sets, the same for a box turned by 180 degrees."""
    return torch.minimum((p - t).abs().mean((-1, -2)), (p[..., _FLIP, :] - t).abs().mean((-1, -2)))


def turned(b):
    """The same box described with its other horizontal side first (sizes swapped, yaw + 90 degrees)."""
    return torch.cat([b[..., :3], b[..., [5, 4, 3]], b[..., 6:] + math.pi / 2], -1)


def aligned_iou(p, t):
    """IoU after turning the prediction to the target's nearest equivalent yaw. Broadcasts; differentiable."""
    d, c, s = p[..., :3] - t[..., :3], torch.cos(t[..., 6]), torch.sin(t[..., 6])
    off = torch.stack([c * d[..., 0] - s * d[..., 2], d[..., 1], s * d[..., 0] + c * d[..., 2]], -1).abs()
    dy = torch.remainder(p[..., 6] - t[..., 6] + math.pi / 2, math.pi) - math.pi / 2
    sp = torch.where((dy.abs() > math.pi / 4)[..., None], p[..., [5, 4, 3]], p[..., 3:6])
    st = t[..., 3:6]
    inter = torch.minimum(torch.minimum(sp, st), (sp + st) / 2 - off).clamp(min=0).prod(-1)
    return inter / (sp.prod(-1) + st.prod(-1) - inter).clamp(min=1e-9)


# ---------------------------------------------------------------- 3DETR
def mlp(i, h, o, n=2):
    layers = [nn.Linear(i, h), nn.GELU()]
    for _ in range(n - 2):
        layers += [nn.Linear(h, h), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(h, o))


def fourier3d(p, n=8, extent=8.0):
    x = (p / extent).clamp(-1, 1)[..., None] * (2.0 ** torch.arange(n, device=p.device)) * math.pi
    return torch.cat([x.sin(), x.cos()], -1).flatten(-2)


class EncoderLayer(nn.Module):
    def __init__(self, d, h, ffn, p):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(p), nn.Linear(ffn, d))

    def forward(self, x, pe):
        h = self.n1(x)
        x = x + self.drop(self.sa(h + pe, h + pe, h, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, h, ffn, p):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ca = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.n1, self.n2, self.n3, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(p), nn.Linear(ffn, d))
        self.rpe = mlp(6, 32, h)                             # where a point lies relative to the query's box -> attention bias
        nn.init.zeros_(self.rpe[-1].weight)
        nn.init.zeros_(self.rpe[-1].bias)

    def forward(self, x, qpe, mem, mpe, rel, sa_mask):
        h = self.n1(x)
        x = x + self.drop(self.sa(h + qpe, h + qpe, h, attn_mask=sa_mask, need_weights=False)[0])
        h = self.n2(x)
        bias = self.rpe(rel).permute(0, 3, 1, 2).flatten(0, 1)                       # (B*heads, Q, T)
        x = x + self.drop(self.ca(h + qpe, mem + mpe, mem, attn_mask=bias.to(h.dtype), need_weights=False)[0])
        return x + self.drop(self.ff(self.n3(x)))


class ThreeDETR(nn.Module):
    def __init__(self, num_classes, dino_dim=768, d=512, heads=8, ffn=2048, n_enc=3, n_dec=6, n_query=64, n_extra=128,
                 dropout=0.1, log_size=(-0.08, -0.25, -0.63)):
        super().__init__()
        self.n_query, self.n_extra = n_query, n_extra        # n_extra: training-only queries with one-to-many matching
        self.from_dec = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d))
        self.from_enc = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d))
        self.from_dino = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, d)) if dino_dim else None
        self.scale_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.scale_att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.scale_out = mlp(d + 4, d // 2, 1)
        nn.init.zeros_(self.scale_out[-1].weight)
        nn.init.constant_(self.scale_out[-1].bias, math.log(0.5))
        self.local = mlp(3 * SUB * SUB, d, d)                # shape of the surface patch behind each token
        self.pe = mlp(48, d, d)
        self.encoder = nn.ModuleList([EncoderLayer(d, heads, ffn, dropout) for _ in range(n_enc)])
        self.enc_norm = nn.LayerNorm(d)
        self.q0, self.q_proj = nn.Parameter(torch.randn(1, 1, d) * 0.02), nn.Linear(d, d)
        self.size_pe = mlp(3, d, d)
        self.decoder = nn.ModuleList([DecoderLayer(d, heads, ffn, dropout) for _ in range(n_dec)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_dec)])
        self.cls = nn.ModuleList([nn.Linear(d, num_classes) for _ in range(n_dec + 1)])
        self.box = nn.ModuleList([mlp(d, d, 8, 3) for _ in range(n_dec + 1)])        # last one: per-token proposals
        for c, b in zip(self.cls, self.box):
            nn.init.constant_(c.bias, -math.log(99))         # start with low scores (focal loss)
            nn.init.zeros_(b[-1].weight)
            nn.init.zeros_(b[-1].bias)
            with torch.no_grad():
                b[-1].bias[7] = 1.0                          # cos(2*yaw) = 1
        self.register_buffer('log_size', torch.tensor(log_size))

    @staticmethod
    def make_box(centre, size, sc):
        yaw = 0.5 * torch.atan2(sc[..., 0], sc[..., 1])
        return torch.cat([centre, size.clamp(0.02, 10), yaw[..., None]], -1)

    @staticmethod
    def relative(pts, box):
        """Memory points in each query box's own frame: in box half-sizes and in metres (signed log), (B,Q,T,6)."""
        d, c, s = pts[:, None] - box[:, :, None, :3], torch.cos(box[..., 6])[..., None], torch.sin(box[..., 6])[..., None]
        l = torch.stack([c * d[..., 0] - s * d[..., 2], d[..., 1], s * d[..., 0] + c * d[..., 2]], -1)
        f = torch.cat([2 * l / box[:, :, None, 3:6], 4 * l], -1)
        return f.sign() * f.abs().log1p()

    def forward(self, dec_tok, g, R_gc, dino=None, pose_feat=None, scale=None):
        """scale: optional (log scale (B,), use (B,) bool) that replaces the predicted scale where use is True."""
        B = dec_tok.shape[0]
        up = lambda t: F.interpolate(t.float().transpose(1, 2).reshape(B, -1, SLAM_GRID, SLAM_GRID), size=(GRID, GRID), mode='bilinear',
                                     align_corners=False).flatten(2).transpose(1, 2)
        x = up(self.from_dec(dec_tok)) + up(self.from_enc(g['enc']))
        if self.from_dino is not None:
            x = x + self.from_dino(dino)
        pf = pose_feat if pose_feat is not None else x.new_zeros(B, 4)
        pooled = self.scale_att(self.scale_q.expand(B, -1, -1), x, x, need_weights=False)[0][:, 0]
        log_s = self.scale_out(torch.cat([pooled, pf.to(pooled.dtype)], -1))[:, 0].float()
        used = log_s.detach().clamp(-2.5, 1.5)
        if scale is not None:
            used = torch.where(scale[1], scale[0], used)

        with torch.autocast(x.device.type, enabled=False):   # geometry in fp32
            to_g = lambda p: torch.einsum('bij,b...j->b...i', R_gc.float(), p * used.exp().view(-1, *[1] * (p.dim() - 1)))
            pts = to_g(g['centre'])                          # (B, 576, 3) metres, gravity frame
            loc = (to_g(g['pts']) - pts[:, :, None]).flatten(2)
            loc = loc.sign() * (10 * loc.abs()).log1p()
            pe_in = fourier3d(pts)
        x, mpe = x + self.local(loc), self.pe(pe_in)
        for layer in self.encoder:
            x = layer(x, mpe)
        mem = self.enc_norm(x)

        # proposals: every token predicts a class and a box around its own 3D point
        lg, raw = self.cls[-1](mem).float(), self.box[-1](mem).float()
        prop = dict(logits=lg, raw=raw, box=self.make_box(pts + raw[..., :3], (self.log_size + raw[..., 3:6].clamp(-4, 3)).exp(), raw[..., 6:]))
        groups = [self.n_query] + ([self.n_extra] if self.training and self.n_extra else [])
        order = lg.max(-1).values.topk(max(groups), dim=1).indices
        top = torch.cat([order[:, :n] for n in groups], 1)
        take = lambda t: t.gather(1, top[..., None].expand(-1, -1, t.shape[-1]))
        h, ref = self.q0 + self.q_proj(take(mem)), take(prop['box']).detach()
        mask = None
        if len(groups) > 1:                                  # the two query groups do not see each other
            gid = torch.cat([torch.full((n,), i, device=x.device) for i, n in enumerate(groups)])
            mask = gid[:, None] != gid[None]
        layers = []
        for layer, norm, cls, box in zip(self.decoder, self.norms, self.cls, self.box):
            with torch.autocast(x.device.type, enabled=False):
                rel, qin, qs = self.relative(pts, ref), fourier3d(ref[..., :3]), ref[..., 3:6].log()
            h = layer(h, self.pe(qin) + self.size_pe(qs), mem, mpe, rel, mask)
            o = norm(h)
            lg, raw = cls(o).float(), box(o).float()
            b = self.make_box(ref[..., :3] + raw[..., :3] * ref[..., 3:6].mean(-1, keepdim=True),
                              ref[..., 3:6] * raw[..., 3:6].clamp(-2, 2).exp(), raw[..., 6:])
            layers.append(dict(logits=lg, raw=raw, box=b))
            ref = b.detach()
        n = self.n_query
        cut = lambda a, b: {k: torch.stack([o[k][:, a:b] for o in layers]) for k in ('logits', 'raw', 'box')}
        return dict(main=cut(0, n), extra=cut(n, None) if len(groups) > 1 else None,
                    prop={k: v[None] for k, v in prop.items()}, log_s=log_s, log_used=used)


# ---------------------------------------------------------------- loss
def hungarian(C, n):
    """C (L,B,Q,M) numpy cost, n[b] real targets first. Returns index arrays (layer, image, query, target)."""
    C = np.nan_to_num(C, nan=1e6, posinf=1e6, neginf=-1e6)
    out = []
    for l in range(C.shape[0]):
        for b in range(C.shape[1]):
            if n[b]:
                q, m = linear_sum_assignment(C[l, b, :, :n[b]])
                out.append(np.stack([np.full_like(q, l), np.full_like(q, b), q, m]))
    return np.concatenate(out, 1) if out else None


class DetectionLoss(nn.Module):
    """3DETR set loss: Hungarian matching, IoU-aware focal classification, L1 + corner + IoU box losses.
    Extra queries and proposals use one-to-many matching (each object repeated) for more training signal."""

    def __init__(self, repeat_extra=5, repeat_prop=4, w_cls=2.0, w_centre=2.0, w_size=1.0, w_yaw=0.5, w_corner=2.0, w_iou=2.0, w_scale=2.0):
        super().__init__()
        self.repeat_extra, self.repeat_prop = repeat_extra, repeat_prop
        self.w = dict(cls=w_cls, centre=w_centre, size=w_size, yaw=w_yaw, corner=w_corner, iou=w_iou, scale=w_scale)

    def group(self, o, lab, tb, n, k):
        lg, raw, box = o['logits'], o['raw'], o['box']                                # (L,B,Q,·)
        L, B, Q, _ = lg.shape
        if k > 1:                                                                     # repeat each image's objects k times
            nt = torch.tensor(n, device=lab.device).clamp(min=1)[:, None]
            j = torch.arange(max(max(n), 1) * k, device=lab.device)[None].expand(B, -1)
            keep, idx = j < nt * k, (j % nt).clamp(max=lab.shape[1] - 1)
            lab = torch.where(keep, lab.gather(1, idx), torch.full_like(idx, -1))
            tb, n = tb.gather(1, idx[..., None].expand(-1, -1, 7)), [x * k for x in n]
        nb, target, match = max(sum(min(Q, x) for x in n), 1), torch.zeros_like(lg), None
        if sum(n):
            with torch.no_grad():
                M = max(n)
                lm, tm = lab[:, :M].clamp(min=0), tb[:, :M]
                p = lg.sigmoid().gather(3, lm[None, :, None].expand(L, B, Q, M))
                c_cls = 0.25 * (1 - p) ** 2 * -(p + 1e-8).log() - 0.75 * p ** 2 * -(1 - p + 1e-8).log()
                pb, t = box[:, :, :, None], tm[None, :, None]
                c_cor = torch.minimum(corner_dist(box_corners(pb), box_corners(t)), corner_dist(box_corners(pb), box_corners(turned(t))))
                cost = (self.w['cls'] * c_cls + self.w['centre'] * (pb[..., :3] - t[..., :3]).abs().sum(-1)
                        + self.w['corner'] * c_cor - self.w['iou'] * aligned_iou(pb, t))
            match = hungarian(cost.float().cpu().numpy(), n)
        parts = {}
        if match is not None:
            li, bi, qi, mi = torch.as_tensor(match, device=lg.device).unbind(0)
            pb, t, r = box[li, bi, qi], tb[bi, mi], raw[li, bi, qi]
            iou = aligned_iou(pb, t)
            target[li, bi, qi, lab[bi, mi]] = 0.2 + 0.8 * iou.detach()
            both = []
            for tt in (t, turned(t)):                                                 # two descriptions of the same box: use the closer
                yaw = (r[:, 6:] - torch.stack([torch.sin(2 * tt[:, 6]), torch.cos(2 * tt[:, 6])], -1)).abs().sum(-1)
                both.append(self.w['size'] * (pb[:, 3:6].log() - tt[:, 3:6].log()).abs().sum(-1) + self.w['yaw'] * yaw
                            + self.w['corner'] * corner_dist(box_corners(pb), box_corners(tt)))
            parts = dict(centre=self.w['centre'] * (pb[:, :3] - t[:, :3]).abs().sum() / nb,
                         shape=torch.minimum(*both).sum() / nb, iou=self.w['iou'] * (1 - iou).sum() / nb)
        parts['cls'] = self.w['cls'] * (F.binary_cross_entropy_with_logits(lg, target, reduction='none')
                                        * (lg.sigmoid() - target).abs() ** 2).sum() / nb
        return parts

    def forward(self, out, b, gt_scale):
        n = (b['labels'] >= 0).sum(1).tolist()
        total, log = 0.0, {}
        for name, k in (('main', 1), ('extra', self.repeat_extra), ('prop', self.repeat_prop)):
            if out.get(name) is not None:
                parts = self.group(out[name], b['labels'], b['box7'], n, k)
                total = total + sum(parts.values())
                if name == 'main':
                    log = {f'loss_{a}': v.detach() for a, v in parts.items()}
        log_s, valid = gt_scale
        err = (out['log_s'] - log_s).abs() * valid
        n_ok = valid.sum().clamp(min=1)
        total = total + self.w['scale'] * err.sum() / n_ok
        log['scale_err'] = err.detach().sum() / n_ok
        return total, log


# ---------------------------------------------------------------- the detector
class Detector(nn.Module):
    def __init__(self, i2p, dino, num_classes, n_tune=4, **head):
        super().__init__()
        self.backbone = Slam3rBackbone(i2p, n_tune)
        self.dino = dino
        self.head = ThreeDETR(num_classes, dino_dim=dino.config.hidden_size if dino is not None else 0, **head)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def features(self, b):
        g = self.backbone.geometry(b['images'])
        with torch.autocast(b['images'].device.type, enabled=False):      # geometry always in fp32
            pose, lidar = pose_scale(g['src_pts'], g['src_conf'], b['K_src'], b['T_ref_src']), lidar_scale(g['z'], b['depth'])
        f = dict(g=g, tok=self.backbone.tokens(g), dino=None, pose=pose, lidar=lidar)
        if self.dino is not None:
            x = F.interpolate((b['images'][:, 1] + 1) / 2, size=(DINO_RES, DINO_RES), mode='bilinear', align_corners=False)
            f['dino'] = self.dino(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, -GRID * GRID:]
        return f

    def detect(self, f, R_gc, mode='poses'):
        """mode: 'images' (RGB only), 'poses' (RGB + ARKit camera poses), 'lidar' (metric scale taken from LiDAR)."""
        return self.head(f['tok'], f['g'], R_gc, f['dino'], None if mode == 'images' else f['pose'],
                         f['lidar'] if mode == 'lidar' else None)

    def forward(self, b):
        """Training: poses are hidden 30% of the time, and half of the images use the true scale, so the model works
        in all three modes."""
        f, B, dev = self.features(b), b['images'].shape[0], b['images'].device
        pose = f['pose'] * (torch.rand(B, 1, device=dev) < 0.7)
        s, ok = f['lidar']
        out = self.head(f['tok'], f['g'], b['R_gc'], f['dino'], pose, (s, ok & (torch.rand(B, device=dev) < 0.5)))
        return out, f['lidar']


def flip_batch(b, which):
    """Mirror whole samples left-right (images, intrinsics, poses, depth, boxes) where `which` (B,) is True."""
    S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=b['images'].device))
    w = lambda t: which.view(-1, *[1] * (t.dim() - 1))
    b = dict(b)
    b['images'] = torch.where(w(b['images']), b['images'].flip(-1), b['images'])
    b['depth'] = torch.where(w(b['depth']), b['depth'].flip(-1), b['depth'])
    b['R_gc'] = torch.where(w(b['R_gc']), S @ b['R_gc'] @ S, b['R_gc'])
    T = b['T_ref_src']
    b['T_ref_src'] = torch.where(w(T), torch.cat([S @ T[..., :3] @ S, S @ T[..., 3:]], -1), T)
    for k in ('K', 'K_src'):
        K = b[k].clone()
        K[..., 0, 2] = IMG - 1 - K[..., 0, 2]
        b[k] = torch.where(w(K), K, b[k])
    m = b['box7'] * torch.tensor([-1.0, 1, 1, 1, 1, 1, -1], device=T.device)
    b['box7'] = torch.where(w(m), m, b['box7'])
    return b
