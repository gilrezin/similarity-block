# train.py - part of the similarity-block project
# by Gil Rezin
# Built for MUSA 6950 - AI for Urban Sustainability
# at the University of Pennsylvania
#
#
# This script uses the built dataset from build-db.py to train upon ResNet Neural Networks.
# The output NNs place the dataset's tiles across a latent space upon 3 embeddings:
# Built environment, demographics, and CLIP joint embedding.
#
# ---------------------------------------------------------------------------------------------------
# DESIGN (what is trained, and why each choice is made)
#
#   Three encoders, one shared 128-d latent space (cosine geometry, every embedding L2-normalised):
#     raster encoder  ResNet-18, ImageNet-pretrained, first conv widened to the 4 raster channels
#                     (buildings / roads / POIs / parks). Pretrained edge+shape filters transfer to
#                     line drawings; 18 layers is the right depth for 563k 224px images on an 8 GB
#                     laptop GPU (bigger backbones overfit sooner and halve the batch, which hurts a
#                     contrastive loss more than depth helps).
#     stats encoder   MLP on the precomputed urban-form stats (counts log-transformed, standardised).
#     demo encoder    MLP on the derived ACS table (shares + log medians, standardised). The raw
#                     areal-weighted counts in tile_acs are NOT used: they mostly encode tract size
#                     and are collinear (see the curse-of-dimensionality discussion).
#
#   Alignment: CLIP-style symmetric InfoNCE between every pair of encoders (raster<->stats,
#   raster<->demo, stats<->demo) with one learnable temperature. Each encoder therefore learns what
#   in its own modality predicts the other two, which is exactly the "same kind of neighbourhood"
#   signal kNN needs, and the three can be queried separately (toggle in the app) or averaged.
#
#   Overlap handling: the 1 km stride makes neighbouring tiles 75% identical. Inside a batch those
#   pairs are masked out of the contrastive denominator (they are false negatives), and the
#   train/validation split is by 50 km geographic block so validation never sees a tile that
#   overlaps a training tile. Validation retrieval numbers are therefore honest.
#
#   Augmentation (proposal: jitter + channel dropout): raster = random 224px crop out of 256 (a
#   +-125 m positional jitter), random flips and 90-degree rotations (map orientation is not a
#   neighbourhood property), and dropping one whole channel with p=0.2 so no single layer (e.g.
#   buildings, which are missing in some regions of OSM) becomes a crutch. Tabular = Gaussian
#   jitter in standardised units and per-feature dropout.
#
#   Optimisation: AdamW, lower LR for the pretrained backbone than for the fresh heads, cosine
#   schedule with warm-up, bf16 autocast, batch 256 (the largest that fits; more in-batch negatives
#   = better contrastive gradients). Checkpoint selection by validation cross-modal Recall@10.
#
#   Diagnostics each epoch: cross-modal Recall@1/@10, effective rank of the joint embedding (guards
#   against dimensional collapse) and hubness skew (guards against distance concentration).
#
#   Output: table tile_embeddings in the DuckDB file with emb_raster, emb_stats, emb_demo,
#   emb_built (raster+stats), emb_joint (all three), each FLOAT[128] unit vectors ready for cosine
#   kNN; and models/similarity-block.pt holding weights + feature scalers so the app can embed new
#   areas with embed_tiles() below. Final embeddings use 4-rotation test-time averaging.
#
# Usage (geoai env):
#   python train.py                              # full training, ~10 epochs
#   python train.py --limit 20000 --epochs 2     # smoke test
#   python train.py --arch resnet34 --batch-size 192 --simclr-weight 0.5
# ---------------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
import zlib
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

DB_PATH = Path("data/similarity-block.duckdb")
MODEL_DIR = Path("models")
RASTER_PX = 256
CROP_PX = 224
TILE_K = 2                  # tile edge in stride units (2 km / 1 km): tiles overlap when |dix|,|diy| < TILE_K
BLOCK_CELLS = 50            # geographic split block edge, in 1 km cells
VAL_FRACTION = 0.10

# (column, transform). log1p for counts/areas/densities, log for strictly positive medians.
STATS_FEATURES = [
    ("n_buildings", "log1p"), ("building_area_m2", "log1p"), ("building_coverage", "id"),
    ("mean_building_area_m2", "log1p"), ("n_intersections", "log1p"), ("road_km", "log1p"),
    ("n_pois", "log1p"), ("park_coverage", "id"),
]
DEMO_FEATURES = [
    ("pop_per_km2", "log1p"), ("median_hh_income", "log"), ("median_housing_cost", "log"),
    ("pct_poverty", "id"), ("pct_family_hh", "id"), ("pct_married_couple", "id"), ("pct_other_family", "id"),
    ("pct_living_alone", "id"), ("pct_bachelor_plus", "id"), ("pct_owner", "id"),
    ("pct_single_family", "id"), ("pct_2to4_units", "id"), ("pct_5plus_units", "id"), ("pct_mobile_other", "id"),
    ("pct_mgmt_prof", "id"), ("pct_service", "id"), ("pct_sales_office", "id"), ("pct_construction", "id"),
    ("pct_production", "id"), ("pct_commute_car", "id"), ("pct_commute_transit", "id"), ("pct_commute_bike", "id"),
    ("pct_commute_walk", "id"), ("pct_wfh", "id"),
]   # pct_renter and pct_nonfamily are omitted: they are 1 - pct_owner and 1 - pct_family_hh


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------
def transform_col(x: np.ndarray, how: str) -> np.ndarray:
    x = x.astype(np.float64)
    if how == "log1p":
        return np.log1p(np.clip(x, 0, None))
    if how == "log":
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.log(x)
        out[~np.isfinite(out)] = np.nan
        return out
    return x


class Scaler:
    """Transform + median-impute + standardise a feature block; fitted on the training split only."""

    def __init__(self, spec):
        self.spec = spec
        self.median = self.mean = self.std = None

    def _raw(self, cols: dict) -> np.ndarray:
        return np.stack([transform_col(cols[c], how) for c, how in self.spec], axis=1)

    def fit(self, cols: dict, train_mask: np.ndarray) -> "Scaler":
        x = self._raw(cols)[train_mask]
        self.median = np.nanmedian(x, axis=0)
        x = np.where(np.isnan(x), self.median, x)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        return self

    def transform(self, cols: dict) -> np.ndarray:
        x = self._raw(cols)
        x = np.where(np.isnan(x), self.median, x)
        return ((x - self.mean) / self.std).astype(np.float32)

    def state(self) -> dict:
        return {"spec": self.spec, "median": self.median.tolist(), "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, s: dict) -> "Scaler":
        sc = cls([tuple(p) for p in s["spec"]])
        sc.median, sc.mean, sc.std = (np.array(s[k]) for k in ("median", "mean", "std"))
        return sc


def load_tabular(db: Path, limit: int | None, seed: int):
    con = duckdb.connect(str(db), read_only=True)
    cols = ", ".join([f"s.{c}" for c, _ in STATS_FEATURES] + [f"d.{c}" for c, _ in DEMO_FEATURES])
    q = f"""
        SELECT t.tile_id, t.crs, t.ix, t.iy, {cols}
        FROM tiles t
        JOIN tile_stats s ON s.tile_id = t.tile_id
        JOIN tile_demographics d ON d.tile_id = t.tile_id
        JOIN tile_raster r ON r.tile_id = t.tile_id
        ORDER BY t.tile_id
    """
    if limit:
        q = f"SELECT * FROM ({q}) USING SAMPLE reservoir({int(limit)} ROWS) REPEATABLE ({seed})"
    res = con.execute(q).fetchnumpy()
    con.close()
    out = {k: (np.ma.filled(v.astype(np.float64), np.nan) if np.ma.isMaskedArray(v) else v) for k, v in res.items()
           if k not in ("tile_id", "crs")}
    out["tile_id"] = np.asarray(res["tile_id"]).astype(str)
    out["crs"] = np.asarray(res["crs"]).astype(str)
    return out


def geographic_split(data: dict, seed: int) -> np.ndarray:
    """True = validation. Whole 50 km blocks go to one side so overlapping tiles never straddle."""
    bx = np.floor_divide(data["ix"].astype(np.int64), BLOCK_CELLS)
    by = np.floor_divide(data["iy"].astype(np.int64), BLOCK_CELLS)
    keys = [f"{c}:{x}:{y}:{seed}" for c, x, y in zip(data["crs"], bx, by)]
    h = np.array([zlib.crc32(k.encode()) for k in keys], dtype=np.uint32)
    return (h % 1000) < int(VAL_FRACTION * 1000)


def decode_png(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))        # (256, 256, 4) uint8


class RasterDataset(Dataset):
    """Yields (uint8 image tensor [4, 224, 224], row index). Each DataLoader worker opens its own
    read-only DuckDB connection (lazily, so the dataset pickles cleanly under spawn)."""

    def __init__(self, db: Path, tile_ids: np.ndarray, train: bool, channel_dropout: float = 0.2):
        self.db, self.tile_ids, self.train, self.channel_dropout = str(db), tile_ids, train, channel_dropout
        self.con = None

    def __len__(self):
        return len(self.tile_ids)

    def _connect(self):
        self.con = duckdb.connect(self.db, read_only=True)
        self.con.execute("SET memory_limit = '512MB'; SET threads = 1; SET enable_progress_bar = false;")

    def __getitem__(self, i: int):
        if self.con is None:
            self._connect()
        png = self.con.execute("SELECT png FROM tile_raster WHERE tile_id = ?", [self.tile_ids[i]]).fetchone()[0]
        return self._sample(bytes(png), i)

    def __getitems__(self, idxs):
        """Batched fetch (used automatically by the DataLoader): one query per batch instead of one
        per tile, which is what keeps the loader ahead of the GPU."""
        if self.con is None:
            self._connect()
        ids = [self.tile_ids[i] for i in idxs]
        rows = self.con.execute(
            f"SELECT tile_id, png FROM tile_raster WHERE tile_id IN ({', '.join('?' * len(ids))})", ids).fetchall()
        pngs = {t: p for t, p in rows}
        return [self._sample(bytes(pngs[t]), i) for t, i in zip(ids, idxs)]

    def _sample(self, png: bytes, i: int):
        img = decode_png(png)
        if self.train:
            y0, x0 = random.randint(0, RASTER_PX - CROP_PX), random.randint(0, RASTER_PX - CROP_PX)   # jitter
            img = img[y0:y0 + CROP_PX, x0:x0 + CROP_PX]
            img = np.rot90(img, random.randint(0, 3))
            if random.random() < 0.5:
                img = img[:, ::-1]
        else:
            o = (RASTER_PX - CROP_PX) // 2
            img = img[o:o + CROP_PX, o:o + CROP_PX]
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        if self.train and random.random() < self.channel_dropout:
            t = t.clone()
            t[random.randint(0, 3)] = 0
        return t, i


# ---------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------
class RasterEncoder(nn.Module):
    def __init__(self, arch: str = "resnet18", dim: int = 128, pretrained: bool = True, in_ch: int = 4):
        super().__init__()
        weights = None
        if pretrained:
            try:
                weights = getattr(torchvision.models, f"{arch.replace('resnet', 'ResNet')}_Weights").DEFAULT
            except AttributeError:
                weights = None
        try:
            net = getattr(torchvision.models, arch)(weights=weights)
        except Exception as e:                                             # no internet for the weights
            log(f"  pretrained weights unavailable ({e.__class__.__name__}); training from scratch")
            net = getattr(torchvision.models, arch)(weights=None)
        old = net.conv1
        net.conv1 = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():
            if weights is not None:
                net.conv1.weight[:, :3] = old.weight
                net.conv1.weight[:, 3:] = old.weight.mean(1, keepdim=True)   # 4th channel starts as a grey filter
            else:
                nn.init.kaiming_normal_(net.conv1.weight, mode="fan_out", nonlinearity="relu")
        feat = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Sequential(nn.Linear(feat, feat), nn.BatchNorm1d(feat), nn.ReLU(inplace=True), nn.Linear(feat, dim))

    def forward(self, x):                      # x: float [B, 4, H, W] in [0, 1]
        return F.normalize(self.head(self.backbone(x)), dim=-1)


class TabEncoder(nn.Module):
    def __init__(self, n_in: int, dim: int = 128, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class SimilarityBlock(nn.Module):
    def __init__(self, n_stats: int, n_demo: int, arch="resnet18", dim=128, pretrained=True):
        super().__init__()
        self.raster = RasterEncoder(arch, dim, pretrained)
        self.stats = TabEncoder(n_stats, dim)
        self.demo = TabEncoder(n_demo, dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))   # CLIP init, learnable temperature

    def scale(self):
        return self.log_scale.clamp(max=math.log(100.0)).exp()


def tab_augment(x: torch.Tensor, sigma: float = 0.1, p_drop: float = 0.1) -> torch.Tensor:
    x = x + sigma * torch.randn_like(x)
    return x * (torch.rand_like(x) > p_drop)


def overlap_mask(ix: torch.Tensor, iy: torch.Tensor, crs: torch.Tensor) -> torch.Tensor:
    """[B, B] True where two different tiles share ground (same CRS, grid offset < TILE_K)."""
    same = (crs[:, None] == crs[None, :]) & ((ix[:, None] - ix[None, :]).abs() < TILE_K) \
        & ((iy[:, None] - iy[None, :]).abs() < TILE_K)
    return same & ~torch.eye(len(ix), dtype=torch.bool, device=ix.device)


def clip_loss(za: torch.Tensor, zb: torch.Tensor, scale: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits = (za.float() @ zb.float().t()) * scale
    logits = logits.masked_fill(mask, float("-inf"))
    labels = torch.arange(len(za), device=za.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


# ---------------------------------------------------------------------------------------------------
# Evaluation diagnostics
# ---------------------------------------------------------------------------------------------------
@torch.no_grad()
def retrieval(za, zb, mask, ks=(1, 10)) -> dict:
    sim = (za @ zb.t()).masked_fill(mask, float("-inf"))
    rank = (sim > sim.diag()[:, None]).sum(1)          # how many wrong answers beat the right one
    return {f"R@{k}": (rank < k).float().mean().item() for k in ks}


@torch.no_grad()
def effective_rank(z: torch.Tensor) -> float:
    s = torch.linalg.svdvals((z - z.mean(0)).float())
    p = s ** 2 / (s ** 2).sum()
    return math.exp(-(p * (p + 1e-12).log()).sum().item())


@torch.no_grad()
def hubness_skew(z: torch.Tensor, k: int = 10) -> float:
    sim = z @ z.t()
    sim.fill_diagonal_(float("-inf"))
    idx = sim.topk(k, dim=1).indices.flatten()
    counts = torch.bincount(idx, minlength=len(z)).float()
    c = counts - counts.mean()
    return ((c ** 3).mean() / (c ** 2).mean() ** 1.5).item()


@torch.no_grad()
def encode_rasters(model, loader, device, tta: bool) -> torch.Tensor:
    model.eval()
    out = torch.empty(len(loader.dataset), model.demo.net[-1].out_features, device=device)
    for img, idx in loader:
        x = img.to(device, non_blocking=True).float() / 255.0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if tta:
                z = sum(model.raster(torch.rot90(x, k, dims=(2, 3))) for k in range(4))
            else:
                z = model.raster(x)
        out[idx.to(device)] = F.normalize(z.float(), dim=-1)
    return out


@torch.no_grad()
def encode_tab(encoder, x: torch.Tensor, bs: int = 8192) -> torch.Tensor:
    encoder.eval()
    return torch.cat([encoder(x[i:i + bs]) for i in range(0, len(x), bs)]).float()


# ---------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------
def build_loader(db, tile_ids, train, batch_size, workers, shuffle):
    return DataLoader(RasterDataset(db, tile_ids, train), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=True, drop_last=train, persistent_workers=False,
                      prefetch_factor=4 if workers else None)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    log(f"device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    log("loading tabular features ...")
    data = load_tabular(args.db, args.limit, args.seed)
    n = len(data["tile_id"])
    val = geographic_split(data, args.seed)
    train_idx, val_idx = np.where(~val)[0], np.where(val)[0]
    log(f"  {n:,} tiles: {len(train_idx):,} train / {len(val_idx):,} val (split by {BLOCK_CELLS} km blocks)")

    stats_sc = Scaler(STATS_FEATURES).fit(data, ~val)
    demo_sc = Scaler(DEMO_FEATURES).fit(data, ~val)
    X_stats = torch.from_numpy(stats_sc.transform(data)).to(device)
    X_demo = torch.from_numpy(demo_sc.transform(data)).to(device)
    IX = torch.from_numpy(data["ix"].astype(np.int64)).to(device)
    IY = torch.from_numpy(data["iy"].astype(np.int64)).to(device)
    crs_codes = {c: i for i, c in enumerate(sorted(set(data["crs"])))}
    CRS = torch.tensor([crs_codes[c] for c in data["crs"]], device=device)

    model = SimilarityBlock(len(STATS_FEATURES), len(DEMO_FEATURES), args.arch, args.dim, not args.no_pretrained).to(device)
    backbone = list(model.raster.backbone.parameters())
    bb_ids = {id(p) for p in backbone}
    others = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr_backbone}, {"params": others, "lr": args.lr}],
                            weight_decay=args.weight_decay)

    train_loader = build_loader(args.db, data["tile_id"][train_idx], True, args.batch_size, args.workers, True)
    rng = np.random.default_rng(args.seed)
    val_sample = np.sort(rng.choice(val_idx, size=min(args.val_sample, len(val_idx)), replace=False))
    val_loader = build_loader(args.db, data["tile_id"][val_sample], False, args.batch_size, args.workers, False)

    steps_per_epoch = len(train_loader)
    total = steps_per_epoch * args.epochs
    warm = min(steps_per_epoch, max(1, int(0.03 * total)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODEL_DIR / "similarity-block.pt"
    best, history = -1.0, []
    log(f"training {args.arch} dim={args.dim} batch={args.batch_size} epochs={args.epochs} "
        f"steps/epoch={steps_per_epoch} simclr_weight={args.simclr_weight}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), {"total": 0.0, "rs": 0.0, "rd": 0.0, "sd": 0.0, "rr": 0.0}
        for step, (img, idx) in enumerate(train_loader, 1):
            gidx = torch.from_numpy(train_idx[idx.numpy()]).to(device)
            x = img.to(device, non_blocking=True).float() / 255.0
            xs = tab_augment(X_stats[gidx])
            xd = tab_augment(X_demo[gidx])
            mask = overlap_mask(IX[gidx], IY[gidx], CRS[gidx])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                zr, zs, zd = model.raster(x), model.stats(xs), model.demo(xd)
                scale = model.scale()
                l_rs, l_rd, l_sd = clip_loss(zr, zs, scale, mask), clip_loss(zr, zd, scale, mask), clip_loss(zs, zd, scale, mask)
                loss = l_rs + l_rd + l_sd
                l_rr = torch.zeros((), device=device)
                if args.simclr_weight > 0:          # second augmented raster view: within-modality invariance
                    x2 = torch.rot90(x.flip(3), random.randint(0, 3), dims=(2, 3))
                    l_rr = clip_loss(zr, model.raster(x2), scale, mask)
                    loss = loss + args.simclr_weight * l_rr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            for k, v in zip(run, (loss, l_rs, l_rd, l_sd, l_rr)):
                run[k] += v.item()
            if step % args.log_every == 0 or step == steps_per_epoch:
                rate = step * args.batch_size / (time.time() - t0)
                log(f"  ep {epoch} {step}/{steps_per_epoch}  loss {run['total'] / step:.3f}  "
                    f"(r-s {run['rs'] / step:.3f}  r-d {run['rd'] / step:.3f}  s-d {run['sd'] / step:.3f}"
                    + (f"  r-r {run['rr'] / step:.3f}" if args.simclr_weight > 0 else "")
                    + f")  temp {1 / model.scale().item():.3f}  {rate:.0f} tiles/s")

        # ---- validation on a fixed geographic hold-out sample
        zr = encode_rasters(model, val_loader, device, tta=False)
        vs = torch.from_numpy(val_sample).to(device)
        zs, zd = encode_tab(model.stats, X_stats[vs]), encode_tab(model.demo, X_demo[vs])
        mask = overlap_mask(IX[vs], IY[vs], CRS[vs])
        m = {"r->d": retrieval(zr, zd, mask), "r->s": retrieval(zr, zs, mask), "s->d": retrieval(zs, zd, mask)}
        zj = F.normalize(zr + zs + zd, dim=-1)
        m["eff_rank"] = effective_rank(zj)
        m["hubness"] = hubness_skew(zj)
        score = float(np.mean([m[p]["R@10"] for p in ("r->d", "r->s", "s->d")]))
        log(f"  val ep {epoch}: " + "  ".join(f"{p} R@1 {m[p]['R@1']:.3f} R@10 {m[p]['R@10']:.3f}" for p in ("r->d", "r->s", "s->d"))
            + f"  eff_rank {m['eff_rank']:.1f}/{args.dim}  hubness_skew {m['hubness']:.2f}  ({(time.time() - t0) / 60:.1f} min)")
        history.append({"epoch": epoch, "train_loss": run["total"] / steps_per_epoch, **m})
        if score > best:
            best = score
            torch.save({
                "config": vars(args) | {"arch": args.arch, "dim": args.dim, "n_stats": len(STATS_FEATURES),
                                        "n_demo": len(DEMO_FEATURES), "crs_codes": crs_codes},
                "stats_scaler": stats_sc.state(), "demo_scaler": demo_sc.state(),
                "model": model.state_dict(), "epoch": epoch, "val": m,
            }, ckpt_path)
            log(f"  saved {ckpt_path} (mean R@10 {score:.3f})")
    (MODEL_DIR / "history.json").write_text(json.dumps(history, indent=1))
    del train_loader, val_loader

    # ---- embed every tile with the best checkpoint and write to the database
    log("embedding all tiles with the best checkpoint ...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
    all_loader = build_loader(args.db, data["tile_id"], False, args.batch_size, args.workers, False)
    zr = encode_rasters(model, all_loader, device, tta=not args.no_tta)
    del all_loader
    zs, zd = encode_tab(model.stats, X_stats), encode_tab(model.demo, X_demo)
    zb = F.normalize(zr + zs, dim=-1)
    zj = F.normalize(zr + zs + zd, dim=-1)
    write_embeddings(args, data["tile_id"], val, zr, zs, zd, zb, zj, best, history[-1])


def write_embeddings(args, tile_ids, val, zr, zs, zd, zb, zj, best, last):
    con = duckdb.connect(str(args.db))
    dim = zr.shape[1]
    con.execute(f"""
        CREATE OR REPLACE TABLE tile_embeddings (
            tile_id VARCHAR PRIMARY KEY, split VARCHAR,
            emb_raster FLOAT[{dim}], emb_stats FLOAT[{dim}], emb_demo FLOAT[{dim}],
            emb_built FLOAT[{dim}], emb_joint FLOAT[{dim}])
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS embedding_runs (
            trained_at TIMESTAMP, model_path VARCHAR, arch VARCHAR, dim INTEGER, epochs INTEGER,
            n_tiles INTEGER, best_mean_r10 DOUBLE, last_val JSON)
    """)
    arrs = [z.cpu().numpy().astype(np.float32) for z in (zr, zs, zd, zb, zj)]
    split = np.where(val, "val", "train")
    chunk = 20000
    for i in range(0, len(tile_ids), chunk):
        rows = [(tile_ids[j], split[j], *[a[j].tolist() for a in arrs]) for j in range(i, min(i + chunk, len(tile_ids)))]
        con.executemany("INSERT INTO tile_embeddings VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("INSERT INTO embedding_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [datetime.now(), str(MODEL_DIR / "similarity-block.pt"), args.arch, dim, args.epochs,
                 len(tile_ids), best, json.dumps(last)])
    con.close()
    log(f"wrote {len(tile_ids):,} rows to tile_embeddings (dim {dim}); best mean R@10 {best:.3f}")


# ---------------------------------------------------------------------------------------------------
# Inference helpers for the map application
# ---------------------------------------------------------------------------------------------------
def load_model(path: Path = MODEL_DIR / "similarity-block.pt", device: str | None = None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = SimilarityBlock(cfg["n_stats"], cfg["n_demo"], cfg["arch"], cfg["dim"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, Scaler.from_state(ck["stats_scaler"]), Scaler.from_state(ck["demo_scaler"]), device


@torch.no_grad()
def embed_tiles(model, stats_sc, demo_sc, device, pngs: list[bytes], stats_rows: list[dict], demo_rows: list[dict],
                tta: bool = True) -> dict[str, np.ndarray]:
    """Embed new tiles built the same way as build-db.py builds them (same PNG channels, same stat and
    demographic columns). Returns unit vectors for each embedding kind, shape [n, dim]."""
    o = (RASTER_PX - CROP_PX) // 2
    imgs = torch.stack([torch.from_numpy(np.ascontiguousarray(decode_png(p)[o:o + CROP_PX, o:o + CROP_PX])).permute(2, 0, 1)
                        for p in pngs]).to(device).float() / 255.0
    zr = sum(model.raster(torch.rot90(imgs, k, dims=(2, 3))) for k in range(4)) if tta else model.raster(imgs)
    zr = F.normalize(zr, dim=-1)
    cols_s = {c: np.array([float(r.get(c, np.nan) if r.get(c) is not None else np.nan) for r in stats_rows]) for c, _ in stats_sc.spec}
    cols_d = {c: np.array([float(r.get(c, np.nan) if r.get(c) is not None else np.nan) for r in demo_rows]) for c, _ in demo_sc.spec}
    zs = model.stats(torch.from_numpy(stats_sc.transform(cols_s)).to(device))
    zd = model.demo(torch.from_numpy(demo_sc.transform(cols_d)).to(device))
    out = {"raster": zr, "stats": zs, "demo": zd,
           "built": F.normalize(zr + zs, dim=-1), "joint": F.normalize(zr + zs + zd, dim=-1)}
    return {k: v.float().cpu().numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description="Train the similarity-block embedding encoders.")
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3, help="LR for MLPs, heads and temperature")
    ap.add_argument("--lr-backbone", type=float, default=1e-4, help="LR for the pretrained ResNet trunk")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--simclr-weight", type=float, default=0.0, help=">0 adds a second raster view (doubles raster compute)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-tta", action="store_true", help="skip 4-rotation averaging for the final embeddings")
    ap.add_argument("--workers", type=int, default=12, help="loader processes; 12 keeps an RTX 4060 fed (~1000 tiles/s)")
    ap.add_argument("--val-sample", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=None, help="train on a random subset of tiles (smoke test)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
