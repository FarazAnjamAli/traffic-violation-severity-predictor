"""Prepare both datasets for the ANN project.

Helmet (VOC boxes -> classification crops):
  - exact (MD5) + near-duplicate (dHash) images are merged into groups
  - splits are made BY GROUP, so crops of one photo / duplicates never span splits
Car damage (minor/moderate/severe):
  - original train+validation are merged, de-duplicated, cross-class duplicate
    groups (same image, different label) are dropped, then re-split by group into
    train/val/test.
Writes ./prepared/ and ./prepared/prep_report.json
"""
import hashlib, json, random, shutil, sys, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "prepared"
SEED = 42
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
NEAR_DUP_HAMMING = 4      # dHash bits (of 64) treated as near-duplicate
MIN_BOX = 24              # drop helmet boxes smaller than this (px, w or h)
PAD = 0.15                # context padding around each helmet box
CROP_SIZE = None          # keep native crop size; resize happens in training


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def dhash(p):
    im = Image.open(p).convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits)  # 8 bytes


POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def merge_boxes(box_lists):
    """Union of boxes from all copies of one image. Same-class boxes with IoU>=0.5 are one box;
    overlapping boxes with different classes are a label conflict and both are dropped."""
    keep = []  # [name, coords, conflict]
    for bl in box_lists:
        for name, c in bl:
            for k in keep:
                if iou(c, k[1]) >= 0.5:
                    if k[0] != name:
                        k[2] = True
                    break
            else:
                keep.append([name, c, False])
    return [(n, c) for n, c, f in keep if not f], sum(1 for _, _, f in keep if f)


def group_images(paths):
    """Union-find over exact (md5) and near (dHash) duplicates. Returns (group_id list, stats)."""
    n = len(paths)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_md5 = defaultdict(list)
    for i, p in enumerate(paths):
        by_md5[md5(p)].append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            union(idx[0], j)
    exact_groups = sum(1 for v in by_md5.values() if len(v) > 1)
    exact_roots = len({find(i) for i in range(n)})

    H = np.stack([dhash(p) for p in paths])  # n x 8 uint8
    for i in range(n - 1):
        d = POP[np.bitwise_xor(H[i], H[i + 1:])].sum(axis=1)
        for j in np.nonzero(d <= NEAR_DUP_HAMMING)[0]:
            union(i, i + 1 + int(j))
    roots = [find(i) for i in range(n)]
    stats = {
        "images": n,
        "exact_duplicate_groups": exact_groups,
        "groups_after_exact": exact_roots,
        "groups_after_near": len(set(roots)),
    }
    return roots, stats


def split_groups(group_ids, strata, rng):
    """Assign each group to a split. strata: dict group -> stratum label (balances splits per stratum)."""
    assign = {}
    by_stratum = defaultdict(list)
    for g in sorted(set(group_ids)):
        by_stratum[strata[g]].append(g)
    for s, gs in sorted(by_stratum.items(), key=lambda kv: str(kv[0])):
        rng.shuffle(gs)
        n = len(gs)
        n_train = round(n * SPLITS["train"])
        n_val = round(n * SPLITS["val"])
        for k, g in enumerate(gs):
            assign[g] = "train" if k < n_train else "val" if k < n_train + n_val else "test"
    return assign


def prep_helmet(report):
    img_dir, ann_dir = ROOT / "images", ROOT / "annotations"
    imgs = sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.jpeg"))
    roots, stats = group_images(imgs)
    gid = {p: r for p, r in zip(imgs, roots)}
    rep = defaultdict(list)
    for p, r in gid.items():
        rep[r].append(p)

    # Annotations per group (use first image of each group; duplicates share the same boxes)
    def boxes(p):
        x = ann_dir / (p.stem + ".xml")
        if not x.exists():
            return []
        out = []
        for o in ET.parse(x).getroot().findall("object"):
            name = o.findtext("name")
            b = o.find("bndbox")
            out.append((name, [int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]))
        return out

    group_boxes, differing, class_conflict_boxes = {}, 0, 0
    for r, ps in rep.items():
        ps.sort()
        bx = [boxes(p) for p in ps]
        if any(sorted(map(str, b)) != sorted(map(str, bx[0])) for b in bx[1:]):
            differing += 1
        merged, nconf = merge_boxes(bx)
        group_boxes[r] = merged
        class_conflict_boxes += nconf
    stats["groups_with_differing_annotations"] = differing
    stats["boxes_dropped_class_conflict_between_duplicates"] = class_conflict_boxes

    cls_map = {"With Helmet": "helmet", "Without Helmet": "no_helmet"}
    strata = {r: ("has_no_helmet" if any(n == "Without Helmet" for n, _ in group_boxes[r]) else "helmet_only") for r in rep}
    rng = random.Random(SEED)
    assign = split_groups(list(rep), strata, rng)

    dropped_small = Counter()
    invalid_boxes = Counter()
    counts = defaultdict(Counter)
    manifest = []
    for r, ps in sorted(rep.items()):
        p = ps[0]
        im = Image.open(p).convert("RGB")
        W, H = im.size
        for k, (name, (x0, y0, x1, y1)) in enumerate(group_boxes[r]):
            c = cls_map[name]
            # corrupted annotation: box lies (partly) outside the image by more than 2 px
            if x0 < -2 or y0 < -2 or x1 > W + 2 or y1 > H + 2 or x1 <= x0 or y1 <= y0:
                invalid_boxes[c] += 1
                continue
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if (x1 - x0) < MIN_BOX or (y1 - y0) < MIN_BOX:
                dropped_small[c] += 1
                continue
            pw, ph = int((x1 - x0) * PAD), int((y1 - y0) * PAD)
            box = (max(0, x0 - pw), max(0, y0 - ph), min(W, x1 + pw), min(H, y1 + ph))
            sp = assign[r]
            d = OUT / "helmet" / sp / c
            d.mkdir(parents=True, exist_ok=True)
            fn = f"{p.stem}_{k}.png"
            im.crop(box).save(d / fn)
            counts[sp][c] += 1
            manifest.append(f"{sp},{c},{fn},{p.name},{r}")
    (OUT / "helmet").mkdir(parents=True, exist_ok=True)
    (OUT / "helmet" / "manifest.csv").write_text("split,class,file,source_image,group\n" + "\n".join(manifest))
    stats.update({
        "min_box_px": MIN_BOX, "padding": PAD,
        "dropped_small_boxes": dict(dropped_small),
        "dropped_invalid_boxes_outside_image": dict(invalid_boxes),
        "crops_per_split": {s: dict(c) for s, c in counts.items()},
        "images_per_split": dict(Counter(assign.values())),
    })
    report["helmet"] = stats


def prep_car(report):
    base = ROOT / "data3a"
    items = []  # (path, label)
    for sp in ("training", "validation"):
        for cdir in sorted((base / sp).iterdir()):
            if cdir.is_dir():
                lab = cdir.name.split("-", 1)[1]
                for p in sorted(cdir.iterdir()):
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        items.append((p, lab))
    paths = [p for p, _ in items]
    roots, stats = group_images(paths)
    glabels = defaultdict(set)
    for (p, lab), r in zip(items, roots):
        glabels[r].add(lab)
    conflict = {r for r, s in glabels.items() if len(s) > 1}
    stats["cross_class_conflict_groups_dropped"] = len(conflict)
    stats["images_in_dropped_conflict_groups"] = sum(1 for r in roots if r in conflict)

    keep = {}  # group -> (path, label): one representative per group
    for (p, lab), r in zip(items, roots):
        if r not in conflict and r not in keep:
            keep[r] = (p, lab)
    strata = {r: lab for r, (_, lab) in keep.items()}
    assign = split_groups(list(keep), strata, random.Random(SEED))
    counts = defaultdict(Counter)
    manifest = []
    for r, (p, lab) in sorted(keep.items()):
        sp = assign[r]
        d = OUT / "car_damage" / sp / lab
        d.mkdir(parents=True, exist_ok=True)
        fn = f"{p.parent.parent.name}_{p.name}"
        shutil.copy2(p, d / fn)
        counts[sp][lab] += 1
        manifest.append(f"{sp},{lab},{fn},{r}")
    (OUT / "car_damage" / "manifest.csv").write_text("split,class,file,group\n" + "\n".join(manifest))
    stats["images_kept"] = len(keep)
    stats["images_per_split"] = {s: dict(c) for s, c in counts.items()}
    report["car_damage"] = stats


if __name__ == "__main__":
    if OUT.exists():  # deletion is not enabled in this folder: move the old output aside
        trash = ROOT / "_to_delete"
        trash.mkdir(exist_ok=True)
        k = 0
        while (trash / f"prepared_{k}").exists():
            k += 1
        OUT.rename(trash / f"prepared_{k}")
    OUT.mkdir(parents=True)
    report = {"seed": SEED, "splits": SPLITS, "near_dup_hamming_bits": NEAR_DUP_HAMMING}
    prep_helmet(report)
    prep_car(report)
    (OUT / "prep_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
