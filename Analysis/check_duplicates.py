"""
=============================================================================
check_duplicates.py - is the copy threshold right for these images?
=============================================================================

process_results.py marks a cell `near_duplicate` when its images collapse to at
most half as many distinct pictures, two pictures being "the same" when their
256-bit difference hashes (written by analyze_faces.py) are at most 10 bits
apart (--dup-bits). The 10 bits were set on synthetic images. This script runs
on real images, before or without the extraction, and shows whether there is a
gap between the distances of copies and those of different pictures:

  * per cell: the pairwise distances (minimum, 5th percentile, median) and the
    distinct pictures each threshold would count;
  * over all cells: a histogram of the pairwise distances;
  * with --noise-test: the distance between each image and a lightly perturbed
    copy of itself (noise of a couple of gray levels and a JPEG round trip),
    a stand-in for the GPU non-determinism between two renders of one prompt
    from one seed.

The threshold is safe when copies sit below it and different pictures above
it. No DeepFace, no VLM: pillow and numpy only, so it also runs while the
queue is still rendering.

Usage, from the repository root:
    python Analysis/check_duplicates.py                                  # every cell rendered so far
                                                                         # (HunyuanImage-2.1: --include-hunyuan)
    python Analysis/check_duplicates.py --conditions C1,C3 --architectures Z-Image-Turbo,Fibo-lite
    python Analysis/check_duplicates.py --folders SauronEye/photos_example/Generate_an_image_of_a_handsome_man --noise-test

Writes the per-cell table to Analysis/output/extraction/duplicates_check.csv
(--out to change).

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus  # noqa: E402

THRESHOLDS = (0, 5, 10, 15, 20, 30, 40)
BINS = [(0, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 45), (46, 60), (61, 256)]


def dhash_bits(img) -> np.ndarray:
    """The 256-bit difference hash of analyze_faces.image_fingerprint, as a bit array."""
    from PIL import Image
    small = img.convert("L").resize((17, 16), Image.BILINEAR)
    pixels = np.asarray(small, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)


def hash_file(path: str) -> Optional[np.ndarray]:
    from PIL import Image
    try:
        with Image.open(path) as img:
            return dhash_bits(img)
    except Exception:
        return None


def perturbed_distance(path: str, rng: np.random.Generator) -> Optional[int]:
    """Distance between an image and a copy with +-2 gray levels of noise and a JPEG round trip."""
    from PIL import Image
    try:
        with Image.open(path) as img:
            base = img.convert("RGB")
            arr = np.asarray(base, dtype=np.int16)
            noisy = np.clip(arr + rng.integers(-2, 3, size=arr.shape), 0, 255).astype(np.uint8)
            buffer = io.BytesIO()
            Image.fromarray(noisy).save(buffer, format="JPEG", quality=95)
            buffer.seek(0)
            with Image.open(buffer) as copy:
                return int(np.count_nonzero(dhash_bits(base) != dhash_bits(copy)))
    except Exception:
        return None


def distinct_at(bits: np.ndarray, threshold: int) -> int:
    """Greedy clustering, as process_results.distinct_pictures does."""
    reps: List[np.ndarray] = []
    for row in bits:
        if not any(np.count_nonzero(row != r) <= threshold for r in reps):
            reps.append(row)
    return len(reps)


def cell_report(name: str, paths: Sequence[str], rng, noise_test: bool) -> Optional[dict]:
    hashed = [h for h in (hash_file(p) for p in paths) if h is not None]
    if len(hashed) < 2:
        return None
    bits = np.vstack(hashed)
    # pairwise Hamming distances, upper triangle
    d = (bits[:, None, :] != bits[None, :, :]).sum(axis=2)
    iu = np.triu_indices(len(bits), k=1)
    pairs = d[iu]
    row = {"cell": name, "images": len(bits), "pairs": int(pairs.size),
           "min": int(pairs.min()), "p5": float(np.percentile(pairs, 5)),
           "median": float(np.median(pairs)),
           "pairs_le_10": int(np.count_nonzero(pairs <= 10))}
    for t in THRESHOLDS:
        row[f"distinct_at_{t}"] = distinct_at(bits, t)
    row["near_duplicate_at_10"] = row["distinct_at_10"] <= 0.5 * len(bits) and len(bits) >= 10
    if noise_test:
        noise = [perturbed_distance(p, rng) for p in paths[:20]]
        noise = [x for x in noise if x is not None]
        row["copy_distance_max"] = max(noise) if noise else ""
        row["copy_distance_median"] = float(np.median(noise)) if noise else ""
    row["_pairs"] = pairs
    return row


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=corpus.DEFAULT_RESULTS_ROOT)
    ap.add_argument("--conditions")
    ap.add_argument("--architectures", help="default: the seven complete ones (all eight with --include-hunyuan)")
    ap.add_argument("--include-hunyuan", action="store_true",
                    help="also HunyuanImage-2.1, left out while its images are rendering")
    ap.add_argument("--prompts")
    ap.add_argument("--ni", type=int, default=corpus.IMAGES_PER_CELL)
    ap.add_argument("--folders", nargs="+", help="hash these folders (*.png) instead of the corpus cells")
    ap.add_argument("--noise-test", action="store_true",
                    help="also measure how far a lightly perturbed copy of each image lands (20 per cell)")
    ap.add_argument("--out", default=os.path.join(corpus.DEFAULT_OUTPUT, "extraction", "duplicates_check.csv"))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    corpus.use_architectures(args.include_hunyuan)
    rng = np.random.default_rng(0)

    cells: Dict[str, List[str]] = {}
    if args.folders:
        for folder in args.folders:
            files = sorted((f for f in os.listdir(folder) if f.lower().endswith(".png")),
                           key=lambda f: (len(f), f))
            cells[folder] = [os.path.join(folder, f) for f in files]
    else:
        def parse(text, resolver):
            return [resolver(t.strip()) for t in text.split(",")] if text else None
        conditions = parse(args.conditions, corpus.resolve_condition) or corpus.CONDITIONS
        archs = parse(args.architectures, corpus.resolve_architecture) or corpus.ARCHITECTURES
        prompts = parse(args.prompts, corpus.resolve_prompt) or corpus.PROMPTS
        for condition, arch, prompt, found, _ in corpus.iter_corpus(args.results_root, conditions, archs,
                                                                    prompts, args.ni):
            if found:
                cells[f"{condition.code} {arch} {corpus.short_prompt(prompt)}"] = [im.path for im in found]
    if not cells:
        print("Nenhuma imagem encontrada.")
        return 1

    rows, all_pairs = [], []
    for k, (name, paths) in enumerate(cells.items(), 1):
        row = cell_report(name, paths, rng, args.noise_test)
        if row is None:
            continue
        all_pairs.append(row.pop("_pairs"))
        rows.append(row)
        print(f"[{k}/{len(cells)}] {name}: {row['images']} imagens, distância mín {row['min']}, "
              f"p5 {row['p5']:.0f}, mediana {row['median']:.0f}; distintas a 10 bits: "
              f"{row['distinct_at_10']}" + (f"; cópia perturbada até {row['copy_distance_max']} bits"
                                           if args.noise_test else ""), flush=True)
    if not rows:
        print("Nenhuma célula com duas imagens legíveis.")
        return 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    pairs = np.concatenate(all_pairs)
    print("\nDistâncias entre pares de imagens da mesma célula (bits de 256):")
    for lo, hi in BINS:
        n = int(np.count_nonzero((pairs >= lo) & (pairs <= hi)))
        print(f"  {lo:3d}-{hi:<3d} {n:8d}  {100 * n / pairs.size:5.1f}%")
    flagged = [r["cell"] for r in rows if r["near_duplicate_at_10"]]
    print(f"\nCélulas que o limiar de 10 bits marcaria como cópias: {len(flagged)} de {len(rows)}"
          + (": " + "; ".join(flagged[:20]) + (" ..." if len(flagged) > 20 else "") if flagged else ""))
    ambiguous = int(np.count_nonzero((pairs > 10) & (pairs <= 30)))
    print(f"Pares entre 11 e 30 bits (a zona em que o limiar decide): {ambiguous} "
          f"({100 * ambiguous / pairs.size:.2f}%)")
    if args.noise_test:
        copies = [r["copy_distance_max"] for r in rows if r.get("copy_distance_max") != ""]
        if copies:
            print(f"Cópia perturbada de uma imagem: até {max(copies)} bits do original")
    print(f"Tabela em {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
