#!/usr/bin/env python3
"""Voxelise conformational ensembles and pool them to one fixed-size input/sample."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pyuul import VolumeMaker, utils
from tqdm import tqdm


def tensor_to_numpy(tensor):
    if getattr(tensor, "is_sparse", False):
        tensor = tensor.to_dense()
    return tensor.detach().cpu().numpy()


def normalise_voxel(voxel: np.ndarray) -> np.ndarray:
    """Remove only pyuul's batch axis, never singleton spatial/channel axes."""
    if voxel.ndim == 5 and voxel.shape[0] == 1:
        voxel = voxel[0]
    if voxel.ndim != 4:
        raise ValueError(f"Expected [C, X, Y, Z], received {voxel.shape}")
    return voxel.astype(np.float32, copy=False)


def centre_crop_or_pad(voxel: np.ndarray, spatial_size: int) -> np.ndarray:
    """Produce a fixed [C, S, S, S] tensor without distorting voxel values."""
    result = np.zeros((voxel.shape[0], spatial_size, spatial_size, spatial_size), dtype=np.float32)
    source, destination = [], []
    for current in voxel.shape[1:]:
        if current >= spatial_size:
            start = (current - spatial_size) // 2
            source.append(slice(start, start + spatial_size))
            destination.append(slice(0, spatial_size))
        else:
            start = (spatial_size - current) // 2
            source.append(slice(0, current))
            destination.append(slice(start, start + current))
    result[(slice(None), *destination)] = voxel[(slice(None), *source)]
    return result


def discover_ensembles(input_dir: Path):
    """Yield V2 directories, plus root PDBs as one-frame legacy samples."""
    for directory in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        members = sorted(directory.glob("*.pdb"))
        if members:
            yield directory.name, members
    for pdb in sorted(input_dir.glob("*.pdb")):
        yield pdb.stem.replace("_activesite", ""), [pdb]


def voxelise(pdb_file: Path, voxels, device: str, spatial_size: int) -> np.ndarray:
    coords, atom_names = utils.parsePDB(str(pdb_file))
    channels = utils.atomlistToChannels(atom_names)
    radii = utils.atomlistToRadius(atom_names)
    volume = voxels(coords.to(device), radii.to(device), channels.to(device))
    return centre_crop_or_pad(normalise_voxel(tensor_to_numpy(volume)), spatial_size)


def parse_args():
    parser = argparse.ArgumentParser(description="Create fixed-size pooled 3D ensemble embeddings.")
    parser.add_argument("--input-dir", default=None, help="Defaults to data/activesite.")
    parser.add_argument("--output-dir", default=None, help="Defaults to outputs/3D_embeddings.")
    parser.add_argument("--spatial-size", type=int, default=32,
                        help="Final voxel length S, producing [channels, S, S, S].")
    parser.add_argument("--pooling", choices=("mean", "max"), default="mean",
                        help="How to combine an arbitrary number of conformations.")
    parser.add_argument("--save-frame-embeddings", action="store_true",
                        help="Also save unpooled [n_models, C, S, S, S] arrays as .npz files.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.spatial_size < 8:
        raise ValueError("--spatial-size must be at least 8 for the 3D CNN")
    root = Path(__file__).resolve().parents[1]
    input_dir = Path(args.input_dir) if args.input_dir else root / "data" / "activesite"
    output_dir = Path(args.output_dir) if args.output_dir else root / "outputs" / "3D_embeddings"
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    ensembles = list(discover_ensembles(input_dir))
    if not ensembles:
        raise RuntimeError(f"No active-site PDB files found in {input_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    voxels = VolumeMaker.Voxels(device=device, sparse=True)
    manifest = {}
    for sample, pdb_files in tqdm(ensembles, desc="Voxelising ensembles", ncols=90):
        frames = []
        for pdb_file in pdb_files:
            try:
                frames.append(voxelise(pdb_file, voxels, device, args.spatial_size))
            except Exception as error:
                print(f"[FAILED] {sample}/{pdb_file.name}: {error}")
        if not frames:
            print(f"[WARNING] Skipping {sample}: no frames were voxelised")
            continue
        stacked = np.stack(frames, axis=0)
        pooled = stacked.mean(axis=0) if args.pooling == "mean" else stacked.max(axis=0)
        np.save(output_dir / f"{sample}_activesite_voxel.npy", pooled.astype(np.float32))
        if args.save_frame_embeddings:
            np.savez_compressed(output_dir / f"{sample}_frames.npz", frames=stacked)
        manifest[sample] = {"n_input_models": len(pdb_files), "n_voxelised_models": len(frames),
                            "pooling": args.pooling, "shape": list(pooled.shape)}

    with (output_dir / "ensemble_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(f"[INFO] Wrote {len(manifest)} pooled embedding(s) to {output_dir}")


if __name__ == "__main__":
    main()
