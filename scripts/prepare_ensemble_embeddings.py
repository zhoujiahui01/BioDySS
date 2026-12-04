#!/usr/bin/env python3
"""One-command preparation of pooled 3D ensemble embeddings (and optional 1D embeddings)."""

import argparse
import subprocess
import sys
from pathlib import Path


def run(command):
    print("[RUN]", " ".join(map(str, command)))
    subprocess.run(command, check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract ensemble active sites and generate fixed-size embeddings."
    )
    parser.add_argument("--substrate-selection", required=True,
                        help='PyMOL selection, e.g. "resn NAD".')
    parser.add_argument("--key-residues", required=True,
                        help='Catalytic residues, e.g. "A:45,A:88".')
    parser.add_argument("--radius", type=float, default=10.0)
    parser.add_argument("--structures-dir", default=None,
                        help="Input PDB folder; defaults to data/structures.")
    parser.add_argument("--spatial-size", type=int, default=32)
    parser.add_argument("--pooling", choices=("mean", "max"), default="mean")
    parser.add_argument("--save-frame-embeddings", action="store_true")
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--skip-1d", action="store_true",
                        help="Do not run ESM sequence embedding generation.")
    return parser.parse_args()


def main():
    args = parse_args()
    scripts = Path(__file__).resolve().parent
    extract = [sys.executable, scripts / "active_site_extract.py",
               "--substrate-selection", args.substrate_selection,
               "--key-residues", args.key_residues, "--radius", str(args.radius)]
    if args.structures_dir:
        extract.extend(["--structures-dir", args.structures_dir])
    if args.align:
        extract.append("--align")
    run(extract)

    voxelise = [sys.executable, scripts / "generate_3Dembeddings.py",
                "--spatial-size", str(args.spatial_size), "--pooling", args.pooling]
    if args.save_frame_embeddings:
        voxelise.append("--save-frame-embeddings")
    run(voxelise)

    if not args.skip_1d:
        run([sys.executable, scripts / "generate_1Dembeddings.py"])
    print("[DONE] Embeddings are available under outputs/.")


if __name__ == "__main__":
    main()
