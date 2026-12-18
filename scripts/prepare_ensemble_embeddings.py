#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path

def run(command):
    print("[RUN]", " ".join(map(str, command)))
    subprocess.run(command, check=True)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract active sites listed in a CSV and generate structural inputs."
    )
    parser.add_argument("--substrate-selection", required=True,
                        help='PyMOL selection, e.g. "resn MOL".')
    parser.add_argument("--radius", type=float, default=10.0)
    parser.add_argument("--structures-dir", default=None,
                        help="Input PDB folder; defaults to example/ for the Quick Start.")
    parser.add_argument("--input-csv", default="example/example.csv",
                        help="CSV whose Items column lists PDB stems (default: example/example.csv).")
    parser.add_argument("--spatial-size", type=int, default=32)
    parser.add_argument("--pooling", choices=("mean", "max"), default="mean")
    parser.add_argument("--structure-encoder", choices=("voxel", "se3"), default="se3",
                        help="Default se3 writes fixed-shape graph tensors; voxel calls the legacy pyuul pipeline.")
    parser.add_argument("--save-frame-embeddings", action="store_true")
    parser.add_argument("--max-frames", type=int, default=100, help="SE3 fixed frame dimension.")
    parser.add_argument("--max-atoms", type=int, default=2048, help="SE3 fixed atom dimension per frame.")
    parser.add_argument("--align", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    scripts = Path(__file__).resolve().parent
    root = scripts.parent
    input_csv = Path(args.input_csv)
    if not input_csv.is_absolute():
        input_csv = root / input_csv
    structures_dir = Path(args.structures_dir) if args.structures_dir else root / "example"
    extract = [sys.executable, scripts / "active_site_extract.py",
               "--substrate-selection", args.substrate_selection,
               "--radius", str(args.radius),
               "--structures-dir", structures_dir, "--input-csv", input_csv]
    if args.align:
        extract.append("--align")
    run(extract)

    if args.structure_encoder == "voxel":
        voxelise = [sys.executable, scripts / "generate_3Dembeddings.py",
                    "--spatial-size", str(args.spatial_size), "--pooling", args.pooling]
        if args.save_frame_embeddings:
            voxelise.append("--save-frame-embeddings")
        run(voxelise)
    else:
        run([sys.executable, scripts / "generate_se3_inputs.py", "--input-csv", input_csv,
             "--max-frames", str(args.max_frames), "--max-atoms", str(args.max_atoms)])
    output_dir = root / "outputs" / "3D_embeddings"
    extraction_log = root / "data" / "activesite" / "active_site_extraction_log.json"
    processing_log = {"parameters": vars(args), "resolved_paths": {"input_csv": str(input_csv),
                      "structures_dir": str(structures_dir)}, "active_site_extraction_log": str(extraction_log)}
    if extraction_log.exists():
        processing_log["extraction_summary"] = json.loads(extraction_log.read_text(encoding="utf-8"))
    manifest_name = "ensemble_manifest.json" if args.structure_encoder == "voxel" else "se3_manifest.json"
    manifest_path = output_dir / manifest_name
    if manifest_path.exists():
        processing_log["embedding_manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    log_path = output_dir / "preparation_log.json"
    log_path.write_text(json.dumps(processing_log, indent=2), encoding="utf-8")
    print(f"[INFO] Preparation log written to {log_path}")
    print("[DONE] Structural inputs are available under outputs/3D_embeddings/. ")


if __name__ == "__main__":
    main()
