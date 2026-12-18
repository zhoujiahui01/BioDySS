# BioStrucTag-2

BioStrucTag-2 extends BioStrucTag beyond single structural snapshots by incorporating **conformational ensembles** derived from molecular dynamics (MD) simulations, enabling the identification of key dynamic structural features associated with enzyme enantioselectivity and substrate recognition.


BioStrucTag-2 is developed by QUB HuangGroup: https://www.huanggroup.co.uk/

Find more AI tools in our enzyme design platform (LEAD-Zyme): https://www.greencatalysis.co.uk/lead-zyme


## Dependencies

This package is tested with Python 3.10.16 and CUDA 12.8 on Ubuntu 22.04.

- Python 3.10 
- PyTorch 2.6.0 
- Transformers 4.51.3 
- pyuul 0.4.2 
- scikit-learn 1.6.1 
- pandas 2.2.3 
- numpy 1.26.4 
- tensorflow 2.18.0 
- joblib 1.4.2 
- tqdm 4.67.1 

## Quick start

Use the pre-prepared `example/example.csv` and ensemble PDB file `example/1ZK4-100-frames.pdb`. The PDB filenames should match the Items column.

Run the command below to generate 3D embeddings.

```bash
python scripts/prepare_ensemble_embeddings.py \
  --substrate-selection "resn MOL" \
  --radius 10
```

`--substrate-selection`: PyMOL selection expression. 

`--radius 10` keeps all full protein residues within 10 Å of the substrate.

3D embeddings `*_se3.npz` saves fixed-size inputs for the SE(3) graph network. The dimensions are controlled by `--max-frames` and `--max-atoms`, respectively. Zero-padding and masking are applied where the actual size is smaller to ensure consistent input shapes across all samples for the SE(3) model.


## Training Workflow

### 1. Preparing the Ensemble Structures

The ensemble structures are generated from Amber molecular dynamics (MD) trajectories. The `cpptraj` tool is used to export these as multi-model PDB files—suitable for visualization—which are then stored in the `data/structures/` directory. Each PDB file represents a specific protein variant to be modeled and may contain multiple conformations.

BioStrucTag-2 is not restricted to any specific source for these ensembles; they can also be derived from other MD software, alternative conformational sampling methods, or structural prediction models.

Additionally, prepare a `data/mutations.csv` file containing a `Mutations` column and the target label column(s) for prediction, and place the wild-type sequence in `data/wildtype.fasta`.


### 2. Extracting Active Sites for an Ensemble

Define the active site using a PyMOL selection expression for the substrate and key catalytic residues. For example:

```bash
python scripts/active_site_extract.py \
  --substrate-selection "resn MOL" \
  --key-residues "A:142,A:155" \
  --radius 10
```

The `--substrate-selection` argument accepts a PyMOL selection expression;

The `--key-residues` argument takes a comma-separated list of residue identifiers;

The `--radius 10` parameter retains all protein residues located within 10 Å of the substrate or the key residues, while ensuring that the substrate and the key residues themselves are always included.


### 3. Generating 1D and 3D Embeddings

Generate sequences based on the mutation table:

```bash
python scripts/genesequences_from_csv.py --input mutations.csv --fasta wildtype.fasta --output sequences.csv
```

Generate both structural and sequence embeddings:

```bash
python scripts/prepare_ensemble_embeddings.py \
  --substrate-selection "resn MOL" \
  --key-residues "A:142,A:155" \
  --spatial-size 32 \
  --pooling mean \
  --save-frame-embeddings
```

- `--spatial-size 32`: Crops or zero-pads each frame (voxel grid) to a size of `32 × 32 × 32`.
- `--pooling mean`: Computes the element-wise mean across all conformations for a given sample, resulting in a fixed-size 3D embedding. Alternatively, `max` can be used to take the element-wise maximum.
- `--save-frame-embeddings`: Saves the individual, unaggregated frame-level tensors for inspection; only the aggregated `.npy` files are used for training.


### 4. Training

```bash
python scripts/training.py \
  --label <LABEL_COLUMN> \
  --structure-encoder se3 \
  --ensemble-pooling attention \
  --fusion cross-attention
```

Replace `<LABEL_COLUMN>` with the name of the target property column from `data/mutations.csv`.


## Directory Structure

```text
BioStrucTag-2/
├─ data/
│  ├─ structures/                  # PDB files of complex ensembles for training
│  ├─ activesite/<variant>/         # Active sites extracted for each conformation
│  ├─ mutations.csv
│  └─ wildtype.fasta
├─ example/
│  └─ ensemble_complex_pdb/         # Location for ensemble PDB files (for quick start)
├─ outputs/
│  ├─ sequences.csv
│  ├─ 1D_embeddings/
│  └─ 3D_embeddings/
│     └─ ensemble_manifest.json
├─ models/
└─ scripts/
└─ prepare_ensemble_embeddings.py
```


Reference:
```text
Lu, Z, Zhou, J, Han, T, Zhang, Z, Xu, W*, Cen, Y*, Jiang, C, Zhang, J, Guo, X, Cao, C, Huang, M* & Wu, Q*, Precisely accessing all possible stereoisomers of chiral alcohols with multiple 1stereocenters enabled by machine learning-empowered protein engineering, manuscript under review.
```
