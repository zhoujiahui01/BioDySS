# BioDySS

BioDySS: Biocatalysis through Dynamic Structure-based Substrate Specificity.

<div align=center>
<img width="500" height="460" alt="image" src="https://github.com/user-attachments/assets/06d3d7ea-850c-4399-8259-41eba4075ec5" />


**BioDySS is developed by QUB HuangGroup:**  https://www.huanggroup.co.uk/

**Find more AI tools in our enzyme design platform:** https://www.greencatalysis.co.uk/lead-zyme

</div>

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

Use the pre-prepared `example/example.csv` and unzip the ensemble PDB file `example/1ZK4-100-frames.pdb`. The PDB filenames should match the Items column.

Run the command below to generate 3D embeddings.

```bash
python scripts/prepare_ensemble_embeddings.py \
  --substrate-selection "resn MOL" \
```

`--substrate-selection`: PyMOL selection expression. 

3D embeddings `*_se3.npz` saves fixed-size inputs for the SE(3) graph network. The dimensions are controlled by `--max-frames` and `--max-atoms`, respectively.


## Training Workflow

### 1. Preparing the Ensemble Structures

Prepare `data/mutations.csv` with an `Items` column and one or more target label columns. Place the wild-type amino-acid sequence in `data/wildtype.fasta`.

Ensemble structures can be generated from Amber molecular-dynamics trajectories. In the reference workflow, `cpptraj` exports each trajectory as a multi-model PDB file, which is placed in `data/structures/`. Each PDB stem must match the corresponding value in the `Items` column.

BioDySS is not restricted to Amber. Ensembles from other MD packages, alternative conformational-sampling methods, or structural prediction methods can be used, provided that every PDB contains the substrate required for active-site selection.


### 2. Generating 1D Embeddings

Generate sequences (Optional):

```bash
python scripts/genesequences_from_csv.py \
  --input data/mutations.csv \
  --fasta data/wildtype.fasta \
  --output sequences.csv
```

Then generate frozen ESM-2 embeddings:

```bash
python scripts/generate_1Dembeddings.py
```

One embedding per item is saved under `outputs/1D_embeddings/`.


### 3. Generating 3D Embeddings

Create SE3 structural inputs for the PDB files in `data/structures/` :

```bash
python scripts/prepare_ensemble_embeddings.py \
  --input-csv data/mutations.csv \
  --structures-dir data/structures \
  --substrate-selection "resn MOL" \
  --radius 10
```

Alternatively, you can choose the voxel representation:

```bash
python scripts/prepare_ensemble_embeddings.py \
  --input-csv data/mutations.csv \
  --structures-dir data/structures \
  --substrate-selection "resn MOL" \
  --radius 10 \
  --structure-encoder voxel \
  --spatial-size 32 \
  --pooling mean
```

### 4. Training

`training.py` uses the SE3 ensemble model by default. It reads the matching 1D ESM embedding and `<item>_se3.npz` structural input for each row in `data/mutations.csv`.

```bash
python scripts/training.py \
  --label <LABEL_COLUMN> \
  --ensemble-pooling attention \
  --fusion cross-attention
```

Replace `<LABEL_COLUMN>` with the name of the target property column in `data/mutations.csv`. 


## Directory Structure

```text
BioDySS/
├─ data/
│  ├─ structures/
│  ├─ activesite/
│  ├─ mutations.csv
│  └─ wildtype.fasta
├─ outputs/
│  ├─ sequences.csv
│  ├─ 1D_embeddings/
│  └─ 3D_embeddings/
├─ models/
├─ example/
└─ scripts/
```


Reference:

```text
Lu, Z, Zhou, J, Han, T, Ding, Y, Xia, K, Zhang, J, Xu, W*, Cen, Y*, Huang, M* & Wu, Q*, Machine learning-empowered stereodivergent protein engineering with broad substrate scope: access to all four stereoisomers of β-hydroxy nitriles bearing two stereocenters, manuscript under review.

Lu, Z, Zhou, J, Han, T, Zhang, Z, Xu, W*, Cen, Y*, Jiang, C, Zhang, J, Guo, X, Cao, C, Huang, M* & Wu, Q*, Precisely accessing all possible stereoisomers of chiral alcohols with multiple 1 stereocenters enabled by machine learning-empowered protein engineering, 2026 Nature Synthesis. (https://www.nature.com/articles/s44160-026-01144-y)

```
