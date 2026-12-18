"""Encode the matched RNA with scVI (negative binomial, as designed for counts).

Cell lines play the role of cells. data_source (Sanger/Broad) is the batch covariate,
which matters because the merged release mixes two pipelines.
Usage: python -I src/s3_scvi.py <rnadir> <outdir> [n_latent] [n_hvg]
"""
import sys, os, json
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scvi
import torch

rnadir, outdir = sys.argv[1], sys.argv[2]
n_latent = int(sys.argv[3]) if len(sys.argv) > 3 else 32
n_hvg = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
os.makedirs(outdir, exist_ok=True)
scvi.settings.seed = 0

C = np.load(f"{rnadir}/rna_counts.npy")
genes = pd.read_csv(f"{rnadir}/rna_genes.csv")
info = pd.read_csv(f"{rnadir}/rna_models.csv")
print("counts", C.shape, flush=True)
# 51 genes carry NaN in the merged release; drop them rather than impute
good = ~np.isnan(C).any(0)
print(f"dropping {int((~good).sum())} genes with NaN", flush=True)
C, genes = C[:, good], genes.loc[good].reset_index(drop=True)

A = ad.AnnData(X=np.rint(C).astype(np.float32))
A.var_names = [f"{s}|{e}" for s, e in zip(genes.gene_symbol, genes.ensembl)]
A.var["gene_symbol"] = genes.gene_symbol.to_numpy()
A.obs = info.set_index(info.model_id.astype(str)).copy()
A.obs_names = info.model_id.astype(str).to_numpy()
A.layers["counts"] = A.X.copy()

# seurat_v3 picks HVGs from raw counts, which is what scVI wants
sc.pp.highly_variable_genes(A, n_top_genes=n_hvg, flavor="seurat_v3",
                            layer="counts", batch_key="data_source", subset=True)
print("after HVG", A.shape, flush=True)

scvi.model.SCVI.setup_anndata(A, layer="counts", batch_key="data_source")
model = scvi.model.SCVI(A, n_latent=n_latent, n_layers=2, n_hidden=256, gene_likelihood="nb")
model.train(max_epochs=800, early_stopping=True, early_stopping_patience=50,
            batch_size=128, accelerator="gpu" if torch.cuda.is_available() else "cpu")

Z = model.get_latent_representation()
np.save(f"{outdir}/scvi_latent.npy", Z)
A.obs[["model_id", "model_name", "data_source"] +
      ([c for c in ["tissue", "cancer_type"] if c in A.obs.columns])].to_csv(
          f"{outdir}/scvi_models.csv", index=False)
pd.Series(A.var_names).to_csv(f"{outdir}/scvi_genes.csv", index=False, header=["gene"])
model.save(f"{outdir}/scvi_model", overwrite=True)

hist = model.history
rep = {"n_lines": int(A.n_obs), "n_genes": int(A.n_vars), "n_latent": n_latent,
       "final_elbo_train": float(hist["elbo_train"].iloc[-1]) if "elbo_train" in hist else None,
       "final_elbo_val": float(hist["elbo_validation"].iloc[-1]) if "elbo_validation" in hist else None,
       "epochs": int(len(hist["elbo_train"])) if "elbo_train" in hist else None}
json.dump(rep, open(f"{outdir}/scvi_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2), flush=True)
