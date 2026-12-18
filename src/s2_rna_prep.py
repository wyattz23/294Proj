"""Build the RNA count matrix matched to the proteomics lines.

Writes counts (lines x genes), TPM, gene names, and per-line metadata including the
data_source (Sanger/Broad) that scVI will take as a batch covariate.
Usage: python -I src/s2_rna_prep.py <counts.csv> <tpm.csv> <model_list.csv> <s1dir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd

cnt_p, tpm_p, model_p, s1dir, outdir = sys.argv[1:6]
os.makedirs(outdir, exist_ok=True)

prot_models = pd.read_csv(f"{s1dir}/models.csv")["model_id"].astype(str).tolist()
prot_set = set(prot_models)
print(f"{len(prot_set)} proteomics lines", flush=True)


def read_wide(path):
    hdr = pd.read_csv(path, nrows=3, header=None, low_memory=False)
    model_id = hdr.iloc[0, 3:].to_numpy().astype(str)
    model_name = hdr.iloc[1, 3:].to_numpy().astype(str)
    source = hdr.iloc[2, 3:].to_numpy().astype(str)
    body = pd.read_csv(path, skiprows=4, header=None, low_memory=False)
    genes = body.iloc[:, 0].to_numpy().astype(str)
    ens = body.iloc[:, 1].to_numpy().astype(str)
    M = body.iloc[:, 3:].to_numpy(dtype=np.float32).T       # lines x genes
    return model_id, model_name, source, genes, ens, M


mid, mname, src, genes, ens, C = read_wide(cnt_p)
print("counts", C.shape, flush=True)
mid2, _, _, genes2, _, T = read_wide(tpm_p)
assert (mid2 == mid).all() and (genes2 == genes).all()

# keep lines that also have proteomics
keep_l = np.array([m in prot_set for m in mid])
print(f"{keep_l.sum()} of {len(mid)} RNA lines have proteomics", flush=True)
mid, mname, src, C, T = mid[keep_l], mname[keep_l], src[keep_l], C[keep_l], T[keep_l]

# drop duplicate model ids (keep the first), drop all-zero genes
_, first = np.unique(mid, return_index=True)
first.sort()
mid, mname, src, C, T = mid[first], mname[first], src[first], C[first], T[first]

# Library QC. One line (MZ1-PC: 169k reads, 58 genes above 1) is a failed library that sat in every
# early fit as a huge-leverage outlier. TPM in this release is ALREADY log2(TPM+1); never log it again.
good = np.nansum(T > 1, axis=1) >= 5000
print("failed libraries dropped:", list(mname[~good]), flush=True)
mid, mname, src, C, T = mid[good], mname[good], src[good], C[good], T[good]

expressed = (C > 0).mean(0) > 0.05
C, T, genes, ens = C[:, expressed], T[:, expressed], genes[expressed], ens[expressed]
print("after gene filter", C.shape, flush=True)

meta = pd.read_csv(model_p, low_memory=False)
cols = [c for c in ["model_id", "model_name", "tissue", "cancer_type", "sample_site",
                    "growth_properties", "msi_status", "ploidy"] if c in meta.columns]
meta = meta[cols].drop_duplicates("model_id")
info = pd.DataFrame({"model_id": mid, "model_name": mname, "data_source": src}).merge(
    meta, on="model_id", how="left", suffixes=("", "_meta"))

np.save(f"{outdir}/rna_counts.npy", C)
np.save(f"{outdir}/rna_tpm.npy", T)
pd.DataFrame({"gene_symbol": genes, "ensembl": ens}).to_csv(f"{outdir}/rna_genes.csv", index=False)
info.to_csv(f"{outdir}/rna_models.csv", index=False)

rep = {"n_lines": int(C.shape[0]), "n_genes": int(C.shape[1]),
       "source_counts": info["data_source"].value_counts().to_dict(),
       "lib_size_median": float(np.median(C.sum(1))),
       "tissue_counts": info["tissue"].value_counts().head(20).to_dict() if "tissue" in info else {}}
json.dump(rep, open(f"{outdir}/rna_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2), flush=True)
