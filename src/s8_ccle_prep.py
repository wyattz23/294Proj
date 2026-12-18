"""Build a CCLE TMT protein matrix aligned to the ProCan lines and protein panel.

CCLE columns are named CELLLINE_TISSUE_TenPxNN; several TenPx runs can carry the same line,
so those are averaged. Line names are matched to Cell Model Passports by a normalized name
(uppercase, alphanumeric only), which is how CCLE writes them.

Usage: python -I src/s8_ccle_prep.py <ccle.csv.gz> <model_list.csv> <s1dir> <outdir>
"""
import sys, os, json, re
import numpy as np
import pandas as pd

ccle_p, model_p, s1dir, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


df = pd.read_csv(ccle_p, low_memory=False)
val_cols = [c for c in df.columns if re.search(r"_TenPx\d+$", c) and not c.endswith("_Peptides")]
print(f"{len(val_cols)} CCLE sample columns, {len(df)} protein rows", flush=True)

sym = df["Gene_Symbol"].astype(str).to_numpy()
V = df[val_cols].to_numpy(dtype=np.float32)          # proteins x samples

# CCLE names look like MDAMB468_BREAST, and the tissue suffix itself can contain
# underscores (HAEMATOPOIETIC_AND_LYMPHOID_TISSUE), so the line name is the leading
# field(s). Keep every prefix as a candidate and resolve against the lookup later.
line_of = [re.sub(r"_TenPx\d+$", "", c) for c in val_cols]
line_cands = []
for x in line_of:
    parts = x.split("_")
    cands = [norm("".join(parts[:k])) for k in range(1, len(parts) + 1)]
    line_cands.append([c for c in cands if c])
line_norm = [c[0] for c in line_cands]

# average repeated runs of the same line
uniq = sorted(set(line_norm))
idx = {u: [i for i, l in enumerate(line_norm) if l == u] for u in uniq}
M = np.full((len(uniq), V.shape[0]), np.nan, np.float32)
for r, u in enumerate(uniq):
    cols = idx[u]
    with np.errstate(invalid="ignore"):
        M[r] = np.nanmean(V[:, cols], axis=1)
print("CCLE matrix", M.shape, flush=True)

# collapse duplicate gene symbols by mean
sdf = pd.DataFrame(M, columns=sym)
sdf = sdf.T.groupby(level=0).mean().T
ccle_sym = sdf.columns.to_numpy().astype(str)
M = sdf.to_numpy(dtype=np.float32)

# map to Cell Model Passports model ids
meta = pd.read_csv(model_p, low_memory=False)
name_cols = [c for c in ["model_name", "synonyms", "CCLE_ID", "BROAD_ID"] if c in meta.columns]
lookup = {}
for _, row in meta.iterrows():
    for c in name_cols:
        v = row.get(c)
        if pd.isna(v):
            continue
        for piece in str(v).split(";"):
            k = norm(piece)
            if k and k not in lookup:
                lookup[k] = row["model_id"]
cand_of = {}
for cands, first in zip(line_cands, line_norm):
    cand_of.setdefault(first, cands)
def resolve(u):
    for c in cand_of.get(u, [u]):
        if c in lookup:
            return lookup[c]
    return ""
mid = np.array([resolve(u) for u in uniq])
ok = mid != ""
print(f"matched {ok.sum()} of {len(uniq)} CCLE lines to model ids", flush=True)

pm = pd.read_csv(f"{s1dir}/models.csv")
prot = pd.read_csv(f"{s1dir}/proteins.csv")
procan_ids = set(pm.model_id.astype(str))
shared_mask = ok & np.isin(mid, list(procan_ids))
print(f"{shared_mask.sum()} CCLE lines also in ProCan", flush=True)

M, mid, uniq = M[shared_mask], mid[shared_mask], np.array(uniq)[shared_mask]
# align proteins to the ProCan panel
pos = {s: i for i, s in enumerate(ccle_sym)}
col = np.array([pos.get(s, -1) for s in prot.symbol.astype(str)])
has = col >= 0
A = np.full((M.shape[0], len(prot)), np.nan, np.float32)
A[:, has] = M[:, col[has]]
print(f"{has.sum()} of {len(prot)} ProCan proteins found in CCLE", flush=True)

np.save(f"{outdir}/ccle_X.npy", A)
np.save(f"{outdir}/ccle_obs.npy", np.isfinite(A))
pd.DataFrame({"model_id": mid, "ccle_name": uniq}).to_csv(f"{outdir}/ccle_models.csv", index=False)
json.dump({"n_lines": int(A.shape[0]), "n_proteins_matched": int(has.sum()),
           "missing_frac": float(np.isnan(A[:, has]).mean())},
          open(f"{outdir}/ccle_report.json", "w"), indent=2)
print(json.dumps(json.load(open(f"{outdir}/ccle_report.json")), indent=2), flush=True)
