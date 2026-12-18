"""s33 -- how much of the leak-free protein state's advantage is the target's own complex?

The per-protein-block control of Appendix L removes the target protein from the model that
scores it, but leaves its complex partners in.  Here the blocks are whole connected components
of the CORUM co-membership graph, with the same number of proteins held out per fold, so a
protein is scored by a model that saw neither it nor any protein that shares a complex with it
(transitively).  Everything else -- architecture, lines, folds, ridge, scoring -- is identical.
"""
import json, os, sys
import numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "/scratch/users/xiangz/294Proj"
OUT = f"{R}/out/s33score"
A = pd.read_csv(f"{R}/out/s7/leakfree_r2.csv")          # per-index blocks (partners present)
B = pd.read_csv(f"{OUT}/leakfree_r2.csv")               # complex blocks (partners absent)
D = pd.read_csv(f"{R}/out/s5c/per_protein_tissue_r2.csv")[["protein", "tissue", "own_rna", "prot_latent"]]

fold = np.load(f"{R}/out/s5fold/complex_folds.npy")
prot = pd.read_csv(f"{R}/out/s1/proteins.csv").symbol.astype(str).to_numpy()
corum = set()
comp_size = {}
ix = {s: i for i, s in enumerate(prot)}
par = list(range(len(prot)))
def find(a):
    while par[a] != a:
        par[a] = par[par[a]]; a = par[a]
    return a
for line in open(f"{R}/data/ext/corum/corum_enrichr.gmt"):
    f = line.rstrip("\n").split("\t")
    if not f[0].endswith("(human)"):
        continue
    k = [ix[g] for g in f[2:] if g in ix]
    corum.update(prot[i] for i in k)
    for b in k[1:]:
        ra, rb = find(k[0]), find(b)
        if ra != rb:
            par[rb] = ra
root = np.array([find(i) for i in range(len(prot))])
sz = pd.Series(root).map(pd.Series(root).value_counts()).to_numpy()
INFO = pd.DataFrame({"protein": prot, "component_size": sz})

M = (A.rename(columns={"prot_latent_leakfree": "partners_in"})
       .merge(B.rename(columns={"prot_latent_leakfree": "partners_out"})[["protein", "tissue", "partners_out"]],
              on=["protein", "tissue"])
       .merge(D, on=["protein", "tissue"], how="left")
       .merge(INFO, on="protein", how="left"))
M["in_corum"] = M.protein.isin(corum)
M.to_csv(f"{OUT}/compare.csv", index=False)

def med(d, c):
    return float(np.nanmedian(d[c]))

rep = {"n_rows": int(len(M)), "n_proteins": int(M.protein.nunique()),
       "giant_component_size": int(sz.max())}
for name, d in (("all", M), ("corum", M[M.in_corum]), ("non_corum", M[~M.in_corum]),
                ("giant_component", M[M.component_size >= 100]),
                ("small_complexes", M[(M.component_size > 1) & (M.component_size < 100)])):
    if not len(d):
        continue
    rep[name] = {"n": int(len(d)),
                 "partners_in": med(d, "partners_in"), "partners_out": med(d, "partners_out"),
                 "leaky": med(d, "prot_latent"), "own_rna": med(d, "own_rna"),
                 "paired_drop": float(np.nanmedian(d.partners_in - d.partners_out)),
                 "frac_pos_in": float(np.nanmean(d.partners_in > 0)),
                 "frac_pos_out": float(np.nanmean(d.partners_out > 0)),
                 "retained": float(med(d, "partners_out") / med(d, "partners_in"))}
    print(name, json.dumps(rep[name]), flush=True)

# families
fams = {"ribosome": r"^RP[SL]\d", "mitoribosome": r"^MRP[SL]", "proteasome": r"^PSM",
        "chaperonin": r"^CCT\d", "eif": r"^EIF3", "spliceosome": r"^(SNRP|SF3|PRPF)"}
rep["families"] = {}
for f, pat in fams.items():
    d = M[M.protein.str.match(pat)]
    if len(d) < 50:
        continue
    rep["families"][f] = {"n": int(len(d)), "partners_in": med(d, "partners_in"),
                          "partners_out": med(d, "partners_out"),
                          "retained": float(med(d, "partners_out") / med(d, "partners_in"))}
print(json.dumps(rep["families"], indent=1), flush=True)
json.dump(rep, open(f"{OUT}/s33_report.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "families"}, indent=1))
