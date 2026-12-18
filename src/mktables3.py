"""The slope-simulation table; separate because s23 finishes after the others."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mktables import R, num, pval, table  # noqa: E402
J = lambda p: json.load(open(f"{R}/{p}"))

# ------------------------------------------------------------------ slopesim
sim = pd.read_csv(f"{R}/out/s23/simulation.csv")
rows = []
for (lam, beta), g in sim.groupby(["lam", "beta"]):
    rows.append(f"{lam:.1f} & {beta:.0f} & {num(np.mean(g.naive-g.true))} & {num(np.mean(g.detect-g.true))} & "
                f"{num(np.mean(g.rna-g.true))} & {num(np.mean(g.both-g.true))} & {num(g.beta_hat.mean(),2)} \\\\")
s23r = {c: {"mean_bias": float((sim[c]-sim.true).mean()), "max_abs_bias": float((sim[c]-sim.true).abs().max())} for c in ("naive","detect","rna","both")}
table("slopesim", "rrrrrrr",
      "$\\lambda$ & $\\beta$ & naive & $+$detection & $+$mRNA error & $+$both & $\\hat\\beta$ \\\\", rows,
      "Simulation recovery of the within-tissue slope, on the real tissue structure and missingness "
      "rate. Columns are the mean signed error of the estimated slope, averaged over the four true "
      "slopes $\\{0, 0.3, 0.7, 1.0\\}$; $\\lambda$ is mRNA reliability and $\\beta$ the detection "
      "slope. Correcting detection alone or mRNA error alone leaves most of the bias "
      f"(mean ${s23r['detect']['mean_bias']:+.3f}$ and ${s23r['rna']['mean_bias']:+.3f}$ against "
      f"${s23r['naive']['mean_bias']:+.3f}$ uncorrected); correcting both removes it "
      f"(${s23r['both']['mean_bias']:+.4f}$, worst case ${s23r['both']['max_abs_bias']:.3f}$). The "
      "last column shows the detection slope is itself recovered.",
      "tab:slopesim", sep="5pt")

print("done3")
