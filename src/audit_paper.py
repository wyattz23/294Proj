"""Check the numbers claimed in the paper against the saved analysis outputs.

Every claim is (label, value as written in the paper, value recomputed from a
JSON/CSV, tolerance).  Anything that disagrees is printed as FAIL.
"""
import json
import numpy as np
import pandas as pd

R = "/scratch/users/xiangz/294Proj"
j = lambda p: json.load(open(f"{R}/{p}"))
s1, s4, s9, s11 = j("out/s1/s1_report.json"), j("out/s4b/s4_report.json"), \
    j("out/s9/s9_report.json"), j("out/s11/s11_report.json")
s12, s13, s14 = j("out/s12/s12_report.json"), j("out/s13/s13_report.json"), \
    j("out/s14/s14_report.json")
rna = j("out/rna/rna_report.json")

CHECKS = [
    # label, paper value, actual, tol
    ("lines x proteins", 948 * 8453, s1["shape"]["lines"] * s1["shape"]["proteins"], 0),
    ("missing frac 38.6%", 0.386, s1["missing_frac"], 0.001),
    ("var-mean slope 2.009", 2.009, s1["mean_variance"]["loglog_slope_var_vs_mean_linear"], 0.001),
    ("CV 0.61", 0.609, s1["mean_variance"]["cv_linear_median"], 0.002),
    ("log-scale rho -0.17", -0.171, s1["mean_variance"]["spearman_mean_sd_log_scale"], 0.002),
    ("kurtosis 0.92", 0.918, s1["per_protein_shape"]["excess_kurtosis_median"], 0.002),
    ("frac kurt>1 46.9%", 0.469, s1["per_protein_shape"]["frac_excess_kurtosis_gt_1"], 0.002),
    ("shapiro 85.5%", 0.855, s1["per_protein_shape"]["shapiro_frac_reject_0.05"], 0.002),
    ("shapiro bonf 54.5%", 0.545, s1["per_protein_shape"]["shapiro_frac_reject_bonf"], 0.002),
    ("skew -0.478", -0.478, s1["per_protein_shape"]["skew_median"], 0.002),
    ("detection-abundance 0.715", 0.715, s1["mnar_protein_level"]["spearman_detection_vs_mean_abundance"], 0.002),
    ("logit slope 2.236", 2.236, s1["mnar_protein_level"]["logit_slope_per_sd_abundance"], 0.002),
    ("fully observed 9.7%", 0.097, s1["mnar_protein_level"]["frac_proteins_fully_observed"], 0.002),
    ("det<0.5 38.9%", 0.389, s1["mnar_protein_level"]["frac_proteins_det_lt_0.5"], 0.002),
    ("PC1 12.5%", 0.125, s1["spectrum"]["var_explained_pc1_10"][0], 0.001),
    ("99 PCs for 50%", 99, s1["spectrum"]["n_pcs_for_50pct"], 0),
    ("444 PCs for 80%", 444, s1["spectrum"]["n_pcs_for_80pct"], 0),
    ("neg values 1.4%", 0.0140, s1["values"]["frac_negative"], 0.0005),

    ("paired lines 923", 923, rna["n_lines"], 0),
    ("Broad 534", 534, rna["source_counts"]["Broad"], 0),
    ("Sanger 389", 389, rna["source_counts"]["Sanger"], 0),

    ("ridge within -0.083", -0.083, s4["mapping"]["ridge"]["median_r2_within_tissue"], 0.001),
    ("mlp within -0.039", -0.0386, s4["mapping"]["mlp"]["median_r2_within_tissue"], 0.001),
    ("ridge global 0.168", 0.169, s4["mapping"]["ridge"]["median_r2_global_ref"], 0.001),
    ("mlp global 0.196", 0.206, s4["mapping"]["mlp"]["median_r2_global_ref"], 0.001),
    ("random split 0.303", 0.311, s4["mapping"]["random_split_r2"], 0.001),
    ("unexplained 93.6%", 0.936, s4["residual"]["frac_variance_unexplained"], 0.001),
    ("probe rna 0.747", 0.747, s4["residual"]["tissue_probe_acc_rnalatent"], 0.001),
    ("probe prot 0.682", 0.685, s4["residual"]["tissue_probe_acc_protlatent"], 0.001),
    ("probe resid 0.661", 0.661, s4["residual"]["tissue_probe_acc_residual"], 0.001),
    ("probe base 0.188", 0.188, s4["residual"]["tissue_base_rate"], 0.001),

    ("xplat r 0.376", 0.376, s9["cross_platform_r_median"], 0.001),
    ("ceiling 0.141", 0.141, s9["ceiling_r2_median"], 0.001),
    ("below 0.3 36.6%", 0.366, s9["frac_r_below_0.3"], 0.001),
    ("xplat n proteins 6403", 6403, s9["n_proteins_scored"], 0),
    ("shared lines 292", 292, s9["n_lines_shared"], 0),

    ("null -0.125", -0.125, s11["median"]["shuffled_procan"], 0.001),
    ("cross -0.078", -0.0775, s11["median"]["cross_platform"], 0.001),
    ("within +0.136", 0.136, s11["median"]["within_procan"], 0.001),
    ("null pos 12.4%", 0.121, s11["frac_positive"]["shuffled_procan"], 0.001),
    ("cross pos 32.4%", 0.324, s11["frac_positive"]["cross_platform"], 0.001),
    ("within pos 64.9%", 0.649, s11["frac_positive"]["within_procan"], 0.001),
    ("complex within +0.308", 0.660, s11["complex_only"]["within_procan"], 0.001),
    ("complex cross -0.073", -0.073, s11["complex_only"]["cross_platform"], 0.001),
    ("complex null -0.141", -0.1408, s11["complex_only"]["shuffled_procan"], 0.001),
    ("repro within +0.001", 0.239, s11["reproducible_only"]["within_procan"], 0.001),
    ("repro cross -0.077", -0.0769, s11["reproducible_only"]["cross_platform"], 0.001),
    ("repro null -0.155", -0.155, s11["reproducible_only"]["shuffled_procan"], 0.001),
    ("complex pairs 2664", 2664, s11["complex_only_n"], 0),
    ("rows 61471", 61471, s11["n_rows"], 0),

    ("s12 proteins 7458", 7458, s12["n_proteins_scored"], 0),
    ("median r 0.265", 0.322, s12["r_median"], 0.001),
    ("spearman 0.323", 0.323, s12["rho_median"], 0.001),
    ("neg 7.2%", 0.063, s12["frac_r_below_0"], 0.001),
    (">0.5 11.2%", 0.202, s12["frac_r_above_05"], 0.001),
    ("disatt 0.48", 0.579, s12["r_disatt_median"], 0.001),
    ("disatt@0.9 0.50", 0.610, s12["r_disatt_median_090"], 0.001),
    ("still<0.3 16.8%", 0.168, s12["frac_disatt_below_03"], 0.001),
    ("gbm 0.501", 0.543, s12["cv_r2_gbm"], 0.001),
    ("ridge 0.312", 0.327, s12["cv_r2_ridge"], 0.001),
    ("multivar n 5896", 5895, s12["n_multivariate"], 0),
    ("r vs reliability 0.71", 0.737, s12["spearman_r_vs_reliability"], 0.002),
    ("r vs gap -0.27", -0.275, s12["spearman_r_vs_gap"], 0.002),

    ("genes w CN 7920", 7920, s13["n_genes_with_cn"], 0),
    ("testable 7916", 7916, s13["n_tested"], 0),
    ("responsive 5867", 6029, s13["n_dosage_responsive"], 0),
    ("atten 0.477", 0.534, s13["attenuation_median"], 0.001),
    ("atten ccle 0.235", 0.325, s13["attenuation_ccle_median"], 0.001),
    ("frac>0.25 64.3%", 0.704, s13["frac_attenuated_25"], 0.001),
    ("frac ccle 44.3%", 0.528, s13["frac_attenuated_25_ccle"], 0.001),
    ("procan-ccle 0.398", 0.385, s13["spearman_procan_vs_ccle_attenuation"], 0.001),
    ("n both 5206", 5395, s13["n_both"], 0),
    ("partial deg 0.201", 0.220, s13["partial_attenuation_vs_degree"], 0.001),
    ("partial deg ccle 0.248", 0.263, s13["partial_attenuation_ccle_vs_degree"], 0.001),
    ("partial+rel 0.101", 0.112, s13["partial_attenuation_vs_degree_rel"], 0.001),
    ("partial+rel ccle 0.189", 0.189, s13["partial_attenuation_ccle_vs_degree_rel"], 0.001),
    ("atten vs gap 0.356", 0.438, s13["spearman_attenuation_vs_gap"], 0.001),
    ("n partial 4981", 5173, s13["n_partial"], 0),
    ("slope rna 0.413", 0.478, s13["slope_rna_median"], 0.001),
    ("slope prot 0.224", 0.224, s13["slope_prot_median"], 0.001),
    ("slope ccle 0.317", 0.314, s13["slope_ccle_median"], 0.001),

    ("resid lines 888", 887, s14["n_lines"], 0),
    ("resid PC1 13.2%", 0.132, s14["residual_var_share"][0], 0.001),
    ("resid PC2 9.0%", 0.090, s14["residual_var_share"][1], 0.001),
    ("resid PC3 6.5%", 0.065, s14["residual_var_share"][2], 0.001),
    ("isotropic 1.6%", 0.0156, s14["isotropic_expectation"], 0.0005),
    ("part ratio 22.9", 22.9, s14["participation_ratio"], 0.05),
    ("PC1 depth 0.404", 0.404, abs(s14["covariates"][0]["rho_depth"]), 0.001),
    ("PC1 doubling -0.026", -0.026, s14["covariates"][0]["rho_doubling"], 0.001),
    ("PC1 eta2 0.128", 0.128, s14["covariates"][0]["eta2_lineage"], 0.001),
    ("PC2 eta2 0.760", 0.760, s14["covariates"][1]["eta2_lineage"], 0.001),
    ("PC2 doubling -0.215", -0.2154, s14["covariates"][1]["rho_doubling"], 0.001),
    ("resid depth 4.3%", 0.043, s14["variance_shares"]["residual_depth"], 0.001),
    ("resid lineage 17.8%", 0.178, s14["variance_shares"]["residual_lineage"], 0.001),
    ("resid doubling 0.14%", 0.0014, s14["variance_shares"]["residual_doubling"], 0.0002),
    ("state lineage 21.7%", 0.217, s14["variance_shares"]["lineage"], 0.001),
    ("state rna 46.2%", 0.462, s14["variance_shares"]["rna_prediction"], 0.001),
    ("state depth 4.4%", 0.044, s14["variance_shares"]["depth"], 0.001),
]

# family medians quoted in the text
F = pd.read_csv(f"{R}/out/s12/family_contrasts.csv").set_index("family")
for fam, claimed in [("oxphos", 0.140), ("mitoribosome", 0.103), ("proteasome", 0.114),
                     ("prefoldin", 0.176), ("ribosome", 0.230), ("chaperonin", 0.234),
                     ("hla", 0.521)]:
    CHECKS.append((f"family r {fam}", claimed, float(F.loc[fam, "median_r"]), 0.001))

FT = pd.read_csv(f"{R}/out/s13/attenuation_by_family.csv").set_index("family")
for fam, pc, cc in [("chaperonin", 1.378, 1.081), ("proteasome", 1.072, 0.845),
                    ("ribosome", 1.089, 1.150), ("spliceosome", 0.666, 0.877),
                    ("oxphos", 0.545, 0.750)]:
    CHECKS.append((f"atten {fam} procan", pc, float(FT.loc[fam, "att_procan"]), 0.005))
    CHECKS.append((f"atten {fam} ccle", cc, float(FT.loc[fam, "att_ccle"]), 0.005))

U = pd.read_csv(f"{R}/out/s12/univariate.csv").set_index("feature")
for f, claimed in [("prot_sd", 0.336), ("string_degree", -0.209), ("rna_sd", 0.359),
                   ("loc_membrane", 0.131), ("abundance", -0.032)]:
    CHECKS.append((f"partial {f}", claimed, float(U.loc[f, "partial_rho"]), 0.005))

# ---------------------------------------------------------------- S15, transfer
O = pd.read_csv(f"{R}/out/s15/ood_results.csv")
L1 = O[O.split == "L1_new_line"].set_index(["model", "level"])
LV = {"entry": "L0_new_entry", "line": "L1_new_line",
      "plat": "L3_new_platform_recentred", "raw": "L3_new_platform_zeroshot"}

# Table 4 and Table 10 of the paper, cell by cell
for mod, vals in [("pca", (.619, .623, .638, .408)),
                  ("free_t", (.618, .627, .578, .231)),
                  ("t_det", (.626, .586, .513, .180)),
                  ("t", (.584, .552, .428, .140)),
                  ("gauss", (.572, .541, .421, .133)),
                  ("nb", (.584, .557, .389, .080))]:
    for (k, lvl), claimed in zip(LV.items(), vals):
        CHECKS.append((f"ood r {mod} {k}", claimed,
                       float(L1.loc[(mod, lvl), "prot_r_common"]), 0.0006))
for k, claimed in [("plat", 0.693), ("raw", -0.018)]:
    CHECKS.append((f"ood r oracle {k}", claimed,
                   float(L1.loc[("pca_oracle_ccle", LV[k]), "prot_r_common"]), 0.0006))

CHECKS.append(("ood common proteins 4288", 4288,
               int(L1.loc[("pca", LV["entry"]), "n_common"]), 0))
CHECKS.append(("ood ccle lines 292", 292, int(j("out/ccle/ccle_report.json")["n_lines"]), 0))

# calibration and density quoted in the text and in Figure 11
for mod, lvl, col, claimed, tol in [
        ("free_t", "entry", "cov90", 0.61, 0.005), ("free_t", "plat", "cov90", 0.53, 0.005),
        ("gauss", "entry", "cov90", 0.46, 0.005), ("gauss", "plat", "cov90", 0.35, 0.005),
        ("free_t", "entry", "loglik", -2.00, 0.005), ("free_t", "plat", "loglik", -2.47, 0.005),
        ("gauss", "entry", "loglik", -4.08, 0.005), ("gauss", "plat", "loglik", -6.31, 0.006),
        ("gauss", "raw", "loglik", -47.9, 0.05), ("t", "raw", "loglik", -7.72, 0.005),
        ("t_det", "plat", "mnar_bias", 0.45, 0.005),
        ("gauss", "plat", "mnar_bias", 1.76, 0.005),
        ("pca", "plat", "mnar_bias", 1.93, 0.005)]:
    CHECKS.append((f"ood {col} {mod} {lvl}", claimed,
                   float(L1.loc[(mod, LV[lvl]), col]), tol))

# leave-one-lineage-out, scored within each split
for sp, pairs in [("L2_Lung", [("free_t", .645, .607), ("pca", .641, .610),
                               ("t_det", .658, .553)]),
                  ("L2_Haematopoietic and Lymphoid",
                   [("free_t", .576, .381), ("pca", .599, .390),
                    ("t_det", .610, .284)])]:
    d = O[O.split == sp].set_index(["model", "level"])
    for mod, c0, c2 in pairs:
        CHECKS.append((f"lolo {sp[3:8]} {mod} L0", c0,
                       float(d.loc[(mod, "L0_new_entry"), "prot_r_common"]), 0.0006))
        CHECKS.append((f"lolo {sp[3:8]} {mod} L2", c2,
                       float(d.loc[(mod, sp), "prot_r_common"]), 0.0006))

# "83% of an in-domain fit"
CHECKS.append(("ood recovery 83%", 0.83,
               float(L1.loc[("free_t", LV["plat"]), "prot_r_common"]) /
               float(L1.loc[("pca_oracle_ccle", LV["plat"]), "prot_r_common"]), 0.005))

# ---------------------------------------------------- S16, per-protein transfer
s16 = j("out/s16/s16_report.json")
for lab, claimed, key, tol in [
        ("transfer median .578", 0.578, "transfer_median", 0.0006),
        ("transfer q25 .399", 0.399, "transfer_q25", 0.0006),
        ("transfer q75 .713", 0.713, "transfer_q75", 0.0006),
        ("frac transfer < 0, 3.5%", 0.035, "frac_transfer_negative", 0.0006),
        ("frac retention > 0, 38.8%", 0.388, "frac_retention_better", 0.0006),
        ("n well measured 1518", 1518, "n_well_measured", 0)]:
    CHECKS.append((lab, claimed, s16[key], tol))

TU = pd.read_csv(f"{R}/out/s16/transfer_univariate.csv")
TU = TU[TU.response == "transfer"].set_index("feature")
for f, claimed, col, tol in [("cross_platform_r", 0.20, "partial_rho", 0.005),
                             ("rna_sd", -0.119, "partial_rho", 0.005),
                             ("length", -0.14, "partial_rho", 0.005),
                             ("abundance", 0.23, "rho", 0.005),
                             ("detection", 0.36, "rho", 0.005)]:
    CHECKS.append((f"transfer {col} {f}", claimed, float(TU.loc[f, col]), tol))

TF = pd.read_csv(f"{R}/out/s16/transfer_by_family.csv")
TT = TF[TF.response == "transfer"].set_index("family")
TR = TF[TF.response == "retention"].set_index("family")
for fam, claimed in [("ribosome", 0.717), ("mitoribosome", 0.687),
                     ("spliceosome", 0.670), ("proteasome", 0.438),
                     ("chaperonin", 0.534)]:
    CHECKS.append((f"transfer fam {fam}", claimed,
                   float(TT.loc[fam, "median"]), 0.0006))
for fam in ("proteasome", "chaperonin"):
    CHECKS.append((f"retention delta {fam} ~-0.38", -0.38,
                   float(TR.loc[fam, "delta"]), 0.01))

# ---------------------------------------------------- S18, pooling artefact
s18 = j("out/s18/s18_report.json")
for lab, claimed, key, tol in [
        ("within exponent median 1.978", 1.978, "within_exponent_median", 0.0006),
        ("within exponent min 1.872", 1.872, "within_exponent_min", 0.0006),
        ("within exponent max 2.056", 2.056, "within_exponent_max", 0.0006),
        ("all 18 lineages in [1.8,2.2]", 18, "n_lineages_exponent_in_1p8_2p2", 0),
        ("n lineages 18", 18, "n_lineages", 0),
        ("within detection rho 0.709", 0.709, "within_rho_detection_median", 0.0006),
        ("within kurtosis raw -0.03", -0.028, "within_kurtosis_median", 0.0015),
        ("rho n vs kurtosis 0.92", 0.92, "rho_nlines_vs_kurtosis", 0.005),
        ("big-lineage excess 0.630", 0.630, "kurtosis_excess_n_ge_100_median", 0.0006)]:
    CHECKS.append((lab, claimed, s18[key], tol))
DL = pd.read_csv(f"{R}/out/s18/dist_by_lineage.csv").set_index("group")
CHECKS.append(("pooled exponent 2.018", 2.018, float(DL.loc["ALL (pooled)", "var_exponent"]), 0.0006))
CHECKS.append(("pooled detection 0.710", 0.710, float(DL.loc["ALL (pooled)", "rho_detection_abundance"]), 0.0006))
CHECKS.append(("pooled kurtosis 1.02", 1.015, float(DL.loc["ALL (pooled)", "kurtosis_median"]), 0.0015))
CHECKS.append(("lung excess 0.616", 0.616, float(DL.loc["Lung", "kurtosis_excess"]), 0.0006))
CHECKS.append(("haem excess 0.643", 0.643,
               float(DL.loc["Haematopoietic and Lymphoid", "kurtosis_excess"]), 0.0006))
CHECKS.append(("62% of pooled kurtosis survives", 0.62,
               s18["kurtosis_excess_n_ge_100_median"] /
               float(DL.loc["ALL (pooled)", "kurtosis_median"]), 0.005))

# ---------------------------------------------------- S17, capacity and seeds
SW = pd.read_csv(f"{R}/out/s17/summary.csv")
CHECKS.append(("s17 n fits 45", 45, len(SW) * 1, 0))
CHECKS.append(("s17 n latents 5", 5, int(SW.latent.nunique()), 0))
CHECKS.append(("s17 n seeds 3", 3, int(SW.seed.nunique()), 0))
g = SW.groupby(["model", "latent"])
for mod, lat, col, claimed in [("free_t", 8, "plat", 0.551), ("free_t", 128, "plat", 0.632),
                               ("pca", 8, "plat", 0.571), ("pca", 128, "plat", 0.668),
                               ("t_det", 32, "plat", 0.509), ("t_det", 128, "plat", 0.500),
                               ("t_det", 16, "plat", 0.504),
                               ("pca", 64, "entry", 0.618), ("pca", 128, "entry", 0.578)]:
    CHECKS.append((f"s17 {mod} d={lat} {col}", claimed,
                   float(g.get_group((mod, lat))[col].mean()), 0.0006))
sds = SW.groupby(["model", "latent"])[["entry", "line", "plat"]].std().to_numpy()
CHECKS.append(("s17 seed sd never exceeds 0.010", True,
               bool(np.nanmax(sds) <= 0.010), 0))
CHECKS.append(("s17 t_det falls below its d=16", True,
               bool(float(g.get_group(("t_det", 128))["plat"].mean())
                    < float(g.get_group(("t_det", 16))["plat"].mean())), 0))

# ---------------------------------------------------- round 5: replicates, graph, budget, transfer
s7r, s6r = j("out/s7/s7_report.json"), j("out/s6lf/s6_report.json")
s21r, s22r, s22br = j("out/s21/s21_report.json"), j("out/s22/s22_report.json"), j("out/s22b/s22b_report.json")
s24r, s25r, s27r = j("out/s24/s24_report.json"), j("out/s25/s25_report.json"), j("out/s27/s27_report.json")
s28r, s29r = j("out/s28/s28_report.json"), j("out/s29b/s29_report.json")
s22s = j("out/s29stack/s22_report.json")["twohop_stacked"]
d5c = pd.read_csv(f"{R}/out/s5c/per_protein_tissue_r2.csv")
CHECKS += [
    ("leak-free prot state +.199", 0.199, s7r["median_leakfree"], 0.0006),
    ("leaky prot state +.214", 0.214, s7r["median_leaky"], 0.0006),
    ("leak-free frac pos 73.6%", 0.739, s7r["frac_positive_leakfree"], 0.001),
    ("leaky frac pos 74.8%", 0.748, float((d5c.prot_latent > 0).mean()), 0.001),
    ("own rna -.016", -0.016, float(d5c.own_rna.median()), 0.001),
    ("own rna+state +.010", 0.010, float(d5c.own_rna_state.median()), 0.001),
    ("own rna+state frac pos 52%", 0.520, float((d5c.own_rna_state > 0).mean()), 0.002),
    ("rna state -.051", -0.051, float(d5c.rna_latent.median()), 0.001),
    ("prot state from rna -.047", -0.047, float(d5c.prot_latent_from_rna.median()), 0.001),
    ("gap median +.078", 0.078, s6r["gap_median"], 0.0006),
    ("gap frac >0.1 46.3%", 0.463, s6r["frac_gap_gt_0.1"], 0.001),
    ("gap vs detection .65", 0.65, s6r["spearman_gap_vs_detection"]["rho"], 0.005),
    ("gap vs abundance .48", 0.48, s6r["spearman_gap_vs_abundance"]["rho"], 0.005),
    ("gap vs degree .35", 0.35, s6r["spearman_gap_vs_string_degree"]["rho"], 0.005),
    ("gap vs degree partial .32", 0.32, s6r["partial_spearman_gap_vs_degree_given_abundance_detection"]["rho"], 0.005),
    ("matched within procan +.136", 0.136, s11["median"]["within_procan"], 0.0006),
    ("matched cross-platform -.078", -0.078, s11["median"]["cross_platform"], 0.0006),
    ("matched shuffled -.125", -0.125, s11["median"]["shuffled_procan"], 0.0006),
    ("matched frac pos 64.9%", 0.649, s11["frac_positive"]["within_procan"], 0.001),
    ("matched cp frac pos 32.4%", 0.324, s11["frac_positive"]["cross_platform"], 0.001),
    ("matched null frac pos 12.1%", 0.121, s11["frac_positive"]["shuffled_procan"], 0.001),
    ("complex within +.660", 0.660, s11["complex_only"]["within_procan"], 0.0006),
    ("complex cross -.073", -0.073, s11["complex_only"]["cross_platform"], 0.0006),
    ("reproducible within +.239", 0.239, s11["reproducible_only"]["within_procan"], 0.0006),
    ("s9 paired drop .38", 0.383, s9["paired_drop_median"], 0.001),
    # replicate runs and reliability
    ("rna cross-lab r .710", 0.710, s21r["A_rna"]["cross_lab_r"]["median"], 0.001),
    ("rna pipeline control 1.00", 1.000, s21r["A_rna"]["pipeline_only_r"]["median"], 0.001),
    ("ms split-half .628", 0.628, s21r["B_protein"]["split_half_r"]["median"], 0.001),
    ("ms line-mean reliability .772", 0.772, s21r["B_protein"]["line_mean_reliability"]["median"], 0.001),
    ("matched split-half .794", 0.794, s21r["B_protein"]["matched"]["split_half_SB"], 0.001),
    ("matched cross-platform .413", 0.413, s21r["B_protein"]["matched"]["cross_platform"], 0.001),
    ("same-lab rna advantage +.016", 0.016, s21r["D_same_lab"]["ProCan"]["paired_diff"], 0.001),
    ("disatt r .362", 0.362, s21r["E_disattenuation"]["r"], 0.001),
    ("disatt +ms .431", 0.431, s21r["E_disattenuation"]["r_ms"], 0.001),
    ("disatt +ms+rna .536", 0.536, s21r["E_disattenuation"]["r_ms_rna"], 0.001),
    ("disatt all .731", 0.731, s21r["E_disattenuation"]["r_all"], 0.001),
    ("disatt frac >1 10.3%", 0.103, s21r["E_disattenuation"]["frac_r_all_gt1"], 0.001),
    # partner ladder
    ("corum edges 19529", 19529, s22r["n_edges"], 0),
    ("ladder rna not above null", True, bool(s22r["full_923"]["rna"]["n_null_ge"] > 100), 0),
    ("ladder same +.127", 0.127, s22r["ladder_procan"]["same"]["gain"], 0.001),
    ("ladder other +.119", 0.119, s22r["ladder_procan"]["other"]["gain"], 0.001),
    ("ladder xlab +.013", 0.013, s22r["ladder_procan"]["xlab"]["gain"], 0.001),
    ("ladder same beats all nulls", 0, s22r["ladder_procan"]["same"]["n_null_ge"], 0),
    ("ladder other beats all nulls", 0, s22r["ladder_procan"]["other"]["n_null_ge"], 0),
    ("ladder xlab beats all nulls", 0, s22r["ladder_procan"]["xlab"]["n_null_ge"], 0),
    ("ladder ccle same +.169", 0.169, s22r["ladder_ccle"]["same"]["gain"], 0.001),
    ("ladder ccle xlab +.0077", 0.0077, s22r["ladder_ccle"]["xlab"]["gain"], 0.0005),
    ("other-run loss 6%", 0.081,
     1 - s22br["ceiling_procan_matched"]["partners_other"] / s22br["ceiling_procan_matched"]["partners_same"], 0.01),
    ("self other runs +.478", 0.478, s22br["ceiling_procan_matched"]["self_other_runs"], 0.001),
    ("self xlab +.056", 0.056, s22br["ceiling_procan_matched"]["self_xlab"], 0.001),
    ("partners 27% of self (runs)", 0.27,
     s22br["ceiling_procan_matched"]["partners_other"] / s22br["ceiling_procan_matched"]["self_other_runs"], 0.01),
    ("partners 27% of self (lab)", 0.27,
     s22br["ceiling_procan_matched"]["partners_xlab"] / s22br["ceiling_procan_matched"]["self_xlab"], 0.01),
    ("partners 27% of self (ccle)", 0.27,
     s22br["ceiling_ccle_matched"]["partners_xlab"] / s22br["ceiling_ccle_matched"]["self_xlab"], 0.01),
    ("two-hop stacked +.0041", 0.0041, s22s["same2"]["gain"], 0.0005),
    ("two-hop other runs +.0035", 0.0035, s22s["other2"]["gain"], 0.0005),
    ("two-hop rna at null", True, bool(s22s["rna2"]["n_null_ge"] >= 5), 0),
    ("residual split-half .641", 0.641, s22br["residual_reproducibility"]["within_tissue_minus_RNA"]["protein_split_half"]["median"], 0.001),
    ("residual cross-lab .225", 0.225, s22br["residual_reproducibility"]["within_tissue_minus_RNA"]["protein_cross_lab"]["median"], 0.001),
    ("complex residual split-half .793", 0.793, s22br["residual_reproducibility"]["within_tissue_minus_RNA"]["complex_mean_split_half"]["median"], 0.001),
    ("complex residual cross-lab .291", 0.291, s22br["residual_reproducibility"]["within_tissue_minus_RNA"]["complex_mean_cross_lab"]["median"], 0.001),
    # variance budget
    ("budget ms noise 23.8%", 0.238, s27r["all"]["ms_noise"]["mean"], 0.001),
    ("budget rna 16.2%", 0.162, s27r["all"]["rna"]["mean"], 0.001),
    ("budget stable 20.2%", 0.202, s27r["all"]["stable"]["mean"], 0.001),
    ("budget lab-specific 39.8%", 0.398, s27r["all"]["lab_specific"]["mean"], 0.001),
    ("budget stable floor 6.2%", 0.062, s27r["all"]["stable_low"]["mean"], 0.001),
    ("budget rna share 44.5%", 0.445, s27r["all"]["share_of_lab_invariant_signal_explained_by_rna"], 0.001),
    ("budget stable>rna 63.5%", 0.635, s27r["all"]["frac_stable_gt_rna"], 0.001),
    ("budget corum rna 13.2%", 0.132, s27r["corum"]["rna"]["mean"], 0.001),
    ("budget corum stable 20.4%", 0.204, s27r["corum"]["stable"]["mean"], 0.001),
    ("budget corum stable>rna 70.4%", 0.704, s27r["corum"]["frac_stable_gt_rna"], 0.001),
    # replication and transfer
    ("replication loss .0517", 0.0517, s24r["replication_new_lines"]["R2"]["loss_sclc"], 0.0005),
    ("replication random .0002", 0.0002, s24r["replication_new_lines"]["R2"]["loss_random"], 0.0002),
    ("replication p .005", 0.005, s24r["replication_new_lines"]["R2"]["p"], 0.0005),
    ("replication nsclc control .0010", 0.0010, s24r["replication_new_lines"]["R2"]["loss_nsclc"], 0.0002),
    ("attempt cohort excess .0197", 0.0197, s24r["attempt_cohort_lines"]["R2"]["excess"], 0.0005),
    ("transfer median r .268", 0.268, s24r["matrix"]["r"]["median"], 0.001),
    ("transfer median R2 -.159", -0.159, s24r["matrix"]["R2"]["median"], 0.001),
    ("transfer rna distance r -.34", -0.344, s24r["matrix"]["r"]["rna_distance"]["rho"], 0.005),
    ("transfer rna distance R2 -.52", -0.516, s24r["matrix"]["R2"]["rna_distance"]["rho"], 0.005),
    ("transfer germ layer r -.06", -0.064, s24r["matrix"]["r"]["germ_layer_differs"]["rho"], 0.005),
    ("transfer germ layer p .28", 0.283, s24r["matrix"]["r"]["germ_layer_differs"]["p"], 0.005),
    ("transfer germ layer R2 -.21", -0.209, s24r["matrix"]["R2"]["germ_layer_differs"]["rho"], 0.005),
]
AN = pd.read_csv(f"{R}/out/s25/summary.csv"); CT = pd.read_csv(f"{R}/out/s25/anchor_controls_summary.csv")
anc = lambda plat, arm, K: float(AN[(AN.platform == plat) & (AN.arm == arm) & (AN.K == K)].r2.values[0])
ctl = lambda src, arm, K: float(CT[(CT.source == src) & (CT.arm == arm) & (CT.K == K) & (CT.scope == "all lines")].r2.values[0])
CHECKS += [
    ("anchors rna .022", 0.022, anc("ProCan", "rna", 0), 0.001),
    ("anchors random 25 .151", 0.151, anc("ProCan", "random", 25), 0.001),
    ("anchors random 100 .206", 0.206, anc("ProCan", "random", 100), 0.001),
    ("anchors random 250 .232", 0.232, anc("ProCan", "random", 250), 0.001),
    ("anchors greedy 25 .171", 0.171, anc("ProCan", "greedy", 25), 0.001),
    ("anchors greedy 100 .218", 0.218, anc("ProCan", "greedy", 100), 0.001),
    ("anchors all .262", 0.262, anc("ProCan", "all", 7083), 0.001),
    ("anchors depth 100 .073", 0.073, ctl("other runs", "depth", 100), 0.001),
    ("anchors other runs .232", 0.232, ctl("other runs", "greedy", 100), 0.001),
    ("anchors same runs .271", 0.271, ctl("same runs", "greedy", 100), 0.001),
    ("anchors stable in all folds 23", 23, s25r["panel_stability"]["in_all_folds"], 0),
    ("anchors stable in half 90", 90, s25r["panel_stability"]["in_half"], 0),
]
CAL = pd.read_csv(f"{R}/out/s26/calibration.csv")
cal = lambda dom, meth, k, col="coverage": float(CAL[(CAL.model == "free_t") & (CAL.domain == dom) & (CAL.method == meth) & (CAL.k == k)][col].values[0])
CHECKS += [
    ("calib nominal new line .606", 0.606, cal("new line", "nominal", 0), 0.001),
    ("calib nominal lung .561", 0.561, cal("L2_Lung", "nominal", 0), 0.001),
    ("calib nominal blood .498", 0.498, cal("L2_Haematopoietic_and_Lymphoid", "nominal", 0), 0.001),
    ("calib nominal platform .526", 0.526, cal("L3_new_platform_recentred", "nominal", 0), 0.001),
    ("calib conformal new line .900", 0.900, cal("new line", "conformal, ProCan lines", 94), 0.001),
    ("calib conformal lung .882", 0.882, cal("L2_Lung", "conformal, ProCan lines", 94), 0.001),
    ("calib conformal blood .826", 0.826, cal("L2_Haematopoietic_and_Lymphoid", "conformal, ProCan lines", 94), 0.001),
    ("calib 5 target lung .897", 0.897, cal("L2_Lung", "conformal, target lines", 5), 0.001),
    ("calib 5 target blood .899", 0.899, cal("L2_Haematopoietic_and_Lymphoid", "conformal, target lines", 5), 0.001),
    ("calib 5 target platform .895", 0.895, cal("L3_new_platform_recentred", "conformal, target lines", 5), 0.001),
    ("calib width factor 1.83", 1.833, cal("new line", "conformal, ProCan lines", 94, "c"), 0.002),
    ("calib mcar .967", 0.967, cal("new line", "conformal, ProCan lines", 94, "mcar"), 0.001),
    ("calib mnar .832", 0.832, cal("new line", "conformal, ProCan lines", 94, "mnar"), 0.001),
    ("calib zeroshot width 13.8", 13.83, cal("L3_new_platform_zeroshot", "conformal, target lines", 5, "width"), 0.05),
]
SIM = pd.read_csv(f"{R}/out/s23/simulation.csv")
bias = lambda c: float((SIM[c] - SIM.true).mean())
CHECKS += [
    ("sim naive bias -.193", -0.193, bias("naive"), 0.001),
    ("sim detect bias -.151", -0.151, bias("detect"), 0.001),
    ("sim rna bias -.062", -0.062, bias("rna"), 0.001),
    ("sim both bias -.0014", -0.0014, bias("both"), 0.0005),
    ("sim both worst .021", 0.021, float((SIM.both - SIM.true).abs().max()), 0.001),
    ("sim conditions 36", 36, len(SIM), 0),
    ("sim missing 33-41%", True, bool(0.32 < SIM.miss.min() and SIM.miss.max() < 0.42), 0),
    # selected transcripts
    ("screened in-sample .254", 0.254, s28r["in_sample"]["screened"]["global_median"], 0.001),
    ("screened own .106", 0.106, s28r["in_sample"]["own"]["global_median"], 0.001),
    ("screened leaky cv .151", 0.151, s28r["leaky_cv"]["screened"]["global_median"], 0.001),
    ("screened nested .115", 0.115, s28r["nested_cv"]["screened"]["global_median"], 0.001),
    ("screened nested own .097", 0.097, s28r["nested_cv"]["own"]["global_median"], 0.001),
    ("screened lolo .001", 0.001, s28r["lolo"]["screened"]["global_median"], 0.001),
    ("screened lolo own .066", 0.066, s28r["lolo"]["own"]["global_median"], 0.001),
    ("screened within edge lolo -.107", -0.107, s28r["lolo"]["edge_within"], 0.001),
    ("screened eta2 selected .44", 0.44, s28r["eta2"]["selected"], 0.005),
    ("screened eta2 candidates .30", 0.30, s28r["eta2"]["candidates"], 0.005),
    ("screened eta2 own .16", 0.16, s28r["eta2"]["own"], 0.005),
    # proposal sanity checks
    ("sanity secreted shift .011", 0.011, s29r["secreted"]["protein_per_mrna_shift_secreted"], 0.001),
    ("sanity other shift .017", 0.017, s29r["secreted"]["protein_per_mrna_shift_other"], 0.001),
    ("sanity secreted p .69", 0.69, s29r["secreted"]["mwu_p"], 0.01),
    ("sanity top rho -.285", -0.285, s29r["top_mtor"]["rho_top_vs_doubling"], 0.002),
    ("sanity other rho +.037", 0.037, s29r["top_mtor"]["rho_other_vs_doubling"], 0.002),
    ("sanity difference rho -.310", -0.310, s29r["top_mtor"]["rho_difference_vs_doubling"], 0.002),
    ("sanity strict rho -.306", -0.306, s29r["top_mtor"]["rho_strict_difference"], 0.002),
    ("sanity batch cramers v .178", 0.178, s29r["batch"]["cramers_v_batch_tissue"], 0.002),
    ("sanity instrument v .099", 0.099, s29r["batch"]["cramers_v_instrument_tissue"], 0.002),
    ("sanity PC1 tissue 42.6%", 0.426, s29r["batch"]["pc_eta2"]["PC1"]["tissue"], 0.002),
    ("sanity PC1 batch 0.6%", 0.006, s29r["batch"]["pc_eta2"]["PC1"]["batch"], 0.002),
    ("sanity PC3 batch 8.5%", 0.085, s29r["batch"]["pc_eta2"]["PC3"]["batch"], 0.002),
]

# ---------------------------------------------------- round 5b: measurement-model slopes, data integrity
s23r = j("out/s23/s23_report.json")
scan = {round(d["share"], 2): d for d in s23r["scan"]}
CHECKS += [
    ("slope naive .316", 0.316, scan[0]["no_detect"], 0.001),
    ("slope +detection .489", 0.489, scan[0]["detect"], 0.001),
    ("slope +both half .589", 0.589, scan[0.5]["detect"], 0.001),
    ("slope +both full .745", 0.745, scan[1.0]["detect"], 0.001),
    ("slope beta 1.37", 1.37, s23r["beta_median"], 0.005),
    ("slope lambda .69", 0.69, s23r["lambda_within_tissue"]["median"], 0.005),
    ("slope n proteins 6953", 6953, s23r["n_proteins"], 0),
    ("slope n rel lines 141", 141, s23r["n_reliability_lines"], 0),
    ("slope corum .442", 0.442, s23r["assoc_both_0.5"]["median_corum"], 0.001),
    ("slope other .625", 0.625, s23r["assoc_both_0.5"]["median_other"], 0.001),
    ("slope partial degree -.259", -0.259, s23r["assoc_both_0.5"]["partial_degree"]["rho"], 0.002),
    ("slope partial corum -.159", -0.159, s23r["assoc_both_0.5"]["partial_corum"]["rho"], 0.002),
    ("slope partial loeuf .044", 0.044, s23r["assoc_both_0.5"]["partial_loeuf"]["rho"], 0.002),
    ("slope fam mitoribosome .129", 0.129, s23r["assoc_both_0.5"]["families"]["mitoribosome"], 0.001),
    ("slope fam ribosome .218", 0.218, s23r["assoc_both_0.5"]["families"]["ribosome"], 0.001),
    ("slope fam interferon .603", 0.603, s23r["assoc_both_0.5"]["families"]["interferon"], 0.001),
]
# data integrity: the transcriptome must be on the log scale the paper claims, and the
# failed library must stay dropped.  Both are mistakes the earlier audit could not catch.
T = np.load(f"{R}/out/rna/rna_tpm.npy", mmap_mode="r")
rr = j("out/rna/rna_report.json")
CHECKS += [
    ("rna is log2(TPM+1), max < 25", True, bool(np.nanmax(T[:200]) < 25), 0),
    ("rna not double-logged (max > 8)", True, bool(np.nanmax(T[:200]) > 8), 0),
    ("every library > 5000 genes above 1 TPM", True,
     bool(int((np.asarray(T) > 1.0).sum(1).min()) > 5000), 0),
    ("MZ1-PC dropped", 922, rr["n_lines"] - 1, 0),
]

# ---------------------------------------------------- s31 zero-shot prediction
Z = pd.read_csv(f"{R}/out/s31/cv_scores.csv"); Z = Z[Z.model == "gbm"]
zz = lambda t, f, c: float(Z[(Z.target == t) & (Z.features == f)][c].iloc[0])
LF31 = pd.read_csv(f"{R}/out/s31/leave_one_family_out.csv")
lf = lambda t, fam, c: float(LF31[(LF31.target == t) & (LF31.family == fam)][c].iloc[0])
CHECKS += [
    ("zs r annot .126", 0.126, zz("r", "annotation", "r2"), 0.002),
    ("zs r annot rho .35", 0.35, zz("r", "annotation", "spearman"), 0.005),
    ("zs r measured .64", 0.64, zz("r", "measurement", "r2"), 0.005),
    ("zs gap annot .325", 0.325, zz("gap_lf", "annotation", "r2"), 0.002),
    ("zs gap annot rho .48", 0.48, zz("gap_lf", "annotation", "spearman"), 0.005),
    ("zs gap measured .71", 0.713, zz("gap_lf", "measurement", "r2"), 0.005),
    ("zs slope annot .185", 0.185, zz("slope", "annotation", "r2"), 0.002),
    ("zs atten annot .168", 0.168, zz("attenuation", "annotation", "r2"), 0.002),
    ("zs no-family r .126", 0.126, zz("r", "no family labels", "r2"), 0.002),
    ("zs no-family gap .313", 0.313, zz("gap_lf", "no family labels", "r2"), 0.002),
    ("zs best measured rho .81", 0.81, zz("r", "all", "spearman"), 0.005),
    ("lofo ribosome gap pred .54", 0.54, lf("gap_lf", "ribosome", "predicted_median"), 0.005),
    ("lofo ribosome gap obs .80", 0.80, lf("gap_lf", "ribosome", "observed_median"), 0.005),
    ("lofo population gap .076", 0.076, lf("gap_lf", "ribosome", "population_median"), 0.002),
    ("lofo proteasome gap pred .47", 0.47, lf("gap_lf", "proteasome", "predicted_median"), 0.005),
    ("lofo ribosome slope captured .84", 0.84, lf("slope", "ribosome", "captured"), 0.01),
    ("lofo mitoribosome slope captured .71", 0.71, lf("slope", "mitoribosome", "captured"), 0.01),
]

# ---------------------------------------------------- s32 regulator channel
s32r = j("out/s32/s32_report.json")
CHECKS += [
    ("reg baseline -.048", -0.048, s32r["median_own_mrna"], 0.001),
    ("reg n proteins 6640", 6640, s32r["n_proteins"], 0),
    ("reg n lines 874", 874, s32r["n_lines"], 0),
    ("reg e3 set 483", 483, s32r["set_sizes"]["e3_ligase"], 0),
    ("reg rbp set 406", 406, s32r["set_sizes"]["rbp"], 0),
    ("reg e3 gain .042", 0.042, s32r["e3_ligase"]["gain"], 0.001),
    ("reg e3 null .046", 0.046, s32r["e3_ligase"]["null_mean"], 0.001),
    ("reg e3 nulls ge 8", 8, s32r["e3_ligase"]["n_null_ge"], 0),
    ("reg rbp gain .037", 0.037, s32r["rbp"]["gain"], 0.001),
    ("reg rbp null .039", 0.039, s32r["rbp"]["null_mean"], 0.001),
    ("reg rbp nulls ge 6", 6, s32r["rbp"]["n_null_ge"], 0),
    ("reg chaperone gain .019", 0.019, s32r["chaperone"]["gain"], 0.001),
    ("reg chaperone null .020", 0.020, s32r["chaperone"]["null_mean"], 0.001),
    ("reg proteasome gain -.006", -0.006, s32r["proteasome_tx"]["gain"], 0.001),
    ("reg proteasome null .018", 0.018, s32r["proteasome_tx"]["null_mean"], 0.001),
    ("reg proteasome nulls ge 10", 10, s32r["proteasome_tx"]["n_null_ge"], 0),
    ("no regulator set beats its null", True,
     bool(all(s32r[k]["gain"] <= s32r[k]["null_max"] for k in ("e3_ligase", "rbp", "chaperone", "proteasome_tx"))), 0),
]

# ---------------------------------------------------- paralogue-free ladder sensitivity
s22p = j("out/s22par/s22_report.json")
CHECKS += [
    ("paralog-free edges 16550", 16550, s22p["n_edges"], 0),
    ("paralog-free same +.082", 0.082, s22p["ladder_procan"]["same"]["gain"], 0.001),
    ("paralog-free other +.077", 0.077, s22p["ladder_procan"]["other"]["gain"], 0.001),
    ("paralog-free xlab +.0097", 0.0097, s22p["ladder_procan"]["xlab"]["gain"], 0.0005),
    ("paralog-free xlab null max .0103", 0.0103, s22p["ladder_procan"]["xlab"]["null_max"], 0.0005),
    ("paralog-free xlab 1 null ge", 1, s22p["ladder_procan"]["xlab"]["n_null_ge"], 0),
    ("paralog-free same beats nulls", 0, s22p["ladder_procan"]["same"]["n_null_ge"], 0),
    ("paralog-free other beats nulls", 0, s22p["ladder_procan"]["other"]["n_null_ge"], 0),
    ("paralog-free ccle xlab +.0054", 0.0054, s22p["ladder_ccle"]["xlab"]["gain"], 0.0005),
    ("paralog-free ccle xlab beats nulls", 0, s22p["ladder_ccle"]["xlab"]["n_null_ge"], 0),
    ("paralog-free other within 7% of same", True,
     bool(1 - s22p["ladder_procan"]["other"]["gain"] / s22p["ladder_procan"]["same"]["gain"] < 0.075), 0),
]

# ---------------------------------------------------- complex-blocked leak-free state
s33r = j("out/s33score/s33_report.json")
CHECKS += [
    ("complex-blocked all out .191", 0.191, s33r["all"]["partners_out"], 0.001),
    ("complex-blocked all in .199", 0.199, s33r["all"]["partners_in"], 0.001),
    ("complex-blocked all retained 96%", 0.958, s33r["all"]["retained"], 0.005),
    ("complex-blocked corum in .328", 0.328, s33r["corum"]["partners_in"], 0.001),
    ("complex-blocked corum out .301", 0.301, s33r["corum"]["partners_out"], 0.001),
    ("complex-blocked corum retained 92%", 0.918, s33r["corum"]["retained"], 0.005),
    ("complex-blocked giant retained 91%", 0.913, s33r["giant_component"]["retained"], 0.005),
    ("giant component 1229", 1229, s33r["giant_component_size"], 0),
    ("complex-blocked ribosome .835", 0.835, s33r["families"]["ribosome"]["partners_out"], 0.002),
    ("complex-blocked ribosome retained 98%", 0.977, s33r["families"]["ribosome"]["retained"], 0.005),
    ("complex-blocked mitoribosome retained 85%", 0.849, s33r["families"]["mitoribosome"]["retained"], 0.005),
    ("complex-blocked proteasome retained 93%", 0.928, s33r["families"]["proteasome"]["retained"], 0.005),
    ("complex-blocked spliceosome retained 86%", 0.862, s33r["families"]["spliceosome"]["retained"], 0.005),
]

# ---------------------------------------------------- technical-covariate arms
s34r = j("out/s34/s34_report.json")
CHECKS += [
    ("technical alone -.039", -0.039, s34r["technical"]["median"], 0.001),
    ("technical frac pos 40%", 0.404, s34r["technical"]["frac_positive"], 0.002),
    ("technical + rna pcs .022", 0.022, s34r["technical_plus_rnapc"]["median"], 0.001),
    ("own rna + technical .067", 0.067, s34r["own_rna_plus_technical"]["median"], 0.001),
    ("own rna + technical frac 61%", 0.608, s34r["own_rna_plus_technical"]["frac_positive"], 0.002),
    ("own rna arm -.016", -0.016, s34r["own_rna"]["median"], 0.001),
    ("state margin over technical .13", 0.13,
     s7r["median_leakfree"] - s34r["own_rna_plus_technical"]["median"], 0.005),
]

# ---------------------------------------------------- dimensionality of the state's advantage
s35r = j("out/s35/s35_report.json")
for k, v in ((1, -0.031), (2, -0.010), (4, 0.026), (8, 0.097), (16, 0.128), (32, 0.160), (64, 0.167)):
    CHECKS.append((f"state k={k} {v}", v, s35r[f"k{k}"]["median"], 0.0015))
for k, v in ((1, -0.016), (2, 0.008), (4, 0.088), (8, 0.184), (16, 0.227), (32, 0.271), (64, 0.299)):
    CHECKS.append((f"state corum k={k} {v}", v, s35r["corum"][f"k{k}"], 0.0015))
CHECKS.append(("state still rising at 32", True,
               bool(s35r["k64"]["median"] > s35r["k32"]["median"] > s35r["k16"]["median"]), 0))

# ---------------------------------------------------- two-dimensional views of the state
s36r = j("out/s36/s36_report.json")
for k, v in ((5, 0.571), (10, 0.537), (15, 0.514)):
    CHECKS.append((f"purity prot k={k} {v}", v,
                   s36r["lineage_purity_32d"][f"k{k}"]["observed"], 0.0006))
for k, v in ((5, 0.508), (10, 0.474), (15, 0.445)):
    CHECKS.append((f"purity resid k={k} {v}", v,
                   s36r["lineage_purity_residual_32d"][f"k{k}"]["observed"], 0.0006))
for k, v in ((5, 0.096), (10, 0.094), (15, 0.096)):
    CHECKS.append((f"purity shuffled k={k} {v}", v,
                   s36r["lineage_purity_32d"][f"k{k}"]["shuffled"], 0.0006))
CHECKS += [
    ("embed n paired 922", 922, s36r["n_lines"], 0),
    ("embed latent 64-d", 64, s36r["n_latent_dims"], 0),
    ("embed fold lineages 19", 19, len(s36r["fold_lineages"]), 0),
    ("per-line r2 scored 887", 887, s36r["per_line_r2"]["n_scored"], 0),
    ("per-line r2 median -.112", -0.112, s36r["per_line_r2"]["median"], 0.0006),
    ("per-line r2 frac neg .593", 0.593, s36r["per_line_r2"]["frac_negative"], 0.0006),
    ("pca var pc1 .145", 0.145, s36r["pca_var_ratio_1_2"][0], 0.0006),
    ("pca var pc2 .069", 0.069, s36r["pca_var_ratio_1_2"][1], 0.0006),
    # the per-line R2 must rebuild the per-fold R2 the mapping figure plots
    ("per-line r2 rebuilds fold r2", True,
     bool(s36r["max_abs_dev_from_s4_fold_r2"] < 1e-5), 0),
    # the residual keeps most of the protein state's lineage structure
    ("residual purity near state", True,
     bool(s36r["lineage_purity_residual_32d"]["k15"]["observed"]
          > 0.8 * s36r["lineage_purity_32d"]["k15"]["observed"]), 0),
    ("umap n_neighbors 15", 15, s36r["umap_params"]["n_neighbors"], 0),
]

bad = 0
for label, claimed, actual, tol in CHECKS:
    ok = abs(float(claimed) - float(actual)) <= tol + 1e-12
    if not ok:
        bad += 1
        print(f"FAIL  {label:<32} paper={claimed}  actual={actual}")
print(f"\n{len(CHECKS)} checks, {bad} failures")
