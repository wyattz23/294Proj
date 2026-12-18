"""Resolve reference titles to DOIs via Crossref, then fetch authoritative BibTeX.

Crossref happily returns Faculty Opinions stubs, eLife decision letters, figure
DOIs and preprints for a title query, so matches are filtered: junk record types
are rejected outright, journal articles are preferred over preprints, and the
match must clear a title-similarity bar.  Everything that survives is printed
with the title it actually matched, so each entry can be checked by eye.

Machine-learning references that Crossref does not index canonically (ICLR, ICML,
NeurIPS) are written out by hand below.
"""
import difflib, json, re, time, urllib.parse, urllib.request

CROSSREF = [
    ("procan2022", "Pan-cancer proteomic map of 949 human cell lines", "Cancer Cell"),
    ("nusinow2020", "Quantitative Proteomics of the Cancer Cell Line Encyclopedia", "Cell"),
    ("goncalves2017", "Widespread Post-transcriptional Attenuation of Genomic Copy-Number Variation in Cancer", "Cell Systems"),
    ("liu2016", "On the Dependency of Cellular Protein Levels on mRNA Abundance", "Cell"),
    ("buccitelli2020", "mRNAs, proteins and the emerging principles of gene expression control", "Nature Reviews Genetics"),
    ("schwanhausser2011", "Global quantification of mammalian gene expression control", "Nature"),
    ("mathieson2018", "Systematic analysis of protein turnover in primary cells", "Nature Communications"),
    ("mcshane2016", "Kinetic Analysis of Protein Stability Reveals Age-Dependent Degradation", "Cell"),
    ("taggart2018", "Production of Protein-Complex Components Is Stoichiometric and Lacks General Feedback Regulation in Eukaryotes", "Cell Systems"),
    ("szklarczyk2023", "The STRING database in 2023: protein-protein association networks and functional enrichment analyses for any sequenced genome of interest", "Nucleic Acids Research"),
    ("vandermeer2019", "Cell Model Passports-a hub for clinical, genetic and functional datasets of preclinical cancer models", "Nucleic Acids Research"),
    ("ludwig2018", "Data-independent acquisition-based SWATH-MS for quantitative proteomics: a tutorial", "Molecular Systems Biology"),
    ("harper2016", "Proteome complexity and the forces that drive proteome imbalance", "Nature"),
    ("sousa2019", "Multi-omics characterization of interaction-mediated control of human protein abundance levels", "Molecular Systems Biology"),
    ("lazar2016", "Accounting for the Multiple Natures of Missing Values in Label-Free Quantitative Proteomics Data Sets to Compare Imputation Strategies", "Journal of Proteome Research"),
    ("eraslan2019", "Single-cell RNA-seq denoising using a deep count autoencoder", "Nature Communications"),
    ("stingele2012", "Global analysis of genome, transcriptome and proteome reveals the response to aneuploidy in human cells", "Molecular Systems Biology"),
    ("dephoure2014", "Quantitative proteomic analysis reveals posttranslational responses to aneuploidy in yeast", "eLife"),
    ("bekker-jensen2017", "An Optimized Shotgun Strategy for the Rapid Generation of Comprehensive Human Proteomes", "Cell Systems"),
    ("mertins2016", "Proteogenomics connects somatic mutations to signalling in breast cancer", "Nature"),
    ("kustatscher2017", "Co-regulation map of the human proteome enables identification of protein functions", "Nature Biotechnology"),
    ("upadhya2022", "Automated Exploratory Proteomics", "Journal of Proteome Research"),
]

BAD = re.compile(r"faculty opinions|decision letter|supplementary|^figure |^table |"
                 r"^abstract |^chapter |author response|correction to|erratum", re.I)
UA = "bibtool/1.0 (academic reference resolution)"


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def sim(a, b):
    return difflib.SequenceMatcher(None, " ".join(norm(a)), " ".join(norm(b))).ratio()


def fetch(url, accept=None):
    h = {"User-Agent": UA}
    if accept:
        h["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=45) as r:
        return r.read().decode("utf-8", "replace")


report, out = [], []
for key, title, venue in CROSSREF:
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 8,
                                "select": "DOI,title,score,type,container-title"})
    try:
        items = json.loads(fetch(f"https://api.crossref.org/works?{q}"))["message"]["items"]
    except Exception as e:
        report.append((key, "QUERY-FAIL", "", str(e)[:50])); continue

    best, bestscore = None, -1.0
    for it in items:
        t = (it.get("title") or [""])[0]
        if not t or BAD.search(t):
            continue
        s = sim(title, t)
        if it.get("type") == "journal-article":
            s += 0.25
        ct = " ".join(it.get("container-title") or [])
        if venue and sim(venue, ct) > 0.8:
            s += 0.25
        if s > bestscore:
            best, bestscore = it, s
    if best is None or sim(title, (best.get("title") or [""])[0]) < 0.75:
        got = (best.get("title") or [""])[0][:60] if best else ""
        report.append((key, "REJECT", best["DOI"] if best else "", got)); continue
    try:
        bt = fetch(f"https://doi.org/{best['DOI']}", "application/x-bibtex").strip()
    except Exception as e:
        report.append((key, "BIBTEX-FAIL", best["DOI"], str(e)[:40])); continue
    bt = re.sub(r"^(@\w+\{)[^,]*,", r"\1" + key + ",", bt, count=1)
    out.append(bt)
    report.append((key, "ok", best["DOI"], (best.get("title") or [""])[0][:62]))
    time.sleep(0.3)

MANUAL = r"""
@inproceedings{kingma2014,
  title = {Auto-Encoding Variational Bayes},
  author = {Kingma, Diederik P. and Welling, Max},
  booktitle = {2nd International Conference on Learning Representations (ICLR)},
  year = {2014}
}

@inproceedings{rezende2014,
  title = {Stochastic Backpropagation and Approximate Inference in Deep Generative Models},
  author = {Rezende, Danilo Jimenez and Mohamed, Shakir and Wierstra, Daan},
  booktitle = {Proceedings of the 31st International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {32},
  pages = {1278--1286},
  year = {2014}
}

@inproceedings{higgins2017,
  title = {beta-{VAE}: Learning Basic Visual Concepts with a Constrained Variational Framework},
  author = {Higgins, Irina and Matthey, Loic and Pal, Arka and Burgess, Christopher and
            Glorot, Xavier and Botvinick, Matthew and Mohamed, Shakir and Lerchner, Alexander},
  booktitle = {5th International Conference on Learning Representations (ICLR)},
  year = {2017}
}

@inproceedings{mattei2019,
  title = {{MIWAE}: Deep Generative Modelling and Imputation of Incomplete Data Sets},
  author = {Mattei, Pierre-Alexandre and Frellsen, Jes},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {97},
  pages = {4413--4423},
  year = {2019}
}

@inproceedings{ipsen2021,
  title = {not-{MIWAE}: Deep Generative Modelling with Missing Not at Random Data},
  author = {Ipsen, Niels Bruun and Mattei, Pierre-Alexandre and Frellsen, Jes},
  booktitle = {9th International Conference on Learning Representations (ICLR)},
  year = {2021}
}

@inproceedings{cremer2018,
  title = {Inference Suboptimality in Variational Autoencoders},
  author = {Cremer, Chris and Li, Xuechen and Duvenaud, David},
  booktitle = {Proceedings of the 35th International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {80},
  pages = {1078--1086},
  year = {2018}
}

@article{lopez2018,
  title = {Deep generative modeling for single-cell transcriptomics},
  author = {Lopez, Romain and Regier, Jeffrey and Cole, Michael B. and Jordan, Michael I.
            and Yosef, Nir},
  journal = {Nature Methods},
  volume = {15},
  number = {12},
  pages = {1053--1058},
  year = {2018},
  doi = {10.1038/s41592-018-0229-2}
}

@article{spearman1904,
  title = {The Proof and Measurement of Association between Two Things},
  author = {Spearman, Charles},
  journal = {The American Journal of Psychology},
  volume = {15},
  number = {1},
  pages = {72--101},
  year = {1904},
  doi = {10.2307/1412159}
}

@article{burges2016,
  title = {Importance Weighted Autoencoders},
  author = {Burda, Yuri and Grosse, Roger and Salakhutdinov, Ruslan},
  journal = {4th International Conference on Learning Representations (ICLR)},
  year = {2016}
}
"""

path = "/scratch/users/xiangz/294Proj/paper/refs.bib"
open(path, "w").write("\n\n".join(out) + "\n" + MANUAL)
for r in report:
    print(f"{r[1]:<12} {r[0]:<18} {r[2]:<32} {r[3]}")
print(f"\nwrote {len(out)} crossref + {MANUAL.count('@')} manual entries to {path}")
