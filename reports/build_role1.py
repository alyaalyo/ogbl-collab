"""Build editable LaTeX report sources and standalone figures from audited JSON.

Run collab.finalize_role1 first. Requires requirements-report.txt; never trains models.
"""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, ORANGE, GRAY = "#17324D", "#168B87", "#D5823B", "#657586"


def tex_escape(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                    "±": r"\ensuremath{\pm}", "·": r"\textperiodcentered{}"}
    return "".join(replacements.get(char, char) for char in str(value))


class InlineTex(HTMLParser):
    """Convert the report's small inline-markup vocabulary into editable LaTeX."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(tex_escape(data))

    def handle_starttag(self, tag, attrs):
        if tag == "b":
            self.parts.append(r"\textbf{")
        elif tag == "code":
            self.parts.append(r"\texttt{")
        elif tag == "br":
            self.parts.append(r"\\" + "\n")
        elif tag == "link":
            self.parts.append(r"\href{" + dict(attrs)["href"].replace("%", r"\%") + "}{")
        else:
            raise ValueError(f"Unsupported inline tag: {tag}")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag in ("b", "link", "code"):
            self.parts.append("}")


def inline_tex(value):
    parser = InlineTex()
    parser.feed(str(value))
    parser.close()
    return "".join(parser.parts)


def build(snapshot="2026-12-02"):
    payload = json.loads((ROOT / "results/role1_report.json").read_text(encoding="utf-8"))
    methods, variants, models = payload["methods"], payload["variants"], payload["models"]
    cn, aa, tie, mlp, n2v, sage = methods
    cnv, aav, sagev = variants
    names = {cn: "CN", aa: "AA", tie: "CN + AA", mlp: "MLP", n2v: "node2vec", sage: "GraphSAGE",
             cnv: "CN", aav: "AA", sagev: "GraphSAGE"}
    lookup = {(r["method"], r["partition"], r["bucket"]): r
              for group in ("buckets", "buckets_valinput") for r in payload[group]["rows"]}
    tex_dir, figures = ROOT / "output/tex", ROOT / "output/figures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": NAVY,
                         "text.color": NAVY, "axes.edgecolor": "#CCD3DA", "savefig.facecolor": "white"})

    def pct(value):
        if value is None:
            return "N/A"
        if isinstance(value, dict):
            text = f"{100 * value['mean']:.2f}"
            return text + (f" ± {100 * value['std']:.2f}" if value["std"] is not None else "")
        return f"{100 * value:.2f}"

    def metric(method, split="test", k=50):
        return models[method]["metrics"][split][f"hits@{k}"]

    def cohort(method, part, bucket):
        return lookup[method, part, bucket]

    def bucket_pct(method, part, bucket):
        row = cohort(method, part, bucket)
        return pct(row) if row["mean"] is not None else "N/A"

    def counts(group, part="all", bucket="all"):
        rows = [r for r in payload[group]["intersections"] if r["partition"] == part and r["bucket"] == bucket]
        return {key: float(np.mean([r[key] for r in rows])) for key in ("both", "left_only", "right_only", "neither")}

    def count(value):
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"

    def figure(fig, name):
        fig.tight_layout(pad=1.1)
        for extension in ("png", "svg"):
            fig.savefig(figures / f"role1_{name}.{extension}", dpi=220)
        plt.close(fig)
        return figures / f"role1_{name}.png"

    fig, ax = plt.subplots(figsize=(7.1, 2.25))
    vals = [100 * metric(m)["mean"] for m in methods]
    bars = ax.bar([names[m] for m in methods], vals, color=[GRAY, TEAL, "#66B6AC", "#A4B3C2", "#648CB1", ORANGE], width=.62)
    ax.set_ylim(0, 65); ax.set_ylabel("Test Hits@50 (%)")
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=3, fontsize=9)
    overall_figure = figure(fig, "overall")

    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    categories = ["0", "1", "2-4", ">=5"]
    x = np.arange(4)
    for i, method in enumerate((aa, n2v, sage)):
        ax.bar(x + (i - 1) * .24, [100 * cohort(method, "common_neighbors", b)["mean"] for b in categories],
               .23, color=[TEAL, "#648CB1", ORANGE][i], label=names[method])
    ax.set_xticks(x, [f"{b}\nn={cohort(aa, 'common_neighbors', b)['size']:,}" for b in categories])
    ax.set_ylim(0, 108); ax.set_ylabel("Test Hits@50 (%)")
    ax.set_xlabel("Common neighbours in the training graph")
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=8)
    cohort_figure = figure(fig, "common_neighbors")

    fig, ax = plt.subplots(figsize=(7.1, 2.0))
    intersections = [counts("buckets"), counts("buckets_valinput")]
    offset = np.zeros(2)
    total = payload["dataset"]["split_sizes"]["test_pos"]
    for key, label, colour in zip(("both", "left_only", "right_only", "neither"),
                                  ("Both hit", "AA only", "SAGE only", "Neither"),
                                  (NAVY, TEAL, ORANGE, "#D7DFE6")):
        values = np.array([r[key] for r in intersections]) / total * 100
        ax.barh([1, 0], values, left=offset, height=.45, label=label, color=colour)
        for i in range(2):
            ax.text(offset[i] + values[i] / 2, 1 - i, count(intersections[i][key]), ha="center", va="center",
                    fontsize=7.6, color="white" if key in ("both", "left_only") else NAVY)
        offset += values
    ax.set_yticks([1, 0], ["Train graph", "+ 2018 edges"])
    ax.set_xlim(0, 100); ax.set_xlabel("Share of all test-positive pairs (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.28), ncol=4, frameon=False, fontsize=8)
    overlap_figure = figure(fig, "intersections")

    fig, ax = plt.subplots(figsize=(7.1, 2.0))
    x = np.arange(3)
    for shift, ms, colour, label in ((-.17, [cn, aa, sage], NAVY, "Train graph"), (.17, variants, TEAL, "+ 2018 edges")):
        bars = ax.bar(x + shift, [100 * metric(m)["mean"] for m in ms], .32, color=colour, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(x, ["CN", "AA", "GraphSAGE"]); ax.set_ylim(0, 76)
    ax.set_ylabel("Test Hits@50 (%)"); ax.legend(frameon=False, ncol=2, fontsize=8)
    val_figure = figure(fig, "valinput")

    story = [r"""% Editable source generated from results/role1_report.json.
% Compile from this directory: pdflatex team8_role1_report.tex (twice).
% Regeneration overwrites this file; preserve editorial changes before rebuilding.
% Official, unmodified NeurIPS 2026 style. Course report, not a conference submission.
\documentclass{article}
\usepackage[preprint,nonatbib]{neurips_2026}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{graphicx,array,booktabs,microtype,amsfonts}
\usepackage{hyperref}
\usepackage{url}
\hypersetup{hidelinks,
 pdftitle={Link Prediction Three Ways on ogbl-collab},pdfauthor={Team 8}}
\graphicspath{{../figures/}{figures/}}
\title{Link Prediction Three Ways on ogbl-collab:\\Reproduction and Bucket Analysis}
\author{Alena Petrenko\And Irina Napalkova\And Ekaterina Salazkina}
\begin{document}
\maketitle
"""]
    table_captions = iter([
        "Dataset and evaluation-pair sizes under the shared temporal protocol.",
        "Fixed local configurations; selected and stopped decoder epochs (seed 0).",
        "Overall validation and test Hits@K (%). Learned methods use one local seed; det. denotes a deterministic heuristic.",
        "Test Hits@50 (%) by fixed training-graph cohort, using each method's global negative threshold. N/A denotes an empty cohort.",
        "AA/GraphSAGE intersection counts by training common-neighbour count (seed 0).",
        "Repeat versus new collaborations on the training graph (test Hits@50, %).",
        "Test Hits@K (%) after adding 2018 edges to the input graph.",
        "Original training cohorts retained across graph variants (test Hits@50, %).",
        "Available evidence and the remaining inputs for the team handoff.",
    ])
    figure_captions = {
        "overall": "Test Hits@50 on the training-only graph. Learned results are single-seed observations.",
        "common_neighbors": "Performance across common-neighbour cohorts. GraphSAGE recovers some zero-CN positives missed by AA.",
        "intersections": "AA and GraphSAGE hit-set intersections for each input graph. Labels show positive-pair counts; widths show shares.",
        "valinput": "Test Hits@50 before and after adding validation edges. GraphSAGE uses the same selected weights in both cases.",
    }

    def p(text, style="body"):
        value = inline_tex(text)
        if style == "h1":
            value = r"\section{" + value + "}"
        elif style == "h2":
            value = r"\subsection{" + value + "}"
        elif style == "small":
            value = r"{\small " + value + r"\par}"
        elif style == "code":
            value = r"{\small\ttfamily " + value + r"\par}"
        story.append(value + "\n")

    def table(headers, rows, widths):
        columns = "".join(r">{\raggedright\arraybackslash}p{\dimexpr" + f"{w / sum(widths):.6f}"
                          + r"\linewidth-2\tabcolsep\relax}" for w in widths)
        story.append(r"\begin{table}[ht]\centering" + "\n" + r"\caption{" + tex_escape(next(table_captions)) + "}\n"
                     + r"\small\setlength{\tabcolsep}{3pt}" + "\n"
                     + r"\begin{tabular}{" + columns + "}\n" + r"\toprule" + "\n"
                     + " & ".join(r"\textbf{" + inline_tex(h) + "}" for h in headers) + r" \\ \midrule" + "\n")
        story.extend(" & ".join(inline_tex(c) for c in row) + r" \\" + "\n" for row in rows)
        story.append(r"\bottomrule\end{tabular}\end{table}" + "\n")

    def plot(path, height):
        caption = figure_captions[path.stem.removeprefix("role1_")]
        story.append(r"\begin{figure}[ht]\centering\includegraphics[width=\linewidth,height=" + str(height)
                     + r"pt,keepaspectratio]{" + path.name + "}\n" + r"\caption{" + tex_escape(caption)
                     + r"}\end{figure}" + "\n")

    def next_page(title):
        story.append(r"\clearpage" + "\n")
        p(title.split(". ", 1)[-1], "h1")

    n_sage = len(models[sage]["seeds"])
    single = all(len(models[m]["seeds"]) == 1 for m in (mlp, n2v, sage))
    base_counts, vi_counts = intersections
    story.append(r"\begin{abstract}" + "\n")
    p(f"We compare local common-neighbour heuristics, frozen node2vec embeddings and a GraphSAGE encoder on the official temporal co-authorship split. "
      f"AA reaches {pct(metric(aa))}% test Hits@50, versus {pct(metric(n2v))}% for node2vec and {pct(metric(sage))}% for GraphSAGE. "
      f"The aggregate ordering hides complementary hit sets: GraphSAGE recovers {count(base_counts['right_only'])} positives missed by AA. "
      "We analyse common-neighbour, endpoint-degree and pair-history cohorts at each method's global negative threshold. "
      + ("Learned results use one local seed and do not estimate run-to-run uncertainty." if single else "We report the available audited seeds."))
    story.append(r"\end{abstract}" + "\n")
    p("Task and evaluation", "h1")
    p(f"Team 8, B24-DS-01, Data and Knowledge Representation. Evidence snapshot: {snapshot}.", "small")
    p("Given collaborations up to 2017, rank author pairs that collaborate in 2019. The 2018 split is used for model selection. "
      "All methods use the same unweighted graph and official evaluation pairs [1,2].")
    table(["Item", "Observed / official size"], [
        ["Authors / text features", f"{payload['dataset']['nodes']:,} / 128 dimensions"],
        ["Training records / unique undirected pairs", f"1,179,052 / {payload['dataset']['train_unique']:,}"],
        ["Validation / test positives", "60,084 / 46,329"],
        ["Negatives per evaluation split", "100,000 fixed pairs"],
        ["Train + 2018 graph", f"{payload['dataset']['expanded_edges']:,} unique undirected pairs"]], [260, 247])
    p("Evaluation contract", "h2")
    p("Hits@50 counts a positive only when its score is <b>strictly greater</b> than the 50th-highest score among all 100,000 negatives. "
      "The same global threshold is retained inside every bucket. Hits@20 and Hits@100 check sensitivity to K. "
      "Bucket membership always uses the original training graph, including the secondary valinput experiment.")
    p("Scope of this version", "h2")
    p("This report completes the role-1 analysis and report assembly for the available evidence. The proposal's ten-seed final study is not complete. "
      "Local reproductions are kept separate from the teammates' aggregate-only results; they are not pooled or relabeled.")

    next_page("1. Methods and overall results")
    p("CN counts shared neighbours; AA weights each shared neighbour w by 1/log(deg(w)) [3]. Both score only queried pairs using sparse row intersections. "
      "CN + AA orders pairs lexicographically by (CN, AA), represented by exact float32 ranks within each evaluation split; ranks are not probabilities.")
    p("The learned methods share a three-linear-layer decoder on the elementwise product of node vectors, hidden size 256, ReLU and binary cross-entropy "
      "against an equal number of uniform random pairs. MLP uses the original text features. Node2vec uses frozen 128-dimensional vectors, p=q=1, "
      "ten walks of length 40, context size 10 and three skip-gram epochs [4]. GraphSAGE uses three mean-aggregation layers with hidden size 256 [5].")
    table(["Local model", "Learning rate", "Patience", "Best / stopped epoch"], [
        [names[m], str(models[m]["runs"][0]["hparams"]["lr"]), str(models[m]["runs"][0]["hparams"]["patience"]),
         f"{models[m]['runs'][0]['best_epoch']} / {models[m]['runs'][0]['epochs_run']}"] for m in (mlp, n2v, sage)], [125, 100, 90, 192])
    p("Dropout is 0 for these local runs; all use an epoch cap of 400. GraphSAGE clips encoder and decoder gradients separately at 1.0. "
      "Patience 50 follows the documented role-3 reproduction attempt; MLP/node2vec retain 20. These are fixed local reproductions, not the completed role-2 tuning grid.", "small")
    table(["Method", "Runs", "Val @50", "Test @20", "Test @50", "Test @100"], [
        [names[m], "det." if m in (cn, aa, tie) else str(len(models[m]["seeds"])), pct(metric(m, "valid")),
         pct(metric(m, k=20)), pct(metric(m)), pct(metric(m, k=100))] for m in methods], [105, 42, 90, 90, 90, 90])
    plot(overall_figure, 160)
    p("Table and figure: Hits@K in percent. Standard deviations appear only when multiple learned seeds are available. "
      "Original teammate metrics (including GraphSAGE 48.13%) are documented separately and are not substituted for the score-producing local runs.", "small")

    next_page("2. Cohorts reveal the aggregate trade-offs")
    p("Each row uses the same positive-pair cohort for all methods. Sizes sum to 46,329 separately within each partition. "
      "Empty cohorts are N/A, not zero performance. Values are test Hits@50 in percent.")
    cohort_specs = [("all", "all", "All"), ("common_neighbors", "0", "CN = 0"), ("common_neighbors", "1", "CN = 1"),
                    ("common_neighbors", "2-4", "CN = 2-4"), ("common_neighbors", ">=5", "CN >= 5"),
                    ("min_degree", "0", "Min degree = 0"), ("min_degree", "1-5", "Min degree = 1-5"),
                    ("min_degree", ">5", "Min degree > 5"), ("pair_history", "repeat", "Repeat pair"), ("pair_history", "new", "New pair")]
    table(["Cohort", "Size", "CN", "AA", "CN+AA", "MLP", "n2v", "SAGE"], [
        [label, f"{cohort(aa, part, b)['size']:,}"] + [bucket_pct(m, part, b) for m in methods]
        for part, b, label in cohort_specs], [113, 52, 48, 57, 57, 57, 61, 62])
    plot(cohort_figure, 182)
    p("The CN tie effect", "h2")
    p("In the observed seed-0 heuristic scores, CN's 50th-negative threshold is 1. Its strict comparison therefore misses all 5,949 positives with exactly "
      "one common neighbour. AA recovers 4,958 of these and loses none of CN's hits. AA and CN + AA have identical test Hits@50 hit sets (24,277 pairs), "
      "although their Hits@20 values differ slightly. This supports a tie-related explanation for this dataset, not universal equivalence.")
    p("The 21,061 positives with no common neighbour form 45.46% of the test set. CN and AA miss all of them on the training graph. "
      "The degree-0 cohort is empty, so this split supplies no observed isolated-node cold-start evidence.")

    next_page("3. Which positives does AA miss?")
    p(f"AA leads GraphSAGE by {100 * (metric(aa)['mean'] - metric(sage)['mean']):.2f} percentage points overall, but their hits are not nested. "
      f"They share {count(base_counts['both'])} hits; {count(base_counts['left_only'])} are AA-only and {count(base_counts['right_only'])} are GraphSAGE-only. "
      + ("Counts below refer to the single available GraphSAGE seed." if n_sage == 1 else f"Counts below are means across {n_sage} GraphSAGE seeds."))
    plot(overlap_figure, 148)
    p("Exclusive hits by training common-neighbour count", "h2")
    table(["Cohort", "Both hit", "AA only", "SAGE only", "Neither"], [
        [b] + [count(counts("buckets", "common_neighbors", b)[key]) for key in ("both", "left_only", "right_only", "neither")]
        for b in ("0", "1", "2-4", ">=5")], [99, 102, 102, 102, 102])
    zero = counts("buckets", "common_neighbors", "0")
    one = counts("buckets", "common_neighbors", "1")
    p(f"Of GraphSAGE's exclusive hits, {count(zero['right_only'])} have no common neighbour and {count(one['right_only'])} have exactly one. "
      f"GraphSAGE reaches {bucket_pct(sage, 'common_neighbors', '0')}% on the zero-CN cohort, versus {bucket_pct(n2v, 'common_neighbors', '0')}% for node2vec "
      "and 0% for AA. It recovers some positives with little local structural evidence, but loses more positives in the other cohorts.")
    p("Repeat versus new collaborations", "h2")
    table(["History in training graph", "Size", "AA @50", "SAGE @50"], [
        [b, f"{cohort(aa, 'pair_history', b)['size']:,}", bucket_pct(aa, "pair_history", b), bucket_pct(sage, "pair_history", b)]
        for b in ("repeat", "new")], [235, 82, 95, 95])
    p("Repeat collaborations are substantially easier for every available method. The paired disagreements establish complementarity of hit sets; "
      "they do not identify a causal mechanism or measure an ensemble's performance. A future combination would require validation-based selection.")
    p("Exact disagreements are exported with official test row index, node IDs, both hit flags and the three cohort attributes. "
      "The compressed CSVs and NPZ index sets are in the handoff bundle; no author identities are inferred from node IDs.", "small")

    next_page("4. Adding 2018 edges without retraining")
    p("The secondary experiment adds validation positives to the message-passing graph and reuses the selected GraphSAGE weights. CN and AA are recomputed. "
      "Only test is scored for this variant: validation positives are now input edges. Node2vec is excluded because changing its graph would require retraining.")
    table(["Method", "Test @20", "Test @50", "Test @100"], [
        [names[m], pct(metric(m, k=20)), pct(metric(m)), pct(metric(m, k=100))] for m in variants], [153, 118, 118, 118])
    plot(val_figure, 142)
    table(["Fixed training cohort", "Size", "AA train", "AA +2018", "SAGE train", "SAGE +2018"], [
        [label, f"{cohort(aa, part, b)['size']:,}"] + [bucket_pct(m, part, b) for m in (aa, aav, sage, sagev)]
        for part, b, label in cohort_specs if (part, b) in (("common_neighbors", "0"), ("common_neighbors", "1"),
              ("min_degree", "1-5"), ("min_degree", ">5"), ("pair_history", "repeat"), ("pair_history", "new"))], [147, 56, 76, 76, 76, 76])
    p(f"GraphSAGE gains {100 * (metric(sagev)['mean'] - metric(sage)['mean']):.2f} points overall, reaching {pct(metric(sagev))}%; AA reaches {pct(metric(aav))}%. "
      f"On pairs with zero common neighbours in the <b>original</b> graph, AA now hits {bucket_pct(aav, 'common_neighbors', '0')}% and GraphSAGE "
      f"{bucket_pct(sagev, 'common_neighbors', '0')}%. Those pairs may acquire common neighbours through the new edges, so AA's gain does not contradict its zero-CN limitation.")
    p(f"The expanded-graph hit sets share {count(vi_counts['both'])} positives, with {count(vi_counts['left_only'])} AA-only and "
      f"{count(vi_counts['right_only'])} GraphSAGE-only. More input information does not guarantee improvement in every cohort.")
    p(f"Reproduction gate: baseline GraphSAGE {pct(metric(sage))}% lies within the proposal's 48.10 ± 2 points; valinput {pct(metric(sagev))}% lies within "
      "54.63 ± 2. Both checks passed before these comparisons were generated. These are fixed proposal targets, not a claim about a changing live leaderboard.", "small")

    next_page("5. Reproducibility, limits and handoff")
    p("Evidence checks", "h2")
    p(f"The final audit checks {len(payload['score_sha256'])} finite float32 score files, official split lengths, recorded OGB metrics, source hashes and "
      "pair-order manifests. It recomputes all cohort memberships from the training graph, verifies bucket totals and thresholds, and checks exact AA/SAGE "
      "intersection indices. CN + AA hit masks match direct lexicographic comparisons for all validation/test positives.")
    p(f"Selected-weight inference was additionally verified for {len(payload['weights_verified'])} local model/graph combinations. "
      "Raw scores preserve official pair order. The model artifacts and source audits remain distinct from aggregate-only teammate results.")
    p("Rebuild without training", "h2")
    p("python -m collab.buckets<br/>python -m collab.buckets --valinput<br/>python -m collab.finalize_role1<br/>python reports/build_role1.py --date " + snapshot, "code")
    p("Use the pinned experiment environment for auditing and requirements-report.txt for LaTeX/figure generation. Source tables, checksums, compressed "
      "disagreement CSVs, editable LaTeX and standalone PNG/SVG figures are packaged for handoff. The bundle includes scores but excludes the downloaded dataset and model weights. "
      "Optional <code>--verify-weights</code> repeats inference when the local checkpoints and embeddings are present.")
    p("Limits that remain visible", "h2")
    p("<b>Seed coverage.</b> The local learned results here are single-seed observations; the planned ten-seed means and sample deviations remain outstanding. "
      "<b>Protocol history.</b> Earlier teammate tuning computed test metrics, and GraphSAGE patience was raised after failed reproduction attempts; these choices "
      "must remain disclosed. The local runs use fixed documented settings. <b>Comparability.</b> Node2vec omits text concatenation and uses dense Adam. "
      "<b>Validation.</b> A clean environment on this Windows host is not a full reproduction on a teammate's machine or a T4.")
    p("Responsibilities after this handoff", "h2")
    table(["Role", "Available now / external follow-up"], [
        ["1: data, heuristics, analysis", "Audited data/evaluator, both graph variants, complete available-score bucket analysis, exact disagreements and six-page report."],
        ["2: MLP and node2vec", "Local seed-0 scores available. Final validation-selected configurations, ten-seed arrays and final method text belong to role 2."],
        ["3: GraphSAGE", "Local baseline and valinput pass the gates. Additional seeds and final limitations text belong to role 3."]], [128, 379])
    story.append(r"\begin{thebibliography}{5}" + "\n")
    for i, text in enumerate([
        'Hu et al. Open Graph Benchmark. NeurIPS, 2020. <link href="https://arxiv.org/abs/2005.00687">arXiv:2005.00687</link>.',
        'OGB. Link property prediction: ogbl-collab. <link href="https://ogb.stanford.edu/docs/linkprop/#ogbl-collab">Dataset and evaluation documentation</link>.',
        'Adamic and Adar. Friends and neighbors on the Web. Social Networks 25(3), 2003.',
        'Grover and Leskovec. node2vec. KDD, 2016. <link href="https://arxiv.org/abs/1607.00653">arXiv:1607.00653</link>.',
        'Hamilton, Ying and Leskovec. Inductive Representation Learning on Large Graphs. NeurIPS, 2017. <link href="https://arxiv.org/abs/1706.02216">arXiv:1706.02216</link>.'], 1):
        story.append(r"\bibitem{ref" + str(i) + "} " + inline_tex(text) + "\n")
    story.append(r"\end{thebibliography}" + "\n")

    story.append(r"\end{document}" + "\n")
    output = tex_dir / "team8_role1_report.tex"
    output.write_text("\n".join(story), encoding="utf-8")
    print(f"Built {output}: editable LaTeX with six page sections")
    return output


def bundle(tex):
    root = ROOT / "output/artifacts"
    root.mkdir(parents=True, exist_ok=True)
    payload = json.loads((ROOT / "results/role1_report.json").read_text())
    files = [tex, ROOT / "results/role1_report.json", ROOT / "requirements.txt", ROOT / "requirements-lock.txt",
             ROOT / "requirements-report.txt", ROOT / "reports/build_role1.py", ROOT / "README.md", ROOT / "Makefile"]
    files += list((ROOT / "collab").glob("*.py"))
    files += list((ROOT / "output/tex").glob("*.sty"))
    files += list((ROOT / "output/tex").glob("*.md"))
    files += list((ROOT / "docs").glob("*.md"))
    files += list((ROOT / "output/figures").glob("role1_*"))
    files += [ROOT / path for path in payload["score_sha256"]]
    files += list(root.glob("*_disagreements.csv.gz"))
    files += list((ROOT / "results").glob("*.jsonl"))
    files += list((ROOT / "results").glob("*_audit.json"))
    for variant in ("buckets", "buckets_valinput"):
        files += list((ROOT / "results" / variant).glob("*"))
        files += list((ROOT / "scores" / variant).glob("*.npz"))
    files = sorted(set(files))
    manifest = {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in files if path.is_file()}
    archive = root / "role1_handoff.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for path in files:
            if path.is_file():
                out.write(path, str(path.relative_to(ROOT)).replace("\\", "/"))
        out.writestr("HANDOFF_SHA256.json", json.dumps(manifest, indent=2) + "\n")
        out.writestr("HANDOFF_README.txt", "Role 1 evidence handoff. Scores preserve official OGB pair order.\n"
                     "See docs/role1-handoff.md and output/tex/team8_role1_report.tex.\n"
                     "Dataset and model weights are excluded. Single-seed results are not a completed ten-seed study.\n")
    with zipfile.ZipFile(archive) as check:
        if check.testzip() is not None:
            raise ValueError("Corrupt handoff archive")
    print(f"Built {archive}: {len(manifest)} files, {archive.stat().st_size / 2**20:.2f} MiB")
    overleaf = root / "role1_overleaf.zip"
    with zipfile.ZipFile(overleaf, "w", zipfile.ZIP_DEFLATED) as out:
        out.write(tex, tex.name)
        out.write(tex.parent / "neurips_2026.sty", "neurips_2026.sty")
        out.write(tex.parent / "TEMPLATE.md", "TEMPLATE.md")
        for path in sorted((ROOT / "output/figures").glob("role1_*.png")):
            out.write(path, "figures/" + path.name)
        out.writestr("README.txt", "Select team8_role1_report.tex as main document and pdfLaTeX as compiler.\n"
                     "This is editable LaTeX with bundled figures; no Python or dataset is needed to compile.\n"
                     "Evidence snapshot: local single-seed runs. Not the completed ten-seed team study.\n")
    print(f"Built {overleaf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-12-02")
    parser.add_argument("--bundle", action="store_true")
    arguments = parser.parse_args()
    result = build(arguments.date)
    if arguments.bundle:
        bundle(result)
