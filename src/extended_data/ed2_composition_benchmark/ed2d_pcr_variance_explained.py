import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# cramers_v: Measures association between two categorical variables.
# compute_interactions: Measures pairwise relationships between all pairs of columns in a DataFrame:

import argparse
parser = argparse.ArgumentParser(description='PCR variance explained by sample covariates')
parser.add_argument('--input_h5ad_path','-i',type=str, default = "bk",required=True,help="input_h5ad_path")
parser.add_argument('--output_dir','-o',type=str, default = f"{HOCA_DATA}/4_Integration/benchmarking",required=True,help="output_dir")

args = parser.parse_args()
input_h5ad_path=args.input_h5ad_path
output_dir=args.output_dir

import scib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import textwrap
import matplotlib.colors as mcolors
from scipy.stats import pearsonr, chi2_contingency
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
import scanpy as sc
import matplotlib
import gc

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

def setup_cns_style():
    """Compact, editable-text plotting style for CNS-style supplementary panels."""
    sns.set_theme(style="white")
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 6.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.transparent": True,
    })

def prettify_covariate_label(label, width=28):
    label = str(label).replace("_ontology_term_id", "").replace("_perstudy", "/study")
    label = label.replace("_", " ")
    return "\n".join(textwrap.wrap(label, width=width, break_long_words=False))

def plot_pcr_scores_cns(pcr_score_df, output_path="pcr_score_whole.pdf"):
    setup_cns_style()
    df_plot = pcr_score_df.sort_values("pcr_score", ascending=True).copy()
    df_plot["label"] = [prettify_covariate_label(v, width=30) for v in df_plot["variate"]]

    n_items = len(df_plot)
    fig_h = max(3.6, 0.26 * n_items + 0.8)
    fig, ax = plt.subplots(figsize=(4.9, fig_h))

    score = df_plot["pcr_score"].astype(float).to_numpy()
    finite_score = score[np.isfinite(score)]
    color_min = float(np.min(finite_score)) if len(finite_score) else 0
    color_max = float(np.max(finite_score)) if len(finite_score) else 1
    if color_min == color_max:
        color_max = color_min + 1
    norm = mcolors.Normalize(vmin=color_min, vmax=color_max)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "cns_pcr_blue",
        ["#DCEAF2", "#8FBBD4", "#3F7FA6", "#174A6A"],
    )
    colors = [cmap(norm(v)) for v in score]

    bars = ax.barh(
        np.arange(n_items),
        score,
        height=0.68,
        color=colors,
        edgecolor="#2F3A40",
        linewidth=0.25,
    )

    x_max = max(0.4, color_max * 1.12)
    ax.set_xlim(0, x_max)
    ax.set_yticks(np.arange(n_items))
    ax.set_yticklabels(df_plot["label"])
    ax.set_xlabel("PCR score")
    ax.set_title("Principal component regression by covariate", loc="left", pad=6, fontweight="bold")
    ax.xaxis.grid(True, color="#D9DDE1", linewidth=0.45)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, score):
        ax.text(
            bar.get_width() + x_max * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=5.8,
            color="#263238",
        )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9AA1A8")
    ax.spines["bottom"].set_color("#9AA1A8")
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", pad=2)

    fig.tight_layout(pad=0.6)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

def order_interaction_matrix(matrix_df):
    matrix = matrix_df.astype(float).copy()
    if matrix.shape[0] < 3:
        return matrix
    values = matrix.fillna(0).clip(0, 1)
    distance = 1 - values
    np.fill_diagonal(distance.values, 0)
    condensed = squareform(distance.values, checks=False)
    order = leaves_list(linkage(condensed, method="average"))
    return matrix.iloc[order, order]

def plot_covariable_interaction_cns(interaction_matrix, output_path="covariable_explain.pdf"):
    setup_cns_style()
    mat = order_interaction_matrix(interaction_matrix)
    labels = [prettify_covariate_label(v, width=18) for v in mat.index]
    n = len(labels)

    fig_w = max(5.0, min(8.2, 0.23 * n + 2.2))
    fig_h = max(4.6, min(8.0, 0.23 * n + 1.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "cns_covariate_interaction",
        ["#F7F8FA", "#D9E7EF", "#8EB9CB", "#3D7EA6", "#173F5F"],
    )

    hm = sns.heatmap(
        mat.astype(float),
        ax=ax,
        cmap=cmap,
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.22,
        linecolor="white",
        cbar=True,
        cbar_kws={
            "label": "Association strength",
            "shrink": 0.55,
            "pad": 0.015,
            "ticks": [0, 0.25, 0.5, 0.75, 1],
        },
    )

    ax.set_xticklabels(labels, rotation=90, ha="center", va="top")
    ax.set_yticklabels(labels, rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Covariate interaction structure", loc="left", pad=6, fontweight="bold")
    ax.tick_params(axis="both", length=0, pad=1.5)

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = hm.collections[0].colorbar
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=2, width=0.45, pad=1.5)
    cbar.ax.yaxis.label.set_size(6.5)

    fig.tight_layout(pad=0.6)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

def cramers_v(confusion_matrix):
    """Compute Cramér's V for two categorical variables"""
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    return np.sqrt(phi2 / min(k - 1, r - 1))

def compute_interactions(df):
    cols = df.columns
    result = pd.DataFrame(index=cols, columns=cols, dtype=float)

    for col1 in cols:
        for col2 in cols:
            if col1 == col2:
                result.loc[col1, col2] = 1.0
                continue

            x = df[col1]
            y = df[col2]

            # type check
            x_is_cat = x.dtype == 'object' or x.dtype.name == 'category'
            y_is_cat = y.dtype == 'object' or y.dtype.name == 'category'

            try:
                if not x_is_cat and not y_is_cat:
                    # numeric vs numeric
                    r, _ = pearsonr(x, y)
                    result.loc[col1, col2] = abs(r)

                elif x_is_cat and y_is_cat:
                    # categorical vs categorical
                    confusion = pd.crosstab(x, y)
                    v = cramers_v(confusion)
                    result.loc[col1, col2] = v

                elif x_is_cat and not y_is_cat:
                    # categorical explaining numeric
                    mi = mutual_info_regression(pd.get_dummies(x), y, discrete_features=True)
                    result.loc[col1, col2] = np.mean(mi)

                elif not x_is_cat and y_is_cat:
                    # numeric explaining categorical
                    mi = mutual_info_classif(pd.DataFrame(x), y)
                    result.loc[col1, col2] = np.mean(mi)

            except Exception as e:
                result.loc[col1, col2] = np.nan  # ignore errors
                print(f"Error for {col1} vs {col2}: {e}")

    return result

### set up dir
output_dir_use=os.path.join(output_dir,'1_PCR')
os.makedirs(output_dir_use,exist_ok=True)
sc.settings.figdir = output_dir_use

print('0. Loading')
adata=sc.read(input_h5ad_path)

print(f'data, gene numnber: {adata.shape[1]}, cell number: {adata.shape[0]}')

# remove IG genes (human IGH*/IGK*/IGL*)
mask = adata.var_names.str.match(r"^IG[HKL][A-Z0-9]")
adata_sub = sc.AnnData.concatenate(adata[:, ~mask])
# compute HVGs
sc.pp.highly_variable_genes(
    adata_sub,
    n_top_genes=7500,
    subset=True,
)

# extract HVG list
hvgs = adata_sub.var_names.tolist()

# free memory
del adata_sub
gc.collect()
# subset original adata
adata = sc.AnnData.concatenate(adata[:, hvgs])
print(adata.shape)

sc.pp.scale(adata, max_value=10)

sc.tl.pca(adata,n_comps=100)
sc.pl.pca_variance_ratio(adata, log=True, n_pcs=100,save='.pdf')

### calculate the pcr score
print('2. calculate the pcr score')
adata.obs['library_sequencing_run_perstudy']=adata.obs['study'].astype('str')+'__'+adata.obs['library_sequencing_run'].astype('str')
adata.obs['library_preparation_batch_perstudy']=adata.obs['study'].astype('str')+'__'+adata.obs['library_preparation_batch'].astype('str')

obs_list = [
    'harmonizing_disease_name',
    'tier_1',
    'tier_2',
    'tier_3',
    'tier_4',
    'tier_5',
    'tier_6',
    'assay_ontology_term_id',
    'batch_condition',
    'cell_enrichment',
    'cell_number_loaded',
    'cell_viability_percentage',
    'age_group',
    'donor_id',
    'library_id',
    'library_sequencing_run_perstudy',
    'library_preparation_batch_perstudy',
    'sample_collection_method',
    'sample_collection_relative_time_point',
    'sample_collection_site',
    'sample_batch',
    'sample_source',
    'sample_preservation_method',
    'sampled_site_condition',
    'self_reported_ethnicity_ontology_term_id',
    'sex_ontology_term',
    'study_id_raw',
    'suspension_type',
    'wave',
]
obs_list = [i for i in obs_list if i in adata.obs.columns]

holder=[]
for obs in obs_list:
    score=scib.metrics.pcr(
        adata,
        covariate=obs,
        recompute_pca=False,
        linreg_method='numpy',
        n_threads=20
    )
    holder.append([obs,score])

pcr_score=pd.DataFrame(holder,columns=['variate','pcr_score']).sort_values('pcr_score',ascending=False)
filename=os.path.join(output_dir_use,'pcr_score_whole.csv')
pcr_score.to_csv(filename)

########### visualization
plot_pcr_scores_cns(pcr_score, output_path=os.path.join(output_dir_use, 'pcr_score_whole.pdf'))

interaction_matrix = compute_interactions(adata.obs.loc[:,obs_list])
filename=os.path.join(output_dir_use,'covariable_explain.csv')
interaction_matrix.to_csv(filename)

plot_covariable_interaction_cns(interaction_matrix, output_path=os.path.join(output_dir_use, 'covariable_explain.pdf'))
