#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


# 1. load the data and assemble into a useful dataframe (split the metadata columns into different groups)
# 
# 2. assemble the permitted values from the assemble list
# 
# 3. assess the correctness of the metadata (correctness: percentage of entries that are non-missing and, for columns with a permitted value list or pattern, match a permitted value)
#
# 4. plot the heatmap
# 
# 5. export the heatmap to pdf.
# 
# 
# 
# 

import pandas as pd
import seaborn as sns

meta=pd.read_csv(f"{HOCA_DATA}/HOCA/HOCA/Fig1/data_overview/metadata_completeness/sample_metadata.csv")


meta.drop_duplicates(['tier_3','tier_5']).loc[:,['tier_3','tier_5']].sort_values('tier_3').to_csv('tier3_tier5_mapping.csv',index=False)

meta['sample_id']=meta['sample_id_raw']

mask=meta['Disease_level1']=='Normal'
meta=meta.loc[mask]

# ## 2. assemble the permitted values from the assemble list

permitted_values_dict={}

## Dataset
sheet='Tier 1 Dataset Metadata'
allow_matrix_file=f"{HOCA_DATA}/HOCA/HOCA/Fig1/data_overview/Allowed metadata entries_Apr2026.xlsx"
allow_matrix = pd.read_excel(allow_matrix_file,sheet_name=sheet)
allow_matrix = allow_matrix.dropna(axis=1, how='all')


for col in allow_matrix.columns:
    permitted_values_dict[col] = allow_matrix[col][allow_matrix[col].notna()].values.tolist()

sheet='Tier 1 Donor Metadata'
allow_matrix = pd.read_excel(allow_matrix_file,sheet_name=sheet)
allow_matrix = allow_matrix.dropna(axis=1, how='all')
for col in allow_matrix.columns:
    permitted_values_dict[col] = allow_matrix[col][allow_matrix[col].notna()].values.tolist()

sheet='Tier 1 Sample Metadata'
allow_matrix = pd.read_excel(allow_matrix_file,sheet_name=sheet)
allow_matrix = allow_matrix.dropna(axis=1, how='all')
for col in allow_matrix.columns:
    permitted_values_dict[col] = allow_matrix[col][allow_matrix[col].notna()].values.tolist()

permitted_patterns_dict = {
    # Dataset
    'title':r'^.{1,}$', # a string with any number of characters
    'study_pi':r'^.{1,}$', 
    'doi': r'^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$', # DOI in its expected form - prefix 10, a ., then numbers, followed by any suffix (e.g. for journals)
    'contact_email': r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$', # a string with an @ and a domain name
}

# ### annotate the metadatas

column_dict_use ={
    'Tier 1 Dataset Metadata': ['alignment_software',
                              'batch_condition',
                              'comments',
                              'default_embedding',
                              'gene_annotation_version',
                              'institute',
                              'intron_inclusion',
                              'reference_genome',
                              'sequenced_fragment',
                              'study_pi','author_batch_notes','title'],

 'Tier 1 Donor Metadata': ['donor_id',
                              'manner_of_death',
                              'organism_ontology_term_id',
                              'sex_ontology_term',
                              'sex_ontology_term_id',
                          'development_stage',
                           'disease',
                           'disease_ontology_term_id'],

 'Tier 1 Sample Metadata': ['assay_ontology_term_id',
                             'tissue_free_text',
                            'cell_enrichment',
                            'cell_number_loaded',
                            'cell_viability_percentage',
                            'development_stage_ontology_term_id',
                            'is_primary_data',
                            'library_id',
                            'library_id_repository',
                            'library_preparation_batch',
                            'library_sequencing_run',
                            'sample_collection_method',
                            'sample_collection_relative_time_point',
                            'sample_collection_site',
                            'sample_id',
                            'sample_preservation_method',
                            'sample_source',
                            'sampled_site_condition',
                            'sample_collection_year',
                            'suspension_type',
                            'protocol_url',
                            'self_reported_ethnicity_ontology_term_id',
                            'tissue_ontology_term_id',                            
                            'tissue_type','sequencing_platform']}

meta_orig=pd.read_excel(f"{HOCA_DATA}/HOCA/HOCA/Fig1/data_overview/Milner et al HCA_Tier 1 metadata_HOCA.xlsx")
meta_orig.drop(['manner_of_death.1'],axis=1,inplace=True) #  remove the duplicated column: 'manner_of_death.1'
type1 = pd.DataFrame.from_dict(meta_orig.iloc[3,1:].to_dict(),orient='index')
type1.columns=['type1']

tmp=[]
for k, v in column_dict_use.items():
    tmp.append(pd.DataFrame({'name':v, 'type2':k}))
type2=pd.concat(tmp).set_index('name')



column_meta= pd.merge(type1,type2,left_index=True,right_index=True,how='outer')

column_meta = column_meta.sort_values(['type1','type2'])

# ## 3. assess the correctness of the metadata (correctness: percentage of entries that are non-missing and, for columns with a permitted value list or pattern, match a permitted value)
#

import re

def calculate_correctness_per_group(df, permitted_values, permitted_patterns, group_by='worksheet'):
    # Create an empty DataFrame to store aggregated correctness data
    all_correctness = pd.DataFrame()
    # Group the DataFrame by the specified column
    groups = df.groupby(group_by)
    for group_key, group_data in groups:
        correctness = {}
        for column in group_data.columns:
            if column in permitted_values:
                correctness[column] = (group_data[column].isin(permitted_values[column]).mean()) * 100
            elif column in permitted_patterns:
                pattern = re.compile(permitted_patterns[column])
                correctness[column] = (group_data[column].apply(
                    lambda x: bool(pattern.match(str(x))) if pd.notna(x) else False).mean()) * 100
            else:
                correctness[column] = (group_data[column].notna().mean()) *100
        correctness_df = pd.DataFrame(correctness, index=[group_key])
        all_correctness = pd.concat([all_correctness, correctness_df], axis=0)
    return all_correctness


meta['manner_of_death']=meta['manner_of_death'].astype('str')

permitted_values_dict['manner_of_death']=['not applicable', 'unknown', '0', '1', '2', '3', '4']

correctness_df = calculate_correctness_per_group(meta,
                                permitted_values=permitted_values_dict,
                                permitted_patterns=permitted_patterns_dict,
                               group_by='study')

correctness_df.drop('study',inplace=True,axis=1)



# ### split into different type of metadata

mask=column_meta.index.isin(['default_embedding','batch_condition','sex_ontology_term'])
column_meta=column_meta.loc[~mask]

column_meta = column_meta.sort_values(['type1','type2'])
correctness_df_order=correctness_df.loc[:,column_meta.index.tolist()]


import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42


tier3_colors_all = {
    "Oral Mucosa": "#4E79A7",
    "Oral Tongue (Ant 2/3)": "#F28E2B",
    "Tooth & Supporting Periodontium": "#59A14F",
    "Salivary Glands": "#EDC948",
    "Soft Palate": "#B07AA1",
    "Pharyngeal Mucosa": "#76B7B2",
    "Tonsils & Waldeyer's Ring": "#E15759",
    "Posterior Tongue (Post 1/3)": "#9C755F",
    "Larynx": "#86BCB6",
}

def plot_correctness_heatmap_with_anno_and_tier3(
    correctness_df,
    anno_df,
    meta,
    title="Metadata correctness of curated healthy oral single-cell studies",
    figsize=(15, 7),
    group_col="study",
    tier_col="tier_3",
    row_cluster=False,
    col_cluster=False,
    pdf_title="metadata_correctness_heatmap_with_tier3",
    save_png=True
):
    """
    Plot metadata correctness heatmap with:
    - column annotations: type1 and type2
    - row annotation: major tier 3
    - rows ordered by major tier 3, then mean metadata correctness

    Parameters
    ----------
    correctness_df : pd.DataFrame
        Rows = studies / datasets.
        Columns = metadata fields.
        Values = percentage of correctly filled entries from 0 to 100.

    anno_df : pd.DataFrame
        Index should match correctness_df.columns.
        Must contain columns: 'type1' and 'type2'.

    meta : pd.DataFrame
        Metadata table used to infer study-level tier 3 annotation.
        Must contain group_col and tier_col.

    group_col : str
        Column in meta corresponding to correctness_df.index.
        Usually 'study' or 'sample_id_raw'.

    tier_col : str
        Column in meta containing tier 3 labels.
        Usually 'tier_3'.

    row_cluster : bool
        Usually keep False, because rows are ordered by tier 3.

    col_cluster : bool
        Whether to cluster columns.

    pdf_title : str
        Output file name without extension.
    """

    import matplotlib.patches as mpatches
    from matplotlib.colors import LinearSegmentedColormap

    # -----------------------------
    # 1. Prepare heatmap matrix
    # -----------------------------
    plot_df = correctness_df.copy()
    plot_df = plot_df.round().astype(int)
    plot_df = plot_df.clip(lower=0, upper=100)

    # Align column annotation
    anno_df = anno_df.loc[plot_df.columns].copy()

    # -----------------------------
    # 2. Column annotation colors
    # -----------------------------
    type1_colors = {
        "MUST": "#D55E00",
        "RECOMMENDED": "#0072B2",
    }

    type2_colors = {
        "Tier 1 Dataset Metadata": "#66C2A5",
        "Tier 1 Donor Metadata": "#FC8D62",
        "Tier 1 Sample Metadata": "#8DA0CB",
    }

    # Add fallback colors if unexpected categories exist
    for val, color in zip(
        anno_df["type1"].dropna().unique(),
        sns.color_palette("Set2", anno_df["type1"].nunique())
    ):
        if val not in type1_colors:
            type1_colors[val] = color

    for val, color in zip(
        anno_df["type2"].dropna().unique(),
        sns.color_palette("Set3", anno_df["type2"].nunique())
    ):
        if val not in type2_colors:
            type2_colors[val] = color

    type1_col_colors = anno_df["type1"].map(type1_colors)
    type2_col_colors = anno_df["type2"].map(type2_colors)

    col_colors = pd.concat(
        [type1_col_colors, type2_col_colors],
        axis=1
    )
    col_colors.columns = ["Priority", "Class"]

    # -----------------------------
    # 3. Row annotation: major tier 3
    # -----------------------------
    if group_col not in meta.columns:
        raise ValueError(f"`{group_col}` is not found in meta.columns")

    if tier_col not in meta.columns:
        raise ValueError(f"`{tier_col}` is not found in meta.columns")

    tmp_meta = meta[[group_col, tier_col]].copy()
    tmp_meta[tier_col] = tmp_meta[tier_col].fillna("Unknown")

    study_tier3 = pd.crosstab(
        tmp_meta[group_col],
        tmp_meta[tier_col],
        dropna=False
    )

    # Align to heatmap rows
    study_tier3 = study_tier3.reindex(plot_df.index).fillna(0)

    # Major tier 3 for each study
    major_tier3 = study_tier3.idxmax(axis=1)

    # If a row has no tier 3 information, label as Unknown
    no_tier3_info = study_tier3.sum(axis=1) == 0
    major_tier3.loc[no_tier3_info] = "Unknown"

    # -----------------------------
    # 4. Define tier 3 order
    # -----------------------------
    preferred_tier3_order = [
        "Oral Mucosa",
        "Oral Tongue (Ant 2/3)",
        "Tooth & Supporting Periodontium",
        "Salivary Glands",
        "Tonsils & Waldeyer's Ring",
        "Pharyngeal Mucosa",
        "Soft Palate",
        "Posterior Tongue (Post 1/3)",
        "Larynx",
        "Unknown",
    ]

    present_tier3 = list(pd.unique(major_tier3))

    tier3_order = [x for x in preferred_tier3_order if x in present_tier3]
    tier3_order += [x for x in present_tier3 if x not in tier3_order]

    # -----------------------------
    # 5. Reorder rows by tier 3
    # -----------------------------
    row_info = pd.DataFrame(
        {
            "major_tier3": major_tier3,
            "mean_correctness": plot_df.mean(axis=1),
        },
        index=plot_df.index
    )

    row_info["major_tier3"] = pd.Categorical(
        row_info["major_tier3"],
        categories=tier3_order,
        ordered=True
    )

    row_order = (
        row_info
        .sort_values(
            by=["major_tier3", "mean_correctness"],
            ascending=[True, False]
        )
        .index
    )

    plot_df = plot_df.loc[row_order]
    major_tier3 = major_tier3.loc[row_order]

    # -----------------------------
    # 6. Row color annotation
    # -----------------------------
    fallback_palette = sns.color_palette("tab20", len(tier3_order))
    tier3_colors = {
        val: tier3_colors_all.get(val, fallback)
        for val, fallback in zip(tier3_order, fallback_palette)
    }

    major_tier3_colors = major_tier3.map(tier3_colors)

    row_colors = pd.DataFrame(
        {
            "Major tier 3": major_tier3_colors
        },
        index=plot_df.index
    )

    # -----------------------------
    # 7. Heatmap completeness colormap
    # -----------------------------
    completeness_cmap = LinearSegmentedColormap.from_list(
        "metadata_completeness_blue_soft",
        [
            "#F7F9FB",
            "#DCE8F3",
            "#A9C6DF",
            "#5A8FC2",
            "#1F4E79",
        ]
    )

    # -----------------------------
    # 8. Plot heatmap
    # -----------------------------
    sns.set_theme(style="white", font_scale=0.7)

    g = sns.clustermap(
        plot_df,
        cmap=completeness_cmap,
        vmin=0,
        vmax=100,
        row_cluster=row_cluster,
        col_cluster=col_cluster,
        xticklabels=True,
        yticklabels=True,
        col_colors=col_colors,
        row_colors=row_colors,
        linewidths=0.12,
        linecolor="#F2F2F2",
        figsize=figsize,
        cbar_kws={
            "label": "Percent of field correctly filled",
            "ticks": [0, 25, 50, 75, 100],
        }
    )

    # -----------------------------
    # 9. Clean dendrograms
    # -----------------------------
    if not row_cluster:
        g.ax_row_dendrogram.set_visible(False)

    if not col_cluster:
        g.ax_col_dendrogram.set_visible(False)

    # -----------------------------
    # 10. Axis label formatting
    # -----------------------------
    for label in g.ax_heatmap.get_xticklabels():
        label.set_rotation(60)
        label.set_horizontalalignment("right")
        label.set_fontsize(6.5)

    for label in g.ax_heatmap.get_yticklabels():
        label.set_rotation(0)
        label.set_fontsize(6.8)

    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")

    # Column annotation labels
    g.ax_col_colors.set_yticklabels(["Priority", "Class"])
    g.ax_col_colors.tick_params(axis="y", labelsize=7, length=0)

    # Row annotation label
    g.ax_row_colors.set_xticklabels(["Major tier 3"])
    g.ax_row_colors.tick_params(axis="x", labelsize=7, rotation=45, length=0)

    # -----------------------------
    # 11. Title
    # -----------------------------
    g.fig.suptitle(
        title,
        y=0.98,
        fontsize=11,
        fontweight="bold"
    )

    # -----------------------------
    # 12. Legends
    # -----------------------------
    type1_label_map = {
        "MUST": "Required",
        "RECOMMENDED": "Recommended",
    }

    type2_label_map = {
        "Tier 1 Dataset Metadata": "Dataset",
        "Tier 1 Donor Metadata": "Donor",
        "Tier 1 Sample Metadata": "Sample",
    }

    handles_type1 = [
        mpatches.Patch(
            color=type1_colors[val],
            label=type1_label_map.get(val, val)
        )
        for val in anno_df["type1"].dropna().unique()
    ]

    handles_type2 = [
        mpatches.Patch(
            color=type2_colors[val],
            label=type2_label_map.get(val, val)
        )
        for val in anno_df["type2"].dropna().unique()
    ]

    handles_tier3 = [
        mpatches.Patch(
            color=tier3_colors[val],
            label=val
        )
        for val in tier3_order
        if val in major_tier3.unique()
    ]

    # Move legends farther right
    g.fig.legend(
        handles=handles_type1,
        title="Field priority",
        loc="upper left",
        bbox_to_anchor=(1.18, 0.90),
        frameon=True,
        fontsize=7,
        title_fontsize=8,
        borderpad=0.5,
        labelspacing=0.35,
        handlelength=1.2,
    )

    g.fig.legend(
        handles=handles_type2,
        title="Metadata class",
        loc="upper left",
        bbox_to_anchor=(1.18, 0.73),
        frameon=True,
        fontsize=7,
        title_fontsize=8,
        borderpad=0.5,
        labelspacing=0.35,
        handlelength=1.2,
    )

    g.fig.legend(
        handles=handles_tier3,
        title="Major tier 3",
        loc="upper left",
        bbox_to_anchor=(1.18, 0.53),
        frameon=True,
        fontsize=6.5,
        title_fontsize=8,
        borderpad=0.5,
        labelspacing=0.35,
        handlelength=1.2,
    )

    # -----------------------------
    # 13. Colorbar position
    # -----------------------------
    g.cax.set_position([0.055, 0.70, 0.018, 0.20])
    g.cax.tick_params(labelsize=7)
    g.cax.yaxis.label.set_size(8)

    # -----------------------------
    # 14. Save
    # -----------------------------
    g.fig.savefig(
        f"{pdf_title}.pdf",
        bbox_inches="tight",
        dpi=300
    )

    if save_png:
        g.fig.savefig(
            f"{pdf_title}.png",
            bbox_inches="tight",
            dpi=300
        )


plot_correctness_heatmap_with_anno_and_tier3(
    correctness_df=correctness_df_order,
    anno_df=column_meta,
    meta=meta,
    group_col="study",
    tier_col="tier_3",
    title="Metadata correctness of curated healthy oral single-cell studies",
    figsize=(13, 8),
    row_cluster=False,
    col_cluster=False,
    pdf_title="metadata_correctness_heatmap_with_tier3"
)


tier5_colors_use = {
    # Oral Mucosa family: based on "#4E79A7", with stronger internal contrast
    "Labial Mucosa": "#2F5F8F",
    "Buccal Mucosa": "#4E79A7",
    "Lateral Tongue Mucosa": "#6F9BC3",
    "Gingival Mucosa": "#8AB6A6",
    "Hard Palatal Mucosa": "#AEC7E8",

    # Oral Tongue family: based on "#F28E2B"
    "Circumvallate Papillae": "#D3721D",
    "Filiform Papillae": "#F5B66C",

    # Pharyngeal Mucosa family: based on "#76B7B2"
    "Lower Laryngopharyngeal Mucosa": "#4F9C98",
    "Oropharyngeal Mucosa": "#9FD0CC",

    # Posterior Tongue family: based on "#9C755F"
    "Posterior Tongue Mucosa": "#C49A83",

    # Salivary Glands family: based on "#EDC948", with stronger internal contrast
    "Labial Minor SGs": "#B07D2C",
    "Submandibular Gland": "#D49A2A",
    "Parotid Gland": "#EDC948",
    "Lingual Minor SGs": "#F6DFA1",

    # Soft Palate family: based on "#B07AA1"
    "Soft Palatal Mucosa": "#D6A5C4",

    # Tonsils family: based on "#E15759"
    "Palatine Tonsil": "#F28E8C",

    # Tooth / periodontium family: based on "#59A14F"
    "Dental Pulp": "#3F7F3A",
    "Periodontal Ligament (PDL)": "#A1C98E",
}

dd=pd.DataFrame.from_dict(tier3_colors_all, orient='index', columns=['color'])
dd2=pd.DataFrame.from_dict(tier5_colors_use, orient='index', columns=['color'])
dd['tier'] = 'tier3'
dd2['tier'] = 'tier5'
dd_all = pd.concat([dd, dd2], axis=0)
dd_all.to_csv(f"{HOCA_DATA}/HOCA/HOCA/Fig1/data_overview/tier3_tier5_colors.csv", index=True)

