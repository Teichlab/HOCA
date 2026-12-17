# Notebook index

Use [metadata/figure_index.tsv](metadata/figure_index.tsv) to look up a manuscript figure panel. See [README.md](README.md) for data access and execution order. Raw sequencing preprocessing scripts are in [`scripts/preprocessing/`](scripts/preprocessing/README.md).

## 00 Atlas and lineage annotation

### Atlas integration overviews

- 00.01 [Healthy atlas integration overview](notebooks/00_annotation/atlas/HOCA_Healthy_atlas.ipynb)
- 00.02 [Joint healthy–disease atlas integration overview](notebooks/00_annotation/atlas/HOCA_Joint_atlas.ipynb)
- 00.03 [Atlas-wide scArches projection overview](notebooks/00_annotation/atlas/HOCA_scArches_atlas.ipynb)

### Healthy lineage scVI integration and recursive Leiden annotation (`H01`–`H11`)

- H01 [Healthy non-pulp fibroblast scVI integration and annotation](notebooks/00_annotation/healthy/H01_non_pulp_fibroblast.ipynb)
- H02 [Healthy non-glandular epithelium scVI integration and annotation](notebooks/00_annotation/healthy/H02_non_gland_epithelium.ipynb)
- H03 [Healthy glandular epithelium scVI integration and annotation](notebooks/00_annotation/healthy/H03_gland_epithelium.ipynb)
- H04 [Healthy dental pulp stroma scVI integration and annotation](notebooks/00_annotation/healthy/H04_pulp_stroma.ipynb)
- H05 [Healthy mural cell scVI integration and annotation](notebooks/00_annotation/healthy/H05_mural.ipynb)
- H06 [Healthy T/NK/ILC scVI integration and annotation](notebooks/00_annotation/healthy/H06_t_nk_ilc.ipynb)
- H07 [Healthy B and plasma cell scVI integration and annotation](notebooks/00_annotation/healthy/H07_b_plasma.ipynb)
- H08 [Healthy myeloid cell scVI integration and annotation](notebooks/00_annotation/healthy/H08_myeloid.ipynb)
- H09 [Healthy endothelial cell scVI integration and annotation](notebooks/00_annotation/healthy/H09_endothelium.ipynb)
- H10 [Healthy neural cell scVI integration and annotation](notebooks/00_annotation/healthy/H10_neural.ipynb)
- H11 [Healthy skeletal muscle scVI integration and annotation](notebooks/00_annotation/healthy/H11_muscle.ipynb)

### Joint healthy–disease lineage scVI integration and recursive Leiden annotation (`J01`–`J11`)

- J01 [Joint non-pulp fibroblast scVI integration and annotation](notebooks/00_annotation/joint/J01_non_pulp_fibroblast.ipynb)
- J02 [Joint non-glandular epithelium scVI integration and annotation](notebooks/00_annotation/joint/J02_non_gland_epithelium.ipynb)
- J03 [Joint glandular epithelium scVI integration and annotation](notebooks/00_annotation/joint/J03_gland_epithelium.ipynb)
- J04 [Joint dental pulp stroma scVI integration and annotation](notebooks/00_annotation/joint/J04_pulp_stroma.ipynb)
- J05 [Joint mural cell scVI integration and annotation](notebooks/00_annotation/joint/J05_mural.ipynb)
- J06 [Joint T/NK/ILC scVI integration and annotation](notebooks/00_annotation/joint/J06_t_nk_ilc.ipynb)
- J07 [Joint B and plasma cell scVI integration and annotation](notebooks/00_annotation/joint/J07_b_plasma.ipynb)
- J08 [Joint myeloid cell scVI integration and annotation](notebooks/00_annotation/joint/J08_myeloid.ipynb)
- J09 [Joint endothelial cell scVI integration and annotation](notebooks/00_annotation/joint/J09_endothelium.ipynb)
- J10 [Joint neural cell scVI integration and annotation](notebooks/00_annotation/joint/J10_neural.ipynb)
- J11 [Joint skeletal muscle scVI integration and annotation](notebooks/00_annotation/joint/J11_muscle.ipynb)

## 01 Atlas, metadata, markers and tissue distribution

- 01 [Sample metadata and demographic summaries](notebooks/01_atlas/01_sample_metadata.ipynb) — `Figure1c;ExtendedData1a;ExtendedData1b;ExtendedData1d;ExtendedData2a;ExtendedData2b;ExtendedData2c;ExtendedData2e`
- 02 [Technical covariates](notebooks/01_atlas/02_technical_covariates.ipynb) — `ExtendedData2d`
- 03 [Anatomical hierarchy](notebooks/01_atlas/03_anatomical_hierarchy.ipynb) — `Figure1a;ExtendedData1c`
- 04 [Integration benchmark](notebooks/01_atlas/04_integration_benchmark.ipynb) — `ExtendedData2f`
- 05 [Healthy atlas overview](notebooks/01_atlas/05_healthy_atlas_overview.ipynb) — `Figure1b;Figure1d;ExtendedData5a;ExtendedData5d;SI1`
- 06 [Joint atlas overview](notebooks/01_atlas/06_joint_atlas_overview.ipynb) — `Figure4a;Figure4b`
- 07 [Healthy epithelial lineage UMAPs and marker dotplots](notebooks/01_atlas/07_epithelial_markers.ipynb) — `ExtendedData3a;ExtendedData3i`
- 08 [Healthy immune lineage UMAPs and marker dotplots](notebooks/01_atlas/08_immune_markers.ipynb) — `ExtendedData3c;ExtendedData3d;ExtendedData3f`
- 09 [Healthy stromal, vascular, neural and muscle lineage UMAPs and marker dotplots](notebooks/01_atlas/09_stromal_vascular_neural_markers.ipynb) — `ExtendedData3b;ExtendedData3e;ExtendedData3g;ExtendedData3h;ExtendedData3j`
- 10 [Joint fibroblast identity markers](notebooks/01_atlas/10_joint_fibroblast_markers.ipynb) — `ExtendedData4a;ExtendedData4d`
- 11 [Healthy atlas cell-type UMAP](notebooks/01_atlas/11_healthy_cell_type_umap.ipynb) — `Figure2a`
- 12 [Tissue enrichment maps](notebooks/01_atlas/12_tissue_enrichment_maps.ipynb) — `SI2`
- 13 [Tissue association and tissue-specific expression](notebooks/01_atlas/13_tissue_association.ipynb) — `Figure2b;Figure2c;Figure2d;Figure3b`
- 14 [Atlas-wide scArches reference mapping](notebooks/01_atlas/14_scarches_reference_mapping.ipynb)
  - D01 [Non-pulp fibroblast scArches projection](notebooks/01_atlas/scarches/D01_non_pulp_fibroblast.ipynb)
  - D02 [Non-glandular epithelium scArches projection](notebooks/01_atlas/scarches/D02_non_gland_epithelium.ipynb)
  - D03 [Glandular epithelium scArches projection](notebooks/01_atlas/scarches/D03_gland_epithelium.ipynb)
  - D04 [Dental pulp stroma scArches projection](notebooks/01_atlas/scarches/D04_pulp_stroma.ipynb)
  - D05 [Mural cell scArches projection](notebooks/01_atlas/scarches/D05_mural.ipynb)
  - D06 [T/NK/ILC scArches projection](notebooks/01_atlas/scarches/D06_t_nk_ilc.ipynb)
  - D07 [B and plasma cell scArches projection](notebooks/01_atlas/scarches/D07_b_plasma.ipynb)
  - D08 [Myeloid cell scArches projection](notebooks/01_atlas/scarches/D08_myeloid.ipynb)
  - D09 [Endothelial cell scArches projection](notebooks/01_atlas/scarches/D09_endothelium.ipynb)
  - D10 [Neural cell scArches projection](notebooks/01_atlas/scarches/D10_neural.ipynb)
  - D11 [Skeletal muscle scArches projection](notebooks/01_atlas/scarches/D11_muscle.ipynb)
- 15 [Rare-cell capture in the healthy HOCA reference](notebooks/01_atlas/15_rare_cell_capture.ipynb) — `SI3a`
- 16 [Joint healthy–disease lineage UMAPs and marker dotplots](notebooks/01_atlas/16_joint_lineage_markers.ipynb) — `SI7a;SI7b;SI7c;SI7d;SI7e;SI7f;SI7g;SI7h;SI7i;SI7j`

## 02 Gene programmes and hormone receptors

- 01 [Epithelial cNMF and K selection](notebooks/02_gene_programmes/01_epithelial_cnmf.ipynb) — `Figure2e;Figure2f`
- 02 [Merkel hormone programmes](notebooks/02_gene_programmes/02_merkel_hormone_programmes.ipynb) — `Figure2g`
- 03 [Hormone receptor expression](notebooks/02_gene_programmes/03_hormone_receptor_expression.ipynb) — `SI4a;SI4b`
- 04 [Fibroblast cNMF and K selection](notebooks/02_gene_programmes/04_fibroblast_cnmf.ipynb) — `Figure3a;Figure3c;Figure3d;Figure3e;ExtendedData4b;ExtendedData4c`

## 03 Spatial mapping and cell communication

- 01 [Spatial reference preparation](notebooks/03_spatial/01_reference_preparation.ipynb)
- 02 [Spatial TACCO mapping](notebooks/03_spatial/02_tacco_mapping.ipynb)
- 03 [Merkel spatial localisation](notebooks/03_spatial/03_merkel_localisation.ipynb) — `Figure2h`
- 04 [Epithelial organ axis](notebooks/03_spatial/04_epithelial_organ_axis.ipynb) — `Figure2i`
- 05 [Fibroblast spatial localisation](notebooks/03_spatial/05_fibroblast_localisation.ipynb) — `Figure3f;Figure3g;Figure3k;ExtendedData4g;ExtendedData4h;ExtendedData4j`
- 06 [Fibroblast spatial depth profiles](notebooks/03_spatial/06_fibroblast_depth_profiles.ipynb) — `Figure3h;Figure3i;Figure3l`
- 07 [Spatial WNT communication](notebooks/03_spatial/07_wnt_spatial_communication.ipynb) — `Figure3j`
- 08 [Pericyte spatial allocation](notebooks/03_spatial/08_pericyte_spatial_distribution.ipynb) — `Figure4i;Figure4j`
- 09 [Gingival cell–cell communication](notebooks/03_spatial/09_gingival_cellchat.ipynb) — `SI5a;SI5c;SI5d`

## 04 Disease composition and expression

- 01 [Clinical associations](notebooks/04_disease/01_clinical_association.ipynb) — `ExtendedData5b;ExtendedData5c;SI8`
- 02 [Disease cell-state abundance](notebooks/04_disease/02_cell_state_abundance.ipynb) — `Figure4c;Figure4d`
- 03 [Gingival immune composition](notebooks/04_disease/03_gingival_immune_composition.ipynb) — `SI5b;SI6a;SI6b`
- 04 [Gingival fibroblast abundance](notebooks/04_disease/04_gingival_fibroblast_abundance.ipynb) — `Figure3m;ExtendedData4i`
- 05 [Fibroblast neighbourhood abundance](notebooks/04_disease/05_fibroblast_neighbourhood_abundance.ipynb) — `ExtendedData4e;ExtendedData4f`
- 06 [Mural states and composition](notebooks/04_disease/06_mural_cell_composition.ipynb) — `Figure4f;Figure4g;SI9a;SI9b;SI9c;SI9d;SI9e`
- 07 [Shared cross-disease RNA models](notebooks/04_disease/07_cross_disease_rna_models.ipynb) — `SI10`
- 08 [CD8 T-cell expression and functional programmes](notebooks/04_disease/08_cd8_expression_programmes.ipynb) — `ExtendedData6a;ExtendedData6b;ExtendedData6c`
- 09 [CD8 T-cell disease similarity](notebooks/04_disease/09_cd8_disease_similarity.ipynb) — `Figure4e`
- 10 [Macrophage and Treg disease responses](notebooks/04_disease/10_macrophage_treg_responses.ipynb) — `SI10a;SI10b;SI10c;SI10d`
- 11 [Mural matrix expression](notebooks/04_disease/11_mural_matrix_expression.ipynb) — `Figure4h`
- 12 [Pericyte expression contrasts](notebooks/04_disease/12_pericyte_expression_contrasts.ipynb) — `SI9f`
- 13 [Sjögren–Sicca differential abundance, expression and Hallmark pathways](notebooks/04_disease/13_sjogren_sicca_comparison.ipynb) — `SI11a;SI11b;SI11c;SI11d`

## 05 Drug-target RNA and coverage

- 01 [Drug-target RNA profiles and healthy–disease comparison](notebooks/05_drug_targets/01_drug_target_rna_profiles.ipynb) — `Figure4k;ExtendedData7c;SI12a;SI12b;SI12c;SI12d;SI12e;SI12f`
- 02 [Disease–cell–drug associations](notebooks/05_drug_targets/02_disease_cell_drug_associations.ipynb) — `Figure4l`
- 03 [Drug mechanisms and RNA-detectable cell coverage](notebooks/05_drug_targets/03_drug_mechanisms_rna_coverage.ipynb) — `ExtendedData7d`
- 04 [OSF nintedanib profiles](notebooks/05_drug_targets/04_osf_nintedanib.ipynb) — `ExtendedData7a;ExtendedData7b`

## 06 Genetic associations and candidate genes

- 01 [Full-atlas scDRS scoring](notebooks/06_genetics/01_full_atlas_scdrs.ipynb)
- 02 [Trait cell-type association](notebooks/06_genetics/02_trait_celltype_association.ipynb) — `Figure5a`
- 03 [Salivary trait localisation](notebooks/06_genetics/03_salivary_trait_profiles.ipynb) — `Figure5b;Figure5c;Figure5d;Figure5e`
- 04 [Oral trait profiles](notebooks/06_genetics/04_oral_trait_profiles.ipynb) — `SI13a;SI13b`
- 05 [Spatial genetic localisation](notebooks/06_genetics/05_spatial_genetic_localisation.ipynb) — `Figure5f;Figure5g;Figure5j;Figure5k;SI13e`
- 06 [DEFB1 prioritisation](notebooks/06_genetics/06_defb1_prioritisation.ipynb) — `Figure5h;Figure5i;Figure5l`
- 07 [Dendritic-cell gene prioritisation](notebooks/06_genetics/07_dendritic_gene_prioritisation.ipynb) — `SI13c;SI13d`

## 07 ORACLE training and applications

- 01 [ORACLE training across cell-number caps](notebooks/07_oracle/01_training_caps.ipynb)
- 02 [ORACLE validation and cap comparison](notebooks/07_oracle/02_training_validation.ipynb) — `Figure6b;Figure6c;Figure6d;Figure6e`
- 03 [Uncertainty calibration](notebooks/07_oracle/03_uncertainty_calibration.ipynb)
- 04 [Query inference](notebooks/07_oracle/04_query_inference.ipynb)
- 05 [CellTypist baseline](notebooks/07_oracle/05_celltypist_baseline.ipynb)
- 06 [Peri-implantitis annotations](notebooks/07_oracle/06_pi_annotation.ipynb) — `Figure6f;Figure6h`
- 07 [Peri-implantitis representation benchmark](notebooks/07_oracle/07_pi_representation_benchmark.ipynb) — `Figure6g;SI14a;SI14b`
- 08 [Peri-implantitis endothelial comparison](notebooks/07_oracle/08_pi_endothelial_comparison.ipynb) — `SI14c`
- 09 [Peri-implantitis rare cells](notebooks/07_oracle/09_pi_rare_cells.ipynb) — `Figure6i;Figure6j`
- 10 [Salivary ionocyte application](notebooks/07_oracle/10_salivary_ionocyte.ipynb) — `SI15a;SI15b;SI15c;SI15d`
- 11 [COKC uncertainty application](notebooks/07_oracle/11_cokc_uncertainty.ipynb) — `SI15e;SI15f;SI15g;SI15h;SI15i`
