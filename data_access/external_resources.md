# External resources

Public resources used by the analyses or the figures. Files derived from them that are shipped here are marked in
`figures/data/MANIFEST.csv`; each resource stays under its own terms, which this repository does not change. Check
the provider's terms before redistributing.

| Resource | Used for | Where it enters |
|---|---|---|
| Schaefer et al. 2018 cortical parcellation (100 and 200 parcels, Yeo 7 networks), CBIG repository | regions, network colours, surface label file | `atlas/`, `figures/_lib/common/roi_order.csv`, `vendor/*/sci-figures/assets` |
| fs_LR 32k surfaces (TemplateFlow `tpl-fsLR`, HCP Pipelines templates) | brain renderings | `vendor/*/sci-figures/assets/wb`, `vendor/core/surface_resources` (see `vendor/sci-figures/THIRD_PARTY.md`) |
| nilearn (required dependency) glass-brain outline | glass-brain views | read from the installed nilearn; `vendor/core/nilearn_glass` holds a licence file and a fallback copy of the dorsal outline |
| PET receptor and transporter maps, Hansen et al. 2022 (*Nat Neurosci* 25:1569), via neuromaps | Fig. 4, SI Figs. S13 and S14 | `figures/data/spatial/maps/reference_maps_all100.csv` (ROI means); Fig. S13C: `figures/data/spatial/maps/neurotransmitter_patterns.csv` |
| Principal gradient of FC, Margulies et al. 2016 (*PNAS* 113:12574), via neuromaps | Fig. 4, SI Figs. S13 and S14 | same file, column `G1` |
| HCP S1200 T1w/T2w myelin map, via neuromaps | reference map | same file, column `myelin_T1wT2w` |
| neuromaps (Markello et al. 2022, *Nat Methods*), fs_LR spheres | map access, Moran spectral randomization | spatial analyses (results in `figures/data/spatial/`) |
| Neurosynth database version 7 (Yarkoni et al. 2011, *Nat Methods*), NiMARE | term meta-analysis maps of 123 terms | `figures/data/spatial/neurosynth/neurosynth_terms_123_schaefer100.csv` (parcel means) |
| BrainSpace (Moran spectral randomization) | spatial nulls | spatial analyses (results in `figures/data/spatial/`) |
| Allen Human Brain Atlas microarray expression of six adult donors, Hawrylycz et al. 2012 (*Nature* 489:391); (c) 2010 Allen Institute for Brain Science, human.brain-map.org; used under the Allen Institute Terms of Use (noncommercial use and derivative works with citation); processed with abagen | SI Fig. S12 (gene expression, analyzed as in Buch et al. 2023, *Nat Neurosci* 26:650) | `figures/data/gene/`: 40-bin ROI summary of the expression of the ranked genes (`expression_heatmap_40bins.csv`), PLS1 ROI score (`roi_v_min_pls1_score.csv`), Z values in rank order without gene names (`ranked_z_v_min.csv`), tissue samples per donor (`ahba_donor_samples.csv`); the expression matrix and the gene names are not included |
| Gene sets as used by Buch et al. 2023: SFARI Gene (Abrahams et al. 2013, *Mol Autism* 4:36), the SPARK gene list (SPARK Consortium 2018, *Neuron* 97:488), FMRP-interacting genes (Steinberg & Webber 2013, *Am J Hum Genet* 93:825), Sanders et al. 2019, Grove et al. 2019, Voineagu et al. 2011, Parikshak et al. 2013, Pfenning et al. 2014, DISEASES, RGD, CTD, Pua et al. 2016 and Nair et al. 2009 (sources as cited by Buch et al. 2023); preranked enrichment with fgsea (Korotkevich et al. 2016) | SI Fig. S12 | statistics per gene set only (`figures/data/gene/enrichment_25_sets.csv`, `risk_sets_by_fifth.csv`, `robustness_grid.csv`, `counts.csv`); no gene lists |
| PANTHER GO-slim 14.1 (Mi et al. 2019, *Nucleic Acids Res* 47:D419) and Gene Ontology term names | SI Fig. S12E | `figures/data/gene/top_go_terms.csv`: 12 term identifiers and names with their statistics |
| BrainSpan Atlas of the Developing Human Brain (https://www.brainspan.org/) | SI Fig. S12F (reanalysis) | `figures/data/gene/robustness_grid.csv` and `counts.csv`: counts and the sign of the enrichment only |

The figure scripts need none of these resources beyond the files shipped here. The scripts of the spatial and gene
expression analyses are not part of this repository; they are available from the corresponding author on request
(cszhou@hkbu.edu.hk).
