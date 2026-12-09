# Third-party material in this folder

What the pages named below said on 2026-10-11. A record of what was read, not legal advice.

The toolkit's own files here (`scripts/`, `assets/tokens.json`, `assets/styles/house.json`) are published under the
MIT licence of this repository (`LICENSE`). The files below are third-party material and keep their own terms.

## Bundled

| Files here | Taken from | Licence as stated there |
|---|---|---|
| `assets/wb/Schaefer2018_100Parcels_7Networks_order.dlabel.nii`; `assets/atlas/schaefer100_7net/network_colors.json` (the Yeo 7-network colours of the same parcellation) | the Schaefer-2018 parcellation in the CBIG repository, <https://github.com/ThomasYeoLab/CBIG> (`stable_projects/brain_parcellation/Schaefer2018_LocalGlobal`) | `LICENSE.md` of that repository is the MIT licence text, copyright 2016 Computational Brain Imaging Group. The page names no separate terms for the parcellation files |
| `assets/wb/tpl-fsLR_den-32k_hemi-{L,R}_inflated.surf.gii` | TemplateFlow `tpl-fsLR`, <https://github.com/templateflow/tpl-fsLR> ("HCP Pipelines' fsLR template"; authors listed: Coalson, Glasser, Harms, Van Essen; upstream <https://github.com/Washington-University/HCPpipelines>, `global/templates`) | **not established.** The template record says "See LICENSE file", and the repository has no such file |

## Not bundled: read when used

| What | Where it comes from | Licence as stated there |
|---|---|---|
| the brain outlines of the glass-brain views | read from the installed nilearn (`nilearn/plotting/glass_brain_files`); nothing is copied into this folder | nilearn's own licence |

The figures draw cortical surfaces with the matplotlib renderer of `brainfig.surface`; Connectome Workbench is not
used.

## What follows when this folder is passed on

* **The fs_LR surfaces:** read the terms in the HCP Pipelines repository before redistributing them.
* **Citing.** Figures drawn with these files use the parcellation of Schaefer et al. (Cerebral Cortex, 2018) and
  the fs_LR surfaces (the reference the template record gives: <https://doi.org/10.1093/cercor/bhr291>).
