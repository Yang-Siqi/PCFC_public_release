# Vendor provenance

Assembled 2026-11-07. Source sha256 is the original file; copy sha256 is the file in this package (full 64-hex values).

This folder holds the part of the authors' toolkit that `pcfc.plotting` uses (Figs. 1 to 3 and SI Appendix, Figs. S6 and S12). Checked 2026-12-02 and, for the figure set of the submitted paper, 2026-12-09: every code, style, atlas and surface file here is imported or read when `figures/make_all.py` draws these figures, with the render caches present and with them removed, except `nilearn_glass/brain_schematics_top.json`, which `brainfig.glass` reads only if the nilearn import fails. nilearn is a required dependency of this repository (`environment.yml`, `requirements.txt`; Figs. 4 and 5 and SI Appendix, Figs. S2, S7, S9, S10, S13 and S14 fail without it), so in the pinned environment this file is not read; it is kept as a documented fallback for the dorsal view. The nilearn licence file and this note are documentation.

| file | source path | source sha256 | copy sha256 | modification |
|---|---|---|---|---|
| vendor/sci-figures/scripts/scifig/style.py | <sci-figures toolkit>\scripts\scifig\style.py | 21eba0bb12d9f0e777dc0ba8dcc3e2e350e23e05250530c6e5ec4e5b3a7cf49a | 21eba0bb12d9f0e777dc0ba8dcc3e2e350e23e05250530c6e5ec4e5b3a7cf49a | none (verbatim) |
| vendor/sci-figures/scripts/brainfig/atlas.py | <sci-figures toolkit>\scripts\brainfig\atlas.py | 8e44a79c7bc77b72685e29e7cbd232101c56d0a18fa6c7d4787362c9c30a087c | 8e44a79c7bc77b72685e29e7cbd232101c56d0a18fa6c7d4787362c9c30a087c | none (verbatim) |
| vendor/sci-figures/scripts/brainfig/matrix.py | <sci-figures toolkit>\scripts\brainfig\matrix.py | 4d0717b990096e2ed2c9e62f80dac39bf6027aa03af0f9214c61aef1a4f47263 | 4d0717b990096e2ed2c9e62f80dac39bf6027aa03af0f9214c61aef1a4f47263 | none (verbatim) |
| vendor/sci-figures/scripts/brainfig/surface.py | <sci-figures toolkit>\scripts\brainfig\surface.py | c78b2fd9da3e74cf75e46acf143b1fe5e691be2223a43afeadbf077f170fa939 | c78b2fd9da3e74cf75e46acf143b1fe5e691be2223a43afeadbf077f170fa939 | none (verbatim) |
| vendor/sci-figures/scripts/brainfig/regions.py | <sci-figures toolkit>\scripts\brainfig\regions.py | 91e8231170e1245bad0609a4e1d0eeaff43125fe49ce62344da4d7e33c4196cd | 91e8231170e1245bad0609a4e1d0eeaff43125fe49ce62344da4d7e33c4196cd | none (verbatim) |
| vendor/sci-figures/scripts/brainfig/style.py | <sci-figures toolkit>\scripts\brainfig\style.py | 891254c8e6352505dfbe46dc822b067c539ab9de9453746e5a4a0575f1c5a82e | 891254c8e6352505dfbe46dc822b067c539ab9de9453746e5a4a0575f1c5a82e | none (verbatim) |
| vendor/sci-figures/scripts/brainfig/glass.py | <sci-figures toolkit>\scripts\brainfig\glass.py | 30a1e7f7813618c06bd59059bad2f5c6780f89359589a96aebace5ef9b6a741b | 04a2cb3f496ac7f9de0ddf8a3c160d51e5e80a819b311e47fb7b4693630dbd30 | PATCHED (see below) |
| vendor/sci-figures/assets/tokens.json | <sci-figures toolkit>\assets\tokens.json | f9833ac3ccfe8572effc8681f90e6a54574e17637af6dca3507cd57e29ceb1d2 | f9833ac3ccfe8572effc8681f90e6a54574e17637af6dca3507cd57e29ceb1d2 | none (verbatim) |
| vendor/sci-figures/assets/atlas/schaefer100_7net/nodes.csv | <sci-figures toolkit>\assets\atlas\schaefer100_7net\nodes.csv | 1d49411053483a84a8a57a2aa8225762ce6d407d3831152aa8c3480c025e1893 | 1d49411053483a84a8a57a2aa8225762ce6d407d3831152aa8c3480c025e1893 | none (verbatim) |
| vendor/sci-figures/assets/atlas/schaefer100_7net/network_colors.json | <sci-figures toolkit>\assets\atlas\schaefer100_7net\network_colors.json | e36030fb912265f89423a7cc78ed6b53fe680c1419fe327775950ee519de1bb5 | e36030fb912265f89423a7cc78ed6b53fe680c1419fe327775950ee519de1bb5 | none (verbatim) |
| vendor/sci-figures/assets/atlas/schaefer100_7net/network_labels.json | <sci-figures toolkit>\assets\atlas\schaefer100_7net\network_labels.json | 7a69deca9358a04f21e915e3dfe45982d5f816ebe28f50106a6678dd2012d721 | 7a69deca9358a04f21e915e3dfe45982d5f816ebe28f50106a6678dd2012d721 | none (verbatim) |
| vendor/sci-figures/assets/wb/Schaefer2018_100Parcels_7Networks_order.dlabel.nii | <sci-figures toolkit>\assets\wb\Schaefer2018_100Parcels_7Networks_order.dlabel.nii | 8b25c527d3d507bdc2d74c6cca57ceca9edc2eb210cbc980a7238db42ed1cae6 | 8b25c527d3d507bdc2d74c6cca57ceca9edc2eb210cbc980a7238db42ed1cae6 | none (verbatim) |
| vendor/sci-figures/assets/wb/tpl-fsLR_den-32k_hemi-L_inflated.surf.gii | <sci-figures toolkit>\assets\wb\tpl-fsLR_den-32k_hemi-L_inflated.surf.gii | db27da5accb59612634d239a35939db91c5083595a742325add0fc35b3b1b0c8 | db27da5accb59612634d239a35939db91c5083595a742325add0fc35b3b1b0c8 | none (verbatim) |
| vendor/sci-figures/assets/wb/tpl-fsLR_den-32k_hemi-R_inflated.surf.gii | <sci-figures toolkit>\assets\wb\tpl-fsLR_den-32k_hemi-R_inflated.surf.gii | e4ca2fa8770c5c8eff702c1ebda3142c4244722f0ea5ac4590652d8dacfe7a62 | e4ca2fa8770c5c8eff702c1ebda3142c4244722f0ea5ac4590652d8dacfe7a62 | none (verbatim) |
| vendor/surface_resources/tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii | <authors' lab folder>\cz_ASD_NSP\final_code\GroupEffects\results\surface_resources\tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii | 234d93b074babe135046a4a72d2e26ec6abe236735c07715cbaf04a42abbab7d | 234d93b074babe135046a4a72d2e26ec6abe236735c07715cbaf04a42abbab7d | none (verbatim) |
| vendor/surface_resources/tpl-fsLR_den-32k_hemi-R_midthickness.surf.gii | <authors' lab folder>\cz_ASD_NSP\final_code\GroupEffects\results\surface_resources\tpl-fsLR_den-32k_hemi-R_midthickness.surf.gii | b93dc56eb92299cfe125a404544ae149b091df0568d4e57b99e440bb7167415d | b93dc56eb92299cfe125a404544ae149b091df0568d4e57b99e440bb7167415d | none (verbatim) |
| vendor/nilearn_glass/brain_schematics_top.json | <site-packages>\nilearn\plotting\glass_brain_files\brain_schematics_top.json | e7445a9cda79b086cbcb150fef209ca7d3f0e668c1d5ce9cd80922de6e5069e8 | e7445a9cda79b086cbcb150fef209ca7d3f0e668c1d5ce9cd80922de6e5069e8 | none (verbatim) |
| vendor/palette.py | <authors' results folder>\common\palette.py | d3a89c1cc7b0d4dc68552f8cd4b8380a45e7cf778c584fb3e805525130422d2d | d3a89c1cc7b0d4dc68552f8cd4b8380a45e7cf778c584fb3e805525130422d2d | none (verbatim) |
| atlas/roi_order_schaefer100.csv | <authors' results folder>\common\roi_order.csv | 13217e834cda230fb657b11c2aeec003bc85be8115a76d704a8247592ad09d99 | 13217e834cda230fb657b11c2aeec003bc85be8115a76d704a8247592ad09d99 | none (verbatim) |
| vendor/sci-figures/scripts/scifig/__init__.py | sci-figures/scripts/scifig/__init__.py | (original differs) | 013cc31e086fce1ae7781a845d791a91681dfcf0cb1780c4ed18e39a3f036fc6 | TRIMMED (rewritten) |
| vendor/sci-figures/scripts/brainfig/__init__.py | sci-figures/scripts/brainfig/__init__.py | (original differs) | 734833054900d20969503b55d9a24f55e2b204bcc617bddf081310293597f63a | TRIMMED (rewritten) |
| vendor/nilearn_glass/LICENSE | <site-packages>\nilearn-0.12.1.dist-info\licenses\LICENSE | 51c7f2782990909d5c7a7aa31c9b7976fddb455b96519d1d599af1f303504a8c | 51c7f2782990909d5c7a7aa31c9b7976fddb455b96519d1d599af1f303504a8c | none (verbatim) |

## Modifications

1. `vendor/sci-figures/scripts/scifig/__init__.py`: original did `from . import style, core, data, stats, qa` and defined `FAMILIES`/`charts()`; the copy imports only `style` (core/data/stats/qa/chart families are not vendored).
2. `vendor/sci-figures/scripts/brainfig/__init__.py`: original imported style, atlas, glass, family, matrix, chord, surface, regions, qa, palettes; the copy imports style, atlas, glass, matrix, surface, regions. (`brainfig/style.py` is the verbatim shim that aliases `scifig.style`.) `glass.glass_figure/family_figure` lazily import the unvendored `family` module and are not usable.
3. `vendor/sci-figures/scripts/brainfig/glass.py`, function `schematic()` - exact diff:

```diff
-    from nilearn.plotting import glass_brain as gb
     base = "top" if view == "dorsal" else "side"
-    src = (pathlib.Path(gb.__file__).resolve().parent / "glass_brain_files"
-           / f"brain_schematics_{base}.json")
+    try:
+        from nilearn.plotting import glass_brain as gb
+        src = (pathlib.Path(gb.__file__).resolve().parent / "glass_brain_files"
+               / f"brain_schematics_{base}.json")
+    except ImportError:   # PATCH(core_code): vendored fallback (dorsal schematic only)
+        src = (pathlib.Path(__file__).resolve().parents[3] / "nilearn_glass"
+               / f"brain_schematics_{base}.json")
```

(Original order was: import gb, then `base = ...`, then `src = ...`; the patch moves the import and `src` into a try block.) Only `brain_schematics_top.json` (dorsal view) is vendored; the figures drawn with this copy use only the dorsal view. The fallback is not part of the supported setup. Tested 2026-12-02: with nilearn blocked, Figs. 2 and 3 read this file and their PNGs are identical to the check values.

## Not vendored (on purpose)

`assets/demo`, `examples/`, veryinflated surfaces, `scene_template.scene` (GPL-3.0, Workbench renderer only), `occasions.json`, `styles/`, `regions/library.json`, the chart families, `family.py`, `chord.py`. None is read when Figs. 1 to 3 and SI Appendix, Figs. S6 and S12 are drawn (traced 2026-12-02 and 2026-12-09).

## Midthickness meshes and dlabel

`vendor/surface_resources/tpl-fsLR_den-32k_hemi-{L,R}_midthickness.surf.gii` come from `cz_ASD_NSP/final_code/GroupEffects/results/surface_resources/` (cartoon meshes; the toolkit ships inflated only). That folder's `Schaefer2018_100Parcels_7Networks_order.dlabel.nii` is sha256-identical to the toolkit's, so it was not copied twice (the cartoon should read the one in `vendor/sci-figures/assets/wb/`).

## Third-party notes

- Schaefer 2018 atlas (dlabel, nodes/labels): MIT licence (CBIG).
- fs_LR 32k surfaces (inflated, midthickness): public TemplateFlow `tpl-fsLR` template files.
- nilearn glass-brain schematic: BSD-3-Clause, licence file beside the json.
- sci-figures (`scifig`, `brainfig`, `tokens.json`): the authors' plotting toolkit, published here under the MIT licence of this repository (`LICENSE`).
- `palette.py` and `atlas/roi_order_schaefer100.csv`: project files (verbatim; the csv keeps its UTF-8 BOM).

## Arial

The house style loads the system Arial (C:\Windows\Fonts, msttcorefonts, or macOS paths); no font file is bundled. Without Arial, matplotlib falls back to Liberation Sans / Helvetica / DejaVu Sans and text widths shift (tight panels can overflow). `pcfc.plotting.common.check_fonts()` reports this.
