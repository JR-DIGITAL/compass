# compass: cocoa mapping with geospatial foundation model embeddings

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository holds the code of the paper

> **Low-cost cocoa mapping in Côte d'Ivoire and Ghana with geospatial foundation model
> embeddings**<br>
> Harald Kristen, Juliane Medl, Daniel Kulmer, Koimé-Simon Kouacou, Janik Deutscher<br>
> Submitted to *Science of Remote Sensing*. Preprint: [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)

The paper maps cocoa plantations at 10 m in Côte d'Ivoire and Ghana (the land of both countries
inside 44 Sentinel-2 tiles, about 309,000 km²) for 2019-2021 and 2023-2025. Instead of training
a deep network on satellite images, it trains simple classifiers on pre-computed annual
embeddings of three geospatial foundation models: AlphaEarth Foundations (AEF), TESSERA v1.1 and
OlmoEarth v1.3. It asks four research questions, which the pipeline below refers to:

- **RQ1:** Which embedding product gives the most accurate cocoa map, and how much accuracy does
    a classifier trained on 2019-2021 lose on 2023-2025?
- **RQ2:** Which land covers are mistaken for cocoa, and does the shade level of a farm affect
    whether it is detected?
- **RQ3:** Does a classifier trained in one country work in the other, and how many labels
    from the second country does it need to recover what is
    lost?
- **RQ4:** How many labels does a classifier need, and what does the pipeline cost to train
    and to map, compared with deep-learning approaches?

With this repository alone you can run the test suite (synthetic data, no downloads), read the
code behind every number, table and figure of the paper, and apply an exported model to new
embeddings (section "Applying a model"). Rebuilding the training data, the classifiers and the
maps needs the input data listed in "Data sources".

Some inputs cannot be shared because they hold personal data of farmers: the field survey of the
CAPRESSA cooperative (plots surveyed for cocoa swollen shoot virus disease, called CSSVD plots
in the code and the paper) and the walked plot outlines and drone fields used only in the
exclusion mask (a 1 km buffer around known cocoa in which no forest or land-cover map pixels are
drawn as non-cocoa training samples). Without the CSSVD plots the pipeline still runs and logs a
warning, but its numbers differ from the paper's. The COLD-CI cocoa polygons are available from
WRI under a data sharing agreement.

The OlmoEarth maps of 2019-2021 and 2023-2025 (Cloud-Optimized GeoTIFFs, STAC) will be released
on Source Cooperative at <https://source.coop/jr-digital/compass>, and the OlmoEarth model on
Hugging Face at <https://huggingface.co/JR-DIGITAL/compass>.

## Set-up

Python 3.13 or newer (the paper's runs used 3.14) and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra cpu --extra tune     # or: make install
uv run pytest tests -q               # or: make test
```

torch is needed only for the MLP comparison classifier. The `cpu` extra installs the CPU build.
On a machine with an NVIDIA GPU, use `uv sync --extra cu128 --extra tune` (`make install-cuda`)
instead. The `tune` extra (Optuna) is needed only for `scripts/supplement/xgb_tune.py`.

Data paths are set in `data_paths.yaml` (repo-relative defaults under `data/`). To point a key
at another place, create `data_paths.local.yaml` (gitignored) with only the keys that differ.
Restricted inputs are `null` by default, and a script that needs one stops with a message that
names the key.

## Data sources

| Input                                                                            | Source                                                                                                                                                                                                                                                                                                                                                                                                         | Key in `data_paths.yaml`                    |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| AEF annual embeddings, 2019-2025                                                 | Google and Google DeepMind, `gs://alphaearth_foundations` (CC BY 4.0), [documentation](https://developers.google.com/earth-engine/guides/aef_on_gcs_readme). We read a re-projected GeoZarr mosaic of it and cut one GeoTIFF per MGRS tile and year with the [DeltaBit](https://github.com/calebrob6/deltabit) script `download_aef_geotiff.py`; `data/results/aef_manifest.json` lists the 308 files we used. | `aef_dir`                                   |
| TESSERA v1.1 embeddings                                                          | [geotessera](https://github.com/ucam-eo/geotessera) 0.11.0, dClimate store; local copy with `scripts/mirror_tessera_dclimate.py --study-area`                                                                                                                                                                                                                                                                  | `tessera_dclimate_store`                    |
| OlmoEarth v1.3 embeddings                                                        | Ai2, <https://source.coop/olmoearth/olmoearth-v1-3-embeddings>; local copy with `scripts/mirror_olmo.py`                                                                                                                                                                                                                                                                                                       | `olmo13_store`                              |
| Ghana cocoa farms and surveyed non-cocoa sites                                   | CERSGIS, [doi:10.5281/zenodo.16579443](https://doi.org/10.5281/zenodo.16579443) (CC BY 4.0)                                                                                                                                                                                                                                                                                                                    | `ghana_cocoa_gpkg`                          |
| COLD-CI with the cocoa polygons                                                  | WRI, under a data sharing agreement; the non-cocoa polygons alone are open ([doi:10.5281/zenodo.20743810](https://doi.org/10.5281/zenodo.20743810)), but the pipeline reads both classes from this file                                                                                                                                                                                                        | `coldci_full`                               |
| ForTy 2020 forest types                                                          | Neumann et al., [doi:10.31223/X58R27](https://doi.org/10.31223/X58R27)                                                                                                                                                                                                                                                                                                                                         | `forty2020_path`                            |
| ESA WorldCover 2021 v200                                                         | [doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221); `scripts/download_worldcover.py`                                                                                                                                                                                                                                                                                                         | `worldcover_dir`                            |
| PLUTo cocoa points (exclusion mask)                                              | [doi:10.5281/zenodo.17831353](https://doi.org/10.5281/zenodo.17831353)                                                                                                                                                                                                                                                                                                                                         | `pluto_gpkg`                                |
| Kalischek et al. 2023 cocoa map                                                  | [doi:10.1038/s43016-023-00751-8](https://doi.org/10.1038/s43016-023-00751-8), Earth Engine export; tiles with `scripts/kalischek_to_tiles.py`                                                                                                                                                                                                                                                                  | `kalischek_prob_vrt`, `kalischek_tiles_dir` |
| Hansen Global Forest Change v1.12                                                | `scripts/download_hansen_gfc.py`                                                                                                                                                                                                                                                                                                                                                                               | `hansen_dir`                                |
| JRC GFC2020 (V3 in the paper; the script gets V4, the only version still online) | `scripts/download_gfc2020.py`                                                                                                                                                                                                                                                                                                                                                                                  | `gfc2020_path`                              |
| Copernicus LCFM tree cover density 2020                                          | `scripts/download_tcd2020.py` (needs a CDSE account in `CDSE_USERNAME`, `CDSE_PASSWORD`)                                                                                                                                                                                                                                                                                                                       | `tcd2020_vrt`                               |
| CAPRESSA survey plots (CSSVD)                                                    | not shared (personal data)                                                                                                                                                                                                                                                                                                                                                                                     | `cssvd_gpkg`                                |
| CAPRESSA walked plot outlines, drone fields                                      | not shared (personal data); exclusion mask only                                                                                                                                                                                                                                                                                                                                                                | `capressa_outlines_gpkg`, `drone_rois_gpkg` |

Shipped with the code (`data/`, see `data/README.md`): the test blocks of the paper's runs (405
hexagonal H3 cells of about 26 km² whose labels are kept out of training), the share of each
label source used to weight the training samples, the study area (44 MGRS tiles), the country
boundaries and the list of AEF files.

Three preparation steps have no script here: merging the ForTy 2020 tiles over the study area,
clipping the CERSGIS GeoPackage to the tiles, and exporting the Kalischek map from Earth Engine.
Each is a plain GDAL or Earth Engine export of the source over the 44 tiles in
`data/auxiliary/aoi_cocoa.gpkg`.

## Pipeline

Run every command from the repository root; `--help` lists the options of each script. The
classifier input is three annual embeddings of one period stacked into one vector, and the two
periods 2019-2021 and 2023-2025 are called windows. The paper's base run is called B1 in the
code: `--spec-b1` fixes its settings (seed 0, a 100 m buffer between training and test sites, H3
cells as cross-validation groups, the exclusion mask), and `--holdout-cells data/holdout_cells.json` gives it the paper's held-out blocks. A classifier fitted on the
embeddings is called a head in the code. The letter-number prefixes of many scripts (`c2_`,
`o4_`, `x2_` and so on) are labels of our work plan and carry no further meaning.
`paper_srs/results_v2_sources.yaml` lists which result folder feeds which table of the paper.

1. **Inputs.** Mirror TESSERA and OlmoEarth (`mirror_tessera_dclimate.py --study-area`,
    `mirror_olmo.py`), cut the AEF tiles (DeltaBit), run `aef_manifest.py` (writes
    `data/results/aef_manifest.json`) and the downloads, and cut the Kalischek map into tiles
    (`kalischek_to_tiles.py`). Then draw the study-area pixel sample on which mapped cocoa
    shares are measured: `aoi_sample.py` (AEF) and `aoi_sample_tessera.py` (the same pixels
    for TESSERA and OlmoEarth).
1. **Training data**, one cache per product:
    ```bash
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --build-only --embedding aef \
      --holdout-cells data/holdout_cells.json
    ```
    and the same with `--embedding tessera` and `--embedding olmo`. The paper also tests the
    first 64 of the 128 OlmoEarth dimensions, to compare with the 64 of AEF; this cache is cut
    from the OlmoEarth one (`--embedding olmo64 --derive-olmo64-from <olmo cache>`).
1. **Classifiers** (RQ1). For each product, the XGBoost classifier that makes the maps:
    ```bash
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --embedding aef --fit-only \
      --cache <cache.npz> --models xgb --weighting b1-shares \
      --weighting-reference data/b1_composition.json \
      --holdout-cells data/holdout_cells.json --drop-train-classes galamsey
    ```
    The run writes a run folder with the fitted models. `--drop-train-classes galamsey` leaves
    out the illegal small-scale gold-mining sites (galamsey) of the Ghana survey, as in the
    paper. `--weighting b1-shares` weights each label source within its class by its share in
    `data/b1_composition.json`, renormalised over the samples left after the mining sites are
    dropped. `--models lr,rf,xgb` adds logistic regression and random forest for comparison,
    `--head-seed 1` and `--head-seed 2` repeat the fit with other seeds, and `merge_heads.py`
    merges runs of the same cache.
1. **Evaluation** (RQ1). `rq1_eval.py --run <run folder> --out <results> --check` reproduces the
    run's metrics; `rq1_eval.py --run <run folder> --out <results> --drop-classes galamsey --aoi-sample <sample.npz>` writes the results, with the mining sites also removed from the
    test sites. To compare the products on the test sites that all of them cover, add
    `--units-from <units_*.parquet of all products> --reference-share xgb=0.3164`: each
    product's threshold is then set so that it maps the same 31.64% of the study area as cocoa
    (the common target share, 32% in the paper). Then run `seed_spread.py` (spread over seeds),
    `p_aef_tessera.py` and `p_robust.py` (paired differences between products) and
    `ref_heads.py` (tuned logistic regression, k-nearest neighbours, MLP).
1. **Mapped errors and shade** (RQ2): `kalischek_band_check.py`, `kalischek_share_check.py`,
    `young_farm_trajectory.py`, `e4_kalischek_units.py` and `e4m_kalischek_maps.py` compare our
    maps with the Kalischek map; `t3_young_farm.py` removes test sites flagged as young farms;
    `e2_shade_strata.py` gives the detection rate by shade level;
    `coldci_kalischek_agreement.py` compares the COLD-CI polygons with the Kalischek map.
1. **Transfer between countries** (RQ3): `x2_transfer.py` (models trained in one country, and
    with growing shares of the other country's labels), `x5_distance.py` (distance from each
    test site to the nearest training site).
1. **Labels** (RQ4): `l_ablation.py` (fewer labels, fewer pixels per polygon, no source
    weights).
1. **Maps and operational use**: `c2_maps.py --embedding <product> --job window_2019-2021 --run <run folder> --results <results>` (and `--job window_2023-2025`) writes the maps.
    `o4_seam_fix.py` reduces faint lines along the edges of OlmoEarth's processing windows in
    the 2023-2025 map, `o4_margin_counts.py` counts those windows, and `map_aoi_shares.py`
    gives the mapped cocoa share of each map. `oof_rerun.py` (out-of-fold predictions),
    `operating_threshold.py` and `o1_curves.py` give the threshold for a target false-positive
    rate and the curves behind it. `u1_yearly_update.py` and `u1_operating.py` refit the model
    for 2023-2025 with labels surveyed in 2024-2025.
1. **Computing time**: `c1_map_sample.py` (map timing on sample tiles), `s2_archive_volume.py`
    (size of the Sentinel-2 archive, for the comparison with image-based models),
    `c1_cost_table.py`.
1. **Paper tables, macros and figures**: `rq1_paper_tables.py v2 --root <results root> --maps-root <maps root>` writes `paper_srs/results_v2.tex` and `paper_srs/tables_v2/`.
    `seed_spread_single_fits.py`, `fig_overview_v2.py`, `fig_curves_v2.py`,
    `f_embedding_strip.py`, `e7_map_figure.py` and `pooled_years_fig.py` draw the figures. The
    LaTeX source of the paper is not part of this repository.

`scripts/supplement/` holds the checks made for the revision and the appendices (its README
lists them).

### Hardware

The paper reports the computing times in its cost table. The training data and the maps were
made on a workstation with 24 cores and 125 GiB RAM, without a GPU, and no step from the
embeddings to the maps needed more than 60 GiB of memory. The classifiers were trained on a
server with 32 cores and 750 GB RAM, because the runs that compare all classifiers in both
windows needed up to 289 GiB and the yearly update up to 131 GiB. A training-data cache takes 50
GB (AEF) to 98 GB (OlmoEarth) of disk.

## Applying a model

`scripts/export_model.py` writes a fitted XGBoost pipeline as the booster in XGBoost's JSON
format (`model.json`) plus a `config.json` with the feature standardisation, the feature order
(for OlmoEarth: the 128 dimensions of 2019, then 2020, then 2021), the library versions and the
SHA256 of the source file. It checks that the export gives the same probabilities as the
pipeline. The thresholds of the maps are in the paper. `compass_models.load_model` reads the
export or the original `.joblib`:

```python
import sys

sys.path.insert(0, "scripts")  # run from the repository root
import compass_models as cm
import olmo_store

model = cm.load_model("path/to/export")  # folder with model.json and config.json, or a .joblib
X = olmo_store.dequantize(q).reshape(len(q), -1)  # q: int8 (n, 3, 128), years in order
p_cocoa = model.predict_proba(X)[:, 1]
```

OlmoEarth v1.3 stores quantised int8 values, which `olmo_store.dequantize` turns into
embeddings. A pixel-year with any value of -128 has no embedding, and `dequantize` sets all its
values to zero. `c2_maps.py` writes a pixel as nodata if any of its three years has no
embedding, so remove those pixels before computing probabilities. The input always holds three
years in order: 2019, 2020 and 2021 for the training window, and 2023, 2024 and 2025 when the
model is applied to 2023-2025. `c2_maps.py` itself reads the thresholds from a run folder and
its results, so mapping whole tiles needs a run of the pipeline.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The maps and the model will be released
under CC BY 4.0, with a notice from Ai2 on the use restrictions of the OlmoEarth licence. The
input datasets keep their providers' terms.

If you use this code, please cite the paper (also in `CITATION.cff`):

```bibtex
@article{kristen2026cocoa,
  title   = {Low-cost cocoa mapping in C{\^o}te d'Ivoire and Ghana with geospatial foundation model embeddings},
  author  = {Kristen, Harald and Medl, Juliane and Kulmer, Daniel and Kouacou, Koim{\'e}-Simon and Deutscher, Janik},
  journal = {Science of Remote Sensing},
  note    = {Submitted. Preprint: arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

This work was supported by the Austrian Research Promotion Agency (FFG), grant number 5139817.
