# compass: cocoa mapping with geospatial foundation model embeddings

Code for the paper "Low-cost cocoa mapping in Côte d'Ivoire and Ghana with geospatial
foundation model embeddings" (Kristen, Medl, Kulmer, Kouacou; submitted to Science of Remote
Sensing). The paper compares three embedding products (AlphaEarth Foundations (AEF), TESSERA
v1.1 and OlmoEarth v1.3) as inputs to simple classifiers that map cocoa plantations in 44
Sentinel-2 tiles over Côte d'Ivoire and Ghana, for 2019-2021 and 2023-2025.

What you can do with this repository alone:

- run the test suite (synthetic data, no downloads);
- read the code behind every number, table and figure of the paper;
- export a fitted model and apply it to new embeddings (section "Applying a model").

What needs data from the providers: rebuilding the training data, the classifiers and the
maps (section "Data sources"). Two inputs cannot be shared: the CAPRESSA field survey (CSSVD
plots) and the partner data used only in the exclusion mask (walked plot outlines, drone
fields), because they hold personal data of farmers. The COLD-CI cocoa polygons are available
from WRI under a data sharing agreement. Without CSSVD the pipeline runs, logs a warning and
gives numbers that differ from the paper's.

The OlmoEarth maps of 2019-2021 and 2023-2025 (Cloud-Optimized GeoTIFFs, STAC) will be
released on Source Cooperative at <https://source.coop/jr-digital/compass>, and the OlmoEarth
model on Hugging Face at <https://huggingface.co/JR-DIGITAL/compass>.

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

Shipped with the code (`data/`, see `data/README.md`): the 405 held-out H3 cells of the paper's
runs, the source composition used for the training weights, the study area (44 MGRS tiles),
the country boundaries and the AEF file manifest.

Three preparation steps have no script here: merging the ForTy 2020 tiles over the study area,
clipping the CERSGIS GeoPackage to the tiles, and exporting the Kalischek map from Earth
Engine. Each is a plain GDAL or Earth Engine export of the source over the 44 tiles in
`data/auxiliary/aoi_cocoa.gpkg`.

## Pipeline

Run every command from the repository root. `--help` lists the options of each script. The
names of result folders follow `paper_srs/results_v2_sources.yaml`, which maps each folder to
the paper's macros and tables.

1. **Inputs.** Mirror TESSERA and OlmoEarth (`mirror_tessera_dclimate.py --study-area`,
    `mirror_olmo.py`), cut the AEF tiles (DeltaBit), run `aef_manifest.py` (writes `data/results/aef_manifest.json`), run the
    downloads, `kalischek_to_tiles.py`, then the study-area pixel samples `aoi_sample.py` (AEF)
    and `aoi_sample_tessera.py` (the same pixels for TESSERA and OlmoEarth).
1. **Training data**, one cache per product:
    ```bash
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --build-only --embedding aef \
      --holdout-cells data/holdout_cells.json
    ```
    and the same with `--embedding tessera` and `--embedding olmo`. The 64-dimensional
    OlmoEarth slice is derived from the OlmoEarth cache (`--embedding olmo64 --derive-olmo64-from <olmo cache>`).
1. **Classifiers** (RQ1). For each product, the map classifier and the comparison classifiers:
    ```bash
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --embedding aef --fit-only \
      --cache <cache.npz> --models xgb --weighting b1-shares \
      --weighting-reference data/b1_composition.json \
      --holdout-cells data/holdout_cells.json --drop-train-classes galamsey
    ```
    `--models lr,rf,xgb` fits the comparison classifiers, and `--head-seed 1` and
    `--head-seed 2` repeat the fit with other seeds. `merge_heads.py` merges runs of the same
    cache.
1. **Evaluation** (RQ1). `rq1_eval.py --run <run> --check`, then `rq1_eval.py --run <run> --drop-classes galamsey --aoi-sample <sample.npz>`; for the comparison on common test sites
    add `--units-from <unit tables of all products> --reference-share xgb=0.3164`. Then
    `seed_spread.py`, `p_aef_tessera.py` (paired differences), `p_robust.py`, `ref_heads.py`
    (tuned logistic regression, k-nearest neighbours, MLP).
1. **Errors against the Kalischek map** (RQ2, AEF): `kalischek_band_check.py`,
    `kalischek_share_check.py`, `young_farm_trajectory.py`, `e4_kalischek_units.py`,
    `t3_young_farm.py`, `e2_shade_strata.py`, `e4m_kalischek_maps.py`,
    `coldci_kalischek_agreement.py`.
1. **Transfer between countries** (RQ3): `x2_transfer.py`, `x5_distance.py`.
1. **Label sources** (RQ4): `l_ablation.py`.
1. **Maps and operational use**: `c2_maps.py --embedding <product> --job window_2019-2021 --run <sweep run> --results <rq1_eval results>` (and
    `window_2023-2025`), `o4_seam_fix.py`, `o4_margin_counts.py`, `map_aoi_shares.py`,
    `oof_rerun.py`, `operating_threshold.py`, `o1_curves.py`, `u1_yearly_update.py`,
    `u1_operating.py`.
1. **Computing time**: `c1_map_sample.py`, `s2_archive_volume.py`, `c1_cost_table.py`.
1. **Paper tables, macros and figures**: `rq1_paper_tables.py v2 --root <results> --maps-root <maps>` writes `paper_srs/results_v2.tex` and `paper_srs/tables_v2/`;
    `seed_spread_single_fits.py`, `fig_overview_v2.py`, `fig_curves_v2.py`,
    `f_embedding_strip.py`, `e7_map_figure.py` and `pooled_years_fig.py` draw the figures. The
    LaTeX source of the paper is not part of this repository.

`scripts/supplement/` holds the checks made for the revision and the appendices (its README
lists them).

### Hardware

The paper reports the computing times (Section 4.9 and its cost table). The training data and
the maps were made on a workstation with 24 cores and 125 GiB RAM, without a GPU, and no step
from the embeddings to the maps needed more than 60 GiB of memory. The runs that
compare all classifiers in both windows need up to 289 GiB and the yearly update up to
131 GiB. A training-data cache takes 50 GB (AEF) to 98 GB (OlmoEarth) of disk.

## Applying a model

`scripts/export_model.py` writes a fitted XGBoost pipeline as the booster in XGBoost's JSON
format (`model.json`) plus a `config.json` with the feature standardisation, the feature order
(for OlmoEarth: the 128 dimensions of 2019, then 2020, then 2021), the library versions and the
SHA256 of the source file. It checks that the export gives the same probabilities as the
pipeline. The thresholds of the maps are in the paper.
`compass_models.load_model` reads either form:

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
values to zero. `c2_maps.py` writes a pixel as nodata if any of its three years has no embedding,
so remove those pixels before computing probabilities. The input always holds three years in order: 2019, 2020 and 2021 for the
training window, and 2023, 2024 and 2025 when the model is applied to 2023-2025. `c2_maps.py`
itself reads the thresholds from a run folder and its results, so mapping whole tiles needs a
run of the pipeline.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The maps and the model will be released
under CC BY 4.0, with a notice from Ai2 on the use restrictions of the OlmoEarth licence. The input datasets keep their
providers' terms. If you use this code, please cite the paper (`CITATION.cff`).

This work was supported by the Austrian Research Promotion Agency (FFG), grant number 5139817.
