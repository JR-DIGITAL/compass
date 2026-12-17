# Files shipped in `data/`

All other inputs, caches, results and maps are written below `data/` by the scripts (or
placed there by you) and stay out of git.

| File | What it is |
| --- | --- |
| `holdout_cells.json` | The 405 H3 resolution-6 cells held out for testing in all runs of the paper (SHA256 `2d5bf9ba...`, recorded as `holdout_cells_hash` in each run). Pass it with `--holdout-cells`. Its `params.git_hash` is a commit of the private development repository. |
| `b1_composition.json` | Training pixels (`rows` in the file), units and shares per label source of the reference build. `--weighting b1-shares --weighting-reference data/b1_composition.json` weights the training sources by these shares. The counts are aggregates; the `cache` field names the cache file it was read from. |
| `auxiliary/aoi_cocoa.gpkg` | The study area: the 44 MGRS tiles (29PQJ and 29NQJ cover the same ground; the sweep with `--dedupe-tiles` and the area counts use that box once) (layer `aoi_civ_ghana_cocoa__aoi_tiles`, column `tile`). |
| `auxiliary/country_boundary_civ_gha.gpkg` | Natural Earth 10 m admin-0 boundaries of Côte d'Ivoire and Ghana (layers `civ`, `gha`); public domain. |
| `results/aef_manifest.json` | One record per AEF tile and year used in the paper (308 files): size, fingerprint, grid, tags and source. `manifest_hash` is the hash that every result file records. It was computed over the records with the full file paths of our machines; here the `path` fields hold the file names only, so recomputing the hash from this file gives a different value. |
