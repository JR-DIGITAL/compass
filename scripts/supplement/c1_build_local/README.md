# C1: training-set build timed on local disk

The full training-set builds read the embeddings over a network share. Timings in the paper
are measured on local disk, and the full embedding stores (several TB) do not fit on the local
disk of the workstation. So the build was timed on a sample of three AEF tiles (29NPH, 30NWN,
30NYN) x 7 years (2019-2025) copied to local disk, and the time was scaled to the full build.
The map timings use the same three tiles. 29NPH is dense in labels (COLD-CI, Côte d'Ivoire);
30NWN and 30NYN are sparse (Ghana farms and points, map-derived negatives). Nothing here
makes a training set.

## Scripts

- `plan_shards.py`: the shard files of the TESSERA and OlmoEarth stores that a build of the
    sample tiles can read, plus the store metadata (`--cells-cache` restricts them to the H3
    cells that hold rows of the full cache).
- `select_shards.py`: a subset of those shards within a disk budget, the shards with the most
    labelled rows, the same number per tile. Points in shards that were not copied read as
    unembedded and are dropped, so the sample counts cover only the copied shards; the scaling
    uses those counts.
- `copy_store.py`: copies the planned shards and the metadata to local disk (resume-safe,
    checks free disk space first).
- `scale_build.py`: scales the sample build to the full build (below).

The sample builds are the full build command (`aef_yearwindow_sweep.py --spec-b1 --build-only [--embedding X] --holdout-cells data/holdout_cells.json`) with `--build-tiles 29NPH,30NWN,30NYN`, with the readers pointed at the local copies (`COMPASS_AEF_DIR`,
`COMPASS_OLMO13_STORE`, data_paths key `tessera_dclimate_store`;
`COMPASS_OLMO_ALLOW_INCOMPLETE=1` for the partial OlmoEarth copy). `--build-tiles` is for this
timing only: points and polygons are routed over all tiles as in the full build, and anything
routed to another tile is treated as outside every tile. Before each run the label inputs were
read once into the page cache and the local embedding files were evicted from it, so the build
reads the embeddings from disk. Peak memory is the "Maximum resident set size" of
`/usr/bin/time -v`, as for the full builds.

## Scaling

The sample build runs every label-side step in full (exclusion mask, held-out cells, the
ForTy 2020 and WorldCover sampler scans over the whole study area; for AEF twice, record pass
and replay). Scaling the whole sample time by labelled pixels would multiply that fixed part
too. So `scale_build.py` cuts each build log into stages at its timestamped header lines:

```
full local = sum(fixed stages, sample)
             + sum(read stage, sample x full count / sample count)
             + post stage (buffer, CV groups, cache write) x full rows / sample rows
```

The count of a read stage is the unit its cost follows in the code: AEF point reads by blocks
read, TESSERA and OlmoEarth point reads by points read, polygon reads (CSSVD, Ghana, COLD-CI)
by pixels kept, with the number of polygons, farms and points as a check. Full counts come
from the logs of the full builds, sample counts from the sample logs:

```
python3 scale_build.py --pair aef:<sample log>:<full build log> \
    --pair tessera:... --pair olmo:... --out build_local_scaled.json
```

The output is the sources key `build_local` in `paper_srs/results_v2_sources.yaml`.
