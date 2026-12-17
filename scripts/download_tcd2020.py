"""Download the Copernicus LCFM pan-tropical Tree Cover Density 10 m (2020) tiles over the
AOI from the Copernicus Data Space Ecosystem (CDSE) and build one VRT.

Product: CLMS "Tree Cover Density 2020 (raster 10 m), pantropical, annual, version 1"
(LCFM TCD-10 V100; doi 10.2909/59cc02d6-ddfe-4820-83cb-345205eacec5), EPSG:4326, 3 x 3
degree COG tiles named LCFM_TCD-10_V100_2020_<N03|N06|N09><W012..E000>_cog; values are
tree cover density classes of ten percent (10, 20, ..., 100) like the 30NVN clip in
cc.TCD_PATH. STAC collection clms_tcd_pantropical_10m_yearly_v1_cog.

Steps: STAC search for the tiles intersecting the AOI bbox (cc.TILE_XMIN.. TILE_YMAX), a
CDSE access token (password grant, client cdse-public) from the env vars CDSE_USERNAME /
CDSE_PASSWORD (a free CDSE account; the password is never printed), download
of every product's "$value" (a zip with the COG inside, or the COG itself), skipped when the
tif is already there, size check, extraction, and `gdalbuildvrt` of the tiles into <out>/tcd_2020_aoi.vrt.

    CDSE_USERNAME=... CDSE_PASSWORD=... uv run python scripts/download_tcd2020.py [--out DIR] [--dry-run]

--out defaults to the folder of the data_paths key tcd2020_vrt.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402

STAC = "https://stac.dataspace.copernicus.eu/v1/search"
COLLECTION = "clms_tcd_pantropical_10m_yearly_v1_cog"
TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)
OUT = Path(
    cc.DATA_PATHS.get("tcd2020_vrt", REPO / "data/auxiliary/tcd2020/tcd_2020_aoi.vrt")
).parent


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def credentials() -> tuple[str, str]:
    user, pw = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
    if not (user and pw):
        raise SystemExit("set CDSE_USERNAME and CDSE_PASSWORD (Copernicus Data Space account)")
    return user, pw


def token(user: str, pw: str) -> str:
    r = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "password",
            "username": user,
            "password": pw,
            "client_id": "cdse-public",
        },
        timeout=60,
    )
    if r.status_code != 200:
        raise SystemExit(f"token request failed: HTTP {r.status_code} {r.text[:200]}")
    return r.json()["access_token"]


def stac_items(bbox: tuple[float, float, float, float]) -> list[dict]:
    r = requests.get(
        STAC,
        params={"collections": COLLECTION, "bbox": ",".join(str(v) for v in bbox), "limit": 200},
        timeout=120,
    )
    r.raise_for_status()
    feats = r.json().get("features", [])
    items = []
    for f in feats:
        prod = f["assets"]["Product"]
        items.append(
            {
                "id": f["id"],
                "bbox": f.get("bbox"),
                "href": prod["href"],
                "size": prod.get("file:size"),
                "s3": f["assets"].get("map", {}).get("href"),
            }
        )
    return sorted(items, key=lambda x: x["id"])


def download(url: str, dest: Path, size: int | None, tok: str, chunk: int = 1 << 22) -> None:
    if dest.exists() and size and dest.stat().st_size == size:
        _log(f"  {dest.name}: present ({size:,} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"Authorization": f"Bearer {tok}"}
    with requests.get(url, headers=headers, stream=True, timeout=600, allow_redirects=True) as r:
        if r.status_code != 200:
            raise SystemExit(f"{url}: HTTP {r.status_code} {r.text[:200]}")
        t0 = time.time()
        n = 0
        with tmp.open("wb") as fh:
            for part in r.iter_content(chunk_size=chunk):
                fh.write(part)
                n += len(part)
    if size and n != size:
        raise SystemExit(f"{dest.name}: got {n:,} bytes, expected {size:,}")
    tmp.rename(dest)
    _log(f"  {dest.name}: {n / 1e6:.0f} MB in {time.time() - t0:.0f}s")


def unpack(path: Path, out: Path) -> Path:
    """The product $value is a zip holding the COG (or the COG itself); return the tif."""
    with path.open("rb") as fh:
        magic = fh.read(4)
    if magic[:2] == b"PK":
        with zipfile.ZipFile(path) as zf:
            tifs = [n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff"))]
            if len(tifs) != 1:
                raise SystemExit(f"{path.name}: expected one tif in the zip, found {tifs}")
            target = out / Path(tifs[0]).name
            if not target.exists():
                zf.extract(tifs[0], out)
                extracted = out / tifs[0]
                if extracted != target:
                    extracted.rename(target)
            return target
    if magic in (b"II*\x00", b"MM\x00*"):
        target = path.with_suffix(".tif")
        if not target.exists():
            path.rename(target)
        return target
    raise SystemExit(f"{path.name}: neither zip nor tiff (magic {magic!r})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--bbox", default=None, help="minlon,minlat,maxlon,maxlat (default the AEF tile union)"
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    bbox = (
        tuple(float(v) for v in args.bbox.split(","))
        if args.bbox
        else (cc.TILE_XMIN, cc.TILE_YMIN, cc.TILE_XMAX, cc.TILE_YMAX)
    )
    items = stac_items(bbox)
    total = sum(i["size"] or 0 for i in items)
    _log(f"{len(items)} tiles intersect {bbox}: {total / 1e9:.2f} GB")
    for i in items:
        _log(f"  {i['id']} {i['bbox']} {(i['size'] or 0) / 1e6:.0f} MB")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stac_items.json").write_text(json.dumps(items, indent=1))
    if args.dry_run:
        return
    user, pw = credentials()
    tok = token(user, pw)
    tifs = []
    t_start = time.time()
    for n, i in enumerate(items, 1):
        if time.time() - t_start > 500:  # tokens live ten minutes
            tok = token(user, pw)
            t_start = time.time()
        raw = args.out / f"{i['id']}.download"
        tif = args.out / f"{i['id'].replace('_cog', '_MAP')}.tif"  # name inside the zip
        if not tif.exists():
            download(i["href"], raw, i["size"], tok)
            tif = unpack(raw, args.out)
            if raw.exists():
                raw.unlink()
        tifs.append(tif)
        _log(f"{n}/{len(items)} {tif.name} ready")
    vrt = args.out / "tcd_2020_aoi.vrt"
    subprocess.run(["gdalbuildvrt", "-overwrite", str(vrt), *[str(t) for t in tifs]], check=True)
    info = subprocess.run(["gdalinfo", str(vrt)], capture_output=True, text=True, check=True).stdout
    _log(
        f"wrote {vrt}\n"
        + "\n".join(
            ln
            for ln in info.splitlines()
            if ln.startswith(("Size", "Pixel Size", "Upper Left", "Lower Right"))
        )
    )


if __name__ == "__main__":
    main()
