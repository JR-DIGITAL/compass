"""R5: one GDAL VRT per AEF tile-year with the corrected geotransform, pixel data untouched.

Corrected transform: Affine(p, 0, x0 - p/2, 0, -p, y0 + p/2), p = 10/111320 deg, (x0, y0) the
declared origin of the GeoTIFF (the centre of its first pixel). The VRT points at the original
GeoTIFF with SimpleSource per band, same size, so every read returns the file's int8 values.
Usage: make_vrts.py <out_dir>"""
import sys
from pathlib import Path
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc  # noqa: E402

P = 10 / 111320
YEARS = range(2019, 2026)


def corrected(t: Affine) -> Affine:
    return Affine(P, 0, t.c - P / 2, 0, -P, t.f + P / 2)


def vrt_xml(path: Path, src) -> str:
    t = corrected(src.transform)
    gt = f"{t.c!r}, {t.a!r}, {t.b!r}, {t.f!r}, {t.d!r}, {t.e!r}"
    bx, by = src.block_shapes[0][1], src.block_shapes[0][0]
    bands = []
    for b in range(1, src.count + 1):
        bands.append(
            f'  <VRTRasterBand dataType="Int8" band="{b}" blockXSize="{bx}" blockYSize="{by}">\n'
            f"    <SimpleSource>\n"
            f'      <SourceFilename relativeToVRT="0">{path}</SourceFilename>\n'
            f"      <SourceBand>{b}</SourceBand>\n"
            f'      <SourceProperties RasterXSize="{src.width}" RasterYSize="{src.height}" '
            f'DataType="Int8" BlockXSize="{bx}" BlockYSize="{by}" />\n'
            f'      <SrcRect xOff="0" yOff="0" xSize="{src.width}" ySize="{src.height}" />\n'
            f'      <DstRect xOff="0" yOff="0" xSize="{src.width}" ySize="{src.height}" />\n'
            f"    </SimpleSource>\n  </VRTRasterBand>"
        )
    return (
        f'<VRTDataset rasterXSize="{src.width}" rasterYSize="{src.height}">\n'
        f"  <SRS>{src.crs.to_wkt()}</SRS>\n  <GeoTransform>{gt}</GeoTransform>\n"
        + "\n".join(bands)
        + "\n</VRTDataset>\n"
    )


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tiles = cc.distinct_aef_tiles(cc.AEF_TILES)
    n = 0
    for t in tiles:
        for yr in YEARS:
            p = cc.aef_tile_year_path(t, yr)
            if p is None:
                print("missing", t, yr)
                continue
            with rasterio.open(p) as src:
                assert src.count == 64 and src.dtypes[0] == "int8"
                (out / f"aef_{t}_{yr}.vrt").write_text(vrt_xml(Path(p), src))
            n += 1
    print(f"{n} VRTs written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
