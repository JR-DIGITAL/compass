"""SRS paper results macros and tables for the three-product set-up (v2, "G" runs).

Run through scripts/rq1_paper_tables.py:

    uv run python scripts/rq1_paper_tables.py v2 --sources paper_srs/results_v2_sources.yaml

Every source path comes from the sources file (YAML, see paper_srs/results_v2_sources.yaml);
nothing is found by default. Paths are relative to its `root` (rq1_eval and analysis outputs)
or `maps_root` (c2_maps job folders); --root and --maps-root override them. The old outputs
(paper_srs/results.tex, results_all.tex, tables/) are never written: the script refuses those
targets, and it refuses any source folder that is not one of the v2 names (SOURCE_NAMES), so
the old capped B1 folders (B1_*, T4_*, P_*, X2_*, L_*, E4_kalischek, ...) cannot be mixed in.
Content guards: the mining-site drop (`drop_classes`, galamsey) in training and evaluation of
every G run, no galamsey class in any scored set, one held-out cell set (hash) for all runs,
the common-unit runs (GS) built from the same fitted models as the own-unit runs (GH), the
shared matched-area share, the pair files naming the GS runs, and the Holm values of the
robustness file recomputed here. The with-mining sensitivity runs (S, SU) must not drop
galamsey (that is what they are labelled as). The operational sections check that their runs
pair with the G outputs: the reference heads' own xgb reproduces GH (own units) or GS (common
units) site AUROC and interval, the k and C grids, kNN not eligible as map head; t_op is the
grid argmin of its loss with the shared pi, the O2 held-out file repeats GH's own-t* recall
and draws, the t_op maps come from the GH models and the counted c2_maps manifests; the O1
products, units, thresholds and t_op match GS and O2; a U1 run must hold every config of the
design (else refused) and its gh / target_only rows reproduce GH / GT4.

Products: aef, tessera, olmo (OlmoEarth 128-d, main) and olmo64 (OlmoEarth 64-d, sensitivity
row where it exists). A product set to null in the sources file is "not available": its
macros are written as \\rqNotAvailable and its table cells as n/a (the AEF maps, olmo64 seeds).

Writes:
    <out>                       results_v2.tex, \\newcommand per macro
    <out stem>_provenance.json  every macro and table with its source files, the sources file,
                                git hash
    <tables>/rq1_main.tex       site AUROC field sets / COLD-CI, forest mapped as cocoa (GS)
    <tables>/rq1_pairs.tex      paired differences, Holm over the primary pairs
    <tables>/rq1_robust.tex     robustness variants of the paired differences
    <tables>/rq1_heads.tex      lr / rf / xgb per product, own units (GH)
    <tables>/rq1_upper.tex      2023-2025 models against the 2019-2021 models on 2023-2025
    <tables>/rq1_sensitivity.tex  with mining sites, weighted (S) and unweighted (SU)
    <tables>/rq3_transfer.tex   CIV only / Ghana only / both, per product (XG)
    <tables>/rq3_ladder.csv     ladder points (figure data), all products, heads, windows
    <tables>/rq4_ablation.tex   polygon share, pixels per polygon, weighting (AG)
    <tables>/rq4_ablation.csv   every ablation entry (figure data)
    <tables>/o2_operating.tex   O2 operating threshold t_op: OOF and held-out rates, mapped share
    <tables>/o2_youden.tex      O2 t_op against Youden's J: threshold, held-out DR and FPR (CIs)
    <tables>/u1_update.tex      U1 yearly update: site AUROC and FPR at 90 % recall per config
    <tables>/u1_curve.csv       U1 curve data: site AUROC and FPR at 90 % recall against f
                                (mean and seed range), per product and set
    <tables>/c1_cost.tex        C1 wall-clock time and peak memory per pipeline stage
    <tables>/r13_worldcover_classes.tex  R13 WorldCover sites called cocoa per class (supplement)
    <tables>/pooled_years.tex   pooled-year models against the stacked model: field-set rates
                                per year, calls changed within 2019-2021 (supplement)
    <tables>/app_kalischek.tex  E4/E4m: the AEF model and the OlmoEarth and TESSERA maps
                                against the Kalischek map, rates, paired differences, verdicts
    <tables>/app_kalischek_classes.tex  E4/E4m: paired differences in pixel AUROC and per class
                                (both built from the macros of this run; Appendix B)
    <figures>/o1_curves_sites.pdf  the O1 figure, drawn here with o1_curves.plot from the O1
                                curve and point CSVs (provenance: the CSVs and the sha256)
    <figures>/pooled_years_zoom.pdf  one zoom window, EOxCloudless 2021, stacked and pooled-year
                                maps per product, drawn with pooled_years_fig.plot (sha256)
    <figures>/rq3_transfer.pdf  the data of rq3_transfer.tex as a dot plot: detection and
                                false-positive rate on the Ghana test sites, site AUROC on
                                COLD-CI, 95 % intervals, per window, label set and product (sha256)
    <figures>/kalischek_diff.pdf  E4 (AEF) and E4m (TESSERA, OlmoEarth): our map minus the
                                Kalischek map in detection and false-positive rate, pp with
                                95 % intervals, per product, operating point and window (sha256)

Macro names (P = Aef, Tess, Olmo, OlmoSixtyFour; Set = Field (field sets) or Coldci;
Win = WinNineteenTwentyOne ... WinTwentyThreeTwentyFive; Lo/Hi = 95 % interval):
    \\rqOneMain<P><SiteAuroc|PixAuroc|DetMa|ComMa><Set><Win>[Lo|Hi], \\rqOneMain<P>ForestMa<Win>
        GS common units, window xgb trained 2019-2021; Det/Com site rates at the shared
        matched-area share; Forest: map-derived forest units called cocoa (unit vote).
    \\rqOneMain<P>Cls<Class>Ma<Win>[Lo|Hi]  Ghana units of each class called cocoa at the
        shared matched-area share (GS, primary level: majority vote for polygons, mean
        probability for points); Class = OilPalm, Rubber, OpenDegradedForest, Cocoa.
    \\rqOneMain<P>SiteAurocFieldLossWinTwentyThreeTwentyFive (2019-2021 minus 2023-2025, no
        retraining), \\rqOneMainSiteAurocFieldLossWinTwentyThreeTwentyFive<Min|Max> (over AEF,
        TESSERA, OlmoEarth)
    \\rqOneMainN<Units|Cells><Set>, \\rqOneMainRefShare, \\rqOneMain<P><TStar|TMa>
    \\rqOneMain<P><Det|Com>MaMeanProbField<Win>[Lo|Hi]  field-set rates at the shared
        matched-area share with every site called by its mean probability (unit_mean level;
        sensitivity to the primary rule), windows 2019-2021 and 2023-2025
    \\rqOneSeed<P><Set><Mean|Sd|Min|Max>, \\rqOneSeedMax<Sd|Range>[AllWindows]  (head seeds,
        site AUROC; field sets, Ghana, COLD-CI; window 2019-2021 or every window)
    \\rqOnePair<A>Minus<B><Set><Win><Delta|DeltaLo|DeltaHi|P>[PHolm], ...<DetMa|ComMa>[Lo|Hi]
    \\rqOneRobust<A>Minus<B><Set><Win><Variant><Delta|Lo|Hi|P|NSites|NCells>,
        \\rqOneRobust<A>Minus<B><Set><Win><SameSign|NVariants|NSig>,
        \\rqOneRobust<Set><DistZeroHalf|DistHalfOne|DistOneTwo|DistTwoInf><NSites|NCells>,
        \\rqOneRobust<Set>NWithoutDistance (one count for every pair and window)
    \\rqOneHeads<P><Lr|Rf|Xgb><PixAuroc|SiteAuroc><Set><Win>[Lo|Hi], \\rqOneHeads<P>MapHead,
        \\rqOneHeads<P>XgbMinusLr<PixAuroc|SiteAuroc><Set><Win>[Lo|Hi] (paired, GH
        head_comparison.json)
    \\rqOneUpper<P><Head><PixAuroc|SiteAuroc><Set>[Lo|Hi], \\rqOneUpper<P><Head>Gap<Pix|Site><Set>,
        \\rqOneUpper<P>XgbGapSite<Set><Lo|Hi> (R5: paired interval of the site-AUROC gap,
        scripts/supplement/r5_retrain_pairs.py)
    \\rqOneSens<S|Su><P><SiteAuroc><Set><Win>[Lo|Hi], \\rqOneSens<S|Su>N<Units|Cells><Set>,
        \\rqOneSens<S|Su>Pair<A>Minus<B><Delta|Lo|Hi|P|PHolm>
    \\rqThree<P><Cfg>Xgb<Win><Ghana|Field|Coldci><Auroc|DetTs|ComTs|DetMa|ComMa>[Lo|Hi],
        \\rqThree<P><Cfg>Xgb<Win>Cls<Class><Ts|Ma>, \\rqThree<P><Cfg>Xgb<WeightMode|TStar|NRows>,
        \\rqThree<P>Ladder<Rung>Xgb<Win><Det|Com><Ts|Ma><Mean|Min|Max|NSeeds>
        Cfg = Civ, Ghana, All, LadderZero; Rung = Zero, Ten, TwentyFive, Fifty, Hundred;
        \\rqThree<Civ|All>XgbWinNineteenTwentyOneGhanaDetMa<Min|Max> (over the three products),
        \\rqThree<P>Ladder<Rung>Xgb<Win>SiteAuroc<Mean|Min|Max|NSeeds> (Ghana set),
        \\rqThree<P>GhanaNonCocoa<NSites|NCells> (surveyed non-cocoa Ghana test sites)
    \\rqThree<P><Cfg>Xgb<Win><Ghana|Field|Coldci>DetAtFprTen[Lo|Hi], ...ThrAtFprTen  site
        detection rate at the lowest O1 grid threshold with site FPR <= 10 % (every site by
        its mean probability), Cfg = Civ, Ghana, All, LadderZero, LadderHundred (ladder_100_s0);
        \\rqThree<P><AllMinusCiv|LadderHundredMinusZero>Xgb<Win><Set>DetAtFprTen[Lo|Hi] (paired,
        same draws), \\rqThree<P>Ladder<Rung>Xgb<Win>DetAtFprTen<Mean|Min|Max|NSeeds> (Ghana
        set, over the cell seeds); rq3_fixed_fpr_section, tables_v2/rq3_fixed_fpr.csv
    \\rqThree<P>LadderHundredXgbNRows, \\rqThree<P>XgbNRows<Ghana|NoCountry> (rows_by_country),
        \\rqThree<P>LadderHundredXgbNRowsGhana<Added|LeftOut|LeftOutShare>,
        \\rqThree<P>AllMinusLadderHundredXgbNRows  rows of the 100 % ladder step
    \\rqFour<P><Share<Pct>|Px<N>|WNone|Base><Win><Set>PixAuroc<Mean|Min|Max|NSeeds>,
        \\rqFour<P>WNone<Win><Set>PixAurocDelta (seed means, pixel AUROC)
    \\rqMap<P><Win><ShareMapMaOwn|ShareMapTsOwn|TMaOwn|TStar|NTiles|ValidShareAoi>  (maps
        clipped to the study area, 43 distinct tiles, each product's own thresholds; n/a
        for AEF), \\rqMap<P><Win><ShareSampleMaOwn|ShareSampleTsOwn> (AOI sample, own
        thresholds, GH), \\rqMap<P><Win>ShareSampleMaShared (AOI sample, shared share, GS)
    \\rqMapOlmoMargin<NWindows|ShareNoneTwentyFour|NNone<YY>>  OlmoEarth inference windows
        that cover the map tiles, without the 48 px margin (o4_margin_counts.json)
    \\rqRef<P><LrC|LrTStar|LrCvAuroc[Unweighted|Range]|KnnK|KnnTStar|KnnCvAuroc[K<k>]|
        KnnAtGridEdge|KnnRefRows|KnnNarrowK|KnnNarrowAtGridEdge|KnnNarrowCvAuroc>  reference
        heads: chosen C and k, t*, weighted CV AUROC (RH/RHS tuned LR; RHK/RHKS kNN k 5-200;
        KnnNarrow = RH's kNN with k 5-50, a note), \\rqRefKnnRole (kNN evaluation only)
    \\rqRef<P><Lr|Knn|KnnNarrow><Own|Common><Site|Pix>Auroc<Set><Win>[Lo|Hi],
        \\rqRef<P><Lr|Knn><Own|Common>Minus<Xgb|Lr><Site|Pix><Set><Win>[Lo|Hi] (paired, same
        draws; Minus Lr on own units only)
    \\rqOpPi, \\rqOpPi<KalischekP|NSample|NValid>, \\rqOp<P><TOp|TStar|T<Op>>, \\rqOp<P>Oof<Recall|Fpr><Op>
        O2 t_op and the OOF rates; Op = Op (t_op), Ts, Youden, RNinety, RNinetyFive (OOF 90 /
        95 % recall thresholds); held out (own units, GH draws, primary level of the set,
        \\rqOpLevel<Set>): \\rqOp<P><Set><Win><Op|Ma><Recall|Fpr>[Lo|Hi], \\rqOp<P><Win>TMa,
        \\rqOp<P><Win><Op>Pix<Forest|Worldcover>[Lo|Hi], \\rqOp<P><Win><Op>Forest<Primary|Regen>,
        \\rqOp<P><Win><ShareMapOp|MapTOp> (t_op maps)
    \\rqCurve<P><Set><Win><FprAt|ThrAt><RNinety|RNinetyFive>[Lo|Hi],
        \\rqCurve<P><Set><Win><Op|Ts|Ma><Recall|Fpr>[Lo|Hi]  O1 site curves (GS common units)
    \\rqUpdate<P><Cfg><Field|Coldci><SiteAuroc|PixAuroc|RecallTs|FprTs|FprAtRNinety|
        FprAtRNinetyFive|Cls<Class>>[Lo|Hi], \\rqUpdate<P><Cfg>MapFpr<HZero|HOne|HFive|HTen>[Lo|Hi],
        \\rqUpdate<P><Cfg>Map<H>Cls<Forest|Worldcover>[Lo|Hi], \\rqUpdate<P><Cfg><TStar|NPolygons|
        NPoints|NCells|NUnits>; Cfg = Reembed, F<f>S<seed> (f = One, Five, TwentyFive, Hundred),
        Gh, TargetOnly; per f over the seeds \\rqUpdate<P>F<f><Set><Metric><Mean|Min|Max>,
        \\rqUpdate<P>F<f>MapFpr<H><Mean|Min|Max>, \\rqUpdate<P>F<f><NPolygons|...><Mean|Min|Max>,
        \\rqUpdate<P>F<f>NSeeds. A product without a U1 run (null) is n/a; a partial run
        (configs, sets or design missing, no elapsed_s) is refused.
    \\rqUpdate<P>ReembedMinusCiv<Field|Coldci><SiteAuroc|DetAtFprTen>[Lo|Hi] (paired: U1 f = 0
        minus the RQ3 Ivorian-only model on 2023-2025), \\rqUpdate<P>Reembed<Set>DetAtFprTen[Lo|Hi],
        \\rqUpdate<P>ReembedNRows[Reembedded]; u1_reembed_vs_civ_section
    \\rqTwoWc<P><Class>Ma<Win>[Lo|Hi|NSites|NCalled]  R13: WorldCover sites called cocoa per
        WorldCover class (site class = most common class of its located pixels), GS models at the
        shared matched-area share, common units, unit vote; Class = Shrubland, Grassland,
        Cropland, BuiltUp, BareSparse, Water, Tie (tie between classes), All;
        \\rqTwoWcKal<P>Shrubland<Called|NotCalled><Win><Median|GeSixtyFive|N> (Kalischek P,
        site mean over located pixels, of the sites where shrubland is the most common class);
        \\rqSetupWc<P><Rows|Located|LocatedShare|AmbiguousRows|AmbiguousShare> (cached rows
        located on the product grid; rows of two WorldCover classes, out of the class vote),
        \\rqSetupWc<P><NSitesMixed|MixedMajorityShareMedian|NSitesTie|NSitesNoLocatedPixel|NPix|
        NPixUnlocated|PixUnlocatedShare|NPixAmbiguous|PixAmbiguousShare>, \\rqSetupWcNSites
        (evaluated WorldCover sites and pixels).
    \\rqFourCommonOlmoShareFive<Win>FieldSiteAurocMean[Lo|Hi] (mean over the three unit
        draws), \\rqFourCommonOlmoShareFive<Win>FieldSiteAurocMeanMinus<Aef|Tess>Base[Lo|Hi],
        \\rqFourCommonOlmoShareFiveS<seed><Win>FieldSiteAurocMinus<Aef|Tess>Base[Lo|Hi],
        \\rqFourCommonOlmoShareFive<Win>FieldSiteAurocMinus<Aef|Tess>Base<NSeedsExclZero|NSeeds>
        R4: OlmoEarth with 5 % of the training units minus the AEF or TESSERA base model, site
        AUROC on the GS common field-set sites, paired cluster bootstrap.
    \\rqTwoAefOnlyKalDeltaCom<Class>Ghana[<Win>]<Ma|Ts>[Lo|Hi]  E4 paired per-class
        differences, AEF minus Kalischek (Class = OilPalm, Rubber, OpenDegradedForest)
    \\rqSetupUtmStrip<Field|Coldci><NSites|NTotal|Share>, \\rqSetupUtmStripHalfWidth  common
        test sites within 0.5 degrees of a UTM zone boundary (-6, 0; width assumed)
    \\rqPooled<P>FieldYear<YY><DetMa|FprMa>[Lo|Hi], \\rqPooled<P>Year<YY>TMa,
        \\rqPooledFieldDetMa<Min|Max>, \\rqPooled<P>Flip<Field|Coldci><Cocoa|NonCocoa>,
        \\rqPooledFlipFieldNonCocoa<Min|Max>, \\rqPooled<P>FlipSize<OneFour|OverHundred>,
        \\rqPooledFlipSize<OneFour|OverHundred><Min|Max>, \\rqPooled<P>RhoSOneTwentyOneTwentyTwo
        pooled-year models (YY = Nineteen, Twenty, TwentyOne), own held-out sites (GH): rates
        at each year's area-matched threshold, share of sites whose call changes within
        2019-2021, by site size, rho of |probability change| vs |S1 count change| 2021-2022;
        see pooled_years_section.
    \\rq<One|Two|Three>AefOnly...  the AEF-only analyses (E4, T3, E2, Kalischek band and share,
        trajectory, X5), the macro names of scripts/rq1_paper_tables.py with "AefOnly" after
        the rq<N> prefix.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import rq1_paper_tables as T
import yaml
from rq1_paper_tables import (
    HEAD_NAME,
    HEAD_TOKEN,
    OPS,
    REPO,
    ResultError,
    f_auc,
    f_int,
    f_pct,
    f_pct_tex,
    load_json,
    req,
    win_key,
    window_tok,
    words,
)

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_SOURCES = REPO / "paper_srs/results_v2_sources.yaml"
DEFAULT_OUT = REPO / "paper_srs/results_v2.tex"
DEFAULT_TABLES = REPO / "paper_srs/tables_v2"
DEFAULT_FIGURES = REPO / "paper_srs/figures_v2"
OLD_OUTPUTS = ("results.tex", "results_all.tex")

NA = r"\rqNotAvailable"
NA_DEF = r"\providecommand{\rqNotAvailable}{\textit{n/a}}"

PRODUCTS = ("aef", "tessera", "olmo", "olmo64")
MAIN3 = ("aef", "tessera", "olmo")
PTOK = {"aef": "Aef", "tessera": "Tess", "olmo": "Olmo", "olmo64": "OlmoSixtyFour"}
PNAME = {
    "aef": "AEF",
    "tessera": "TESSERA",
    "olmo": "OlmoEarth",
    "olmo64": "OlmoEarth (64 components)",  # glossary: first 64 OlmoEarth components
}
SETS = (("field_sets", "Field"), ("coldci", "Coldci"))
TRAIN = [2019, 2021]
TRAIN_YEARS = [2019, 2020, 2021]
WINDOWS = ([2019, 2021], [2020, 2022], [2021, 2023], [2022, 2024], [2023, 2025])
WINS2 = ([2019, 2021], [2023, 2025])
LAST = [2023, 2025]
HEADS3 = ("lr", "rf", "xgb")

# Source folder (or file) names the v2 build accepts per section ({p} = product key).
SOURCE_NAMES = {
    "gs": r"GS_{p}",
    "pair": r"PG_(aef|tessera|olmo|olmo64)_(aef|tessera|olmo|olmo64)",
    "robust": r"PG_robust(_olmo64)?(_x5g)?",
    "seeds": r"G_{p}_seeds\.json",
    "seeds_base0": r"G_{p}",
    "heads": r"GH_{p}",
    "upper": r"GT4_{p}",
    "S": r"S_{p}",
    "SU": r"SU_{p}",
    "S_robust": r"PS_robust(_olmo64)?",
    "SU_robust": r"PSU_robust(_olmo64)?",
    "rq3": r"XG_{p}",
    "rq4": r"AG_{p}",
    "maps": r"{p}_gh",
    "map_aoi": r"MapAoi_G3?",
    "kband": r"Kband_G",
    "yft": r"YFT_G",
    "e4": r"E4_G",
    "t3": r"T3_G",
    "e2": r"E2_G",
    "x5": r"X5_G",
    "rh": r"RH_{p}",
    "rhs": r"RHS_{p}",
    "rhd": r"RHD_{p}",
    "rms": r"RMS_{p}(_cpu|_hs1|_hs2)?",
    "e4m": r"E4M_{p}",
    "r6": r"R6_head_pairs",
    "r6d": r"R6D_head_pairs",
    "rk": r"RHK_{p}",
    "rks": r"RHKS_{p}",
    "o2_pi": r"pi\.json",
    "o2_top": r"t_op_{p}\.json",
    "o2_eval": r"eval_{p}",
    "o2_maps": r"maps(_g3\.json)?",
    "o2u": r"{p}",
    "o1": r"O1",
    "u1": r"U1_{p}",
    "cost": r"C1_G3?",
    "r13": r"R13_worldcover_classes",
    "r4": r"R4_common_sites",
    "capressa": r"CAPRESSA_plots",
    "ghana_replant": r"GHANA_replant",
    "holdout_cells": r"holdout_cells\.json",
    "r5": r"R5_retrain_pairs",
    "run_config": r"run_config\.json",
    "o4": r"o4_report\.json",
    "o4_margin": r"o4_margin_counts\.json",
    "utm_strip_check": r"utm_strip_check\.json",
    "aef_halfpixel": r"paired\.json",
    "outside_tiles": r"outside_tiles\.json",
    "tessera_share": r"tessera_share_effect\.json",
    "build_log": r"c3[xo]_{p}_build\.log",
    "aoi_json": r"aoi_sample_aef_2019-2025\.json",
    "galamsey_change": r"analyse_centre\.txt",
    "weighting_rule": r"ablation_result\.json",
    "pooled_years": r"POOLED_years",
    "pooled_sites": r"sites\.json",
    "pooled_tiles": r"basemap_tiles",
    "pooled_map": r"window_2019-2021|year_20(19|20|21)",
    "seed_spread": r"seed_spread\.json",
    "mem_map_fit": r"MEM_both_(aef|tessera|olmo)",
}
OLD_NAME = re.compile(
    r"^(B1|T4|P|PR|R|X2|X5_distance|L_labels|E4_kalischek|T3_young_farm|E2_shade|E0_multiclass|"
    r"T7_calibration|T1|E7_maps|C1(?!_G3?$|_build_local_)|C3x)(_|$)"
)

ROBUST_VARIANTS = (
    ("cell_balanced", "CellBalanced"),
    ("drop_top_cell", "DropTopCell"),
    ("0-0.5 km", "DistZeroHalf"),
    ("0.5-1 km", "DistHalfOne"),
    ("1-2 km", "DistOneTwo"),
    ("2-inf km", "DistTwoInf"),
)
VARIANT_LABEL = {
    "all": "All test sites",
    "cell_balanced": "Blocks weighted equally",
    "drop_top_cell": "Largest block dropped",
    "0-0.5 km": "0--0.5 km",
    "0.5-1 km": "0.5--1 km",
    "1-2 km": "1--2 km",
    "2-inf km": r"$>$2 km",
}
RQ3_CFGS = (("civ", "Civ"), ("ghana", "Ghana"), ("all", "All"), ("ladder_0", "LadderZero"))
RQ3_CFG_LABEL = {
    "civ": r"C\^ote d'Ivoire only",
    "ghana": "Ghana only",
    "all": "Both countries (base model)",
}
RQ3_SETS = (("ghana", "Ghana"), ("field_sets", "Field"), ("coldci", "Coldci"))
RQ3_CLASSES = ("oil_palm", "rubber", "open_degraded_forest")
GHANA_CLASSES = ("oil_palm", "rubber", "open_degraded_forest", "cocoa")
RUNGS = ((0.0, "Zero"), (0.1, "Ten"), (0.25, "TwentyFive"), (0.5, "Fifty"), (1.0, "Hundred"))
AG_SHARES = ((0.05, "Five"), (0.1, "Ten"), (0.25, "TwentyFive"), (0.5, "Fifty"), (1.0, "Hundred"))
AG_PX = ((25, "TwentyFive"), (100, "Hundred"), (300, "ThreeHundred"), ("all", "All"))


# ---------------------------------------------------------------------------- macros


@dataclass
class Macros(T.Macros):
    """rq1_paper_tables.Macros with a source list per macro and n/a instead of pending."""

    src_of: dict[str, list[str]] = field(default_factory=dict)
    cur_src: list[str] = field(default_factory=list)

    def group(self, comment: str, prefix: str = "rqOne", srcs: list[str] | None = None) -> None:
        super().group(comment, prefix)
        self.cur_src = list(srcs or [])

    def add(self, name: str, value: str) -> None:
        super().add(name, value)
        self.src_of[self.prefix + name] = [] if value == NA else self.cur_src

    def add_full(self, full: str, value: str) -> None:
        """A macro with its full name (copied from another Macros)."""
        prefix, self.prefix = self.prefix, ""
        try:
            self.add(full, value)
        finally:
            self.prefix = prefix

    def add_ci(self, name: str, v: tuple[float, float, float] | None, fmt: Callable) -> None:
        if v is None:
            for suffix in ("", "Lo", "Hi"):
                self.add(name + suffix, NA)
            return
        if fmt is f_signed_pp and (
            abs(round(100.0 * v[0], 1)) < 1 or any(_one_decimal_pp(x) for x in v[1:])
        ):
            # any of the three shown with one decimal: all three ([-1.4, -0.3]; +3.6 [+0.8,
            # +15.3], not +4 [+0.8, +15]; App. C review CD-W6, 2026-12-16)
            fmt = f_signed_pp1
        self.add(name, fmt(v[0]))
        self.add(name + "Lo", fmt(v[1]))
        self.add(name + "Hi", fmt(v[2]))

    def val(self, name: str, v: Any, fmt: Callable) -> None:
        self.add(name, NA if v is None else fmt(v))


def _nozero(s: str, zero: str) -> str:
    """'-0.000' / '+0.000' (or '-0' / '+0.0') -> unsigned zero."""
    return zero if float(s) == 0 else s


def f_signed_auc(x: float) -> str:
    return rf"\ensuremath{{{_nozero(f'{x:+.3f}', '0.000')}}}"


def _one_decimal_pp(x: float) -> bool:
    """f_signed_pp shows x with one decimal (under 1 percentage point, not exactly zero)."""
    p = 100.0 * x
    return abs(round(p, 1)) < 1 and p != 0


def f_signed_pp(x: float) -> str:
    """Rate difference in percentage points (whole, one decimal under 1), no '-0'."""
    p = 100.0 * x
    s = f"{p:+.1f}" if _one_decimal_pp(x) else f"{p:+.0f}"
    return rf"\ensuremath{{{_nozero(s, '0')}}}"


def f_signed_pp1(x: float) -> str:
    """Rate difference in percentage points, one decimal, no '-0.0' (interval bounds of a point
    that f_signed_pp shows with one decimal)."""
    return rf"\ensuremath{{{_nozero(f'{100.0 * x:+.1f}', '0.0')}}}"


def s3(x: float) -> str:
    """Signed 3 decimals for table cells, no '-0.000'."""
    return _nozero(f"{x:+.3f}", "0.000")


def f_p(p: float) -> str:
    return f"{p:.3f}"


def f_sd(x: float) -> str:
    return f"{x:.4f}"


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (ties keep their order; monotone, capped at 1)."""
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def _ci3(blk: dict, src: str, metric: str = "auroc") -> tuple[float, float, float]:
    lo, hi = req(blk, "ci95", metric, src=src)
    return float(req(blk, "point", metric, src=src)), T._num(lo, src), T._num(hi, src)


def check_holm(doc: dict, src: str, family: set[str] | None) -> dict[str, float]:
    """The robustness file's Holm family: exactly `family` (None: any), each p_boot equal to
    the primary cell of its pair (xgb, window 2019-2021, field sets, all), and the stored
    Holm values equal to the ones recomputed here. Returns the recomputed values."""
    hp = req(doc, "holm_primary", src=src)
    if family is not None and set(hp) != family:
        raise ResultError(
            f"{src}: Holm family {sorted(hp)} is not the primary pairs {sorted(family)}"
        )
    pairs = req(doc, "pairs", src=src)
    for k, v in hp.items():
        cell = req(pairs, k, "xgb", "window_2019-2021", "field_sets", "all", "p_boot", src=src)
        if abs(float(cell) - float(req(v, "p_boot", src=src))) > 1e-12:
            raise ResultError(f"{src}: Holm p_boot of {k} differs from its primary cell")
    mine = holm({k: float(v["p_boot"]) for k, v in hp.items()})
    for k, v in hp.items():
        if abs(mine[k] - float(v["p_holm"])) > 1e-12:
            raise ResultError(f"{src}: Holm for {k} is {v['p_holm']}, recomputed {mine[k]}")
    return mine


def tf(res: T.Res, set_key: str, level: str) -> tuple[float, float, float]:
    """Threshold-free AUROC of a set at pixel or unit_mean (site) level."""
    return _ci3(req(res.set(set_key), "threshold_free", level, src=res.src), res.src)


def sm_tf(sm: dict, src: str, level: str) -> tuple[float, float, float] | None:
    blk = req(sm, "threshold_free", level, src=src)
    if req(blk, "ci95", "auroc", src=src)[0] is None:
        return None
    return _ci3(blk, src)


def pair_tok(a: str, b: str) -> str:
    return f"{PTOK[a]}Minus{PTOK[b]}"


def pair_label(a: str, b: str) -> str:
    return f"{PNAME[a]} $-$ {PNAME[b]}"


def pair_head(a: str, b: str) -> str:
    """Column header of a pair, broken after the minus sign."""
    return rf"\begin{{tabular}}[b]{{@{{}}c@{{}}}}{PNAME[a]} $-$\\{PNAME[b]}\end{{tabular}}"


def stack(top: str, below: str, align: str = "r") -> str:
    """A value with its interval (in \\tiny) on a second line, in one table cell."""
    return (
        rf"\begin{{tabular}}[t]{{@{{}}{align}@{{}}}}{top}\\[-2pt]"
        rf"{{\tiny {below}}}\end{{tabular}}"
    )


def best_keys(
    vals: dict[Any, float | None], fmt: Callable[[float], str], higher: bool = True
) -> set:
    """Keys of the best value as printed (fmt), for bold table cells: the highest (or lowest)
    of at least two values; every tied key is returned."""
    shown = {k: float(fmt(v)) for k, v in vals.items() if v is not None}
    if len(shown) < 2:
        return set()
    b = max(shown.values()) if higher else min(shown.values())
    return {k for k, x in shown.items() if x == b}


def bf(s: str, bold: bool) -> str:
    return rf"\textbf{{{s}}}" if bold else s


# A table is set at its natural width; only where that is wider than the text is it scaled
# down to the text width. The build log gets the natural width (\typeout) to check the scale.
FIT_OPEN = r"\sbox0{%"
FIT_CLOSE = (
    r"\typeout{table natural width \the\wd0}"
    r"\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\usebox0}\else\usebox0\fi"
)


def wlabel(w: list[int]) -> str:
    return f"{w[0]}--{w[-1]}"


# ---------------------------------------------------------------------------- sources


class Sources:
    """The sources file: explicit paths per section and product, with the v2 name guard."""

    def __init__(self, path: Path, root: Path | None, maps_root: Path | None) -> None:
        self.path = path
        self.cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.src = T.rel(path)
        if req(self.cfg, "version", src=self.src) != 2:
            raise ResultError(f"{self.src}: version must be 2")
        self.root = Path(root or req(self.cfg, "root", src=self.src))
        self.maps_root = Path(maps_root or req(self.cfg, "maps_root", src=self.src))
        self.drop = list(req(self.cfg, "drop_classes", src=self.src))
        self.ref_share = float(req(self.cfg, "reference_share", src=self.src))
        self.used: dict[str, list[str]] = {}

    def section(self, *key: str) -> Any:
        if key[-1] not in self._parent(key[:-1]):
            raise ResultError(f"{self.src}: missing section {'/'.join(key)} (null if absent)")
        return self._parent(key[:-1])[key[-1]]

    def _parent(self, key: tuple[str, ...]) -> dict:
        cur = self.cfg
        for k in key:
            cur = req(cur, k, src=self.src)
        return cur

    def path_for(
        self,
        kind: str,
        rel_path: str | None,
        product: str | None = None,
        maps: bool = False,
        file: bool = False,
    ) -> Path | None:
        """Resolve one source; None for a product marked as not available. Refuses the old
        set-up's folders and any name outside SOURCE_NAMES[kind]."""
        if rel_path is None:
            return None
        p = (self.maps_root if maps else self.root) / rel_path
        for part in Path(rel_path).parts:
            if OLD_NAME.match(part):
                raise ResultError(
                    f"{self.src}: {kind} source {rel_path} is an old (B1 set-up) output; the v2 "
                    "build reads only the G runs"
                )
        pat = SOURCE_NAMES[kind].format(p=re.escape(product or ""))
        if not re.fullmatch(pat, p.name):
            raise ResultError(f"{self.src}: {kind} source {rel_path} does not match {pat}")
        if not (p.is_file() if file else p.is_dir()):
            raise ResultError(f"{self.src}: {kind} source {p} not found")
        self.used.setdefault(kind, []).append(str(p))
        return p

    def per_product(
        self,
        kind: str,
        products: tuple[str, ...],
        *key: str,
        maps: bool = False,
        file: bool = False,
    ) -> dict[str, Path | None]:
        sec = self.section(*key)
        out = {}
        for p in products:
            if p not in sec:
                raise ResultError(
                    f"{self.src}: {'/'.join(key)} has no entry for {p} (null if absent)"
                )
            out[p] = self.path_for(kind, sec[p], p, maps=maps, file=file)
        return out


def tail(p: str | Path, n: int = 2) -> tuple[str, ...]:
    return Path(p).parts[-n:]


def norm_run(p: str) -> str:
    """Fitted-run path without the host prefix: .../data/<emb>/yrwindow_... -> <emb>/yrwindow_..."""
    parts = Path(p).parts
    return "/".join(parts[-2:])


def check_drop(doc: dict, src: str, drop: list[str], with_mining: bool = False) -> None:
    """Mining-site drop in training and evaluation (or, for the with-mining runs, its absence)."""
    cd = (doc.get("class_drop") or {}).get("classes")
    td = (doc.get("train_class_drop") or {}).get("classes")
    if with_mining:
        if cd or td:
            raise ResultError(f"{src}: a with-mining sensitivity run drops {cd or td}")
        return
    if sorted(cd or []) != sorted(drop) or sorted(td or []) != sorted(drop):
        raise ResultError(
            f"{src}: class drop eval {cd} / train {td}, expected {drop} in both (mining sites out)"
        )
    if doc.get("train_eval_drop_mismatch"):
        raise ResultError(f"{src}: train_eval_drop_mismatch is set")


def check_no_class(sets: dict, src: str, drop: list[str]) -> None:
    for s, blk in sets.items():
        comp = blk.get("composition") or blk.get("summary", {}).get("composition") or {}
        hit = set(comp.get("by_class", {})) & set(drop)
        if hit:
            raise ResultError(f"{src}: set {s} still holds {sorted(hit)} units")


class RunV2(T.Run):
    """An rq1_eval output of the v2 set-up with its guards."""

    def __init__(self, root: Path, name: str, drop: list[str], with_mining: bool = False) -> None:
        super().__init__(root, name)
        check_drop(self.summary, self.src, drop, with_mining)
        if not with_mining:
            check_no_class(self.get("sets"), self.src, drop)
        self.holdout = self.get("holdout_cells_hash")

    def window(self, head: str, w: list[int], train: list[int] | None = None) -> T.Res:
        tr = train or TRAIN_YEARS
        return self.result("concat", head, tr, win_key(w))


def same_holdout(runs: dict[str, RunV2 | None]) -> None:
    seen = {k: r.holdout for k, r in runs.items() if r is not None}
    if len(set(seen.values())) > 1:
        raise ResultError(f"held-out cell sets differ across runs: {seen}")


# ---------------------------------------------------------------------------- RQ1 main (GS)


def main_section(m: Macros, src: Sources, out: dict) -> dict[str, RunV2 | None]:
    gs_dirs = src.per_product("gs", PRODUCTS, "main", "gs")
    gs = {p: (RunV2(d, f"GS_{p}", src.drop) if d else None) for p, d in gs_dirs.items()}
    same_holdout(gs)
    n_seen: dict[str, set] = {s: set() for s, _ in SETS}
    for run in gs.values():
        if run is None:
            continue
        rs = run.get("data_paths", "reference_share")
        if rs != f"xgb={src.ref_share}":
            raise ResultError(f"{run.src}: reference_share {rs}, expected xgb={src.ref_share}")
        uf = str(run.get("data_paths", "units_from"))
        for q in PRODUCTS:
            if gs_dirs[q] is not None and f"G_{q}" not in re.split(r"[ &/]+", uf):
                raise ResultError(f"{run.src}: units_from {uf!r} lacks G_{q} (not common units)")
        for s, _ in SETS:
            res = run.window("xgb", TRAIN)
            c = req(res.set(s), "composition", src=res.src)
            n_seen[s].add((c["n_units"], req(res.set(s), "bootstrap", "n_cells", src=res.src)))
    for s, seen in n_seen.items():
        if len(seen) > 1:
            raise ResultError(f"GS runs differ in their {s} units {seen} (not common units)")

    m.group(
        "RQ1 main: common units (GS), window xgb trained 2019-2021",
        srcs=[str(d) for d in gs_dirs.values() if d],
    )
    m.add("MainRefShare", f_pct_tex(src.ref_share))
    for s, st in SETS:
        n, nc = next(iter(n_seen[s])) if n_seen[s] else (None, None)
        m.val(f"MainNUnits{st}", n, f_int)
        m.val(f"MainNCells{st}", nc, f_int)
    rows: dict[tuple[str, str], dict] = {}
    for p in PRODUCTS:
        run = gs[p]
        pt = PTOK[p]
        m.group(f"RQ1 main {PNAME[p]} (GS_{p})", srcs=[str(gs_dirs[p])] if run else [])
        res0 = run.window("xgb", TRAIN) if run else None
        m.val(f"Main{pt}TStar", res0 and res0.threshold("own_t_star"), lambda x: f"{x:.3f}")
        m.val(f"Main{pt}TMa", res0 and res0.threshold("matched_area"), lambda x: f"{x:.2f}")
        for w in WINDOWS:
            wt = window_tok(*w)
            res = run.window("xgb", w) if run else None
            row: dict[str, Any] = {}
            for s, st in SETS:
                site = tf(res, s, "unit_mean") if res else None
                m.add_ci(f"Main{pt}SiteAuroc{st}{wt}", site, f_auc)
                m.add_ci(f"Main{pt}PixAuroc{st}{wt}", tf(res, s, "pixel") if res else None, f_auc)
                m.add_ci(
                    f"Main{pt}DetMa{st}{wt}",
                    res.rate(s, "matched_area", "recall") if res else None,
                    f_pct_tex,
                )
                m.add_ci(
                    f"Main{pt}ComMa{st}{wt}",
                    res.rate(s, "matched_area", "fpr") if res else None,
                    f_pct_tex,
                )
                row[s] = site
            forest = None
            if res:
                if res.level("map_derived") != "unit_vote":
                    raise ResultError(f"{res.src}: map_derived primary level is not unit_vote")
                forest = res.classes("map_derived", "matched_area")["forest"]
            m.add_ci(f"Main{pt}ForestMa{wt}", forest, f_pct_tex)
            row["forest"] = forest
            # sensitivity: every field-set site called by its mean probability (unit_mean
            # level) instead of the primary rule, at the shared matched-area share
            for metric, mt in (("recall", "Det"), ("fpr", "Com")) if w in WINS2 else ():
                v = None
                if res:
                    blk = req(
                        res.set("field_sets"), "operating_points", "matched_area", "unit_mean",
                        src=res.src,
                    )  # fmt: skip
                    lo, hi = req(blk, "ci95", metric, src=res.src)
                    v = (float(req(blk, "point", metric, src=res.src)), T._num(lo, res.src),
                         T._num(hi, res.src))  # fmt: skip
                m.add_ci(f"Main{pt}{mt}MaMeanProbField{wt}", v, f_pct_tex)
            # Ghana per-class called cocoa at the shared share (Q34), the set's primary level
            # (unit_primary: majority vote for polygons, mean probability for points)
            gcls = None
            if res:
                if res.level("ghana") != "unit_primary":
                    raise ResultError(f"{res.src}: ghana primary level is not unit_primary")
                gcls = res.classes("ghana", "matched_area")
                if set(gcls) != set(GHANA_CLASSES):
                    raise ResultError(
                        f"{res.src}: ghana classes {sorted(gcls)}, expected {GHANA_CLASSES}"
                    )
            for cls in GHANA_CLASSES:
                m.add_ci(f"Main{pt}Cls{T.class_tok(cls)}Ma{wt}", gcls and gcls[cls], f_pct_tex)
            row["ghana_cls"] = gcls
            row["ghana_set"] = (res.set("ghana"), res.src) if res else None  # for the S table
            rows[p, win_key(w)] = row
    out["main_rows"] = rows
    out["main_n"] = {s: next(iter(v)) if v else None for s, v in n_seen.items()}
    out["ref_share"] = src.ref_share
    # transfer loss without retraining: field-set site AUROC 2019-2021 minus 2023-2025
    m.group(
        "RQ1 main: field-set site AUROC 2019-2021 minus 2023-2025 (no retraining), GS",
        srcs=[str(d) for d in gs_dirs.values() if d],
    )
    lt = f"SiteAurocFieldLoss{window_tok(*LAST)}"
    losses = {}
    all_src = m.cur_src
    for p in PRODUCTS:
        a, b = rows[p, win_key(TRAIN)]["field_sets"], rows[p, win_key(LAST)]["field_sets"]
        losses[p] = a[0] - b[0] if a and b else None  # unrounded values, rounded once
        m.cur_src = [str(gs_dirs[p])] if gs_dirs[p] else []  # its own GS run only
        m.val(f"Main{PTOK[p]}{lt}", losses[p], lambda x: f"{x:.3f}")
    m.cur_src = all_src
    xs = [losses[p] for p in MAIN3]
    for stat, f in (("Min", min), ("Max", max)):
        m.val(f"Main{lt}{stat}", None if None in xs else f(xs), lambda x: f"{x:.2f}")
    # ranges over the three products for the prose ("17 to 28%"), from the unrounded point
    # values, so the text does not fix which product is lowest or highest
    m.group(
        "RQ1 main: min and max over AEF, TESSERA and OlmoEarth of the forest and Ghana "
        "per-class rates (GS, shared matched-area share)",
        srcs=[str(gs_dirs[p]) for p in MAIN3 if gs_dirs[p]],
    )
    for w in WINS2:
        wt = window_tok(*w)
        fams = [("ForestMa", lambda r: r["forest"])] + [
            (f"Cls{T.class_tok(c)}Ma", lambda r, c=c: r["ghana_cls"] and r["ghana_cls"][c])
            for c in GHANA_CLASSES
        ]
        for fam, get in fams:
            vs = [get(rows[p, win_key(w)]) for p in MAIN3]
            xs = None if None in vs else [v[0] for v in vs]
            for stat, f in (("Min", min), ("Max", max)):
                m.val(f"Main{fam}{wt}{stat}", xs and f(xs), f_pct_tex)
    return gs


SETUP_SETS = ("field_sets", "ghana", "cssvd", "coldci", "map_derived")


def setup_section(m: Macros, gs: dict[str, RunV2 | None]) -> None:
    """Set-up numbers for the Data and Methods sections, from the GS runs (\\rqSetup*).

    Label totals, held-out split, build rules and the mining-site drop come from each run's
    build_info / class_drop (identical across products, checked, except the per-product drop
    counts); the evaluation composition (units, cells) is that of the common units, also
    identical across products (checked); pixels per unit are per product. Study area and
    tile area: rq1_paper_tables.study_area_macros, renamed to \\rqSetup<StudyArea|TileArea>*."""
    runs = {p: r for p, r in gs.items() if r is not None}
    if not runs:
        raise ResultError("setup: no GS run")
    srcs = [str(r.root) for r in runs.values()]
    ref_p, ref = next(iter(runs.items()))

    def same(what: str, f: Callable[[RunV2], Any]) -> Any:
        vals = {p: f(r) for p, r in runs.items()}
        if len({json.dumps(v, sort_keys=True) for v in vals.values()}) != 1:
            raise ResultError(f"setup: {what} differs across GS runs: {vals}")
        return vals[ref_p]

    m.group("Set-up: labels, held-out split, build rules (GS build_info)", "rqSetup", srcs)
    bi = same(
        "build_info rules",
        lambda r: {
            k: r.get("build_info", k)
            for k in ("holdout_params", "rule_counts", "n_forest_neg", "n_worldcover_neg")
        },
    )
    cfg = same(
        "build_config",
        lambda r: {
            k: r.get("build_info", "build_config")[k]
            for k in (
                "coldci_max_polygons",
                "coldci_max_px_per_polygon",
                "coldci_min_background_ha",
                "cross_source_buffer_m",
                "holdout_frac",
                "worldcover_classes",
            )
        },
    )
    if cfg["coldci_max_polygons"] is not None:
        raise ResultError(f"setup: coldci_max_polygons is {cfg['coldci_max_polygons']}, not all")
    hp = bi["holdout_params"]
    per = req(hp, "diagnostics", "per_dataset", src=ref.src)
    if set(per) != set(T.LABEL_TOK):
        raise ResultError(f"setup: per_dataset keys {sorted(per)} != {sorted(T.LABEL_TOK)}")
    for ds, tok in T.LABEL_TOK.items():
        m.add(f"Labels{tok}N", f_int(req(per, ds, "n_points", src=ref.src)))
        m.add(f"Labels{tok}NHoldout", f_int(req(per, ds, "n_holdout", src=ref.src)))
    m.add("HoldoutCells", f_int(req(hp, "diagnostics", "n_holdout_tiles", src=ref.src)))
    m.add("HoldoutResolution", str(req(hp, "h3_resolution", src=ref.src)))
    m.add("HoldoutFrac", f_pct_tex(cfg["holdout_frac"]))
    # the AOI sample is one point set; a product without an embedding at a point drops it
    # (TESSERA under persistent cloud), so the full size is the largest count
    aoi = {p: T.aoi_sample_size(r) for p, r in runs.items()}
    m.add("AoiSample", f_int(max(aoi.values())))
    for p, n in aoi.items():
        m.add(f"AoiSampleValid{PTOK[p]}", f_int(n))
    m.add("BootDraws", f_int(same("bootstrap draws", lambda r: r.get("seeds", "n_draws"))))
    m.add("ColdciMaxPxPerPolygon", f_int(cfg["coldci_max_px_per_polygon"]))
    m.add("RuleSmallMinHa", f"{cfg['coldci_min_background_ha']:g}")
    rc = bi["rule_counts"]
    m.add("RuleSmallDroppedTrain", f_int(req(rc, "coldci_bg_train_small_dropped", src=ref.src)))
    m.add("RuleSmallDroppedHoldout", f_int(req(rc, "coldci_bg_holdout_small_dropped", src=ref.src)))
    m.add("RuleBufferM", f"{cfg['cross_source_buffer_m']:.0f}")
    m.add("NForestNeg", f_int(bi["n_forest_neg"]))
    m.add("NWorldcoverNeg", f_int(bi["n_worldcover_neg"]))

    m.group(
        "Set-up: mining-site drop per product (GS train_class_drop, class_drop)", "rqSetup", srcs
    )
    for p, r in runs.items():
        pt = PTOK[p]
        td = req(r.get("train_class_drop"), "per_class", "galamsey", src=r.src)
        m.add(f"MiningTrainRows{pt}", f_int(req(td, "rows", src=r.src)))
        m.add(f"MiningTrainUnits{pt}", f_int(req(td, "units", src=r.src)))
        ev = req(r.get("class_drop"), "components", "ghana_bg_holdout", src=r.src)
        m.add(f"MiningEvalGhanaBgBefore{pt}", f_int(req(ev, "units_before", src=r.src)))
        m.add(f"MiningEvalGhanaBgAfter{pt}", f_int(req(ev, "units_after", src=r.src)))
        m.add(f"NTrainRows{pt}", f_int(req(r.get("train_class_drop"), "rows_after", src=r.src)))

    # reference shares of the b1-shares weighting after the mining drop, renormalised within
    # each class over the sources present (as cc.b1_share_weights does). The drop differs a
    # little per product, so the main product's shares are written and the others checked
    # to lie within 0.2 percentage points.
    def renorm(r: RunV2) -> dict[str, dict[str, float]]:
        return {
            lab: {k: 100 * v / sum(d.values()) for k, v in d.items()}
            for lab, d in r.get("train_class_drop", "reference_shares_adjusted").items()
        }

    main_p = "olmo" if "olmo" in runs else ref_p
    shares = renorm(runs[main_p])
    for p, r in runs.items():
        other = renorm(r)
        for lab, d in shares.items():
            for source, v in d.items():
                if abs(other[lab][source] - v) > 0.2:
                    raise ResultError(
                        f"setup: {p} reference share {lab}/{source} {other[lab][source]:.2f} "
                        f"differs from {main_p} {v:.2f} by more than 0.2 pp"
                    )
    for lab, d in sorted(shares.items()):
        for source, v in sorted(d.items()):
            m.add(f"RefShare{T.class_tok(lab)}{T.class_tok(source)}", f"{v:.1f}\\%")

    m.group(
        "Set-up: evaluation composition, common units (GS rq1_eval_summary composition)",
        "rqSetup",
        srcs,
    )
    for s in SETUP_SETS:
        st = T.class_tok(s)
        c = same(
            f"{s} units",
            lambda r, s=s: {
                "n": r.composition(s)["n_units"],
                "cells": r.composition(s)["n_cells"],
                "label": {k: v["n_units"] for k, v in r.composition(s)["by_label"].items()},
                "class": {k: v["n_units"] for k, v in r.composition(s)["by_class"].items()},
            },
        )
        m.add(f"NUnits{st}", f_int(c["n"]))
        m.add(f"NCells{st}", f_int(c["cells"]))
        for lab, n in sorted(c["label"].items()):
            m.add(f"NUnits{T.class_tok(lab)}{st}", f_int(n))
        for cls, n in sorted(c["class"].items()):
            if cls not in c["label"]:
                m.add(f"NUnitsClass{T.class_tok(cls)}{st}", f_int(n))
        for p, r in runs.items():
            for source, v in sorted(r.composition(s)["n_pixels_per_unit"].items()):
                m.add(
                    f"NPixPerUnitMedian{T.class_tok(source)}{st}{PTOK[p]}",
                    f"{req(v, 'median', src=r.src):g}",
                )

    n_bg = req(per, "coldci_background", "n_points", src=ref.src)
    n_small = req(rc, "coldci_bg_train_small_dropped", src=ref.src) + req(
        rc, "coldci_bg_holdout_small_dropped", src=ref.src
    )
    m.add("RuleSmallDroppedShare", f_pct_tex(n_small / n_bg))

    # COLD-CI polygons against the Kalischek map (scripts/coldci_kalischek_agreement.py)
    kp = T.REPO / "data/coldci/kalischek_agreement.json"
    k = T.load_json(kp)
    ks = T.rel(kp)
    m.group(f"Set-up: COLD-CI against the Kalischek map ({ks})", "rqSetup", [str(kp)])
    bc = req(k, "by_class", src=ks)
    for lab, tok in (("cocoa", "Cocoa"), ("background", "Background")):
        c = req(bc, lab, src=ks)
        m.add(f"KalAgree{tok}N", f_int(req(c, "n", src=ks)))
        for key, name in (
            ("frac_ge_065", "GeSixtyFive"),
            ("area_frac_ge_065", "AreaGeSixtyFive"),
            ("frac_le_002", "LeTwo"),
        ):
            m.add(f"KalAgree{tok}{name}", T._f_pct1_tex(req(c, key, src=ks)))
    m.add("KalAgreeNOffMap", f_int(req(k, "n_off_map", src=ks)))
    bins = req(k, "by_class_area_bin", src=ks)
    hi_n = hi_a = sm_n = sm_a = 0.0
    for key, b in bins.items():
        lab, rng = key.split("/", 1)
        if lab != "background":
            continue
        n_hi = req(b, "n", src=ks) * req(b, "frac_ge_065", src=ks)
        a_hi = req(b, "area_km2", src=ks) * req(b, "area_frac_ge_065", src=ks)
        hi_n += n_hi
        hi_a += a_hi
        if rng in ("<0.1 ha", "0.1-0.25 ha"):
            sm_n += n_hi
            sm_a += a_hi
    small_area = sum(
        req(b, "area_km2", src=ks)
        for key, b in bins.items()
        if key in ("background/<0.1 ha", "background/0.1-0.25 ha")
    )
    m.add(
        "KalAgreeBackgroundSmallAreaShare",
        T._f_pct1_tex(small_area / req(bc, "background", "area_km2", src=ks)),
    )
    m.add("KalAgreeBackgroundHiSmallShareCount", f_pct_tex(sm_n / hi_n))
    m.add("KalAgreeBackgroundHiSmallShareArea", f_pct_tex(sm_a / hi_a))

    tmp = T.Macros()
    T.study_area_macros(tmp, T.DEFAULT_SPEC)
    m.group(
        "Set-up: study area and tile area (rq1_paper_tables.study_area_macros)",
        "rqSetup",
        [str(T.AEF_MANIFEST), str(T.COUNTRY_BOUNDARY)],
    )
    for _, items in tmp.groups:
        for full, value in items:
            m.add(full[0].upper() + full[1:], value)


def _polygon_precap() -> set[int | None]:
    """Default pixel pre-cap per polygon of the embedding readers (max_polygon_px); the
    sweep passes no other value."""
    import inspect

    import compass_embeddings as ce

    caps = set()
    for c in vars(ce).values():
        if inspect.isclass(c) and c.__module__ == ce.__name__:
            par = inspect.signature(c.__init__).parameters.get("max_polygon_px")
            if par is not None:
                caps.add(par.default)
    return caps


def _scheme_fingerprint() -> str:
    """The scheme<hash> of a v4 dataset cache key from the current code
    (aef_yearwindow_sweep.dataset_cache_key): it hashes NEG_OVERSAMPLE, the within-source
    buffer GHANA_HOLDOUT_BUFFER_M (Ghana farms and points, also used for COLD-CI), the
    WorldCover classes and the other build rules, so equal hashes mean those code constants
    are the ones the GS builds used. CSSVD_HOLDOUT_BUFFER_M is not hashed: a code constant
    only."""
    import aef_yearwindow_sweep as sw

    key = sw.dataset_cache_key(
        [2019],
        0.2,
        "forty2020",
        "balanced",
        scheme=sw.DATASET_SCHEME_VERSION,
        n_forest_neg=1,
        n_worldcover_neg=1,
    )
    return key.rsplit("_scheme", 1)[1]


def _hashed_file(src: Sources, kind: str, entry: Any, product: str | None = None) -> Path | None:
    """A source file given as {path, sha256}; refuses when the file's SHA256 differs."""
    if entry is None:
        return None
    path = src.path_for(kind, req(entry, "path", src=src.src), product, file=True)
    want = req(entry, "sha256", src=src.src)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != want:
        raise ResultError(f"{src.src}: {path} has SHA256 {got[:12]}..., not {want[:12]}...")
    return path


LOG_TS = re.compile(r"^\[[\d:]+\]\s*")
LOG_BUFFER_HEADERS = {  # training extraction headers of a build log -> label source
    "Extracting CSSVD cocoa positive": "cssvd",
    "Extracting Ghana reference-dataset cocoa positives": "ghana_farm",
    "Extracting COLD-CI cocoa positives": "coldci_cocoa",
    "Extracting Ghana reference-dataset land-use negatives": "ghana_point",
    "Extracting COLD-CI background negatives": "coldci_background",
}
LOG_BUFFER_LABEL = {
    "ghana_farm": "Ghana farms",
    "ghana_point": "surveyed Ghana sites",
    "coldci_cocoa": "COLD-CI cocoa",
    "coldci_background": "COLD-CI non-cocoa",
    "cssvd": "CSSVD plots",
}
LOG_WC = re.compile(
    r"^(.+?) \(class (\d+)\): ([\d,]+) available, quota ([\d,]+), sampled ([\d,]+)$"
)


def parse_build_log(text: str, s_: str) -> dict:
    """Counts a dataset build (aef_yearwindow_sweep --build-only) writes only to its log: the
    cache file name, the polygons cut to the read limit, the training units dropped by the
    within-source buffer per label source, the held-out pixels dropped on a cell edge and the
    WorldCover candidates per class and quota. The map-derived draws are logged twice (point
    batch recorded, then replayed); repeated lines must agree. Refuses a log without a
    cache line, without the five buffer lines or with disagreeing repeats."""

    def n(x: str) -> int:
        return int(x.replace(",", ""))

    cache, capped, buf, header = None, [], {}, None
    edge: dict[str, set[int]] = {}
    wc: dict[int, dict[str, set[tuple[int, int]]]] = {}
    for line in text.splitlines():
        body = LOG_TS.sub("", line).strip()
        if body.startswith("Extracting"):
            header = next((v for k, v in LOG_BUFFER_HEADERS.items() if body.startswith(k)), None)
            continue
        if mt := re.match(r"spatial holdout: .* ([\d,]+) \w+ dropped as buffer", body):
            if header is not None:
                if header in buf:
                    raise ResultError(f"{s_}: two buffer lines for {header}")
                buf[header] = n(mt.group(1))
            header = None
        elif mt := re.match(r"Cached wide dataset to (\S+)\.npz", body):
            cache = Path(mt.group(1)).name
        elif mt := re.match(r"(\w+): ([\d,]+) px on a cell edge outside the held-out cells", body):
            edge.setdefault(mt.group(1), set()).add(n(mt.group(2)))
        elif mt := re.search(
            r"polygon capped (?:before|after) the read: (?:[\d,]+ -> )?([\d,]+) ", body
        ):
            capped.append(n(mt.group(1)))
        elif mt := LOG_WC.match(body):
            q = n(mt.group(4))
            wc.setdefault(q, {}).setdefault(mt.group(1), set()).add(
                (n(mt.group(3)), n(mt.group(5)))
            )
    if cache is None:
        raise ResultError(f"{s_}: no 'Cached wide dataset' line")
    if set(buf) != set(LOG_BUFFER_HEADERS.values()):
        raise ResultError(f"{s_}: buffer lines for {sorted(buf)}, expected all five sources")
    for k, v in [*edge.items(), *((f"{q}/{c}", x) for q, d in wc.items() for c, x in d.items())]:
        if len(v) != 1:
            raise ResultError(f"{s_}: repeated log lines disagree for {k}: {sorted(v)}")
    return {
        "cache": cache,
        "capped": capped,
        "buffer": buf,
        "edge": {k: next(iter(v)) for k, v in edge.items()},
        "wc": {q: {c: next(iter(x)) for c, x in d.items()} for q, d in wc.items()},
    }


def sampling_section(m: Macros, src: Sources, gs: dict[str, RunV2 | None], out: dict) -> None:
    """Set-up numbers of the sampling steps (Methods, and the supplement table
    tab:sampling-details), \\rqSetup*: from the GS build_info (identical across products,
    checked, except the forest and WorldCover pixels delivered per product) and the GH run
    configs (the source shares of the weighting before the mining-site drop, which the GS
    summaries do not keep). Code constants (oversampling factor, polygon pre-cap, exclusion
    and within-source buffer radii) come from the modules that apply them.

    Guards: each run config is the fitted run its GS run was evaluated on (the yrwindow folder
    of data_paths.run_config) and holds the GS run's adjusted shares; the weighting reference
    shares are the same in every run config; the build recorded both extra exclusion sets
    (None = file missing at build time); the build's WorldCover classes are the code's (the
    quota formula uses the code's factor); the readers share one polygon pre-cap."""
    import aef_classifier as aefc
    import compass_common as cc

    runs = {p: r for p, r in gs.items() if r is not None}
    if not runs:
        raise ResultError("sampling: no GS run")
    srcs = [str(r.root) for r in runs.values()]
    ref_p, ref = next(iter(runs.items()))

    def same(what: str, f: Callable[[RunV2], Any]) -> Any:
        vals = {p: f(r) for p, r in runs.items()}
        if len({json.dumps(v, sort_keys=True) for v in vals.values()}) != 1:
            raise ResultError(f"sampling: {what} differs across GS runs: {vals}")
        return vals[ref_p]

    keys = (
        "exclusion_extra_positives",
        "holdout_params",
        "rule_counts",
        "build_config",
        "n_forest_neg",
        "n_worldcover_neg",
    )
    cfg_keys = ("coldci_max_px_per_polygon", "cross_source_buffer_m", "holdout_frac")
    cfg_keys += ("worldcover_classes",)  # build_config also names the embedding: not compared
    bi = same(
        "build_info",
        lambda r: {
            k: (
                {c: r.get("build_info", k)[c] for c in cfg_keys}
                if k == "build_config"
                else r.get("build_info", k)
            )
            for k in keys
        },
    )
    cfg = bi["build_config"]

    rc_paths = src.per_product("run_config", PRODUCTS, "run_configs", file=True)
    rcs: dict[str, tuple[dict, str]] = {}
    for p, path in rc_paths.items():
        if path is None:
            continue
        rs_ = T.rel(path)
        run = runs.get(p)
        if run is None:
            raise ResultError(f"{src.src}: run_configs/{p} is given, but GS_{p} is not available")
        want = Path(str(run.get("data_paths", "run_config"))).parent.name
        if path.parent.name != want:
            raise ResultError(
                f"{rs_}: run config of {path.parent.name}, but {run.src} was evaluated on {want}"
            )
        doc = load_json(path)
        adj = req(doc, "train_class_drop", "reference_shares_adjusted", src=rs_)
        if adj != run.get("train_class_drop", "reference_shares_adjusted"):
            raise ResultError(f"{rs_}: adjusted reference shares differ from {run.src}")
        rcs[p] = (doc, rs_)
    if not rcs:
        raise ResultError(f"{src.src}: no run config (run_configs)")
    wrs = {p: req(d, "weighting_reference_shares", src=s) for p, (d, s) in rcs.items()}
    if len({json.dumps(v, sort_keys=True) for v in wrs.values()}) != 1:
        raise ResultError(f"sampling: weighting_reference_shares differ across run configs {wrs}")

    m.group(
        "Set-up: sampling steps and exclusion mask (GS build_info; code constants of "
        "compass_common, compass_embeddings, aef_classifier: NEG_OVERSAMPLE and the "
        "within-source buffer GHANA_HOLDOUT_BUFFER_M (also COLD-CI) checked through the "
        "cache-key scheme hash, the polygon read limit through the build logs; "
        "CSSVD_HOLDOUT_BUFFER_M and EXCL_BUFFER_M code constants only)",
        "rqSetup",
        srcs
        + [
            "scripts/compass_common.py",
            "scripts/compass_embeddings.py",
            "scripts/aef_classifier.py",
        ],
    )
    diag = req(bi["holdout_params"], "diagnostics", src=ref.src)
    m.add("LabelledCells", f_int(req(diag, "n_tiles_combined", src=ref.src)))
    ex = bi["exclusion_extra_positives"]
    excl = {}
    for key, name in (("drone", "ExclDroneFields"), ("pluto", "ExclPlutoPoints")):
        v = (ex or {}).get(key)
        if v is None:  # None: the build found no file and left the set out of the mask
            raise ResultError(f"{ref.src}: exclusion_extra_positives/{key} is None or missing")
        excl[key] = v
        m.add(name, f_int(v))
    rc = bi["rule_counts"]
    edge = sum(
        req(rc, f"{k}_train_in_heldout_cell_dropped", src=ref.src) for k in ("forest", "worldcover")
    )
    m.add("RuleCellEdgeDroppedTrain", f_int(edge))
    wc_classes = req(cfg, "worldcover_classes", src=ref.src)
    if sorted(wc_classes) != sorted(cc.WORLDCOVER_NEG_CLASSES):
        raise ResultError(
            f"{ref.src}: build WorldCover classes {wc_classes} are not the code's "
            f"{sorted(cc.WORLDCOVER_NEG_CLASSES)} (quota formula)"
        )
    quota = int(bi["n_worldcover_neg"] * cc.NEG_OVERSAMPLE / len(wc_classes))
    m.add("NegOversample", f"{cc.NEG_OVERSAMPLE:g}")
    m.add("WcQuotaPerClass", f_int(quota))
    hf = req(cfg, "holdout_frac", src=ref.src)
    draw = {k: max(1, round(bi[f"n_{k}_neg"] * hf / (1.0 - hf))) for k in ("forest", "worldcover")}
    m.add("HoldoutDrawForest", f_int(draw["forest"]))
    m.add("HoldoutDrawWorldcover", f_int(draw["worldcover"]))
    caps = _polygon_precap()
    if len(caps) != 1 or None in caps:
        raise ResultError(f"sampling: the embedding readers differ in their polygon pre-cap {caps}")
    cap = caps.pop()
    m.add("PolygonReadLimitPx", f_int(cap))
    m.add("ExclBufferM", f_int(cc.EXCL_BUFFER_M))
    delivered = {}
    held = {}
    for p, r in runs.items():
        per = req(r.get("build_info", "cross_source_buffer"), "per_source", src=r.src)
        f_ = req(per, "forest", "px_before", src=r.src)
        w_ = req(per, "worldcover", "px_before", src=r.src)
        m.add(f"NForestDelivered{PTOK[p]}", f_int(f_))
        m.add(f"NWorldcoverDelivered{PTOK[p]}", f_int(w_))
        delivered[p] = (f_, w_)
        comp = req(r.get("class_drop"), "components", src=r.src)
        held[p] = tuple(
            req(comp, f"{k}_bg_holdout", "pixels_before", src=r.src)
            for k in ("forest", "worldcover")
        )
    md = same(
        "map_derived units",
        lambda r: (
            r.composition("map_derived")["by_class"]["forest"]["n_units"],
            r.composition("map_derived")["by_class"]["worldcover"]["n_units"],
            r.composition("map_derived")["n_cells"],
        ),
    )

    # the GS builds used the code constants that the cache key hashes
    fp = _scheme_fingerprint()
    for r in runs.values():
        key = str(r.get("build_info", "cache_key"))
        if not key.endswith(f"_scheme{fp}"):
            raise ResultError(
                f"{r.src}: cache key {key[-16:]} is not scheme{fp} of the current code "
                "(NEG_OVERSAMPLE, buffers or WorldCover classes changed since the build)"
            )

    # counts the builds wrote only to their logs (cache name checked against build_info)
    hq = int(draw["worldcover"] * cc.NEG_OVERSAMPLE / len(wc_classes))  # held-out quota
    logs = {}
    log_paths = []
    sec = src.section("build_logs")
    for p in PRODUCTS:
        if p not in sec:
            raise ResultError(f"{src.src}: build_logs has no entry for {p} (null if absent)")
        path = _hashed_file(src, "build_log", sec[p], p)
        if path is None:
            continue
        run = runs.get(p)
        ls_ = T.rel(path)
        if run is None:
            raise ResultError(f"{src.src}: build_logs/{p} is given, but GS_{p} is not available")
        lg = parse_build_log(path.read_text(encoding="utf-8", errors="replace"), ls_)
        if lg["cache"] != run.get("build_info", "cache_key"):
            raise ResultError(f"{ls_}: built {lg['cache']}, not the cache of {run.src}")
        if any(c != cap for c in lg["capped"]):
            raise ResultError(f"{ls_}: polygons cut to {set(lg['capped'])}, not {cap}")
        for q in (quota, hq):
            if q not in lg["wc"] or len(lg["wc"][q]) != len(wc_classes):
                raise ResultError(f"{ls_}: no WorldCover quota line set for quota {q}")
        logs[p] = lg
        log_paths.append(str(path))
    if not logs:
        raise ResultError(f"{src.src}: no build log (build_logs)")
    aoi_path = _hashed_file(src, "aoi_json", src.section("aoi_sample_json"))
    aoi = load_json(aoi_path) if aoi_path else None
    as_ = T.rel(aoi_path) if aoi_path else ""
    if aoi is not None:
        if not aoi.get("partition_overlap"):
            raise ResultError(f"{as_}: drawn without the tile-overlap partition")
        if "aef" in runs and req(aoi, "n_samples", src=as_) != T.aoi_sample_size(runs["aef"]):
            raise ResultError(f"{as_}: n_samples is not the AOI sample of {runs['aef'].src}")
    m.group(
        "Set-up: counts the dataset builds wrote only to their logs (cache names checked), and "
        "the tile-overlap drop of the study-area sample",
        "rqSetup",
        log_paths + ([str(aoi_path)] if aoi_path else []),
    )

    def one(vals: list) -> Any:
        return vals[0] if len(set(vals)) == 1 else None  # n/a where the products differ

    for p, lg in logs.items():
        m.add(f"PolygonsReadLimited{PTOK[p]}", f_int(len(lg["capped"])))
    for source in LOG_BUFFER_HEADERS.values():
        v = one([lg["buffer"][source] for lg in logs.values()])
        m.val(f"RuleWithinBufferDropped{T.class_tok(source)}", v, f_int)
    for k, name in (("forest_bg_holdout", "Forest"), ("worldcover_bg_holdout", "Worldcover")):
        m.val(
            f"RuleCellEdgeDroppedHoldout{name}",
            one([lg["edge"].get(k) for lg in logs.values()]),
            f_int,
        )
    held_wc = {p: lg["wc"][hq] for p, lg in logs.items()}
    m.add("WcHoldoutQuotaPerClass", f_int(hq))
    crop = [d.get("cropland") for d in held_wc.values()]
    m.val("WcHoldoutCroplandAvailable", one([c and c[0] for c in crop]), f_int)
    m.val("WcHoldoutCroplandSampled", one([c and c[1] for c in crop]), f_int)
    m.val("AoiOverlapDropped", aoi and req(aoi, "dropped_overlap", src=as_), f_int)

    rsrc = [s for _, s in rcs.values()]
    m.group(
        "Set-up: source shares of the weighting before the mining-site drop (GH run_config "
        "weighting_reference_shares; after the drop and renormalised: rqSetupRefShare*)",
        "rqSetup",
        [str(rc_paths[p]) for p in rcs],
    )
    for lab, d in sorted(next(iter(wrs.values())).items()):
        for source, v in sorted(d.items()):
            m.add(f"RefShareBeforeDrop{T.class_tok(lab)}{T.class_tok(source)}", f"{100 * v:.1f}\\%")

    out.setdefault("sampling", {}).update(
        {
            "max_px": req(cfg, "coldci_max_px_per_polygon", src=ref.src),
            "precap": cap,
            "n_forest": bi["n_forest_neg"],
            "n_wc": bi["n_worldcover_neg"],
            "oversample": cc.NEG_OVERSAMPLE,
            "n_wc_classes": len(wc_classes),
            "quota": quota,
            "hf": hf,
            "draw": draw,
            "held": held,
            "delivered": delivered,
            "test_sites": md,
            "buffer_cross": req(cfg, "cross_source_buffer_m", src=ref.src),
            "buffer_within": (aefc.GHANA_HOLDOUT_BUFFER_M, aefc.CSSVD_HOLDOUT_BUFFER_M),
            "excl_m": cc.EXCL_BUFFER_M,
            "excl": excl,
            "edge_train": edge,
            "run_configs": rsrc,
            "logs": logs,
            "held_quota": hq,
            "aoi_overlap": aoi and req(aoi, "dropped_overlap", src=as_),
        }
    )


def _tt(s: str) -> str:
    """Code name in \\texttt, breakable after underscores and dots."""
    s = s.replace("_", r"\_\allowbreak{}").replace(".", r".\allowbreak{}")
    return r"\texttt{" + s + "}"


def sampling_table(out: dict, header: str) -> str:
    """Supplement table tab:sampling-details: one row per sampling step with what it does,
    the code that applies it and the count it had, from recorded values only ("not
    recorded" where the build kept no count)."""
    s = out.get("sampling") or {}
    if "max_px" not in s:
        return header + "\n% no sampling source\n"
    nr = "not recorded"
    f_ = f_int

    def per_product(d: dict[str, tuple]) -> str:
        vals = {p: d[p] for p in MAIN3 if p in d}
        if len(set(vals.values())) == 1:
            v = next(iter(vals.values()))
            return " / ".join(f_(x) for x in v) + " in each product"
        return "; ".join(f"{PNAME[p]} " + " / ".join(f_(x) for x in v) for p, v in vals.items())

    gw, cw = s["buffer_within"]
    within = f"{gw:g}~m" + ("" if gw == cw else f" (CSSVD plots {cw:g}~m)")
    kal = s.get("kal_nodata")
    kal_txt = (
        "; ".join(
            f"{lab}: {f_(px)} pixels, {f_(u)} site{'s' if u != 1 else ''} dropped"
            for lab, (px, u) in (("COLD-CI", kal["coldci"]), ("field sets", kal["field_sets"]))
        )
        if kal
        else nr
    )
    hf = s["hf"]
    logs = s.get("logs") or {}

    def from_logs(get: Callable[[dict], Any], fmt: Callable[[Any], str]) -> str:
        """One value if the build logs of all products agree, else per product."""
        vals = {p: get(logs[p]) for p in MAIN3 if p in logs}
        if not vals:
            return nr
        if len(set(vals.values())) == 1:
            return fmt(next(iter(vals.values()))) + " in each product"
        return "; ".join(f"{PNAME[p]} {fmt(v)}" for p, v in vals.items())

    buf_txt = from_logs(
        lambda lg: tuple(lg["buffer"][k] for k in LOG_BUFFER_LABEL),
        lambda v: ", ".join(
            f"{LOG_BUFFER_LABEL[k]} {f_(n)}" for k, n in zip(LOG_BUFFER_LABEL, v, strict=True)
        ),
    )
    hq = s.get("held_quota")
    short = from_logs(  # held-out classes below the quota (all their pixels taken)
        lambda lg: tuple(
            (c, sm) for c, (_, sm) in sorted((lg["wc"].get(hq) or {}).items()) if sm < hq
        ),
        lambda v: (
            ", ".join(f"{c} {f_(n)} of {f_(hq)} (all available)" for c, n in v)
            + ", every other class filled"
            if v
            else "every class filled"
        ),
    )
    full = from_logs(
        lambda lg: all(sm == s["quota"] for _, sm in lg["wc"][s["quota"]].values()),
        lambda v: "every class filled" if v else "not every class filled",
    )
    rows = [
        (
            "Per-polygon limit",
            f"At most {f_(s['max_px'])} pixels per COLD-CI polygon, drawn at random, in training "
            "and evaluation.",
            _tt("aef_classifier.py") + ", " + _tt("extract_coldci_multiyear"),
            f"Limit {f_(s['max_px'])} pixels; polygons above it: {nr}",
        ),
        (
            "Read limit per polygon",
            f"At most {f_(s['precap'])} pixels of a polygon are read, drawn at random before "
            "the read (TESSERA, OlmoEarth) or after it (AEF), seeded by the polygon geometry; "
            "for a COLD-CI polygon this changes only the pool of the "
            f"{f_(s['max_px'])}-pixel draw and, through the shared random generator, which "
            "pixels the later polygons draw.",
            _tt("compass_embeddings.py") + ", readers' " + _tt("max_polygon_px"),
            "Polygons above the limit: "
            + from_logs(lambda lg: len(lg["capped"]), f_)
            + " (build logs)",
        ),
        (
            "Centre-in-polygon rule",
            "A pixel belongs to a polygon or circle when its centre lies inside it.",
            _tt("compass_embeddings.py")
            + " "
            + _tt("_crop")
            + "; "
            + _tt("tessera_dclimate.py")
            + ", "
            + _tt("olmo_store.py")
            + " "
            + _tt("_polygon_pixels"),
            "Rule, no count",
        ),
        (
            "Tile routing",
            "A labelled polygon, circle or buffered point whose centroid lies in no AEF tile "
            "is dropped for all products; the pixels of any other label are clipped to the box "
            "of the first tile that holds its centroid.",
            _tt("compass_embeddings.py") + " " + _tt("_tile_box") + ", " + _tt("_pixels"),
            f"Labels dropped: {nr}",
        ),
        (
            "No tile routing for points",
            "The ForTy forest and WorldCover points of TESSERA and OlmoEarth are not limited to "
            "the AEF tiles.",
            _tt("compass_embeddings.py") + " " + _tt("PixelStoreReader.points"),
            s.get("outside_tiles") or f"Points outside the AEF tiles: {nr}",
        ),
        (
            "Study-area sample",
            "Where tiles overlap, each sample pixel goes to the first tile that contains it.",
            _tt("aoi_sample.py") + " " + _tt("sample_tile"),
            "Sample pixels dropped in overlaps: "
            + (
                f_(s["aoi_overlap"]) + " (study-area sample summary)"
                if s.get("aoi_overlap") is not None
                else nr
            ),
        ),
        (
            "Oversampling and trim",
            f"ForTy forest and WorldCover candidates are drawn at {s['oversample']:g} times the "
            "target and trimmed to the target after the embedding-coverage filter, or fewer "
            "where that filter removes more.",
            _tt("compass_common.py")
            + " "
            + _tt("NEG_OVERSAMPLE")
            + "; "
            + _tt("aef_classifier.py")
            + " "
            + _tt("extract_forest_background_multiyear")
            + ", "
            + _tt("extract_worldcover_background_multiyear"),
            "Forest / WorldCover training pixels before the cross-source buffer: "
            + per_product(s["delivered"]),
        ),
        (
            "WorldCover quota",
            f"Equal quota per WorldCover class: {f_(s['n_wc'])} $\\times$ {s['oversample']:g} / "
            f"{s['n_wc_classes']} = {f_(s['quota'])} candidates per class in the training "
            f"draw and {f_(hq)} in the held-out draw; a class with fewer pixels keeps what it "
            "has, and the shortfall is not moved to other classes.",
            _tt("compass_common.py") + " " + _tt("sample_worldcover_background_coords"),
            f"Training draw: {full}; held-out draw: {short} (build logs)",
        ),
        (
            "Held-out ForTy and WorldCover draw",
            f"Targets of {f_(s['draw']['forest'])} forest and {f_(s['draw']['worldcover'])} "
            "WorldCover pixels inside the held-out blocks (training target "
            f"$\\times$ {hf:g}/{1 - hf:g}).",
            _tt("aef_yearwindow_sweep.py") + " " + _tt("extract_map_holdout"),
            "Held-out pixels in the test sets (forest / WorldCover): "
            + per_product(s["held"])
            + f"; common test sites: {f_(s['test_sites'][0])} forest and "
            f"{f_(s['test_sites'][1])} WorldCover sites in {f_(s['test_sites'][2])} blocks",
        ),
        (
            "Within-source buffer",
            f"Training labels within {within} (centroid distance) of a held-out label of the same "
            f"source are dropped, in addition to the {s['buffer_cross']:g}~m cross-source buffer.",
            _tt("compass_common.py")
            + " "
            + _tt("spatial_holdout_mask")
            + "; "
            + _tt("aef_classifier.py")
            + " "
            + _tt("GHANA_HOLDOUT_BUFFER_M")
            + ", "
            + _tt("CSSVD_HOLDOUT_BUFFER_M"),
            f"Training labels dropped: {buf_txt} (build logs)",
        ),
        (
            "Cell-edge reassignment",
            "ForTy forest and WorldCover pixels are assigned by their own H3 cell: training "
            "pixels in a held-out cell and held-out pixels outside the held-out cells are "
            "dropped.",
            _tt("aef_yearwindow_sweep.py")
            + " "
            + _tt("outside_heldout")
            + ", "
            + _tt("extract_map_holdout"),
            f"Training pixels dropped: {f_(s['edge_train'])}; held-out pixels dropped: "
            + from_logs(
                lambda lg: (
                    lg["edge"].get("forest_bg_holdout"),
                    lg["edge"].get("worldcover_bg_holdout"),
                ),
                lambda v: f"{f_(v[0])} forest and {f_(v[1])} WorldCover",
            )
            + " (build logs)",
        ),
        (
            "Exclusion mask",
            "No ForTy forest or WorldCover sample is drawn within "
            f"{s['excl_m'] / 1000:g}~km of CSSVD plots, CAPRESSA plot boundaries, Ghana farms, "
            "COLD-CI cocoa polygons, drone-mapped cocoa fields or PLUTo cocoa points; the "
            "training draws also leave out the held-out blocks.",
            _tt("compass_common.py")
            + " "
            + _tt("build_exclusion")
            + ", "
            + _tt("load_drone_pluto_positives"),
            f"Drone fields {f_(s['excl']['drone'])}, PLUTo points {f_(s['excl']['pluto'])}; "
            + (
                f"CAPRESSA plots {f_(out['capressa_plots'])} (all outlines in the CAPRESSA file)"
                if out.get("capressa_plots") is not None
                else f"CAPRESSA plots: {nr}"
            ),
        ),
        (
            "Kalischek pixel drop",
            "In the Kalischek comparison, AEF pixels where the Kalischek map has no value are "
            "dropped, and so is a site with no pixel left.",
            _tt("e4_kalischek_units.py") + " (step 2 of the module description)",
            kal_txt,
        ),
        (
            "Map grids",
            "The TESSERA and OlmoEarth maps are drawn on the AEF tile grids; each AEF pixel "
            "centre takes the native pixel that contains it.",
            _tt("c2_maps.py") + " (manifest entry " + _tt("grid") + ")",
            "Rule, no count",
        ),
    ]
    lines = [
        header,
        r"% longtable: the table runs over a page (it overflowed as a float)",
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.15\textwidth}"
        r">{\raggedright\arraybackslash}p{0.34\textwidth}"
        r">{\raggedright\arraybackslash}p{0.22\textwidth}"
        r">{\raggedright\arraybackslash}p{0.24\textwidth}@{}}",
        r"\caption{Sampling details: the sampling steps of the training and test samples that "
        r"the main text does not describe in full, with the code that applies them and their "
        r"effect in the training-set builds of the three products. Counts come from the build "
        r"records of the runs (build information and run configuration) or, where marked, from "
        r"the build logs of the same datasets, and the overlap count from the summary file of "
        r"the study-area sample; ``not recorded'' marks a count that none of these stores. "
        r"Test sites: the common test sites of the "
        r"held-out blocks. Code: file and function or constant in \texttt{scripts/}.}",
        r"\label{tab:sampling-details}\\",
        r"\toprule",
        r"Step & What it does & Code & Count or effect \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Step & What it does & Code & Count or effect \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\end{longtable}", r"\endgroup", ""]
    return "\n".join(lines)


def rq1_main_table(out: dict, header: str) -> str:
    rows, n = out["main_rows"], out["main_n"]
    fs, cc = n["field_sets"], n["coldci"]
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Site AUROC [95\% interval] on the common test sites, XGBoost trained on "
        r"2019--2021. Field sets: "
        + (f"{f_int(fs[0])} sites in {f_int(fs[1])} blocks" if fs else "n/a")
        + "; COLD-CI: "
        + (f"{f_int(cc[0])} sites in {f_int(cc[1])} blocks" if cc else "n/a")
        + r". Forest mapped as cocoa: share of the ForTy forest test sites mapped as cocoa at "
        r"the area-matched threshold with the shared target share [95\% interval]. Bold: best "
        r"of AEF, TESSERA and OlmoEarth per column and window (highest AUROC, lowest share of "
        r"forest mapped as cocoa).}",
        r"\label{tab:v2-rq1-main}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"Product & Applied to & Field sets & COLD-CI & Forest mapped as cocoa \\",
        r"\midrule",
    ]
    best = {  # per window and column, over the three products (not the 64-component variant)
        (wk, c): best_keys(
            {p: (rows[p, wk][c] or [None])[0] for p in MAIN3},
            f_auc if c != "forest" else f_pct,
            higher=c != "forest",
        )
        for wk in map(win_key, WINS2)
        for c in ("field_sets", "coldci", "forest")
    }
    for p in PRODUCTS:
        if p == "olmo64":
            lines.append(r"\midrule")
        for w in WINS2:
            r = rows[p, win_key(w)]
            cells = [PNAME[p] if w == WINS2[0] else "", wlabel(w)]
            bw = {c: p in best[win_key(w), c] for c in ("field_sets", "coldci", "forest")}
            cells += [
                T.f_auc_ci(r[s], bold=bw[s]) if r[s] else "n/a" for s in ("field_sets", "coldci")
            ]
            fo = r["forest"]
            cells.append(
                rf"\begin{{tabular}}[t]{{@{{}}l@{{}}}}{bf(f_pct_tex(fo[0]), bw['forest'])}\\[-2pt]"
                rf"{{\tiny[{f_pct(fo[1])}, {f_pct(fo[2])}]}}\end{{tabular}}"
                if fo
                else "n/a"
            )
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


GHANA_CLASS_LABEL = {
    "oil_palm": "Oil palm",
    "rubber": "Rubber",
    "open_degraded_forest": "Open or degraded forest",
    "cocoa": "Ghana farms (cocoa)",
}


def ghana_classes_table(out: dict, header: str) -> str:
    """Supplement: Ghana sites called cocoa per class (the rqOneMain<P>Cls<Class>Ma macros),
    the three base models at the shared matched-area share on the common units, both windows.
    Refuses when the class site counts, the Ghana units or blocks differ between products or
    windows (the common units are one set)."""
    rows = out["main_rows"]
    comps = set()
    for p in MAIN3:
        for w in WINS2:
            gset = rows[p, win_key(w)].get("ghana_set")
            if gset is None:
                continue
            s, src_ = gset
            gc = req(s, "composition", src=src_)
            comps.add(
                (
                    req(gc, "n_units", src=src_),
                    req(s, "bootstrap", "n_cells", src=src_),
                    tuple(req(gc, "by_class", c, "n_units", src=src_) for c in GHANA_CLASSES),
                )
            )
    if len(comps) > 1:
        raise ResultError(f"Ghana classes: units differ between products or windows: {comps}")
    comp = comps.pop() if comps else None
    n_txt = f"{f_int(comp[0])} sites in {f_int(comp[1])} held-out blocks" if comp else "n/a"

    def cell(p: str, w: list[int], cls: str) -> str:
        g = rows[p, win_key(w)]["ghana_cls"]
        if not g:
            return "n/a"
        v = g[cls]
        return rf"{f_pct(v[0])} {{\tiny[{f_pct(v[1])}, {f_pct(v[2])}]}}"

    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Ghana test sites called cocoa per class: share of the sites in \% [95\% "
        r"interval], XGBoost trained on 2019--2021 and applied to 2019--2021 and, without "
        r"retraining, to 2023--2025, at the area-matched threshold with the shared target share ("
        + (f_pct_tex(out["ref_share"]) if out.get("ref_share") is not None else "n/a")
        + r"), on the common test sites of the Ghana set ("
        + n_txt
        + r"). For Ghana farms the share is the detection rate, for the other classes the "
        r"false-positive rate of the surveyed non-cocoa sites of that class. A farm polygon is "
        r"called cocoa by the majority vote of its pixels, a surveyed point by the mean "
        r"probability of its pixels. Percentile intervals from the cluster bootstrap over the "
        r"held-out "
        r"blocks. Sites: number of sites of the class, the same for every product and "
        r"window.}",
        r"\label{tab:v2-ghana-classes}",
        r"\begin{tabular}{@{}lr" + "rr" * len(MAIN3) + r"@{}}",
        r"\toprule",
        " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{PNAME[p]}}}" for p in MAIN3) + r" \\",
        "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(MAIN3))),
        "Class & Sites & " + " & ".join("2019--2021 & 2023--2025" for _ in MAIN3) + r" \\",
        r"\midrule",
    ]
    for i, cls in enumerate(GHANA_CLASSES):
        if cls == "cocoa":
            lines.append(r"\midrule")
        cells = [GHANA_CLASS_LABEL[cls], f_int(comp[2][i]) if comp else "n/a"]
        cells += [cell(p, w, cls) for p in MAIN3 for w in WINS2]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- seeds


def seeds_section(m: Macros, src: Sources, gs: dict[str, RunV2 | None]) -> None:
    files = src.per_product("seeds", PRODUCTS, "seeds", file=True)
    m.group(
        "Head seeds 0-2: site AUROC of the 2019-2021 window xgb, own G units",
        srcs=[str(f) for f in files.values() if f],
    )
    # spread of the window head (train 2019-2021): on its training window, and over all windows
    spread = {"": [0.0, 0.0], "AllWindows": [0.0, 0.0]}
    any_file = False
    for p, f in files.items():
        pt = PTOK[p]
        doc = load_json(f) if f else None
        s_ = T.rel(f) if f else ""
        if doc is not None:
            any_file = True
            ident = req(doc, "identity", src=s_)
            if sorted(req(ident, "drop_classes", src=s_)) != sorted(src.drop) or sorted(
                req(ident, "train_drop_classes", src=s_)
            ) != sorted(src.drop):
                raise ResultError(f"{s_}: seeds runs without the mining-site drop")
            if list(req(doc, "head_seeds", src=s_)) != [0, 1, 2]:
                raise ResultError(f"{s_}: head seeds {doc['head_seeds']} != [0, 1, 2]")
            if Path(req(doc, "runs", src=s_)[0]).name != f"G_{p}":
                raise ResultError(f"{s_}: first run is not G_{p}")
            if gs.get(p) is not None and ident.get("holdout_cells_hash") != gs[p].holdout:
                raise ResultError(f"{s_}: held-out cells differ from GS_{p}")
            ev = req(doc, "evals", src=s_)
            for key, sets in ev.items():
                if not key.startswith("2019-2021_xgb/window_"):
                    continue
                scopes = ["AllWindows"] + ([""] if key.endswith("window_2019-2021") else [])
                for s in ("field_sets", "ghana", "coldci"):
                    v = req(sets, s, "threshold_free/unit_mean/auroc", src=s_)
                    for sc in scopes:
                        spread[sc][0] = max(spread[sc][0], float(v["std"]))
                        spread[sc][1] = max(spread[sc][1], float(v["max"]) - float(v["min"]))
        for s, st in SETS:
            v = (
                req(
                    doc,
                    "evals",
                    "2019-2021_xgb/window_2019-2021",
                    s,
                    "threshold_free/unit_mean/auroc",
                    src=s_,
                )
                if doc
                else None
            )
            m.val(f"Seed{pt}{st}Mean", v and v["mean"], f_auc)
            m.val(f"Seed{pt}{st}Sd", v and v["std"], f_auc)
            m.val(f"Seed{pt}{st}Min", v and v["min"], f_auc)
            m.val(f"Seed{pt}{st}Max", v and v["max"], f_auc)
    for sc, (sd, rg) in spread.items():
        m.val(f"SeedMaxSd{sc}", sd if any_file else None, f_sd)
        m.val(f"SeedMaxRange{sc}", rg if any_file else None, f_auc)


# ---------------------------------------------------------------------------- pairs, Holm, robustness


def pair_section(m: Macros, src: Sources, gs_dirs: dict[str, Path | None], out: dict) -> None:
    sec = src.section("main", "pairs")
    primary = [tuple(x.split("-")) for x in req(sec, "primary", src=src.src)]
    extra = [tuple(x.split("-")) for x in (sec.get("extra") or [])]
    robust_paths = [src.path_for("robust", r) for r in req(sec, "robust", src=src.src)]
    pair_files = req(sec, "pair_files", src=src.src)
    robust: dict[tuple[str, str], tuple[dict, str, dict]] = {}
    fam = {f"{a}-{b}" for a, b in primary}
    for rp in robust_paths:
        doc = load_json(rp / "robust_result.json")
        s_ = T.rel(rp / "robust_result.json")
        for prod, path in req(doc, "runs", src=s_).items():
            if gs_dirs.get(prod) is None or tail(path) != tail(gs_dirs[prod]):
                raise ResultError(f"{s_}: run {prod} is {path}, not the configured GS run")
        pm = req(doc, "primary", src=s_)
        if pm != {
            "head": "xgb",
            "input": "window_2019-2021",
            "set": "field_sets",
            "variant": "all",
        }:
            raise ResultError(f"{s_}: primary contrast {pm} is not window xgb 2019-2021 field sets")
        holds_primary = any(tuple(k.split("-")) in primary for k in req(doc, "pairs", src=s_))
        check_holm(doc, s_, fam if holds_primary else None)
        hp = doc["holm_primary"]
        for k, v in req(doc, "pairs", src=s_).items():
            a, b = k.split("-")
            robust[a, b] = (v, s_, hp)
    holm_src = [hp for (a, b), (_, _, hp) in robust.items() if (a, b) in primary]
    if not holm_src or any(set(h) != fam for h in holm_src):
        raise ResultError(
            f"no robustness file holds Holm over exactly the primary pairs {sorted(fam)}"
        )
    p_primary = {}
    for a, b in primary:
        v, s_, _ = robust[a, b]
        p_primary[f"{a}-{b}"] = float(
            req(v, "xgb", "window_2019-2021", "field_sets", "all", "p_boot", src=s_)
        )
    p_holm = holm(p_primary)
    out["pairs"] = {}
    for a, b in [*primary, *extra]:
        if (a, b) not in robust:
            raise ResultError(f"pair {a}-{b} is in no robustness file")
        v, s_, _ = robust[a, b]
        pf_rel = pair_files.get(f"{a}-{b}")
        pf_dir = src.path_for("pair", pf_rel)
        pf = load_json(pf_dir / "p_result.json")
        pfs = T.rel(pf_dir / "p_result.json")
        names = req(pf, "names", src=pfs)
        if sorted(names) != sorted([a, b]):
            raise ResultError(f"{pfs}: names {names} are not the pair {a}-{b}")
        sign = 1.0 if names == [a, b] else -1.0
        for q in names:
            if tail(req(pf, f"{q}_run", src=pfs)) != tail(gs_dirs[q]):
                raise ResultError(f"{pfs}: {q}_run is not the configured GS_{q}")
        tok = pair_tok(a, b)
        m.group(
            f"Paired {a} - {b}, site AUROC and matched-area rates (GS common units)",
            prefix="rqOnePair",
            srcs=[s_, pfs],
        )
        for w in WINS2:
            wt = window_tok(*w)
            for s, st in SETS:
                r = req(v, "xgb", win_key(w), s, "all", src=s_)
                d = (float(r["delta"]), float(r["pct95"][0]), float(r["pct95"][1]))
                pb = req(pf, "results", "2019-2021_xgb", win_key(w), s, src=pfs)
                pa = req(pb, "threshold_free_unit_mean", "auroc", src=pfs)
                if abs(sign * float(pa["delta"]) - d[0]) > 1e-9:
                    raise ResultError(f"{pfs}: AUROC delta {w} {s} disagrees with {s_}")
                if int(pb["n_sites"]) != int(r["n_sites"]):
                    raise ResultError(f"{pfs}: n_sites {w} {s} disagrees with {s_}")
                m.add_ci(f"{tok}{st}{wt}Delta", d, f_signed_auc)
                m.add(f"{tok}{st}{wt}P", f_p(float(r["p_boot"])))
                key = f"{a}-{b}"
                if w == TRAIN and s == "field_sets" and key in p_holm:
                    m.add(f"{tok}{st}{wt}PHolm", f_p(p_holm[key]))
                for metric, mt in (("recall", "DetMa"), ("fpr", "ComMa")):
                    x = req(pb, "matched_area", metric, src=pfs)
                    lo, hi = req(x, "ci95", src=pfs)
                    vals = sorted([sign * float(lo), sign * float(hi)])
                    m.add_ci(f"{tok}{st}{wt}{mt}", (sign * float(x["delta"]), *vals), f_signed_pp)
                out["pairs"][a, b, win_key(w), s] = (
                    d,
                    float(r["p_boot"]),
                    p_holm.get(key) if w == TRAIN and s == "field_sets" else None,
                )
        # robustness variants
        m.group(
            f"Robustness of {a} - {b} (site AUROC, window xgb)", prefix="rqOneRobust", srcs=[s_]
        )
        for w in WINS2:
            wt = window_tok(*w)
            for s, st in SETS:
                blk = req(v, "xgb", win_key(w), s, src=s_)
                base = float(req(blk, "all", "delta", src=s_))
                same = nsig = 0
                for var, vt in ROBUST_VARIANTS:
                    r = (
                        req(blk, "distance_bins", var, src=s_)
                        if var.endswith("km")
                        else req(blk, var, src=s_)
                    )
                    d = (float(r["delta"]), float(r["pct95"][0]), float(r["pct95"][1]))
                    m.add(f"{tok}{st}{wt}{vt}Delta", f_signed_auc(d[0]))
                    m.add(f"{tok}{st}{wt}{vt}Lo", f_signed_auc(d[1]))
                    m.add(f"{tok}{st}{wt}{vt}Hi", f_signed_auc(d[2]))
                    m.add(f"{tok}{st}{wt}{vt}P", f_p(float(r["p_boot"])))
                    m.add(f"{tok}{st}{wt}{vt}NSites", f_int(r["n_sites"]))
                    m.add(f"{tok}{st}{wt}{vt}NCells", f_int(r["n_cells"]))
                    same += (d[0] > 0) == (base > 0)
                    nsig += d[1] > 0 or d[2] < 0
                    out.setdefault("robust", {})[a, b, win_key(w), s, var] = (d, float(r["p_boot"]))
                    out.setdefault("robust_n", {}).setdefault((win_key(w), s, var), set()).add(
                        (int(r["n_sites"]), int(r["n_cells"]))
                    )
                if "n_without_distance" in req(blk, "distance_bins", src=s_):
                    nwd = int(req(blk, "distance_bins", "n_without_distance", src=s_))
                    out.setdefault("robust_nwd", {}).setdefault(s, set()).add(nwd)
                m.add(f"{tok}{st}{wt}SameSign", str(same))
                m.add(f"{tok}{st}{wt}NSig", str(nsig))
                m.add(f"{tok}{st}{wt}NVariants", str(len(ROBUST_VARIANTS)))
    out["pair_order"] = [*primary, *extra]
    out["primary"] = primary
    # sites and blocks per distance band: the common sites, so one count for every pair and
    # window (refused otherwise); n_without_distance: sites with no distance to a training site
    m.group(
        "Robustness: test sites and blocks per distance band (common sites, every pair and window)",
        prefix="rqOneRobust",
        srcs=sorted({s_ for _, s_, _ in robust.values()}),
    )
    rn = out["robust_n"]
    out["robust_band_n"] = {}
    for s, st in SETS:
        for var, vt in ROBUST_VARIANTS:
            if not var.endswith("km"):
                continue
            seen = set().union(*(rn[win_key(w), s, var] for w in WINS2))
            if len(seen) != 1:
                raise ResultError(f"robustness: {s} {var} sites differ across pairs or windows")
            ns, nc = next(iter(seen))
            m.add(f"{st}{vt}NSites", f_int(ns))
            m.add(f"{st}{vt}NCells", f_int(nc))
            out["robust_band_n"][s, var] = (ns, nc)
        nwd = out.get("robust_nwd", {}).get(s, set())
        if len(nwd) != 1:
            raise ResultError(f"robustness: {s} n_without_distance {nwd} not one value")
        m.add(f"{st}NWithoutDistance", f_int(next(iter(nwd))))


def _dci(d: tuple[float, float, float], p: float, ph: float | None) -> str:
    """Delta [interval] p; bold only for a primary contrast with Holm p < 0.05 (every other
    cell is descriptive)."""
    bold = ph is not None and ph < 0.05
    top = s3(d[0])
    top = rf"\textbf{{{top}}}" if bold else top
    pt = f"p {f_p(p)}" + (f" (Holm {f_p(ph)})" if ph is not None else "")
    return stack(top, rf"[{s3(d[1])}, {s3(d[2])}] {pt}")


def rq1_pairs_table(out: dict, header: str) -> str:
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Paired differences in site AUROC ($a - b$) on the common test sites, "
        r"XGBoost trained on 2019--2021, percentile 95\% interval and bootstrap p; Holm over "
        r"the primary pairs (2019--2021, field sets). Bold: Holm-adjusted p $<$ 0.05; every other "
        r"cell is descriptive.}",
        r"\label{tab:v2-rq1-pairs}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.3\linewidth}lrr@{}}",
        r"\toprule",
        r"Pair & Applied to & Field sets & COLD-CI \\",
        r"\midrule",
    ]
    for w in WINS2:
        for a, b in out["pair_order"]:
            if w != TRAIN and (a, b) not in out["primary"]:
                continue
            cells = [pair_label(a, b), wlabel(w)]
            for s, _ in SETS:
                d, p, ph = out["pairs"][a, b, win_key(w), s]
                cells.append(_dci(d, p, ph))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


def rq1_robust_table(out: dict, header: str) -> str:
    pairs = out["pair_order"]
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Robustness of the paired site-AUROC differences ($a - b$), field sets, "
        r"XGBoost trained on 2019--2021 and applied to 2019--2021. Distance: "
        r"from the centre of a test site's AEF pixels to the nearest centroid of a training label "
        r"of the AEF base model (for ForTy forest and WorldCover samples, the centre of the 2\,km square), the same for "
        r"every pair; number of test sites / blocks in the band in parentheses. Descriptive (no multiplicity correction).}",
        r"\label{tab:v2-rq1-robust}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}l" + "r" * len(pairs) + r"@{}}",
        r"\toprule",
        "Variant & " + " & ".join(pair_head(a, b) for a, b in pairs) + r" \\",
        r"\midrule",
    ]
    for var in ("all", *(v for v, _ in ROBUST_VARIANTS)):
        cells = [VARIANT_LABEL[var]]
        if var.endswith("km"):
            ns, nc = out["robust_band_n"]["field_sets", var]
            cells = [f"{VARIANT_LABEL[var]} ({f_int(ns)} / {f_int(nc)})"]
        for a, b in pairs:
            if var == "all":
                d, p, _ = out["pairs"][a, b, win_key(TRAIN), "field_sets"]
            else:
                d, p = out["robust"][a, b, win_key(TRAIN), "field_sets", var]
            cells.append(_dci(d, p, None))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- heads (GH), target-window-only reference (GT4)


def map_rule_macros(m: Macros, pt: str, rule: dict | None, path: Any) -> None:
    """The map-head rule (map_head_rule.json): pixel AUROC of each candidate on the Ghana set,
    2023-2025, the top two, their paired difference, whether the tie rule decided, and the
    predict CPU time of the top two. Macros \\rqOneHeads<P>Rule...."""
    toks = {h: HEAD_TOKEN[h] for h in HEADS3}
    if rule is None:
        for h in HEADS3:
            m.add_ci(f"Heads{pt}Rule{toks[h]}PixAurocGhana", None, f_auc)
            m.val(f"Heads{pt}Rule{toks[h]}PredictCpu", None, f_int)
        for k in ("RuleFirst", "RuleSecond", "RuleTie"):
            m.val(f"Heads{pt}{k}", None, str)
        m.add_ci(f"Heads{pt}RuleDelta", None, f_signed_auc)
        return
    srcs = T.rel(path)
    if req(rule, "set", src=srcs) != "ghana" or req(rule, "input", src=srcs) != "window_2023-2025":
        raise ResultError(f"{srcs}: map-head rule not scored on ghana, window 2023-2025")
    if sorted(req(rule, "candidates", src=srcs)) != sorted(HEADS3):
        raise ResultError(f"{srcs}: candidates {rule['candidates']} != {HEADS3}")
    rank = {r["head"]: r for r in req(rule, "ranking", src=srcs)}
    for h in HEADS3:
        r = rank[h]
        m.add_ci(f"Heads{pt}Rule{toks[h]}PixAurocGhana", (r["auroc"], *r["ci95"]), f_auc)
    first, second = req(rule, "top_two", src=srcs)
    d = req(rule, "evidence", "delta_top_minus_second", src=srcs)
    lo, hi = d["ci95"]
    tie = lo <= 0 <= hi
    if tie != req(rule, "decided_by", src=srcs).startswith("tie"):
        raise ResultError(f"{srcs}: decided_by disagrees with the stored interval")
    prose = {h: HEAD_NAME[h] if h == "xgb" else HEAD_NAME[h].lower() for h in HEADS3}
    m.add(f"Heads{pt}RuleFirst", prose[first])
    m.add(f"Heads{pt}RuleSecond", prose[second])
    m.add(f"Heads{pt}RuleTie", "yes" if tie else "no")
    m.add_ci(f"Heads{pt}RuleDelta", (d["point"], lo, hi), f_signed_auc)
    cost = req(rule, "predict_cost", src=srcs)
    for h in HEADS3:
        c = cost.get(h)
        m.val(f"Heads{pt}Rule{toks[h]}PredictCpu", c and round(c["cpu_s"]), f_int)


def heads_section(m: Macros, src: Sources, gs_dirs: dict, out: dict) -> dict[str, RunV2 | None]:
    dirs = src.per_product("heads", MAIN3, "heads")
    gh = {p: (RunV2(d, f"GH_{p}", src.drop) if d else None) for p, d in dirs.items()}
    out["heads"] = {}
    for p in MAIN3:
        run, pt = gh[p], PTOK[p]
        m.group(
            f"Heads lr/rf/xgb, {PNAME[p]}, own units (GH_{p})", srcs=[str(dirs[p])] if run else []
        )
        mh = None
        if run is not None:
            gsr = gs_dirs.get(p) and T.Run(gs_dirs[p], f"GS_{p}")
            if gsr and norm_run(gsr.get("run")) != norm_run(run.get("run")):
                raise ResultError(
                    f"{run.src}: run {run.get('run')} is not the GS_{p} run {gsr.get('run')}"
                )
            mhp = run.root / "map_head_rule.json"
            rule = load_json(mhp)
            mh = req(rule, "chosen_head", src=T.rel(mhp))
        m.val(f"Heads{pt}MapHead", mh, lambda h: HEAD_NAME[h])
        map_rule_macros(m, pt, rule if run is not None else None, mhp if run else None)
        for h in HEADS3:
            for w in WINS2:
                res = run.window(h, w) if run else None
                for s, st in SETS:
                    for lvl, lt in (("pixel", "PixAuroc"), ("unit_mean", "SiteAuroc")):
                        v = tf(res, s, lvl) if res else None
                        m.add_ci(f"Heads{pt}{HEAD_TOKEN[h]}{lt}{st}{window_tok(*w)}", v, f_auc)
                        out["heads"][p, h, win_key(w), s, lvl] = v
        out["heads"][p, "map_head"] = mh
    heads_delta_macros(m, gh, dirs, out)
    return gh


def heads_delta_macros(m: Macros, gh: dict, dirs: dict, out: dict) -> None:
    """XGBoost minus logistic regression, paired (same draws), own test sites, from the GH
    run's head_comparison.json (concat 2019-2021). Guards: the GH draws, and the delta point
    equal to the difference of the two heads' result files (1e-9)."""
    for p in MAIN3:
        run, pt = gh[p], PTOK[p]
        hc = hs = None
        if run is not None:
            hp = run.root / "head_comparison.json"
            hc, hs = load_json(hp), T.rel(hp)
            check_drop(hc, hs, list(run.get("class_drop", "classes")))
        m.group(
            f"Heads: XGBoost minus logistic regression, paired, {PNAME[p]}, own units (GH_{p})",
            srcs=[hs] if hs else [],
        )
        for w in WINS2:
            for s, st in SETS:
                blk = None
                if hc is not None:
                    blk = req(hc, "groups", "concat_2019-2021", "sets", s, "inputs", win_key(w),
                              "xgb_minus_lr", src=hs)  # fmt: skip
                    res = run.window("xgb", w)
                    fp = req(res.set(s), "bootstrap", "fingerprint", src=res.src)
                    if req(blk, "bootstrap", "fingerprint", src=hs) != fp:
                        raise ResultError(f"{hs}: {w} {s} draws are not those of the GH run")
                    if blk.get("same_composition") is not True:
                        raise ResultError(f"{hs}: {w} {s} xgb and lr units differ")
                for lvl, lt in (("pixel", "PixAuroc"), ("unit_mean", "SiteAuroc")):
                    v = None
                    if blk is not None:
                        v = _pc_req(req(blk, "delta", "threshold_free", lvl, "auroc", src=hs),
                                    hs, f"{w} {s} {lvl} xgb - lr")  # fmt: skip
                        x = out["heads"][p, "xgb", win_key(w), s, lvl]
                        y = out["heads"][p, "lr", win_key(w), s, lvl]
                        _close(v[0], x[0] - y[0], f"{w} {s} {lvl} xgb - lr", hs)
                    m.add_ci(f"Heads{pt}XgbMinusLr{lt}{st}{window_tok(*w)}", v, f_signed_auc)


def upper_section(m: Macros, src: Sources, gh: dict, out: dict) -> dict[str, RunV2 | None]:
    dirs = src.per_product("upper", MAIN3, "upper")
    gt = {p: (RunV2(d, f"GT4_{p}", src.drop) if d else None) for p, d in dirs.items()}
    same_holdout(
        {**{f"GH_{k}": v for k, v in gh.items()}, **{f"GT4_{k}": v for k, v in gt.items()}}
    )
    out["upper"] = {}
    for p in MAIN3:
        run, pt = gt[p], PTOK[p]
        m.group(
            f"2023-2025 target-window-only reference, {PNAME[p]} (GT4_{p}; gap vs GH_{p} on 2023-2025)",
            srcs=[str(x) for x in (dirs[p], src.section("heads")[p]) if x] if run else [],
        )
        if run is not None:
            fr = str(run.get("reference_shares", "xgb", "from"))
            if f"GH_{p}" not in fr:
                raise ResultError(f"{run.src}: matched-area reference {fr} is not GH_{p}")
        for h in HEADS3:
            res = run.window(h, LAST, train=[2023, 2024, 2025]) if run else None
            for s, st in SETS:
                for lvl, lt in (("pixel", "Pix"), ("unit_mean", "Site")):
                    v = tf(res, s, lvl) if res else None
                    m.add_ci(f"Upper{pt}{HEAD_TOKEN[h]}{lt}Auroc{st}", v, f_auc)
                    base = out["heads"].get((p, h, win_key(LAST), s, lvl))
                    gap = v[0] - base[0] if v and base else None
                    m.val(f"Upper{pt}{HEAD_TOKEN[h]}Gap{lt}{st}", gap, f_signed_auc)
                    out["upper"][p, h, s, lvl] = v
    return gt


def r5_section(m: Macros, src: Sources, gh: dict, gt: dict, out: dict) -> None:
    """R5 (scripts/supplement/r5_retrain_pairs.py): paired 95 % interval of the site-AUROC gap
    rqOneUpper<P>XgbGapSite<Set> (retrained on 2023-2025 minus the 2019-2021 model, both on
    2023-2025, own units). Guards: the R5 inputs are the configured GH / GT4 files with
    unchanged SHA256, both runs' site AUROC and interval and the draw fingerprint equal the
    files read here, and its delta equals the gap (1e-9)."""
    sec = src.section("r5")
    d = src.path_for("r5", sec) if sec is not None else None
    doc = s_ = None
    if d is not None:
        doc, s_ = load_json(d / "r5_result.json"), T.rel(d / "r5_result.json")
    for p in MAIN3:
        pt = PTOK[p]
        m.group(
            f"R5: paired interval of the 2023-2025 site-AUROC gap (retrained minus 2019-2021 "
            f"model), {PNAME[p]}, own units",
            srcs=[s_] if s_ else [],
        )
        blk = req(doc, "products", p, src=s_) if doc and gh.get(p) and gt.get(p) else None
        if blk is not None:
            ins = req(doc, "inputs", p, src=s_)
            for run_key, run in (("transferred", gh[p]), ("retrained", gt[p])):
                for kind in ("units", "json"):
                    f = Path(req(ins, run_key, kind, "path", src=s_))
                    if tail(f.parent if kind == "units" else f.parent.parent, 1) != tail(
                        run.root, 1
                    ):
                        raise ResultError(f"{s_}: {p} {run_key} {kind} is not from {run.root}")
                    if hashlib.sha256(f.read_bytes()).hexdigest() != ins[run_key][kind]["sha256"]:
                        raise ResultError(f"{s_}: {f} changed since R5 was run")
        for s, st in SETS:
            v = None
            if blk is not None:
                b = req(blk, s, src=s_)
                res_gh = gh[p].window("xgb", LAST)
                res_gt = gt[p].window("xgb", LAST, train=[2023, 2024, 2025])
                for key, res in (("transferred", res_gh), ("retrained", res_gt)):
                    fp = req(res.set(s), "bootstrap", "fingerprint", src=res.src)
                    if req(b, "draws_fingerprint", src=s_) != fp:
                        raise ResultError(f"{s_}: {p} {s} draws differ from {res.src}")
                    mine = (req(b, key, "point", src=s_), *req(b, key, "ci95", src=s_))
                    for x, y in zip(mine, tf(res, s, "unit_mean"), strict=True):
                        _close(x, y, f"{p} {s} {key} site AUROC", s_)
                dd = req(b, "retrained_minus_transferred", src=s_)
                v = (float(dd["delta"]), *map(float, dd["ci95"]))
                gap = out["upper"][p, "xgb", s, "unit_mean"][0]
                gap -= out["heads"][p, "xgb", win_key(LAST), s, "unit_mean"][0]
                _close(v[0], gap, f"{p} {s} delta (GT4 - GH)", s_)
                if bool(dd["excludes_zero"]) != (v[1] > 0 or v[2] < 0):
                    raise ResultError(f"{s_}: {p} {s} excludes_zero disagrees with the interval")
            out.setdefault("r5", {})[p, s] = v
            for suffix, i in (("Lo", 1), ("Hi", 2)):
                m.val(f"Upper{pt}XgbGapSite{st}{suffix}", v and v[i], f_signed_auc)
    r5_claim_guard(out.get("r5", {}))


def r5_claim_guard(r5: dict) -> None:
    """Appendix A states that the retrained-minus-transferred difference in site AUROC is largest
    for AEF and smallest for OlmoEarth on both sets and that all six intervals lie above zero.
    Refuses when that no longer holds; silent while a product is not available."""
    if len(r5) != len(MAIN3) * len(SETS) or any(v is None for v in r5.values()):
        return
    for s, _ in SETS:
        if not r5["aef", s][0] > r5["tessera", s][0] > r5["olmo", s][0]:
            raise ResultError(f"R5: {s} gap is not largest for AEF and smallest for OlmoEarth")
    if any(v[1] <= 0 for v in r5.values()):
        raise ResultError("R5: not every retrained-minus-transferred interval lies above zero")


def rq1_heads_table(out: dict, header: str) -> str:
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Pixel AUROC [95\% interval] per classifier, each product on its own test "
        r"sites, trained on 2019--2021. $\dagger$: the classifier used for the maps. Bold: "
        r"best classifier per product and column. Differences of a few thousandths lie "
        r"within the variation between classifier seeds (Section~\ref{sec:limitations}).}",
        r"\label{tab:v2-rq1-heads}",
        r"\setlength{\tabcolsep}{3pt}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Field sets} & \multicolumn{2}{c}{COLD-CI} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Product & Classifier & 2019--2021 & 2023--2025 & 2019--2021 & 2023--2025 \\",
        r"\midrule",
    ]
    for p in MAIN3:
        mh = out["heads"][p, "map_head"]
        best = {
            (s, w_): best_keys(
                {h: (out["heads"][p, h, win_key(w_), s, "pixel"] or [None])[0] for h in HEADS3},
                f_auc,
            )
            for s, _ in SETS
            for w_ in map(tuple, WINS2)
        }
        for h in HEADS3:
            cells = [
                PNAME[p] if h == HEADS3[0] else "",
                HEAD_NAME[h] + (r"$^\dagger$" if h == mh else ""),
            ]
            for s, _ in SETS:
                for w in WINS2:
                    v = out["heads"][p, h, win_key(w), s, "pixel"]
                    b = h in best[s, tuple(w)]
                    cells.append(T.f_auc_ci(v, bold=b, stacked=False) if v else "n/a")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


def _signed_auc_ci_cell(v: tuple[float, float, float]) -> str:
    """A paired AUROC difference with its 95% interval stacked below, signed."""
    ci = rf"{{\tiny[{f_signed_auc(v[1])}, {f_signed_auc(v[2])}]}}"
    return rf"\begin{{tabular}}[t]{{@{{}}r@{{}}}}{f_signed_auc(v[0])}\\[-2pt]{ci}\end{{tabular}}"


def rq1_upper_table(out: dict, header: str) -> str:
    """Site AUROC of the 2019-2021 models applied to 2019-2021 and to 2023-2025, of the models
    retrained on 2023-2025, and the paired R5 difference (retrained minus transferred, XGBoost
    only; out['r5'])."""
    r5 = out.get("r5", {})

    def stack(*rows: str) -> str:
        return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(rows) + r"\end{tabular}"

    applied_own = stack("Applied to", "2019--2021")
    trained = [
        stack("Trained", "2019--2021"),
        stack("Trained", "2019--2021"),
        stack("Trained", "2023--2025"),
        stack(r"Retrained $-$", "transferred"),
    ]
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Site AUROC [95\% interval] of the models trained on 2019--2021, applied to "
        r"2019--2021 and to 2023--2025, and of models trained on the same labels and the "
        r"embeddings of 2023--2025, applied to 2023--2025; own test sites per product. "
        r"Retrained minus transferred: paired difference between the two models applied to "
        r"2023--2025 (XGBoost only), scored on the same test sites and bootstrap draws. Bold: "
        r"best classifier per product and column. Differences up to "
        r"\rqOneSeedMaxRangeAllWindows{} lie within the variation between classifier seeds in "
        r"2023--2025 (Section~\ref{sec:limitations}).}",
        r"\label{tab:v2-rq1-upper}",
        r"\setlength{\tabcolsep}{3pt}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}llrrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Field sets} & \multicolumn{4}{c}{COLD-CI} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        " & & "
        + " & ".join([applied_own, r"\multicolumn{3}{c}{Applied to 2023--2025}"] * 2)
        + r" \\",
        r"\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(lr){7-7}\cmidrule(lr){8-10}",
        "Product & Classifier & " + " & ".join(trained * 2) + r" \\",
        r"\midrule",
    ]
    cols = ("own", "early", "late")  # trained 2019-2021 on 2019-2021 / on 2023-2025; retrained
    for p in MAIN3:

        def val(h: str, s: str, col: str, p=p) -> tuple[float, float, float] | None:
            if col == "own":
                return out["heads"][p, h, win_key(TRAIN), s, "unit_mean"]
            if col == "early":
                return out["heads"][p, h, win_key(LAST), s, "unit_mean"]
            return out["upper"][p, h, s, "unit_mean"]

        best = {
            (s, c): best_keys({h: (val(h, s, c) or [None])[0] for h in HEADS3}, f_auc)
            for s, _ in SETS
            for c in cols
        }
        for h in HEADS3:
            cells = [PNAME[p] if h == HEADS3[0] else "", HEAD_NAME[h]]
            for s, _ in SETS:
                cells += [
                    T.f_auc_ci(x, bold=h in best[s, c]) if x else "n/a"
                    for c in cols
                    for x in [val(h, s, c)]
                ]
                d = r5.get((p, s)) if h == "xgb" else None
                cells.append(_signed_auc_ci_cell(d) if d else ("n/a" if h == "xgb" else "--"))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- sensitivity (S, SU)


SENS = (("S", "S", "with mining sites, weighted"), ("SU", "Su", "with mining sites, unweighted"))


def sensitivity_section(m: Macros, src: Sources, out: dict) -> None:
    out["sens"] = {}
    primary = set(req(src.section("main", "pairs"), "primary", src=src.src))
    for key, tok, desc in SENS:
        dirs = src.per_product(key, PRODUCTS, "sensitivity", key, "runs")
        runs = {
            p: (RunV2(d, f"{key}_{p}", src.drop, with_mining=True) if d else None)
            for p, d in dirs.items()
        }
        same_holdout(runs)
        rob_rel = src.section("sensitivity", key, "robust")
        rob_dir = src.path_for(f"{key}_robust", rob_rel)
        rob = load_json(rob_dir / "robust_result.json")
        rs = T.rel(rob_dir / "robust_result.json")
        for prod, path in req(rob, "runs", src=rs).items():
            if dirs.get(prod) is None or tail(path) != tail(dirs[prod]):
                raise ResultError(f"{rs}: run {prod} is {path}, not the configured {key}_{prod}")
        m.group(f"Sensitivity {key} ({desc})", srcs=[*(str(d) for d in dirs.values() if d), rs])
        n_seen: dict[str, set] = {s: set() for s, _ in SETS}
        for p in PRODUCTS:
            run = runs[p]
            for w in WINS2:
                res = run.window("xgb", w) if run else None
                for s, st in SETS:
                    v = tf(res, s, "unit_mean") if res else None
                    m.add_ci(f"Sens{tok}{PTOK[p]}SiteAuroc{st}{window_tok(*w)}", v, f_auc)
                    out["sens"][key, p, win_key(w), s] = v
                    if res:
                        n_seen[s].add(
                            (
                                res.set(s)["composition"]["n_units"],
                                res.set(s)["bootstrap"]["n_cells"],
                            )
                        )
        for s, st in SETS:
            if len(n_seen[s]) > 1:
                raise ResultError(f"{key} runs differ in their {s} units {n_seen[s]}")
            n = next(iter(n_seen[s])) if n_seen[s] else None
            m.val(f"Sens{tok}NUnits{st}", n and n[0], f_int)
            m.val(f"Sens{tok}NCells{st}", n and n[1], f_int)
            out["sens"][key, "n", s] = n
        mine = check_holm(rob, rs, primary)
        for k, v in req(rob, "pairs", src=rs).items():
            a, b = k.split("-")
            r = req(v, "xgb", "window_2019-2021", "field_sets", "all", src=rs)
            ptk = f"Sens{tok}Pair{pair_tok(a, b)}"
            m.add(f"{ptk}Delta", f_signed_auc(float(r["delta"])))
            m.add(f"{ptk}Lo", f_signed_auc(float(r["pct95"][0])))
            m.add(f"{ptk}Hi", f_signed_auc(float(r["pct95"][1])))
            m.add(f"{ptk}P", f_p(float(r["p_boot"])))
            if k in mine:
                m.add(f"{ptk}PHolm", f_p(mine[k]))


def rq1_sensitivity_table(out: dict, header: str) -> str:
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Site AUROC [95\% interval] with the mining sites kept in training and "
        r"evaluation, with and without source weights, and the base models "
        r"(mining sites removed) for comparison. XGBoost trained on 2019--2021.}",
        r"\label{tab:v2-rq1-sensitivity}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.17\linewidth}lrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Field sets} & \multicolumn{2}{c}{COLD-CI} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Variant & Product & 2019--2021 & 2023--2025 & 2019--2021 & 2023--2025 \\",
        r"\midrule",
    ]
    blocks = [("G", "Mining sites out (base models)")] + [(k, d) for k, _, d in SENS]
    for key, desc in blocks:
        for p in PRODUCTS:
            cells = [desc if p == PRODUCTS[0] else "", PNAME[p]]
            for s, _ in SETS:
                for w in WINS2:
                    v = (
                        out["main_rows"][p, win_key(w)][s]
                        if key == "G"
                        else out["sens"][key, p, win_key(w), s]
                    )
                    cells.append(T.f_auc_ci(v) if v else "n/a")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- RQ3 transfer (XG)


def _x_guard(doc: dict, s_: str, src: Sources, gh_run: RunV2 | None) -> None:
    check_drop(doc, s_, src.drop)
    if req(doc, "data_paths", "drop_classes", src=s_) != src.drop:
        raise ResultError(f"{s_}: data_paths.drop_classes is not {src.drop}")
    if gh_run is not None and norm_run(req(doc, "b1_run", src=s_)) != norm_run(gh_run.get("run")):
        raise ResultError(f"{s_}: base run {doc['b1_run']} is not the GH run {gh_run.get('run')}")


def rq3_section(m: Macros, src: Sources, gh: dict, out: dict, tables: Path) -> None:
    import pandas as pd

    dirs = src.per_product("rq3", MAIN3, "rq3")
    out["rq3"] = {}
    ladder_rows = []
    for p in MAIN3:
        pt = PTOK[p]
        d = dirs[p]
        x2 = s_ = None
        if d is not None:
            x2 = load_json(d / "x2_result.json")
            s_ = T.rel(d / "x2_result.json")
            _x_guard(x2, s_, src, gh.get(p))
        m.group(
            f"RQ3 transfer, {PNAME[p]} (XG_{p}), xgb", prefix="rqThree", srcs=[s_] if s_ else []
        )
        cfgs = req(x2, "configs", src=s_) if x2 else {}
        for cfg, ct in RQ3_CFGS:
            c = req(cfgs, f"{cfg}:xgb", src=s_) if x2 else None
            m.val(
                f"{pt}{ct}XgbWeightMode",
                c and (c.get("weight_mode") or "b1-shares"),
                lambda x: x.replace("_", " "),
            )
            m.val(f"{pt}{ct}XgbTStar", c and c["t_star"], lambda x: f"{x:.3f}")
            m.val(f"{pt}{ct}XgbNRows", c and c["n_rows"], f_int)
            for w in WINS2:
                wk = f"{w[0]}-{w[-1]}"
                wt = window_tok(*w)
                sets = req(c, "windows", wk, "sets", src=s_) if c else None
                if sets:
                    check_no_class({k: v["summary"] for k, v in sets.items()}, s_, src.drop)
                for sname, stk in RQ3_SETS:
                    sm = req(sets, sname, "summary", src=s_) if sets else None
                    m.add_ci(f"{pt}{ct}Xgb{wt}{stk}Auroc", sm and sm_tf(sm, s_, "pixel"), f_auc)
                    site = sm and sm_tf(sm, s_, "unit_mean")
                    m.add_ci(f"{pt}{ct}Xgb{wt}{stk}SiteAuroc", site, f_auc)
                    out.setdefault("rq3_site", {})[p, cfg, wk, sname] = site
                    for op, ot in OPS:
                        for metric, mt in (("recall", "Det"), ("fpr", "Com")):
                            v = T._sm_rate(sm, op, metric, s_) if sm else None
                            m.add_ci(f"{pt}{ct}Xgb{wt}{stk}{mt}{ot}", v, f_pct_tex)
                            out["rq3"][p, cfg, wk, sname, op, metric] = v
                gh_sm = req(sets, "ghana", "summary", src=s_) if sets else None
                for cls in RQ3_CLASSES:
                    for op, ot in OPS:
                        v = T._sm_class(gh_sm, op, cls, s_) if gh_sm else None
                        m.add_ci(f"{pt}{ct}Xgb{wt}Cls{T.class_tok(cls)}{ot}", v, f_pct_tex)
                        if op == "matched_area":  # supplement table rq3_classes
                            out.setdefault("rq3_cls", {})[p, cfg, wk, cls] = v
                if gh_sm and cfg in RQ3_CFG_LABEL:  # composition checked by the S table
                    out.setdefault("rq3_cls_sm", {})[p, cfg, wk] = (gh_sm, s_)
        # ladder (Ghana held-out set), rung means over the cell seeds
        for w in WINS2:
            wk = f"{w[0]}-{w[-1]}"
            for op, ot in OPS:
                pts = {}
                if x2:
                    if "ladder_0:xgb" not in cfgs:
                        raise ResultError(f"{s_}: no ladder_0 (the f = 0 rung)")
                    pts, _ref = T.ladder_points(x2, s_, "xgb", wk, op)
                    if op == "matched_area":  # the ends of the series vs the 2x2 models
                        ends = out.setdefault("rq3_ladder_ends", {})
                        for f, cfg in ((0.0, "civ"), (1.0, "all")):
                            if len(pts.get(f) or []) != 1:
                                raise ResultError(f"{s_}: ladder rung {f} {wk} is not one fit")
                            for col, metric in ((0, "recall"), (1, "fpr")):
                                r = out["rq3"].get((p, cfg, wk, "ghana", op, metric))
                                if r is None:
                                    raise ResultError(f"{s_}: no {cfg} {metric} {wk} at {op}")
                                ends[p, f, wk, metric] = pts[f][0][col] - r[0]
                for f, rt in RUNGS:
                    vals = pts.get(f) if x2 else None
                    if x2 and not vals:
                        raise ResultError(f"{s_}: no ladder rung {f} for xgb {wk}")
                    for col, mt in ((0, "Det"), (1, "Com")):
                        base = f"{pt}Ladder{rt}Xgb{window_tok(*w)}{mt}{ot}"
                        xs = [v[col] for v in vals] if vals else None
                        if xs:
                            out.setdefault("rq3_ladder_mean", {})[p, f, wk, op, mt] = sum(xs) / len(
                                xs
                            )
                        m.val(f"{base}Mean", xs and sum(xs) / len(xs), f_pct_tex)
                        m.val(f"{base}Min", xs and min(xs), f_pct_tex)
                        m.val(f"{base}Max", xs and max(xs), f_pct_tex)
                        m.val(f"{base}NSeeds", xs and len(xs), str)
        # blocks holding the surveyed non-cocoa Ghana test sites (y = 0), from the saved site
        # tables of the three label sets (one count, refused otherwise)
        nc_seen: set[tuple[int, int]] = set()
        for cfg in RQ3_CFG_LABEL if x2 else ():
            for w in WINS2:
                up = d / f"units_{cfg}_xgb_{w[0]}-{w[-1]}.parquet"
                if not up.is_file():
                    raise ResultError(f"{s_}: site table {up.name} missing")
                u = pd.read_parquet(up, columns=["set", "y", "cell"])
                u = u[(u["set"] == "ghana") & (u["y"] == 0)]
                nc_seen.add((len(u), int(u["cell"].nunique())))
        if len(nc_seen) > 1:
            raise ResultError(f"{s_}: non-cocoa Ghana sites differ across label sets {nc_seen}")
        nc = next(iter(nc_seen)) if nc_seen else None
        out.setdefault("rq3_nc", {})[p] = nc
        m.val(f"{pt}GhanaNonCocoaNSites", nc and nc[0], f_int)
        m.val(f"{pt}GhanaNonCocoaNCells", nc and nc[1], f_int)
        # ladder site AUROC on the Ghana held-out set: mean and range over the block draws
        for w in WINS2:
            wk = f"{w[0]}-{w[-1]}"
            site_pts: dict[float, list[float]] = {}
            for key, c in cfgs.items() if x2 else ():
                cfg, head = key.split(":")
                if head != "xgb" or not cfg.startswith("ladder_"):
                    continue
                f = float(req(c, "ghana_cell_fraction", src=s_))
                sm = req(c, "windows", wk, "sets", "ghana", "summary", src=s_)
                v = sm_tf(sm, s_, "unit_mean")
                if v is None:
                    raise ResultError(f"{s_}: {key} {wk} Ghana site AUROC is null")
                site_pts.setdefault(f, []).append(v[0])
            for f, rt in RUNGS:
                xs = site_pts.get(f) if x2 else None
                if x2 and not xs:
                    raise ResultError(f"{s_}: no ladder rung {f} for xgb {wk} (site AUROC)")
                base = f"{pt}Ladder{rt}Xgb{window_tok(*w)}SiteAuroc"
                m.val(f"{base}Mean", xs and sum(xs) / len(xs), f_auc)
                m.val(f"{base}Min", xs and min(xs), f_auc)
                m.val(f"{base}Max", xs and max(xs), f_auc)
                m.val(f"{base}NSeeds", xs and len(xs), str)
        if x2:
            for key, c in sorted(cfgs.items()):
                cfg, head = key.split(":")
                if not (cfg.startswith("ladder_") or cfg == "all"):
                    continue
                f = 1.0 if cfg == "all" else float(c["ghana_cell_fraction"])
                for wk in (f"{w[0]}-{w[-1]}" for w in WINS2):
                    sm = c["windows"][wk]["sets"]["ghana"]["summary"]
                    for op, _ in OPS:
                        ladder_rows.append(
                            {
                                "product": p,
                                "head": head,
                                "config": cfg,
                                "weight_mode": c.get("weight_mode") or "b1-shares",
                                "window": wk,
                                "threshold": op,
                                "ghana_fraction": f,
                                "base_model": cfg == "all",
                                "seed": cfg.rsplit("_s", 1)[1] if "_s" in cfg else "",
                                "det": T._sm_rate(sm, op, "recall", s_)[0],
                                "fpr": T._sm_rate(sm, op, "fpr", s_)[0],
                                "auroc_pixel": (sm_tf(sm, s_, "pixel") or [None])[0],
                            }
                        )
    # Ghana farm detection at the own matched-area share, 2019-2021, over the three products
    m.group(
        "RQ3 Ghana detection rate (matched area, 2019-2021), min and max over AEF, TESSERA, "
        "OlmoEarth",
        prefix="rqThree",
        srcs=[T.rel(d / "x2_result.json") for d in dirs.values() if d],
    )
    for cfg, ct in (("civ", "Civ"), ("all", "All")):
        vs = [
            out["rq3"].get((p, cfg, "2019-2021", "ghana", "matched_area", "recall")) for p in MAIN3
        ]
        mm = {}
        for stat, f in (("Min", min), ("Max", max)):
            mm[stat] = None if None in vs else f(v[0] for v in vs)
            m.val(f"{ct}Xgb{window_tok(*TRAIN)}GhanaDetMa{stat}", mm[stat], f_pct_tex)
        # main.tex highlight H4 prints AllMin alone, which is right only while min = max
        if cfg == "all" and None not in vs and f_pct_tex(mm["Min"]) != f_pct_tex(mm["Max"]):
            raise ResultError("highlight H4 prints AllMin only; use a range")
    # main text (App. C review CD-C5, 2026-12-16): "a quarter of the Ghana training blocks
    # already gives <min> to <max>" (mean detection over the draws, over the three products)
    lm = out.get("rq3_ladder_mean") or {}
    q = [lm.get((p, 0.25, "2019-2021", "matched_area", "Det")) for p in MAIN3]
    for stat, f in (("Min", min), ("Max", max)):
        m.val(
            f"LadderTwentyFiveXgb{window_tok(*TRAIN)}DetMaMean{stat}",
            None if None in q else f(q),
            f_pct_tex,
        )
    # App. C (review CD-F4): the first and last steps of the series differ from the Ivorian-only
    # and the base model by at most <max> percentage points in detection and false-positive
    # rate on the Ghana set at the area-matched threshold, both windows, every product
    ends = out.get("rq3_ladder_ends") or {}
    m.group(
        "RQ3 ladder ends: largest |first step minus Ivorian-only model| and |last step minus "
        "base model|, Ghana detection and false-positive rate at the area-matched threshold, "
        "both windows, three products, percentage points",
        prefix="rqThree",
        srcs=[T.rel(d / "x2_result.json") for d in dirs.values() if d],
    )
    full = len(ends) == len(MAIN3) * 2 * len(WINS2) * 2
    m.val(
        "LadderEndsMaxAbsDiff",
        max(abs(v) for v in ends.values()) if full else None,
        lambda x: f"{100.0 * x:.1f}",
    )
    path = tables / "rq3_ladder.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        cols = [
            "product",
            "head",
            "config",
            "weight_mode",
            "window",
            "threshold",
            "ghana_fraction",
            "base_model",
            "seed",
            "det",
            "fpr",
            "auroc_pixel",
        ]
        w_ = csv.DictWriter(fh, fieldnames=cols)
        w_.writeheader()
        w_.writerows(ladder_rows)
    out["files"]["tables_v2/rq3_ladder.csv"] = ([str(d) for d in dirs.values() if d], path)
    out["rq3_srcs"] = [T.rel(d / "x2_result.json") for d in dirs.values() if d]


RQ3_CLS_LABEL = RQ3_CFG_LABEL  # the row labels of rq3_table (App. C review CD-W5)


def rq3_classes_table(out: dict, header: str) -> str:
    """Supplement: surveyed non-cocoa Ghana sites called cocoa per class (the
    rqThree<P><Cfg>Xgb<Win>Cls<Class>Ma macros), three products, three label sets, both
    windows, each product's own test sites at its own matched-area share. Refuses when a
    product's Ghana test sites differ between label sets or windows."""
    vals = out.get("rq3_cls") or {}
    seen_by: dict[str, set] = {}
    for (p, _cfg, _wk), (sm, s_) in (out.get("rq3_cls_sm") or {}).items():
        gc = req(sm, "composition", src=s_)
        seen_by.setdefault(p, set()).add(
            (
                req(gc, "n_units", src=s_),
                req(gc, "n_cells", src=s_),
                tuple(req(gc, "by_class", c, "n_units", src=s_) for c in RQ3_CLASSES),
            )
        )
    ns: dict[str, tuple] = {}
    for p, seen in seen_by.items():
        if len(seen) != 1:
            raise ResultError(f"RQ3 classes: {PNAME[p]} Ghana test sites differ: {seen}")
        ns[p] = next(iter(seen))
        nc = (out.get("rq3_nc") or {}).get(p)
        if nc is None or nc[0] != sum(ns[p][2]):
            raise ResultError(f"RQ3 classes: {PNAME[p]} non-cocoa sites {nc} != class counts")

    def cell(v: tuple | None) -> str:
        if v is None:
            return "n/a"
        return rf"{f_pct(v[0])} {{\tiny[{f_pct(v[1])}, {f_pct(v[2])}]}}"

    n_txt = "; ".join(
        f"{PNAME[p]} "
        + ", ".join(
            f"{f_int(n)} {GHANA_CLASS_LABEL[c].lower()}"
            for c, n in zip(RQ3_CLASSES, ns[p][2], strict=True)
        )
        + f" sites in {f_int(out['rq3_nc'][p][1])} blocks"
        for p in MAIN3
        if p in ns
    )
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\caption{Surveyed non-cocoa sites of Ghana called cocoa per class, by the labels the model "
        r"was trained on: share of the sites in \% [95\% interval], XGBoost trained on "
        r"2019--2021 and applied to 2019--2021 and, without retraining, to 2023--2025, at the "
        r"area-matched threshold with each product's own target share (the mapped cocoa area of "
        r"the 2019--2021 base model of the product). Test sites: each product's own surveyed "
        r"non-cocoa test sites of Ghana ("
        + (n_txt or "n/a")
        + r"). A surveyed site is called cocoa by the mean probability of its pixels. "
        r"Percentile intervals from the cluster bootstrap over the held-out blocks.}",
        r"\label{tab:v2-rq3-classes}",
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.13\linewidth}"
        + "rr" * len(RQ3_CLASSES)
        + r"@{}}",
        r"\toprule",
        " & & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{GHANA_CLASS_LABEL[c]}}}" for c in RQ3_CLASSES)
        + r" \\",
        "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(RQ3_CLASSES))),
        "Product & Labels from & "
        + " & ".join("2019--2021 & 2023--2025" for _ in RQ3_CLASSES)
        + r" \\",
        r"\midrule",
    ]
    for i, p in enumerate(MAIN3):
        if i:
            lines.append(r"\midrule")
        for j, cfg in enumerate(RQ3_CFG_LABEL):
            cells = [PNAME[p] if j == 0 else "", RQ3_CLS_LABEL[cfg]]
            cells += [
                cell(vals.get((p, cfg, f"{w[0]}-{w[-1]}", c))) for c in RQ3_CLASSES for w in WINS2
            ]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


RQ3_SEED_KEY = {"civ": "rq3|{p}|civ:xgb", "ghana": "rq3|{p}|ghana:xgb", "all": "rq4|{p}|base"}


def rq3_seed_ties(out: dict, p: str, wk: str, s: str, pts: dict) -> set:
    """Configs whose site AUROC over classifier seeds 0-2 overlaps that of the best config
    (bolded with it in rq3_table), where the seed file has all three configs for this window
    and test set (the base model's seeds are the RQ4 base refits, sets field_sets and coldci
    only). Guard: seed 0 equals the value the table prints for each config."""
    if s != "coldci":  # the caption bolds seed ties on the COLD-CI test sites only
        return set()
    sv = out.get("seed_values") or {}
    keys = {c: f"{RQ3_SEED_KEY[c].format(p=p)}|{wk}|{s}|site_auroc" for c in pts}
    if any(k not in sv for k in keys.values()) or any(v is None for v in pts.values()):
        return set()
    for c, k in keys.items():
        if abs(sv[k][0] - pts[c]) > 1e-9:
            raise ResultError(f"seed 0 of {k} ({sv[k][0]}) is not the table value {pts[c]}")
    top = max(pts, key=lambda c: pts[c])
    lo, hi = min(sv[keys[top]]), max(sv[keys[top]])
    return {c for c, k in keys.items() if min(sv[k]) <= hi and max(sv[k]) >= lo}


def rq3_table(out: dict, header: str) -> str:
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Transfer between the countries, XGBoost trained on 2019--2021 with "
        r"labels from C\^ote d'Ivoire only, labels from Ghana only, or both, at the area-matched "
        r"threshold that gives each model the mapped cocoa area of the 2019--2021 base model of "
        r"its product: detection rate (DR) and false-positive rate (FPR), \% of test sites; "
        r"site AUROC [95\% interval] on the Ghana test sites (Ghana farms and the surveyed "
        r"non-cocoa sites) and on the COLD-CI test sites. Bold: the training labels with the "
        r"highest site AUROC per product and column and, on the COLD-CI test sites, also every "
        r"model whose range of site AUROC over classifier seeds 0--2 overlaps that of the best; "
        r"detection and false-positive rates are not marked. In 2023--2025 some "
        r"differences lie within the variation between classifier seeds, which reaches "
        r"\rqSeedsThreeSiteAurocRange{} in site AUROC (Section~\ref{sec:limitations}).}",
        r"\label{tab:v2-rq3-transfer}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}ll" + "r" * 12 + r"@{}}",
        r"\toprule",
        r" & & \multicolumn{6}{c}{Applied to 2019--2021} & \multicolumn{6}{c}{Applied to 2023--2025} \\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
        r" & & \multicolumn{3}{c}{Ghana} & \multicolumn{3}{c}{COLD-CI} & \multicolumn{3}{c}{Ghana} & \multicolumn{3}{c}{COLD-CI} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}",
        r"Product & Training labels"
        + r" & \begin{tabular}[b]{@{}c@{}}Site\\AUROC\end{tabular} & DR & FPR" * 4
        + r" \\",
        r"\midrule",
    ]
    cfgs = ("civ", "ghana", "all")

    def site(p: str, cfg: str, wk: str, s: str) -> tuple[float, float, float] | None:
        return out.get("rq3_site", {}).get((p, cfg, wk, s))

    def rate(p: str, cfg: str, wk: str, s: str, metric: str) -> tuple[float, float, float] | None:
        return out["rq3"].get((p, cfg, wk, s, "matched_area", metric))

    for p in MAIN3:
        best = {}  # per column: the best training labels of the product
        for wk in (f"{w[0]}-{w[-1]}" for w in WINS2):
            for s in ("ghana", "coldci"):
                pts = {c: (site(p, c, wk, s) or [None])[0] for c in cfgs}
                best[wk, s, "auc"] = best_keys(pts, f_auc) | rq3_seed_ties(out, p, wk, s, pts)
                # rates are not bolded: point differences of 1-2 percentage points, intervals
                # of about +-12 and seed ranges up to rqSeedsThreeRateRange (App. C review
                # CD-D3, 2026-12-16)
        for cfg in cfgs:
            cells = [PNAME[p] if cfg == "civ" else "", RQ3_CFG_LABEL[cfg]]
            for w in WINS2:
                wk = f"{w[0]}-{w[-1]}"
                for s in ("ghana", "coldci"):
                    v = site(p, cfg, wk, s)
                    cells.append(T.f_auc_ci(v, bold=cfg in best[wk, s, "auc"]) if v else "n/a")
                    for metric in ("recall", "fpr"):
                        v = rate(p, cfg, wk, s, metric)
                        cells.append(f_pct(v[0]) if v else "n/a")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- dot-plot figures

# figures set at the text width of main.tex (elsarticle preprint, 12pt: 390 pt, 13.8 cm) with
# 9 pt type; product colours of fig_curves_v2.py and o1_curves.py (PRODUCT_COLORS)
FIG_TEXT_W = 390 / 72.27
FIG_RC = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
}
RQ3_FIGURE = "rq3_transfer.pdf"
KAL_DIFF_FIGURE = "kalischek_diff.pdf"
RQ3_FIG_CFG = {  # top to bottom
    "civ": "C\u00f4te d'Ivoire only",
    "ghana": "Ghana only",
    "all": "Both countries\n(base model)",
}


def _save_figure(fig: Any, out: dict, figures: Path, name: str, srcs: list[str]) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    dest = figures / name
    fig.savefig(dest, bbox_inches="tight", pad_inches=0.01, metadata={"CreationDate": None})
    out["figures"][f"{figures.name}/{name}"] = (
        srcs,
        dest,
        hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


def _hbar(ax: Any, v: tuple[float, float, float], y: float, scale: float, **kw: Any) -> None:
    """A point with its 95% interval as a horizontal error bar."""
    x, lo, hi = (scale * t for t in v)
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], capsize=0, elinewidth=1.2, **kw)


def rq3_transfer_figure(out: dict, figures: Path) -> None:
    """Figure rq3_transfer.pdf, the data of Table tab:v2-rq3-transfer: per window (rows), the
    detection rate on the Ghana farms and the false-positive rate on the surveyed non-cocoa
    sites of Ghana at the area-matched threshold, and the site AUROC on the COLD-CI test
    sites, each with its 95% interval, for the three training-label sets (y axis) and the
    products (colours)."""
    srcs = out.get("rq3_srcs") or []
    if not srcs:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import o1_curves as oc

    cols = (
        ("ghana", "recall", "Detection rate,\nGhana farms (%)"),
        ("ghana", "fpr", "False-positive rate,\nGhana (%)"),
        ("coldci", "auroc", "Site AUROC,\nCOLD-CI set"),
    )
    dy = {p: 0.24 * (k - 1) for k, p in enumerate(MAIN3)}
    with plt.rc_context(FIG_RC):
        fig, axes = plt.subplots(
            2, 3, figsize=(FIG_TEXT_W, 4.4), sharey=True, sharex="col", layout="constrained"
        )
        for i, w in enumerate(WINS2):
            wk = f"{w[0]}-{w[-1]}"
            for j, (st, metric, title) in enumerate(cols):
                ax = axes[i, j]
                for r, cfg in enumerate(RQ3_FIG_CFG):
                    for p in MAIN3:
                        v = (
                            out.get("rq3_site", {}).get((p, cfg, wk, st))
                            if metric == "auroc"
                            else out["rq3"].get((p, cfg, wk, st, "matched_area", metric))
                        )
                        if not v:
                            continue
                        _hbar(
                            ax,
                            v,
                            r + dy[p],
                            1 if metric == "auroc" else 100,
                            fmt="o",
                            ms=4.5,
                            color=oc.PRODUCT_COLORS[PNAME[p]],
                            label=PNAME[p] if (i, j, r) == (0, 0, 0) else None,
                        )
                for r in (0.5, 1.5):
                    ax.axhline(r, color=oc.GRID_C, lw=0.8)
                ax.grid(axis="x", color=oc.GRID_C, lw=0.6)
                ax.set_axisbelow(True)
                ax.set_ylim(2.5, -0.5)
                ax.margins(x=0.08)
                ax.tick_params(axis="y", length=0)
                if i == 0:
                    ax.set_title(title)
            axes[i, 0].set_yticks(range(len(RQ3_FIG_CFG)), list(RQ3_FIG_CFG.values()))
            axes[i, 0].set_ylabel(f"Applied to {w[0]}\u2013{w[-1]}")
        fig.legend(loc="outside lower center", ncol=3, frameon=False)
        _save_figure(fig, out, figures, RQ3_FIGURE, srcs)
        plt.close(fig)


# ------------------------------------------- RQ3 / U1 detection rate at a fixed false-positive rate

FIXED_FPR = 0.10  # site false-positive rate at which the detection rate is read
FIXED_FPR_TOK = "DetAtFprTen"
FIXED_FPR_CFGS = (
    ("civ", "Civ"),
    ("ghana", "Ghana"),
    ("all", "All"),
    ("ladder_0", "LadderZero"),
    ("ladder_100_s0", "LadderHundred"),
)
FIXED_FPR_PAIRS = (  # (a, b, token): a minus b, same sites, same draws
    ("all", "civ", "AllMinusCiv"),
    ("ladder_100_s0", "ladder_0", "LadderHundredMinusZero"),
)
FIXED_FPR_COLS = [
    "product",
    "window",
    "set",
    "config",
    "minus_config",
    "ghana_fraction",
    "seed",
    "metric",
    "value",
    "lo",
    "hi",
    "threshold",
    "fpr_at_threshold",
    "frac_draws_le0",
    "n_pos",
    "n_neg",
    "n_cells",
    "draws_fingerprint",
]


def _site_table(path: Path, set_key: str) -> Any:
    """Held-out sites of one set from a units parquet (x2_transfer / u1_yearly_update), sorted
    by unit_id (one row per site, refused otherwise)."""
    import pandas as pd

    if not path.is_file():
        raise ResultError(f"site table {path} missing")
    u = pd.read_parquet(path, columns=["set", "unit_id", "y", "cell", "mean_prob"])
    u = u[u["set"] == set_key]
    if u.empty or u["unit_id"].duplicated().any():
        raise ResultError(f"{T.rel(path)}: set {set_key} is empty or repeats a unit_id")
    return u.sort_values("unit_id", kind="stable").reset_index(drop=True)


def _same_sites(a: Any, b: Any, what: str) -> None:
    cols = ["unit_id", "y", "cell"]
    if not a[cols].astype(str).equals(b[cols].astype(str)):
        raise ResultError(f"{what}: the held-out sites (unit_id, y, cell) differ")


def det_at_fpr(
    score: np.ndarray, y: np.ndarray, cidx: np.ndarray, weights: np.ndarray, target: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per weight row (B x n_cells): the site detection rate at the lowest threshold of the
    O1 grid (0, 0.001, ..., 1; o1_curves.THR) whose site false-positive rate is at most
    `target`, with that threshold and its false-positive rate. A site is called cocoa when its
    mean probability is >= t (o1_curves.rate_curves). The mirror of the O1 'FPR at a recall
    level' (highest grid t whose recall reaches the level). NaN where no grid t qualifies."""
    import o1_curves

    rc = o1_curves.rate_curves(score, y, cidx, weights)
    rec, fpr = rc["recall"], rc["fpr"]
    if rec is None or fpr is None:
        raise ResultError("detection rate at a fixed FPR needs cocoa and non-cocoa sites")
    ok = fpr <= target + 1e-12  # FPR is non-increasing in t: the qualifying t are a suffix
    has = ok.any(axis=1)
    j = np.argmax(ok, axis=1)
    det = np.where(has, np.take_along_axis(rec, j[:, None], axis=1)[:, 0], np.nan)
    f = np.where(has, np.take_along_axis(fpr, j[:, None], axis=1)[:, 0], np.nan)
    t = np.where(has, o1_curves.THR[j], np.nan)
    return det, t, f


def _site_auroc(score: np.ndarray, y: np.ndarray, cidx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Site AUROC per weight row, as rq1_eval's unit_mean block (compass_eval.weighted_metrics)."""
    import compass_eval as ce

    return ce.weighted_metrics(score, None, y.astype(np.int8), cidx, w, rank=True)["auroc"]


@dataclass
class _Scored:
    """One model on one set: point, interval and replicates of a metric, same draws."""

    pt: float
    lo: float
    hi: float
    reps: np.ndarray
    thr: float | None = None
    fpr: float | None = None


def _score_sites(tab: Any, draws: Any, metric: str, what: str) -> _Scored:
    import compass_eval as ce

    cidx = np.searchsorted(draws.cells, tab["cell"].astype(str).to_numpy())
    if not np.array_equal(
        draws.cells[np.minimum(cidx, draws.cells.size - 1)], tab["cell"].astype(str).to_numpy()
    ):
        raise ResultError(f"{what}: cells outside the draws")
    score = tab["mean_prob"].to_numpy(np.float64)
    y = tab["y"].to_numpy().astype(int)
    ones = np.ones((1, draws.cells.size), dtype=draws.weights.dtype)
    if metric == "auroc":
        pt = float(_site_auroc(score, y, cidx, ones)[0])
        reps = _site_auroc(score, y, cidx, draws.weights)
        lo, hi = ce._ci(reps)
        return _Scored(pt, float(lo), float(hi), reps)
    d, t, f = det_at_fpr(score, y, cidx, ones, FIXED_FPR)
    reps, _, _ = det_at_fpr(score, y, cidx, draws.weights, FIXED_FPR)
    if np.isnan(d[0]) or np.isnan(reps).any():
        raise ResultError(f"{what}: no grid threshold reaches a site FPR of {FIXED_FPR}")
    lo, hi = ce._ci(reps)
    return _Scored(float(d[0]), float(lo), float(hi), reps, float(t[0]), float(f[0]))


def _paired(a: _Scored, b: _Scored) -> tuple[tuple[float, float, float], float]:
    """a minus b: (delta, lo, hi) from the per-draw differences, and the share of draws <= 0."""
    import compass_eval as ce

    d = a.reps - b.reps
    lo, hi = ce._ci(d)
    return (a.pt - b.pt, float(lo), float(hi)), float(np.mean(d <= 0))


def _check_stored_auroc(tab: Any, draws: Any, sm: dict, s_: str, what: str) -> None:
    """The site table reproduces the stored unit_mean site AUROC (point) of its result JSON."""
    cidx = np.searchsorted(draws.cells, tab["cell"].astype(str).to_numpy())
    ones = np.ones((1, draws.cells.size), dtype=draws.weights.dtype)
    pt = float(
        _site_auroc(tab["mean_prob"].to_numpy(np.float64), tab["y"].to_numpy(), cidx, ones)[0]
    )
    _close(pt, req(sm, "threshold_free", "unit_mean", "point", "auroc", src=s_), what, s_)


def _csv_row(p: str, wk: str, s: str, cfg: str, metric: str, v: _Scored | None = None,
             **kw: Any) -> dict:  # fmt: skip
    row = dict.fromkeys(FIXED_FPR_COLS, "")
    row.update(product=p, window=wk, set=s, config=cfg, metric=metric)
    if v is not None:
        row.update(value=v.pt, lo=v.lo, hi=v.hi, threshold=v.thr, fpr_at_threshold=v.fpr)
    row.update(kw)
    return row


def rq3_fixed_fpr_section(m: Macros, src: Sources, out: dict, tables: Path) -> None:
    """RQ3 (XG runs): site detection rate at a fixed 10 % site false-positive rate, from the
    saved per-site predictions (units_<config>_xgb_<window>.parquet), every site scored by its
    mean probability (as the O1 curves). Cluster bootstrap over the held-out H3 blocks with the
    draws of the run (compass_eval.make_draws on the set's cells, n_draws and seed of
    x2_result.json, fingerprint checked against every config); paired differences on the same
    draws and sites. Ladder rungs: mean, min and max over the cell seeds (as the other ladder
    macros). Also the training-row counts behind the 100 % ladder step. Writes
    tables_v2/rq3_fixed_fpr.csv."""
    import compass_eval as ce

    dirs = src.per_product("rq3", MAIN3, "rq3")
    rows: list[dict] = []
    csv_srcs: list[str] = []
    for p in MAIN3:
        pt, d = PTOK[p], dirs[p]
        x2 = s_ = None
        if d is not None:
            x2, s_ = load_json(d / "x2_result.json"), T.rel(d / "x2_result.json")
            csv_srcs.append(str(d))
        cfgs = req(x2, "configs", src=s_) if x2 else {}
        ladder = sorted(
            k.split(":")[0] for k in cfgs if k.endswith(":xgb") and k.startswith("ladder_")
        )
        names = list(dict.fromkeys([c for c, _ in FIXED_FPR_CFGS] + ladder))
        m.group(
            f"RQ3 detection rate at a fixed {FIXED_FPR:.0%} site false-positive rate, "
            f"{PNAME[p]} (XG_{p}), xgb: every site called by its mean probability (as the O1 "
            "curves), lowest O1 grid threshold with site FPR <= 10 %; paired differences on "
            "the same sites and draws",
            prefix="rqThree",
            srcs=([s_] + [T.rel(d / f"units_{c}_xgb_{w[0]}-{w[-1]}.parquet") for c in names
                          for w in WINS2]) if x2 else [],
        )  # fmt: skip
        if x2:
            bs = req(x2, "bootstrap", src=s_)
            n_draws, seed = int(req(bs, "n_draws", src=s_)), int(req(bs, "seed", src=s_))
        ladder_pts: dict[tuple[str, float], list[float]] = {}
        for w in WINS2:
            wk, wt = f"{w[0]}-{w[-1]}", window_tok(*w)
            for sname, stk in RQ3_SETS:
                sc: dict[str, _Scored] = {}
                if x2:
                    tabs = {c: _site_table(d / f"units_{c}_xgb_{wk}.parquet", sname) for c in names}
                    ref = tabs[names[0]]
                    draws = ce.make_draws(ref["cell"].astype(str), n_draws, seed)
                    for c, tab in tabs.items():
                        what = f"{s_}: {c} {wk} {sname}"
                        _same_sites(tab, ref, what)
                        sm = req(cfgs, f"{c}:xgb", "windows", wk, "sets", sname, "summary", src=s_)
                        if req(sm, "bootstrap", "fingerprint", src=s_) != draws.fingerprint:
                            raise ResultError(f"{what}: stored draws differ from the rebuilt ones")
                        _check_stored_auroc(tab, draws, sm, s_, f"{what} site AUROC")
                        sc[c] = _score_sites(tab, draws, "det", what)
                        out.setdefault("rq3_fixed_fpr", {})[p, c, wk, sname] = sc[c].pt
                        cfg_c = cfgs[f"{c}:xgb"]
                        frac = cfg_c.get("ghana_cell_fraction")
                        rows.append(
                            _csv_row(
                                p, wk, sname, c, "det_at_fpr10", sc[c],
                                ghana_fraction="" if frac is None else float(frac),
                                seed=c.rsplit("_s", 1)[1] if "_s" in c else "",
                                n_pos=int(ref["y"].sum()), n_neg=int((ref["y"] == 0).sum()),
                                n_cells=int(draws.cells.size),
                                draws_fingerprint=draws.fingerprint,
                            )
                        )  # fmt: skip
                        if sname == "ghana" and c.startswith("ladder_"):
                            ladder_pts.setdefault((wk, float(frac)), []).append(sc[c].pt)
                for c, ct in FIXED_FPR_CFGS:
                    v = sc.get(c)
                    m.add_ci(
                        f"{pt}{ct}Xgb{wt}{stk}{FIXED_FPR_TOK}",
                        (v.pt, v.lo, v.hi) if v else None,
                        f_pct_tex,
                    )
                    m.val(f"{pt}{ct}Xgb{wt}{stk}ThrAtFprTen", v and v.thr, lambda x: f"{x:.3f}")
                for a, b, tok in FIXED_FPR_PAIRS:
                    dv = le0 = None
                    if sc:
                        dv, le0 = _paired(sc[a], sc[b])
                        out.setdefault("rq3_fixed_fpr_diff", {})[p, tok, wk, sname] = dv
                        rows.append(
                            _csv_row(
                                p, wk, sname, a, "det_at_fpr10_diff", minus_config=b,
                                value=dv[0], lo=dv[1], hi=dv[2], frac_draws_le0=le0,
                                n_cells=int(draws.cells.size),
                                draws_fingerprint=draws.fingerprint,
                            )
                        )  # fmt: skip
                    m.add_ci(f"{pt}{tok}Xgb{wt}{stk}{FIXED_FPR_TOK}", dv, f_signed_pp)
            for f, rt in RUNGS:  # Ghana set, over the cell seeds
                xs = ladder_pts.get((wk, f)) if x2 else None
                if x2 and not xs:
                    raise ResultError(f"{s_}: no ladder rung {f} for xgb {wk} (fixed FPR)")
                base = f"{pt}Ladder{rt}Xgb{wt}{FIXED_FPR_TOK}"
                m.val(f"{base}Mean", xs and sum(xs) / len(xs), f_pct_tex)
                m.val(f"{base}Min", xs and min(xs), f_pct_tex)
                m.val(f"{base}Max", xs and max(xs), f_pct_tex)
                m.val(f"{base}NSeeds", xs and len(xs), str)
        # training rows: the 100 % step adds only the Ghana rows of the blocks with Ghana
        # field labels, so it holds fewer rows than the base model
        m.group(
            f"RQ3 training rows of the 100 % ladder step, {PNAME[p]} (XG_{p}): rows_by_country "
            "and the configs' n_rows of x2_result.json",
            prefix="rqThree",
            srcs=[s_] if s_ else [],
        )
        rc = req(x2, "rows_by_country", src=s_) if x2 else None
        n = (
            {
                c: int(req(cfgs, f"{c}:xgb", "n_rows", src=s_))
                for c in ("civ", "ladder_0", "ladder_100_s0", "all")
            }
            if x2
            else {}
        )
        added = left = None
        if x2:
            n_civ, n_gh, n_none = (int(req(rc, k, src=s_)) for k in ("civ", "ghana", "none"))
            if n["all"] != n_civ + n_gh + n_none:
                raise ResultError(f"{s_}: base rows {n['all']} != the sum of rows_by_country")
            if n["civ"] != n_civ or n["ladder_0"] != n_civ:
                raise ResultError(f"{s_}: civ / ladder_0 rows are not the Ivorian rows {n_civ}")
            if float(req(cfgs, "ladder_100_s0:xgb", "ghana_cell_fraction", src=s_)) != 1.0:
                raise ResultError(f"{s_}: ladder_100_s0 is not the 100 % step")
            added = n["ladder_100_s0"] - n_civ
            left = n_gh - added
            if not 0 < added <= n_gh:
                raise ResultError(f"{s_}: ladder_100_s0 adds {added} rows of {n_gh} Ghana rows")
        m.val(f"{pt}LadderHundredXgbNRows", n.get("ladder_100_s0"), f_int)
        m.val(f"{pt}XgbNRowsGhana", rc and int(rc["ghana"]), f_int)
        m.val(f"{pt}XgbNRowsNoCountry", rc and int(rc["none"]), f_int)
        m.val(f"{pt}LadderHundredXgbNRowsGhanaAdded", added, f_int)
        m.val(f"{pt}LadderHundredXgbNRowsGhanaLeftOut", left, f_int)
        m.val(
            f"{pt}LadderHundredXgbNRowsGhanaLeftOutShare",
            left and left / int(rc["ghana"]),
            f_pct_tex,
        )
        m.val(
            f"{pt}AllMinusLadderHundredXgbNRows",
            n["all"] - n["ladder_100_s0"] if n else None,
            f_int,
        )
    path = tables / "rq3_fixed_fpr.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w_ = csv.DictWriter(fh, fieldnames=FIXED_FPR_COLS)
        w_.writeheader()
        w_.writerows(rows)
    out["files"]["tables_v2/rq3_fixed_fpr.csv"] = (csv_srcs, path)
    rq3_fixed_fpr_range_macros(m, out, [T.rel(d / "x2_result.json") for d in dirs.values() if d])


def rq3_fixed_fpr_range_macros(m: Macros, out: dict, srcs: list[str]) -> None:
    """Min and max over AEF, TESSERA and OlmoEarth of the Ghana-set detection rate at a fixed
    10 % site FPR, Ivorian-only and base model, both windows (as the ...GhanaDetMa<Min|Max>
    macros of rq3_section; n/a unless all three products are there)."""
    vals = out.get("rq3_fixed_fpr") or {}
    m.group(
        f"RQ3 Ghana detection rate at a fixed {FIXED_FPR:.0%} site FPR, min and max over AEF, "
        "TESSERA, OlmoEarth",
        prefix="rqThree",
        srcs=srcs,
    )
    for cfg, ct in (("civ", "Civ"), ("all", "All")):
        for w in WINS2:
            vs = [vals.get((p, cfg, f"{w[0]}-{w[-1]}", "ghana")) for p in MAIN3]
            for stat, f in (("Min", min), ("Max", max)):
                v = None if None in vs else f(vs)
                m.val(f"{ct}Xgb{window_tok(*w)}Ghana{FIXED_FPR_TOK}{stat}", v, f_pct_tex)


# ---------------------------------------------------------------------------- RQ4 ablations (AG)


def rq4_section(m: Macros, src: Sources, gh: dict, out: dict, tables: Path) -> None:
    dirs = src.per_product("rq4", MAIN3, "rq4")
    out["rq4"] = {}
    rows = []
    for p in MAIN3:
        pt = PTOK[p]
        d = dirs[p]
        ag = s_ = None
        if d is not None:
            ag = load_json(d / "ablation_result.json")
            s_ = T.rel(d / "ablation_result.json")
            _x_guard(ag, s_, src, gh.get(p))
        m.group(
            f"RQ4 ablations, {PNAME[p]} (AG_{p}), xgb", prefix="rqFour", srcs=[s_] if s_ else []
        )
        cfgs = req(ag, "configs", src=s_) if ag else {}
        entries = req(ag, "entries", src=s_) if ag else []

        def cfg_list(axis: str, value: Any, entries=entries) -> list[str]:
            out_ = []
            for e in entries:
                if e["axis"] == axis and e["value"] == value and e["config"] not in out_:
                    out_.append(e["config"])
            return out_

        def auc(cfg: str, wk: str, s: str, lvl: str = "pixel", cfgs=cfgs, s_=s_) -> float:
            c = req(cfgs, f"{cfg}:xgb", src=s_)
            sets = req(c, "windows", wk, "sets", src=s_)
            check_no_class({k: v["summary"] for k, v in sets.items()}, s_, src.drop)
            return _ci3(req(sets, s, "summary", "threshold_free", lvl, src=s_), s_)[0]

        points = (
            [(f"Share{t}", "share", v) for v, t in AG_SHARES]
            + [(f"Px{t}", "px", v) for v, t in AG_PX]
            + [("WNone", "weighting", "none"), ("Base", "weighting", "b1-shares")]
        )

        def n_cocoa(units: dict) -> int:
            return sum(int(v) for v in units["cocoa"].values())

        m.val(
            f"{pt}BaseNCocoaUnits", ag and n_cocoa(req(ag, "composition", "units", src=s_)), f_int
        )
        for name, axis, value in points:
            cl = cfg_list(axis, value) if ag else []
            if ag and not cl:
                raise ResultError(f"{s_}: no entry for {axis}={value}")
            if axis == "share":
                ns = (
                    {
                        n_cocoa(
                            req(ag, "composition", "units", src=s_)
                            if c == "base"
                            else req(cfgs, f"{c}:xgb", "units_kept", src=s_)
                        )
                        for c in cl
                    }
                    if ag
                    else None
                )
                if ns and len(ns) != 1:
                    raise ResultError(
                        f"{s_}: cocoa units kept differ across seeds at {value}: {ns}"
                    )
                m.val(f"{pt}{name}NCocoaUnits", ns and ns.pop(), f_int)
            for w in WINS2:
                wk = f"{w[0]}-{w[-1]}"
                for s, st in SETS:
                    for lvl, lt, key in (
                        ("pixel", "PixAuroc", "pix"),
                        ("unit_mean", "SiteAuroc", "site"),
                    ):
                        xs = [auc(c, wk, s, lvl) for c in cl] if ag else None
                        tok = f"{pt}{name}{window_tok(*w)}{st}{lt}"
                        m.val(f"{tok}Mean", xs and sum(xs) / len(xs), f_auc)
                        m.val(f"{tok}Min", xs and min(xs), f_auc)
                        m.val(f"{tok}Max", xs and max(xs), f_auc)
                        m.val(f"{tok}NSeeds", xs and len(xs), str)
                        out["rq4"][key, p, axis, value, wk, s] = xs
                        if key == "pix":
                            out["rq4"][p, axis, value, wk, s] = xs
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        for w in WINS2:
            wk = f"{w[0]}-{w[-1]}"
            for s, st in SETS:
                for lt, key in (("PixAuroc", "pix"), ("SiteAuroc", "site")):
                    b = out["rq4"][key, p, "weighting", "b1-shares", wk, s]
                    a = out["rq4"][key, p, "weighting", "none", wk, s]
                    m.val(
                        f"{pt}WNone{window_tok(*w)}{st}{lt}Delta",
                        a and b and mean(a) - mean(b),
                        f_signed_auc,
                    )
                    # seed-mean difference of every share and px setting to the base model
                    for name, axis, value in points[:-2]:
                        x = out["rq4"][key, p, axis, value, wk, s]
                        m.val(
                            f"{pt}{name}{window_tok(*w)}{st}{lt}DeltaBase",
                            x and b and mean(x) - mean(b),
                            f_signed_auc,
                        )
        for e in entries:
            c = cfgs[f"{e['config']}:xgb"]
            for wk in (f"{w[0]}-{w[-1]}" for w in WINS2):
                for s, _ in (*SETS, ("ghana", "Ghana")):
                    sm = c["windows"][wk]["sets"][s]["summary"]
                    rows.append(
                        {
                            "product": p,
                            "axis": e["axis"],
                            "value": e["value"],
                            "seed": e["seed"],
                            "config": e["config"],
                            "weight_mode": c.get("weight_mode"),
                            "window": wk,
                            "set": s,
                            "auroc_pixel": (sm_tf(sm, s_, "pixel") or [None])[0],
                            "auroc_site": (sm_tf(sm, s_, "unit_mean") or [None])[0],
                            "det_ts": T._sm_rate(sm, "own_t_star", "recall", s_)[0],
                            "fpr_ts": T._sm_rate(sm, "own_t_star", "fpr", s_)[0],
                            "det_ma": T._sm_rate(sm, "matched_area", "recall", s_)[0],
                            "fpr_ma": T._sm_rate(sm, "matched_area", "fpr", s_)[0],
                        }
                    )
    path = tables / "rq4_ablation.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        cols = [
            "product",
            "axis",
            "value",
            "seed",
            "config",
            "weight_mode",
            "window",
            "set",
            "auroc_pixel",
            "auroc_site",
            "det_ts",
            "fpr_ts",
            "det_ma",
            "fpr_ma",
        ]
        w_ = csv.DictWriter(fh, fieldnames=cols)
        w_.writeheader()
        w_.writerows(rows)
    out["files"]["tables_v2/rq4_ablation.csv"] = ([str(d) for d in dirs.values() if d], path)


def rq4_table(out: dict, header: str) -> str:
    max_px = (out.get("sampling") or {}).get("max_px")  # the per-polygon limit of the build
    all_px = "All (per-polygon limit" + (f" {f_int(max_px)})" if max_px else ")")
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Site AUROC on the field sets, XGBoost trained on 2019--2021: mean over the "
        r"draws of training labels with the range in brackets, for each share of the training "
        r"labels (the same share of every source and class, drawn at random), for each number "
        r"of pixels per training polygon, and for the model without the source weights. The "
        r"settings 100\% of training "
        r"labels and all pixels are the base model. No setting is marked as "
        r"best: most differences between the settings lie within the variation between draws "
        r"and classifier seeds (Section~\ref{sec:limitations}).}",
        r"\label{tab:v2-rq4-ablation}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}l" + "rr" * len(MAIN3) + r"@{}}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{PNAME[p]}}}" for p in MAIN3) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(MAIN3))),
        "Setting & " + " & ".join("2019--2021 & 2023--2025" for _ in MAIN3) + r" \\",
        r"\midrule",
    ]
    settings = (
        [(rf"\quad {round(100 * v)}\%", "share", v) for v, _ in AG_SHARES]
        + [(rf"\quad {v}" if v != "all" else rf"\quad {all_px}", "px", v) for v, _ in AG_PX]
        + [("Unweighted", "weighting", "none")]
    )
    groups = {  # a heading row above the first setting of each axis
        "share": "Training labels used",
        "px": "Pixels per training polygon",
    }

    def xs_of(p: str, axis: str, value: Any, w: list[int]) -> list[float] | None:
        return out["rq4"].get(("site", p, axis, value, f"{w[0]}-{w[-1]}", "field_sets"))

    seen: set[str] = set()
    for label, axis, value in settings:
        if axis in groups and axis not in seen:
            seen.add(axis)
            lines.append(rf"\multicolumn{{{1 + 2 * len(MAIN3)}}}{{@{{}}l}}{{{groups[axis]}}} \\")
        cells = [label]
        for p in MAIN3:
            for w in WINS2:
                xs = xs_of(p, axis, value, w)
                b = False  # no bold: within the seed and draw spread (seed check 2026-12-16)
                if not xs:
                    cells.append("n/a")
                elif len(xs) == 1:
                    cells.append(bf(f_auc(xs[0]), b))
                else:
                    mean = bf(f_auc(sum(xs) / len(xs)), b)
                    cells.append(stack(mean, f"[{f_auc(min(xs))}, {f_auc(max(xs))}]"))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- maps


MAP_NA_KEYS = ("ShareMapMaOwn", "ShareMapTsOwn", "TMaOwn", "TStar", "NTiles", "ValidShareAoi")
MAP_NOTE = (
    "rqMap: ShareMap* = c2_maps binary maps clipped to the study area (CIV + Ghana land, "
    "first-match tile partition, duplicate tile dropped) at each product's OWN thresholds "
    "(t* and its own matched-area share, as published); ShareSample*Own = the AOI sample at "
    "the same own thresholds (GH); ShareSampleMaShared = the AOI sample at the shared "
    "matched-area share of the RQ1 tables (GS, reference_share)."
)


def tile_duplicates(spec: Path = T.DEFAULT_SPEC) -> dict[str, str]:
    """spec data.tile_duplicates (29PQJ is the same box as 29NQJ)."""
    doc = yaml.safe_load(spec.read_text(encoding="utf-8"))
    return dict(req(doc, "data", src=T.rel(spec)).get("tile_duplicates") or {})


def seam_section(m: Macros, src: Sources) -> None:
    """O4 seam correction of the 2023-2025 OlmoEarth map (scripts/o4_seam_fix.py,
    o4_report.json of the corrected job, sources key seam_fix, relative to maps_root; absent
    or null = not available): the share of the valid map pixels on an inference-window edge.
    The report covers all 44 tiles, the duplicate 29PQJ (same box as 29NQJ) included, while
    maps_section leaves it out; the share without it rounds to the same 0.2%.
    Guards: the report corrects the 2023-2025 window of the OlmoEarth map job of the sources
    file, and its summary covers every tile it lists."""
    rel_path = src.cfg.get("seam_fix")
    path = src.path_for("o4", rel_path, maps=True, file=True) if rel_path else None
    doc = load_json(path) if path else None
    s_ = T.rel(path) if path else ""
    m.group(
        "Maps: O4 seam correction of the 2023-2025 OlmoEarth map (o4_report.json)",
        "rqMap",
        [str(path)] if path else [],
    )
    share = None
    if doc is not None:
        job = src.section("maps", "jobs").get("olmo")
        want = (str(job), f"window_{LAST[0]}-{LAST[-1]}")
        if tail(req(doc, "maps", src=s_)) != want:
            raise ResultError(f"{s_}: corrects {doc['maps']}, not the map job {'/'.join(want)}")
        summ = req(doc, "summary", src=s_)
        if req(summ, "n_tiles", src=s_) != len(req(doc, "tiles", src=s_)):
            raise ResultError(f"{s_}: summary n_tiles differs from the tiles listed")
        share = req(summ, "seam_px_share", src=s_)
    m.val(f"Olmo{window_tok(*LAST)}SeamPxShare", share, lambda x: f"{100 * x:.1f}\\%")


def seed_spread_section(m: Macros, src: Sources, out: dict) -> None:
    """Seed spread of the single-fit models (2026-12-15): the RQ3 models trained on labels of
    one country and the RQ4 pixel-cap and unweighted models, head seeds 0, 1 and 2 of the same
    seed-0 set-up (scripts/seed_spread_single_fits.py; sources key seed_spread, relative to
    root; absent or null = not available). Macros: the largest range (max minus min over the
    three seeds) over products, configs, windows and sets, per metric group:
    \\rqSeedsThreeSiteAurocRange (RQ3 site AUROC), \\rqSeedsThreeRateRange (RQ3 detection and
    false-positive rate at the area-matched threshold, percentage points),
    \\rqSeedsFourAurocRange (RQ4 pixel and site AUROC of the pixel caps and the unweighted model;
    the refitted base model is left out), \\rqSeedsThreeFixedFprRange (RQ3 detection rate at a
    site false-positive rate of 10 %, percentage points, recomputed here from the units parquets
    of each seed with det_at_fpr, as rq3_fixed_fpr_section), \\rqSeedsThreeClassFprRange (RQ3
    share of the surveyed non-cocoa Ghana sites of one class called cocoa at the area-matched
    threshold, percentage points, per_class_called_cocoa of each seed's x2_result.json, as the
    rq3_classes table).
    Guards: every product has seeds 0, 1 and 2 for both groups; seed 0's detection rate at the
    fixed false-positive rate equals the one of rq3_fixed_fpr_section and its class rates those
    of the rq3_classes table; the Section 5.5 sentence: the fixed-FPR and class ranges both
    exceed the area-matched rate range and both are largest for a Ghana-only model in
    2023-2025 (_seed_range_claims)."""
    rel_path = src.cfg.get("seed_spread")
    path = src.path_for("seed_spread", rel_path, file=True) if rel_path else None
    doc = load_json(path) if path else None
    s_ = T.rel(path) if path else ""
    m.group(
        "Seed spread of the single-fit models (RQ3 one-country models, RQ4 pixel caps and "
        "unweighted model), head seeds 0-2",
        "rqSeeds",
        [str(path)] if path else [],
    )
    vals: dict[str, float | None] = {
        "three_site": None,
        "three_rate": None,
        "four": None,
        "three_fixed": None,
    }
    if doc is not None:
        have = set(req(doc, "sources", src=s_))
        want = {f"{k}/{p}/hs{n}" for k in ("rq3", "rq4") for p in MAIN3 for n in (0, 1, 2)}
        if have != want:
            raise ResultError(f"{s_}: seed runs {sorted(have)} are not {sorted(want)}")
        mr = req(doc, "max_range", src=s_)
        # per model and test set: the values of seeds 0-2, for the bold rule of rq3_table
        out["seed_values"] = {
            k: [float(x) for x in req(v, "values", src=s_)]
            for k, v in req(doc, "ranges", src=s_).items()
        }

        def g(key: str) -> float:
            return float(req(mr, key, "range", src=s_))

        vals["three_site"] = g("rq3|site_auroc")
        vals["three_rate"] = max(g("rq3|recall_ma"), g("rq3|fpr_ma"))
        rng = req(doc, "ranges", src=s_)
        four = [
            float(v["range"])
            for k, v in rng.items()
            if k.startswith("rq4|")
            and k.split("|")[2] != "base"
            and k.endswith(("|pixel_auroc", "|site_auroc"))
        ]
        if not four:
            raise ResultError(f"{s_}: no RQ4 pixel-cap or unweighted ranges")
        vals["four"] = max(four)
        vals["three_fixed"], fixed_where = _seed_fixed_fpr_range(doc, src, out, s_)
        vals["three_class"], class_where = _seed_class_fpr_range(doc, src, out, s_)
        _seed_range_claims(
            vals["three_rate"], vals["three_fixed"], fixed_where, vals["three_class"],
            class_where, s_,
        )  # fmt: skip
        four_claims = _seed_rq4_claims(rng, out, s_)
    m.val("ThreeSiteAurocRange", vals["three_site"], lambda x: f"{x:.3f}")
    m.val("ThreeRateRange", vals["three_rate"], lambda x: f"{100 * x:.1f}")
    m.val("FourAurocRange", vals["four"], lambda x: f"{x:.3f}")
    m.val("ThreeFixedFprRange", vals.get("three_fixed"), lambda x: f"{100 * x:.1f}")
    m.val("ThreeClassFprRange", vals.get("three_class"), lambda x: f"{100 * x:.1f}")
    fc = four_claims if doc is not None else None
    for p in MAIN3:
        falls = fc and fc["falls"][p]
        m.val(f"Four{PTOK[p]}WNoneFallSeedZero", falls and falls[0], lambda x: f"{x:.3f}")
        m.val(f"Four{PTOK[p]}WNoneFallMin", falls and min(falls), lambda x: f"{x:.3f}")
        m.val(f"Four{PTOK[p]}WNoneFallMax", falls and max(falls), lambda x: f"{x:.3f}")
    m.val("FourPxSiteAurocChangeMax", fc and fc["cap_max"], lambda x: f"{x:.3f}")
    rise = fc and fc["tess_px25_late_rise"]
    m.val(
        f"FourTessPxTwentyFive{window_tok(*LAST)}RiseMin", rise and min(rise), lambda x: f"{x:.3f}"
    )
    m.val(
        f"FourTessPxTwentyFive{window_tok(*LAST)}RiseMax", rise and max(rise), lambda x: f"{x:.3f}"
    )


def _seed_rq4_claims(rng: dict, out: dict, s_: str) -> dict:
    """The App. D and Section 5.5 claims on the RQ4 single fits over head seeds 0-2 (2019-2021,
    field sets): per product the fall of the site AUROC without the source weights (base minus
    unweighted, per seed), and the largest absolute change of the site AUROC with a pixel cap
    (25, 100 or 300 px per polygon) over caps, products and seeds.
    Guards (the sentences that use these macros): the unweighted model's site AUROC falls for
    every product and seed; the pixel AUROC falls with 25, 100 and 300 px for every product and
    seed; the
    fall without weights varies most between the seeds for AEF; seed 0 of the seed file equals
    the RQ4 section's values (out["rq4"], AG runs) for base, unweighted and the caps."""

    def vals(p: str, cfg: str, metric: str) -> list[float]:
        k = f"rq4|{p}|{cfg}|2019-2021|field_sets|{metric}"
        return [float(v) for v in req(rng, k, "values", src=s_)]

    def seed0(p: str, axis: str, value: Any, x0: float, what: str) -> None:
        ref = out["rq4"].get(("site", p, axis, value, "2019-2021", "field_sets"))
        if not ref or len(ref) != 1 or abs(ref[0] - x0) > 1e-9:
            raise ResultError(f"{s_}: {p} {what} seed 0 {x0} is not the RQ4 value {ref}")

    falls: dict[str, list[float]] = {}
    caps: list[float] = []
    for p in MAIN3:
        base, wn = vals(p, "base", "site_auroc"), vals(p, "w_none", "site_auroc")
        seed0(p, "weighting", "b1-shares", base[0], "base")
        seed0(p, "weighting", "none", wn[0], "unweighted")
        falls[p] = [b - w for b, w in zip(base, wn, strict=True)]
        if min(falls[p]) <= 0:
            raise ResultError(f"{s_}: {p} unweighted site AUROC does not fall for every seed")
        bp = vals(p, "base", "pixel_auroc")
        for px in (25, 100, 300):
            pc = vals(p, f"px{px}_s0", "pixel_auroc")
            if any(x >= b for x, b in zip(pc, bp, strict=True)):
                raise ResultError(
                    f"{s_}: {p} pixel AUROC does not fall with {px} px for every seed"
                )
        for px in (25, 100, 300):
            xs = vals(p, f"px{px}_s0", "site_auroc")
            seed0(p, "px", px, xs[0], f"{px} px")
            caps += [abs(x - b) for x, b in zip(xs, base, strict=True)]
    spread = {p: max(f) - min(f) for p, f in falls.items()}
    if max(spread, key=spread.__getitem__) != "aef":
        raise ResultError(f"{s_}: the unweighted fall varies most for another product: {spread}")
    # App. D (review CD-D2, 2026-12-16): "In 2023--2025, 25 pixels per polygon raise the site
    # AUROC of TESSERA on the field sets by <min> to <max>, depending on the classifier seed";
    # the rise is per seed (cap model minus base model of the same seed), every one > 0
    late = f"{LAST[0]}-{LAST[-1]}"

    def vals_late(cfg: str) -> list[float]:
        k = f"rq4|tessera|{cfg}|{late}|field_sets|site_auroc"
        return [float(v) for v in req(rng, k, "values", src=s_)]

    base_l, px25_l = vals_late("base"), vals_late("px25_s0")
    for axis, value, x0 in (("weighting", "b1-shares", base_l[0]), ("px", 25, px25_l[0])):
        ref = out["rq4"].get(("site", "tessera", axis, value, late, "field_sets"))
        if not ref or len(ref) != 1 or abs(ref[0] - x0) > 1e-9:
            raise ResultError(f"{s_}: tessera {axis} {value} {late} seed 0 {x0} is not {ref}")
    rise = [x - b for x, b in zip(px25_l, base_l, strict=True)]
    if min(rise) <= 0:
        raise ResultError(f"{s_}: 25 px does not raise TESSERA's {late} site AUROC: {rise}")
    return {"falls": falls, "cap_max": max(caps), "tess_px25_late_rise": rise}


def _seed_run_dir(doc: dict, src: Sources, p: str, n: int, s_: str) -> Path:
    """The folder of the RQ3 (x2_transfer) run of product p with head seed n, from the
    seed_spread file's sources."""
    return src.root / Path(req(doc, "sources", f"rq3/{p}/hs{n}", src=s_)).parent


def _seed_fixed_fpr_range(
    doc: dict, src: Sources, out: dict, s_: str
) -> tuple[float, tuple[str, str, str, str]]:
    """Largest range over head seeds 0-2 of the RQ3 one-country models' site detection rate at a
    10 % site false-positive rate (point estimates, every set and window), and where it is
    (product, config, window, set)."""
    big, where = -1.0, ("", "", "", "")
    for p in MAIN3:
        for c in ("civ", "ghana"):
            for w in WINS2:
                wk = f"{w[0]}-{w[-1]}"
                for sname, _ in RQ3_SETS:
                    pts = []
                    for n in (0, 1, 2):
                        d = _seed_run_dir(doc, src, p, n, s_)
                        tab = _site_table(d / f"units_{c}_xgb_{wk}.parquet", sname)
                        cells = np.unique(tab["cell"].astype(str).to_numpy())
                        cidx = np.searchsorted(cells, tab["cell"].astype(str).to_numpy())
                        ones = np.ones((1, cells.size))
                        det, _, _ = det_at_fpr(
                            tab["mean_prob"].to_numpy(np.float64),
                            tab["y"].to_numpy().astype(int),
                            cidx,
                            ones,
                            FIXED_FPR,
                        )
                        pts.append(float(det[0]))
                    ref = out.get("rq3_fixed_fpr", {}).get((p, c, wk, sname))
                    if ref is None or abs(ref - pts[0]) > 1e-12:
                        raise ResultError(
                            f"{s_}: seed 0 {p} {c} {wk} {sname}: detection at the fixed "
                            f"false-positive rate {pts[0]} differs from rq3_fixed_fpr {ref}"
                        )
                    if max(pts) - min(pts) > big:
                        big, where = max(pts) - min(pts), (p, c, wk, sname)
    return big, where


def _seed_class_fpr_range(
    doc: dict, src: Sources, out: dict, s_: str
) -> tuple[float, tuple[str, str, str, str]]:
    """Largest range over head seeds 0-2 of the RQ3 one-country models' share of the surveyed
    non-cocoa Ghana sites of one class called cocoa at the area-matched threshold (the
    rq3_classes table: per_class_called_cocoa at the Ghana set's primary level, point
    estimates, both windows), and where it is (product, config, window, class). Seed 0 must
    equal the rq3_classes value (out["rq3_cls"])."""
    big, where = -1.0, ("", "", "", "")
    for p in MAIN3:
        docs = []
        for n in (0, 1, 2):
            f = _seed_run_dir(doc, src, p, n, s_) / "x2_result.json"
            docs.append((load_json(f), T.rel(f)))
        for c in ("civ", "ghana"):
            for w in WINS2:
                wk = f"{w[0]}-{w[-1]}"
                for cls in RQ3_CLASSES:
                    pts = []
                    for n, (x2, xs) in enumerate(docs):
                        hs = req(x2, "configs", f"{c}:xgb", "head_seed", src=xs)
                        if int(hs) != n:
                            raise ResultError(f"{xs}: {c}:xgb has head seed {hs}, not {n}")
                        sm = req(x2, "configs", f"{c}:xgb", "windows", wk, "sets", "ghana",
                                 "summary", src=xs)  # fmt: skip
                        v = T._sm_class(sm, "matched_area", cls, xs)
                        if v is None:
                            raise ResultError(f"{xs}: no {cls} rate for {c} {wk}")
                        pts.append(float(v[0]))
                    ref = (out.get("rq3_cls") or {}).get((p, c, wk, cls))
                    if ref is None or abs(ref[0] - pts[0]) > 1e-12:
                        raise ResultError(
                            f"{s_}: seed 0 {p} {c} {wk} {cls}: class rate {pts[0]} differs "
                            f"from the rq3_classes value {ref}"
                        )
                    if max(pts) - min(pts) > big:
                        big, where = max(pts) - min(pts), (p, c, wk, cls)
    return big, where


def _seed_range_claims(
    rate: float,
    fixed: float,
    fixed_where: tuple[str, str, str, str],
    cls: float,
    cls_where: tuple[str, str, str, str],
    s_: str,
) -> None:
    """Section 5.5 (Seeds and confidence intervals): "The detection rate at a false-positive
    rate of 10 % varies more [than the area-matched rates] ..., and the false-positive rates of
    single classes ...; both vary most for the models trained on labels from Ghana alone in
    2023-2025." Refuses when a range does not exceed the area-matched rate range or its
    largest value lies elsewhere."""
    for what, v, where in (("fixed-FPR detection", fixed, fixed_where),
                           ("class false-positive", cls, cls_where)):  # fmt: skip
        if not v > rate:
            raise ResultError(
                f"{s_}: the {what} rate range {v:.4f} does not exceed the area-matched rate "
                f"range {rate:.4f}"
            )
        if where[1:3] != ("ghana", f"{LAST[0]}-{LAST[-1]}"):
            raise ResultError(
                f"{s_}: the {what} rate varies most at {where}, not for a Ghana-only model "
                f"in {LAST[0]}-{LAST[-1]}"
            )


# whether the lean refit reproduces the map model's t* exactly (Methods, Computing time: "the
# same threshold and rates ... for AEF and OlmoEarth and nearly the same for TESSERA")
MEM_T_EXACT = {"aef": True, "tessera": False, "olmo": True}


WORKSTATION_RAM_GIB = 125  # Methods 4.9; the cost paragraph: the map path needs less than half


def mem_map_fit_section(m: Macros, src: Sources, out: dict) -> None:
    """Peak memory of refitting the map classifier on the lean path (2026-12-16): x2_transfer.py
    --subsets both --lean, all training rows of 2019-2021 with the base model's source weights,
    five-fold CV for the threshold and the final fit (sources key mem_map_fit, per product,
    relative to root; absent or null = not available). The peak is the largest process RSS
    over the run's stages in cost_log.json (the same value as /usr/bin/time -v). Since MEM_v2
    (2026-12-16, the loader releases the cache pages it has read) it is reached in the final
    fit, when XGBoost holds its quantised copy next to the training rows. Macros:
    \\rqCostMapFitRss<P> and \\rqCostMapFitRssMax, GiB, rounded up to whole GiB; the peaks go
    to out["map_fit_rss"] for cost_section (largest step of the map path).
    Guards: the folder is MEM_both_<p>; the model is the "both" XGBoost config, seed 0, without
    the scaler, fitted on the lean path; the run has the final fit stage; its t* equals that of
    the 2019-2021 map (maps.jobs, manifest t_star) exactly for AEF and OlmoEarth and on the map
    grid only for TESSERA, as the Methods sentence says (MEM_T_EXACT); the peak is already
    reached in the fit:both:xgb stage: peak_rss_mib is the process maximum so far, so its value
    must rise in that stage above all earlier stages (the Methods sentence says "reached in the
    final fit")."""
    cfg = src.cfg.get("mem_map_fit") or {}
    paths = {p: src.path_for("mem_map_fit", cfg.get(p), p) for p in MAIN3}
    m.group(
        "Peak memory of the lean map-classifier refit (x2_transfer --subsets both --lean)",
        "rqCost",
        [str(v) for v in paths.values() if v],
    )
    peaks: dict[str, float | None] = {}
    for p in MAIN3:
        d = paths[p]
        peaks[p] = None
        if d is not None:
            s_ = T.rel(d)
            if d.name != f"MEM_both_{p}":
                raise ResultError(f"{s_}: mem_map_fit source of {p} is not MEM_both_{p}")
            meta = load_json(d / "model_both_xgb.meta.json")
            if req(meta, "lean_xgb", src=s_) is not True:
                raise ResultError(f"{s_}: the map classifier was not fitted on the lean path")
            got = (meta.get("config"), meta.get("head"), meta.get("scaler"), meta.get("head_seed"))
            if got != ("both", "xgb", False, 0):
                raise ResultError(f"{s_}: config/head/scaler/seed {got}, not (both, xgb, False, 0)")
            job = (src.section("maps", "jobs") or {}).get(p)
            if job is None:
                raise ResultError(f"{s_}: no map job of {p} to compare the refit's t* with")
            man = load_json(src.maps_root / job / "window_2019-2021" / "manifest.json")
            t_ref, t_new = float(man["t_star"]), float(req(meta, "t_star", src=s_))
            exact = abs(t_new - t_ref) < 1e-9
            same_grid = math.ceil(round(100 * t_new, 6)) == round(100 * man["t_star_on_map_grid"])
            if exact != MEM_T_EXACT[p] or not same_grid:
                raise ResultError(
                    f"{s_}: refit t* {t_new:.4f}, map t* {t_ref:.4f} (exact {exact}, same map "
                    f"grid {same_grid}); the Methods sentence expects exact={MEM_T_EXACT[p]}"
                )
            stages = req(load_json(d / "cost_log.json"), "stages", src=s_)
            if "fit:both:xgb" not in {st["name"] for st in stages}:
                raise ResultError(f"{s_}: no final-fit stage in cost_log.json")
            peaks[p] = max(float(st["peak_rss_mib"]) for st in stages) / 1024
            # peak_rss_mib is ru_maxrss, the process maximum so far (compass_cost): the text says
            # the peak is reached in the final fit, so the value must rise during the fit stage
            # above every earlier stage (runs that kept the cache pages peak while loading)
            names = [st["name"] for st in stages]
            i = names.index("fit:both:xgb")
            before = max(float(st["peak_rss_mib"]) for st in stages[:i]) if i else 0.0
            fit_peak = float(stages[i]["peak_rss_mib"])
            if (
                names.count("fit:both:xgb") != 1
                or not fit_peak > before
                or fit_peak / 1024 < peaks[p]
            ):
                raise ResultError(f"{s_}: the peak memory is not reached in the final fit")
        m.val(f"MapFitRss{PTOK[p]}", peaks[p], lambda x: f"{math.ceil(x)}")
    have = [v for v in peaks.values() if v is not None]
    if len(have) == len(MAIN3):
        out["map_fit_rss"] = dict(peaks)
    m.val(
        "MapFitRssMax", max(have) if len(have) == len(MAIN3) else None, lambda x: f"{math.ceil(x)}"
    )


OLMO_SOURCE = "s3://olmoearth/olmoearth-v1-3-embeddings/"
MARGIN_SPEC = ((2024, ("ShareNone", "NNone")), (2025, ("NNone",)))


def margin_section(m: Macros, src: Sources) -> None:
    """OlmoEarth inference windows that cover the map tiles (selection set tile_union, the
    file's "years"; its bounding-box count years_bbox_secondary gets no macro) with and without
    the 48 px margin, per year, from Ai2's provenance tables (scripts/o4_margin_counts.py,
    o4_margin_counts.json, sources key seam_margin, relative to root; absent or null = not
    available).
    Guards: the source is the v1.3 bucket; the selection is tile_union; every parquet read has
    a sha256; per year, with + without = all windows, and every map year (2019-2021,
    2023-2025) has the same window set size; the selection covers the map tiles (tile entries
    minus spec duplicates = distinct tiles); the Limitations sentence holds: every window of
    2019-2021 and 2023 has the margin and no 2025 window has it."""
    rel_path = src.cfg.get("seam_margin")
    path = src.path_for("o4_margin", rel_path, file=True) if rel_path else None
    doc = load_json(path) if path else None
    s_ = T.rel(path) if path else ""
    m.group(
        "Maps: OlmoEarth inference windows with and without the 48 px margin "
        "(o4_margin_counts.json)",
        "rqMap",
        [str(path)] if path else [],
    )
    yrs: dict[str, dict] = {}
    n_win = None
    if doc is not None:
        if req(doc, "source", src=s_) != OLMO_SOURCE:
            raise ResultError(f"{s_}: source {doc['source']} is not {OLMO_SOURCE}")
        yrs = req(doc, "years", src=s_)
        parq = req(req(doc, "provenance", src=s_), "parquets", src=s_)
        sel = req(doc, "selection", src=s_)
        if req(sel, "set", src=s_) != "tile_union":
            raise ResultError(f"{s_}: selection set {sel['set']} is not tile_union")
        n_dup = len(tile_duplicates())
        if req(sel, "n_tile_entries", src=s_) - n_dup != req(sel, "n_tiles_distinct", src=s_):
            raise ResultError(f"{s_}: selection tiles do not match the spec tile duplicates")
        map_years = [*range(TRAIN[0], TRAIN[1] + 1), *range(LAST[0], LAST[1] + 1)]
        for y in map_years:
            b = req(yrs, str(y), src=s_)
            if not req(req(parq, str(y), src=s_), "sha256", src=s_):
                raise ResultError(f"{s_}: no sha256 for the {y} parquet")
            n = req(b, "n_windows", src=s_)
            if not n or n <= 0:
                raise ResultError(f"{s_}: {y} has no windows")
            if req(b, "n_without_margin", src=s_) + req(b, "n_with_margin", src=s_) != n:
                raise ResultError(f"{s_}: {y} with + without margin != n_windows")
            if n_win is not None and n != n_win:
                raise ResultError(f"{s_}: {y} has {n} windows, other years {n_win}")
            n_win = n
        for y in [*range(TRAIN[0], TRAIN[1] + 1), LAST[0]]:
            if yrs[str(y)]["n_without_margin"]:
                raise ResultError(f"{s_}: {y} has windows without the margin (Limitations)")
        if yrs[str(LAST[1])]["n_with_margin"]:
            raise ResultError(f"{s_}: {LAST[1]} has windows with the margin (Limitations: none)")
    m.val("OlmoMarginNWindows", n_win, f_int)
    for y, kinds in MARGIN_SPEC:
        b = yrs[str(y)] if yrs else None
        vals = {
            "ShareNone": (b["n_without_margin"] / b["n_windows"] if b else None, f_pct_tex),
            "NNone": (b["n_without_margin"] if b else None, f_int),
        }
        for kind in kinds:
            m.val(f"OlmoMargin{kind}{T.year_tok(y)}", *vals[kind])


def holdout_area_section(m: Macros, src: Sources, gs: dict[str, RunV2 | None]) -> None:
    """Median area of the held-out H3 blocks in the study area (sources key holdout_cells,
    {path, sha256}; absent = no macro). H3 cells of one resolution differ in area with
    latitude; the global mean at resolution 6 (36 km2) overstates them here. Guards: the
    file's SHA256 equals the holdout_cells_hash of every GS run, and its cell count equals
    rqSetupHoldoutCells. Macro \\rqSetupHoldoutCellAreaKmSq (km2, whole number)."""
    import h3

    entry = src.cfg.get("holdout_cells")
    if not entry:
        return
    path = _hashed_file(src, "holdout_cells", entry)
    sha = req(entry, "sha256", src=src.src)
    runs = {p: r for p, r in gs.items() if r is not None}
    if not runs:
        raise ResultError(f"{path}: no GS run to check the held-out cells against")
    for p, r in runs.items():
        if r.holdout != sha:
            raise ResultError(f"{path}: not the held-out cells of the {p} run ({r.holdout})")
    cells = req(load_json(path), "cells", src=str(path))
    want = next((v for _, rows in m.groups for k, v in rows if k == "rqSetupHoldoutCells"), None)
    if want in (None, NA) or f_int(len(cells)) != want:
        raise ResultError(f"{path}: {len(cells)} cells, the build has {want}")
    area = float(np.median([h3.cell_area(c, "km^2") for c in cells]))
    m.group("Set-up: area of the held-out H3 blocks (holdout_cells.json)", "rqSetup", [str(path)])
    m.val("HoldoutCellAreaKmSq", area, lambda x: f"{x:.0f}")


def ghana_replant_section(m: Macros, src: Sources) -> None:
    """Replanting dates of the Ghana farms (scripts/supplement/ghana_replant_summary.py, summary.json in
    data/results/GHANA_replant, sources key ghana_replant; absent or null = not available):
    farms with a known year of the last major replanting and those replanted after the
    2019-2021 window. Guards: the farm count equals the build's (rqSetupLabelsGhanaCocoaN, when
    available), known + unknown = all, the per-year counts sum to the count after the window,
    the window year is 2022, and the Ghana file still has the SHA256 the summary recorded."""
    sec = src.section("ghana_replant")
    d = src.path_for("ghana_replant", sec) if sec is not None else None
    path = d / "summary.json" if d is not None else None
    doc = load_json(path) if path is not None else None
    s_ = rel_here(path) if path is not None else ""
    m.group(
        "Set-up: replanting dates of the Ghana farms (ghana_replant_summary.py)",
        "rqSetup",
        [str(path)] if path is not None else [],
    )
    if doc is not None:
        g = lambda k: req(doc, k, src=s_)  # noqa: E731
        want = next(
            (v for _, rows in m.groups for k, v in rows if k == "rqSetupLabelsGhanaCocoaN"), None
        )
        if want not in (None, NA) and f_int(g("n_farms")) != want:
            raise ResultError(f"{s_}: {g('n_farms')} Ghana farms, the build has {want}")
        if g("n_known") + g("n_unknown") != g("n_farms"):
            raise ResultError(f"{s_}: known + unknown is not the number of farms")
        if sum(g("n_by_year_after").values()) != g("n_after"):
            raise ResultError(f"{s_}: per-year counts do not sum to n_after")
        if g("after_year") != 2022:
            raise ResultError(f"{s_}: after_year {g('after_year')}, the text says 2022")
        gp = Path(g("source"))
        if hashlib.sha256(gp.read_bytes()).hexdigest() != g("source_sha256"):
            raise ResultError(f"{s_}: {gp} changed since the summary was written")
        m.val("GhanaReplantKnownN", g("n_known"), f_int)
        m.val("GhanaReplantAfterN", g("n_after"), f_int)
        m.val("GhanaReplantAfterShare", g("n_after") / g("n_known"), f_pct1_tex)
        m.val("GhanaReplantUnknownShare", g("n_unknown") / g("n_farms"), f_pct1_tex)
    else:
        for k in ("KnownN", "AfterN", "AfterShare", "UnknownShare"):
            m.val(f"GhanaReplant{k}", None, str)


def capressa_section(m: Macros, src: Sources, out: dict | None = None) -> None:
    """The CAPRESSA cocoa plot outlines that enter only the 1 km exclusion mask
    (scripts/supplement/capressa_plots_summary.py, summary.json in
    data/results/CAPRESSA_plots, sources key capressa; absent or null = not available).
    Guards: the summary's CSSVD plot count equals the build's CSSVD label count
    (rqSetupLabelsCssvdN, set by setup_section, when that is available), and the walk years
    are ordered."""
    sec = src.section("capressa")
    d = src.path_for("capressa", sec) if sec is not None else None
    path = d / "summary.json" if d is not None else None
    doc = load_json(path) if path is not None else None
    s_ = rel_here(path) if path is not None else ""
    m.group(
        "Set-up: CAPRESSA plot outlines in the exclusion mask (capressa_plots_summary.py)",
        "rqSetup",
        [str(path)] if path is not None else [],
    )
    if doc is not None:
        n_cssvd = req(doc, "n_cssvd_plots", src=s_)
        want = next(
            (v for _, rows in m.groups for k, v in rows if k == "rqSetupLabelsCssvdN"), None
        )
        if want not in (None, NA) and f_int(n_cssvd) != want:
            raise ResultError(f"{s_}: {n_cssvd} CSSVD plots, the build has {want}")
        if req(doc, "walk_year_min", src=s_) > req(doc, "walk_year_max", src=s_):
            raise ResultError(f"{s_}: walk_year_min after walk_year_max")
    g = (lambda k: req(doc, k, src=s_)) if doc is not None else (lambda k: None)
    m.val("ExclCapressaPlots", g("n_outlines"), f_int)
    if out is not None:  # the exclusion-mask row of the sampling table
        out["capressa_plots"] = g("n_outlines")
    m.val("CapressaWalkYearMin", g("walk_year_min"), str)
    m.val("CapressaWalkYearMax", g("walk_year_max"), str)


def maps_section(
    m: Macros, src: Sources, gs: dict, gh: dict, dup: dict[str, str] | None = None
) -> None:
    """Map shares per product and window. The maps (c2_maps jobs; AEF since 2026-12-16) give
    their shares through scripts/map_aoi_shares.py (study-area pixels,
    the duplicate tile left out), checked against the job manifests. The AOI-sample shares
    exist for every product: own thresholds from GH, the shared share from GS."""
    dup = tile_duplicates() if dup is None else dup
    dirs = src.per_product("maps", MAIN3, "maps", "jobs", maps=True)
    aoi_dir = src.path_for("map_aoi", src.section("maps", "aoi_shares"))
    aoi_path = aoi_dir / "map_aoi_shares.json"
    aoi = load_json(aoi_path)
    a_src = T.rel(aoi_path)
    tiles = list(req(aoi, "tiles", src=a_src))
    if set(tiles) & set(dup) or len(set(tiles)) != len(tiles):
        raise ResultError(f"{a_src}: tiles hold a duplicate ({sorted(set(tiles) & set(dup))})")
    for p in MAIN3:
        pt = PTOK[p]
        d, ghr, gsr = dirs[p], gh.get(p), gs.get(p)
        srcs: list[str] = [str(x.root) for x in (ghr, gsr) if x is not None]
        jobs = {}
        if d is not None:
            srcs.append(a_src)
            for w in WINS2:
                mp = d / win_key(w) / "manifest.json"
                man = load_json(mp)
                ms = T.rel(mp)
                srcs.append(ms)
                if (
                    req(man, "head", src=ms) != "xgb"
                    or req(man, "config_key", src=ms) != "2019-2021_xgb"
                ):
                    raise ResultError(f"{ms}: not the 2019-2021 xgb map head")
                if req(man, "skipped", src=ms):
                    raise ResultError(f"{ms}: skipped tiles {man['skipped']}")
                if set(req(man, "tiles", src=ms)) - set(dup) != set(tiles):
                    raise ResultError(f"{ms}: map tiles differ from the tiles of {a_src}")
                if ghr is not None:
                    model = Path(req(man, "model_path", src=ms)).parent
                    if norm_run(str(model)) != norm_run(ghr.get("run")):
                        raise ResultError(f"{ms}: model {model} is not from the GH_{p} run")
                    if f"GH_{p}" not in req(man, "thresholds_from", src=ms):
                        raise ResultError(f"{ms}: thresholds not from GH_{p}")
                    res = ghr.window("xgb", w)
                    if abs(res.threshold("matched_area") - man["t_matched"]) > 1e-9:
                        raise ResultError(f"{ms}: t_matched differs from GH_{p} {res.src}")
                    if abs(res.threshold("own_t_star") - man["t_star"]) > 1e-9:
                        raise ResultError(f"{ms}: t_star differs from GH_{p} {res.src}")
                job = req(aoi, "jobs", f"{p}/{win_key(w)}", src=a_src)
                if tail(job["dir"]) != tail(d / win_key(w)):
                    raise ResultError(f"{a_src}: job {p}/{win_key(w)} is {job['dir']}, not {d}")
                if job["manifest_sha256"] != hashlib.sha256(mp.read_bytes()).hexdigest():
                    raise ResultError(f"{a_src}: {ms} changed since the shares were counted")
                jobs[win_key(w)] = (man, job)
        m.group(
            f"Maps and mapped shares, {PNAME[p]}" + ("" if d else " (no maps: map macros n/a)"),
            prefix="rqMap",
            srcs=srcs,
        )
        for w in WINS2:
            wt = window_tok(*w)
            if ghr is not None:
                own = str(ghr.get("reference_shares", "xgb", "from"))
                if own != "this run":
                    raise ResultError(f"{ghr.src}: matched-area reference {own} is not its own")
            res_gh = ghr.window("xgb", w) if ghr else None
            res_gs = gsr.window("xgb", w) if gsr else None
            m.val(f"{pt}{wt}ShareSampleMaOwn", res_gh and res_gh.share("matched_area"), f_pct_tex)
            m.val(f"{pt}{wt}ShareSampleTsOwn", res_gh and res_gh.share("own_t_star"), f_pct_tex)
            m.val(
                f"{pt}{wt}ShareSampleMaShared", res_gs and res_gs.share("matched_area"), f_pct_tex
            )
            man, job = jobs.get(win_key(w), (None, None))
            if man is None:
                for k in MAP_NA_KEYS:
                    m.add(f"{pt}{wt}{k}", NA)
                continue
            m.add(f"{pt}{wt}ShareMapMaOwn", f_pct_tex(job["n_matched"] / job["n_valid_aoi"]))
            m.add(f"{pt}{wt}ShareMapTsOwn", f_pct_tex(job["n_tstar"] / job["n_valid_aoi"]))
            m.add(f"{pt}{wt}TMaOwn", f"{man['t_matched']:.2f}")
            m.add(f"{pt}{wt}TStar", f"{man['t_star']:.3f}")
            m.add(f"{pt}{wt}NTiles", str(len(tiles)))
            m.add(f"{pt}{wt}ValidShareAoi", f_pct_tex(job["n_valid_aoi"] / job["n_aoi"]))


# ---------------------------------------------------------------------------- shared helpers (ops)


def _pc(v: dict | None) -> tuple[float, float, float] | None:
    """{'point': x, 'ci95': [lo, hi]} -> (x, lo, hi); None if the block, point or a bound is null."""
    if not v:
        return None
    pt, ci = v.get("point"), v.get("ci95") or [None, None]
    if pt is None or ci[0] is None or ci[1] is None:
        return None
    return float(pt), float(ci[0]), float(ci[1])


def _pc_req(v: dict, src: str, what: str) -> tuple[float, float, float]:
    """_pc that refuses a null point or bound."""
    x = _pc(v)
    if x is None:
        raise ResultError(f"{src}: {what} has a null point or interval bound")
    return x


def _close(a: float, b: float, what: str, src: str, tol: float = 1e-9) -> None:
    if abs(float(a) - float(b)) > tol:
        raise ResultError(f"{src}: {what} is {a}, expected {b}")


def f_pct1_tex(x: float) -> str:
    """Rate as percent with one decimal (operating-threshold rates sit in the single digits)."""
    return f"{100.0 * x:.1f}" + r"\%"


def f_thr(x: float) -> str:
    return f"{x:.2f}"


def k_tok(k: int) -> str:
    """kNN k as a macro word: 5 -> Five, 100 -> OneHundred, 200 -> TwoHundred."""
    h, r = divmod(int(k), 100)
    return words(h) + "Hundred" + (words(r) if r else "") if h else words(int(k))


def _gh_tstar(ghr: RunV2 | None) -> float | None:
    return ghr.window("xgb", TRAIN).threshold("own_t_star") if ghr is not None else None


# ---------------------------------------------------------------------------- reference heads (RH, RK)


LR_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
KNN_NARROW = [5, 10, 20, 50]
KNN_WIDE = [5, 10, 20, 50, 100, 200]
REF_UNITS = (("own", "Own"), ("common", "Common"))
# (macro token, sources key, config key in ref_heads_result.json, grid key)
REF_HEADS = (("Lr", "lr_knn", "ref:lrtuned"), ("Knn", "knn_wide", "ref:knn"))
REF_NOTE = (
    "rqRef: reference heads (scripts/ref_heads.py) on the G training rows, scored like the main "
    "heads (same held-out units and bootstrap draws, paired). Lr = tuned logistic regression "
    "(C grid 1e-4..100, RH own units / RHS common units). Knn = kNN with the k grid 5-200 "
    "(RHK / RHKS), the main kNN row; KnnNarrow = the kNN of RH / RHS (k grid 5-50, chosen at "
    "the grid edge k = 50), kept only as a note. kNN is an evaluation-only baseline, declared "
    "not eligible as map head (map_head_eligible false, checked). Own = own units of GH_<p>, "
    "Common = the common units of GS_<p>; Minus<Xgb|Lr> = reference head minus the run's head "
    "on the same draws (Lr only on own units)."
)


def _ref_guard(
    doc: dict,
    s_: str,
    src: Sources,
    p: str,
    units: str,
    base: RunV2 | None,
    ghr: RunV2 | None,
    knn_grid: list[int],
    with_lr: bool,
) -> None:
    """One ref_heads_result.json: mining-site drop, the GH run and GH/GS output it pairs with
    (the run's own xgb reproduces that output to the last digit, interval included), the
    grids and the kNN map-head exclusion."""
    check_drop(doc, s_, src.drop)
    for key, c in req(doc, "configs", src=s_).items():
        for wk, wb in req(c, "windows", src=s_).items():
            sets = req(wb, "sets", src=s_)
            check_no_class({k: v["summary"] for k, v in sets.items()}, s_, src.drop)
            if wk not in {f"{w[0]}-{w[-1]}" for w in WINS2}:
                raise ResultError(f"{s_}: {key} window {wk} is not one of {WINS2}")
    want = f"GH_{p}" if units == "own" else f"GS_{p}"
    if Path(req(doc, "results", src=s_)).name != want:
        raise ResultError(f"{s_}: results {doc['results']} is not {want}")
    if ghr is not None and norm_run(req(doc, "run", src=s_)) != norm_run(ghr.get("run")):
        raise ResultError(f"{s_}: run {doc['run']} is not the GH_{p} run {ghr.get('run')}")
    if units == "own":
        if doc.get("matched_share") != "own" or doc.get("units_from") is not None:
            raise ResultError(
                f"{s_}: an own-unit run with matched_share {doc.get('matched_share')}"
            )
        if list(req(doc, "pair_heads", src=s_)) != ["xgb", "lr"]:
            raise ResultError(f"{s_}: pair_heads {doc['pair_heads']} != ['xgb', 'lr']")
    else:
        if doc.get("matched_share") != "xgb":
            raise ResultError(f"{s_}: a common-unit run must take the GS share (matched_share xgb)")
        _close(req(doc, "reference_shares", "xgb", "share", src=s_), src.ref_share, "share", s_)
        uf = req(doc, "units_from", "paths", src=s_)
        if not {f"G_{q}" for q in MAIN3} <= {Path(x).name for x in uf}:
            raise ResultError(f"{s_}: units_from {uf} lacks a G run (not common units)")
    if base is not None:
        allx = req(doc, "configs", "all:xgb", src=s_)
        _close(allx["t_star"], base.window("xgb", TRAIN).threshold("own_t_star"), "xgb t*", s_)
        for w in WINS2:
            res = base.window("xgb", w)
            for s, _ in SETS:
                sm = req(allx, "windows", f"{w[0]}-{w[-1]}", "sets", s, "summary", src=s_)
                mine, ref = sm_tf(sm, s_, "unit_mean"), tf(res, s, "unit_mean")
                if mine is None or any(abs(a - b) > 1e-9 for a, b in zip(mine, ref, strict=True)):
                    raise ResultError(
                        f"{s_}: all:xgb site AUROC {w} {s} {mine} does not reproduce {res.src} {ref}"
                    )
    kc = req(doc, "config", "knn", src=s_)
    if list(req(kc, "grid", src=s_)) != knn_grid:
        raise ResultError(f"{s_}: kNN grid {kc['grid']} != {knn_grid}")
    if kc.get("map_head_eligible") is not False or (
        req(doc, "configs", "ref:knn", src=s_).get("map_head_eligible") is not False
    ):
        raise ResultError(f"{s_}: kNN must be declared not eligible as map head")
    if with_lr:
        if [float(c) for c in req(doc, "config", "lrtuned", "grid", src=s_)] != LR_GRID:
            raise ResultError(f"{s_}: LR C grid is not {LR_GRID}")
    elif "ref:lrtuned" in doc["configs"]:
        raise ResultError(f"{s_}: the wide-k kNN run also holds a tuned LR")


def _cv(doc: dict, s_: str, head: str, v: Any) -> tuple[float, float]:
    pv = req(doc, "config", head, "cv", "per_value", str(v), src=s_)
    return float(pv["mean_auroc_weighted"]), float(pv["mean_auroc"])


REF_EXTRA_SETS = (("field_sets", "Field"), ("coldci", "Coldci"))
REF_EXTRA_WINS = (("2019-2021", "WinNineteenTwentyOne"), ("2023-2025", "WinTwentyThreeTwentyFive"))


def _tf_ci(blk: dict, level: str) -> tuple[float, float, float] | None:
    """(point, lo, hi) AUROC of a summary or a delta's threshold_free block at level."""
    tf = blk.get("threshold_free") or {}
    b = tf.get(level) or {}
    if "auroc" in b and isinstance(b["auroc"], dict):  # delta layout: metric first
        a = b["auroc"]
        return (a["point"], a["ci95"][0], a["ci95"][1]) if a.get("point") is not None else None
    if (b.get("point") or {}).get("auroc") is None:  # summary layout: point / ci95 first
        return None
    return (b["point"]["auroc"], b["ci95"]["auroc"][0], b["ci95"]["auroc"][1])


MLP_EXTRA_SEEDS = {1: "One", 2: "Two"}  # MLP head seeds beyond 0 (init, dropout, early stopping)


def _mlp_extra_seed_macros(
    m: Macros,
    extra: dict[tuple[str, str], list[tuple[float, float, float]]],
    rms_hs: dict,
    allseeds: dict[tuple[str, str, str], list],
) -> None:
    """Range of the site-AUROC difference MLP minus XGBoost over the extra MLP seeds and the
    three products, field sets, 2019-2021 (\\rqRefMlpSeedsMinusXgbSiteField...Min/Max), and
    the range of the MLP site AUROC over all seeds on the COLD-CI set, 2023-2025. Guards, over
    all seeds (0 and the extra ones), for the claims the text makes: every 2019-2021 field-set
    interval lies above zero, every 2023-2025 field-set interval includes zero, on the COLD-CI
    set in 2023-2025 the MLP stays below XGBoost for AEF and OlmoEarth, and that cell (AEF,
    COLD-CI, 2023-2025) has the largest seed spread of the MLP site AUROC. Only when every
    extra seed ran for every product."""
    if any(d is None for hs in rms_hs.values() for d in hs.values()):
        return
    n_runs = sum(len(hs) for hs in rms_hs.values())
    old = extra.get(("Field", "WinNineteenTwentyOne"), [])
    if len(old) != n_runs:
        raise ResultError(f"MLP extra seeds: {len(old)} field deltas, expected {n_runs}")
    n_seeds = 1 + len(MLP_EXTRA_SEEDS)
    for key, rows in allseeds.items():
        if len(rows) != n_seeds or any(r[0] is None or r[1] is None for r in rows):
            raise ResultError(f"MLP seeds: {key} has {len(rows)} of {n_seeds} complete seeds")
    for p in MAIN3:
        f_old = allseeds[(p, "Field", "WinNineteenTwentyOne")]
        f_new = allseeds[(p, "Field", "WinTwentyThreeTwentyFive")]
        cold = allseeds[(p, "Coldci", "WinTwentyThreeTwentyFive")]
        if any(r[1][1] <= 0 for r in f_old):
            raise ResultError(f"MLP seeds: {p} 2019-2021 field-set interval not above zero")
        if any(not (r[1][1] <= 0 <= r[1][2]) for r in f_new):
            raise ResultError(f"MLP seeds: {p} 2023-2025 field-set interval excludes zero")
        if p in ("aef", "olmo") and any(r[1][2] >= 0 for r in cold):
            raise ResultError(f"MLP seeds: {p} COLD-CI 2023-2025 MLP minus XGBoost not below zero")
        sites = [r[0][0] for r in cold]
        m.val(f"MlpSeeds{PTOK[p]}SiteColdciWinTwentyThreeTwentyFiveMin", min(sites), f_auc)
        m.val(f"MlpSeeds{PTOK[p]}SiteColdciWinTwentyThreeTwentyFiveMax", max(sites), f_auc)
    spread = {k: max(r[0][0] for r in v) - min(r[0][0] for r in v) for k, v in allseeds.items()}
    top = ("aef", "Coldci", "WinTwentyThreeTwentyFive")
    if any(v >= spread[top] for k, v in spread.items() if k != top):
        raise ResultError("MLP seeds: AEF COLD-CI 2023-2025 is not the largest seed spread")
    m.val("MlpSeedsMinusXgbSiteFieldWinNineteenTwentyOneMin", min(v[0] for v in old), f_signed_auc)
    m.val("MlpSeedsMinusXgbSiteFieldWinNineteenTwentyOneMax", max(v[0] for v in old), f_signed_auc)


def ref_extra_section(m: Macros, src: Sources, gs: dict, gh: dict, out: dict) -> None:
    """Revision (2026-11-24): the tuned LR on the dequantised AEF embedding
    (RHD_aef, own units, paired with the run's xgb and int8 lr) and the MLP comparison
    classifier (RMS_<p>, common units, paired with the run's xgb). Pixel and site AUROC and
    the paired deltas per window and set, from ref_heads_result.json."""
    sec = src.section("ref_extra")
    rhd = src.path_for("rhd", sec.get("rhd_aef"), "aef")
    rms = src.per_product("rms", MAIN3, "ref_extra", "mlp_common")
    rms_hs = {
        hs: src.per_product("rms", MAIN3, "ref_extra", f"mlp_common_hs{hs}")
        for hs in MLP_EXTRA_SEEDS
    }
    out["ref_extra"] = {}
    jobs = [("aef", rhd, "lrtuned", "DeqAefLr", ("xgb", "lr"), "aef_dequantised", "own")]
    jobs += [(p, rms[p], "mlp", f"Mlp{PTOK[p]}", ("xgb",), "as_cached", "common") for p in MAIN3]
    jobs += [
        (p, rms_hs[hs][p], "mlp", f"MlpHs{tk}{PTOK[p]}", ("xgb",), "as_cached", "common")
        for hs, tk in MLP_EXTRA_SEEDS.items()
        for p in MAIN3
    ]
    extra: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    allseeds: dict[tuple[str, str, str], list] = {}  # (product, set, window) -> [(site, delta)]
    for p, d, head, tok, pairs, want_input, units in jobs:
        if d is None:
            continue
        f = d / "ref_heads_result.json"
        doc, s_ = load_json(f), T.rel(f)
        if doc.get("embedding") != p:
            raise ResultError(f"{s_}: embedding {doc.get('embedding')} is not {p}")
        if (doc.get("reference_input") or "as_cached") != want_input:
            raise ResultError(
                f"{s_}: reference input {doc.get('reference_input')} is not {want_input}"
            )
        if units == "common" and not doc.get("units_from"):
            raise ResultError(f"{s_}: an MLP run must use the common units (--units-from)")
        if units == "own" and doc.get("units_from"):
            raise ResultError(f"{s_}: the dequantised LR run must use own units")
        base = (gh if units == "own" else gs).get(p)
        base_root = getattr(base, "root", base)
        if base_root is not None and Path(doc["results"]).name != Path(str(base_root)).name:
            raise ResultError(f"{s_}: paired with {doc['results']}, expected {base_root}")
        want_seed = next(
            (hs for hs, tk in MLP_EXTRA_SEEDS.items() if tok.startswith(f"MlpHs{tk}")),
            0 if tok.startswith("Mlp") else None,
        )
        if want_seed is not None and doc.get("head_seed") != want_seed:
            raise ResultError(
                f"{s_}: head seed {doc.get('head_seed')}, the {tok} macros need {want_seed}"
            )
        cfg = req(doc, "configs", f"ref:{head}", src=s_)
        m.group(
            f"Comparison classifier {head} ({p}, {units} units, input {want_input}): AUROC and "
            "paired deltas (minus the run's heads, same draws)",
            prefix="rqRef",
            srcs=[s_],
        )
        m.val(f"{tok}TStar", req(doc, "config", head, "t_star", src=s_), lambda x: f"{x:.3f}")
        if head == "mlp":
            mc = req(doc, "config", "mlp", src=s_)
            fits = [*mc["cv"]["per_value"][mc["setting"]]["fits"], mc["final_fit"]]
            m.val(f"{tok}EpochsMax", max(f["n_epochs_run"] for f in fits), str)
            m.val(f"{tok}BestEpochMax", max(f["best_epoch"] or 0 for f in fits), str)
            m.val(f"{tok}Device", ", ".join(mc.get("devices") or []), str)
            m.val(f"{tok}RowSplitFallbacks", mc.get("n_fits_row_split_fallback"), str)
        for w, wt in REF_EXTRA_WINS:
            for st, stt in REF_EXTRA_SETS:
                blk = req(cfg, "windows", w, "sets", st, src=s_)
                for lvl, lt in (("pixel", "Pix"), ("unit_mean", "Site")):
                    site = _tf_ci(blk["summary"], lvl)
                    m.add_ci(f"{tok}{lt}Auroc{stt}{wt}", site, f_auc)
                    for ph in pairs:
                        dl = req(blk, f"delta_vs_all_{ph}", src=s_)
                        if not dl.get("same_composition", True):
                            raise ResultError(
                                f"{s_}: {head} vs {ph} {w} {st} not on the same units"
                            )
                        v = _tf_ci(dl["delta"], lvl)
                        m.add_ci(f"{tok}Minus{ph.capitalize()}{lt}{stt}{wt}", v, f_signed_auc)
                        if want_seed and lt == "Site" and ph == "xgb" and v is not None:
                            extra.setdefault((stt, wt), []).append(v)
                        if head == "mlp" and lt == "Site" and ph == "xgb":
                            allseeds.setdefault((p, stt, wt), []).append((site, v))
        out["ref_extra"][tok] = s_
    # the seed macros draw on every MLP run (seed 0 and the extra head seeds), not the last group
    m.cur_src = sorted({v for k, v in out["ref_extra"].items() if k.startswith("Mlp")})
    _mlp_extra_seed_macros(m, extra, rms_hs, allseeds)


E4M_CMP = (
    ("w2019-2021_own_vs_kal_own", "WinNineteenTwentyOneOwn"),
    ("w2019-2021_kal065share_vs_kal_065", "WinNineteenTwentyOneKalSixtyFive"),
    ("w2023-2025_own_vs_kal_own", "WinTwentyThreeTwentyFiveOwn"),
    ("w2023-2025_kal065share_vs_kal_065", "WinTwentyThreeTwentyFiveKalSixtyFive"),
)


def _pci3(b: dict | None) -> tuple[float, float, float] | None:
    if not b or b.get("point") is None:
        return None
    return (b["point"], b["ci95"][0], b["ci95"][1])


def _op_rate(sm: dict, op: str, metric: str) -> tuple[float, float, float] | None:
    lvl = sm["primary_level"]
    row = sm["operating_points"][op][lvl]
    if row["point"].get(metric) is None:
        return None
    return (row["point"][metric], row["ci95"][metric][0], row["ci95"][metric][1])


E4M_PRODUCTS = {"olmo": ("Olmo", "OlmoEarth"), "tessera": ("Tess", "TESSERA")}
# the base-model run (G set-up, no mining sites) whose maps each E4m run must have read
E4M_MODEL_RUN = {
    "olmo": "yrwindow_20261101_070058_drop-galamsey",
    "tessera": "yrwindow_20261101_054822_drop-galamsey",
}


def e4m_section(m: Macros, src: Sources, out: dict) -> None:
    """Revision (2026-11-24): the released OlmoEarth map against the Kalischek
    map on E4's held-out pixels and draws (scripts/e4m_kalischek_maps.py), and the
    young-farm filter for that map. 2026-12-15: also the TESSERA map (prefix
    rqTwoTessMapKal), when the sources file lists it."""
    for p, (tok, name) in E4M_PRODUCTS.items():
        if p == "olmo" or p in src.section("e4m"):
            _e4m_product(m, src, out, p, tok, name)


def _e4m_product(m: Macros, src: Sources, out: dict, p: str, ptok: str, pname: str) -> None:
    d = src.path_for("e4m", src.section("e4m", p), p)
    if d is None:
        return
    f = d / "e4m_result.json"
    doc, s_ = load_json(f), T.rel(f)
    if doc.get("product") != p:
        raise ResultError(f"{s_}: product {doc.get('product')} is not {p}")
    for name, st in doc["sets"].items():
        if not st.get("draws_fingerprint_equals_E4"):
            raise ResultError(f"{s_}: {name} draws differ from E4")
    for w, mp in req(doc, "map_models", src=s_).items():
        if E4M_MODEL_RUN[p] not in str(mp):
            raise ResultError(f"{s_}: {w} map model {mp} is not the base run {E4M_MODEL_RUN[p]}")
    m.group(
        f"{pname} map vs the Kalischek map on E4's held-out pixels (E4m); deltas {pname} minus "
        "Kalischek, percentage points, paired on the same draws",
        prefix=f"rqTwo{ptok}MapKal",
        srcs=[s_],
    )
    ops, sh = doc["operating_points"], doc["aoi_shares"]
    m.val("ThrOwn", ops["ours_2019-2021"]["own_share"], lambda x: f"{x:.2f}")
    m.val(
        "ThrOwnWinTwentyThreeTwentyFive", ops["ours_2023-2025"]["own_share"], lambda x: f"{x:.2f}"
    )
    m.val("KalThrOwn", ops["kalischek"]["own_share"], lambda x: f"{x:.2f}")
    m.val("ThrKalShare", ops["ours_2019-2021"]["kal065_share"], lambda x: f"{x:.2f}")
    m.val(
        "ThrKalShareWinTwentyThreeTwentyFive",
        ops["ours_2023-2025"]["kal065_share"],
        lambda x: f"{x:.2f}",
    )
    m.val("OwnShare", sh["ours_2019-2021"]["own_share"], T.f_pct_tex)
    m.val("OwnShareOneDec", sh["ours_2019-2021"]["own_share"], lambda x: f"{100 * x:.1f}" + r"\%")
    m.val("KalShareSixtyFive", sh["kalischek"]["kalischek_065"], lambda x: f"{100 * x:.1f}" + r"\%")
    fs = doc["sets"]["field_sets"]
    m.val("NUnitsField", fs["composition"]["n_units"], T.f_int)
    m.val("NUnitsFieldFull", fs["composition_full"]["n_units"], T.f_int)
    for w, wt in (("2019-2021", "WinNineteenTwentyOne"), ("2023-2025", "WinTwentyThreeTwentyFive")):
        m.add_ci(f"AurocOurs{wt}", _tf_ci(fs["products"][f"ours_{w}"], "pixel"), f_auc)
    m.add_ci("AurocKal", _tf_ci(fs["products"]["kalischek"], "pixel"), f_auc)
    for cid, tok in E4M_CMP:
        c = req(doc, "comparisons", cid, src=s_)
        w = c["ours"]["window"]
        m.add_ci(f"DeltaDet{tok}", _pci3(c["detection_field_set_cocoa_units"]), T.f_signed_pp1)
        m.add_ci(
            f"DeltaCom{tok}", _pci3(c["commission_ghana_other_land_use_units"]), T.f_signed_pp1
        )
        m.add_ci(f"DeltaAuroc{tok}", _pci3(c["by_set"]["field_sets"]["pixel_auroc"]), f_signed_auc)
        m.val(f"Verdict{tok}", c["verdict"], T.verdict_label)
        our_op, kal_op = c["ours"]["operating_point"], c["kalischek"]["operating_point"]
        fsp, ghp = fs["products"], doc["sets"]["ghana"]["products"]
        m.add_ci(f"DetOurs{tok}", _op_rate(fsp[f"ours_{w}"], our_op, "recall"), T.f_pct_tex)
        m.add_ci(f"DetKal{tok}", _op_rate(fsp["kalischek"], kal_op, "recall"), T.f_pct_tex)
        m.add_ci(f"ComOurs{tok}", _op_rate(ghp[f"ours_{w}"], our_op, "fpr"), T.f_pct_tex)
        m.add_ci(f"ComKal{tok}", _op_rate(ghp["kalischek"], kal_op, "fpr"), T.f_pct_tex)
        # per-class false-positive-rate differences on the Ghana set (share of the surveyed
        # non-cocoa sites of each class called cocoa), guarded against the per-class rates
        g = req(c, "by_set", "ghana", src=s_)
        if g.get("same_composition") is not True:
            raise ResultError(f"{s_}: {cid} Ghana units differ between {pname} and Kalischek")
        lvl = req(ghp[f"ours_{w}"], "primary_level", src=s_)
        if lvl != req(ghp["kalischek"], "primary_level", src=s_) or lvl != g.get("level"):
            raise ResultError(f"{s_}: {cid} Ghana primary levels differ")
        if set(req(g, "per_class", src=s_)) - {"cocoa"} != set(RQ3_CLASSES):
            raise ResultError(f"{s_}: {cid} Ghana non-cocoa classes are not {RQ3_CLASSES}")
        o = req(ghp[f"ours_{w}"], "operating_points", our_op, lvl, "per_class_called_cocoa", src=s_)
        k = req(ghp["kalischek"], "operating_points", kal_op, lvl, "per_class_called_cocoa", src=s_)
        for cls in RQ3_CLASSES:
            v = _pc_req(req(g, "per_class", cls, src=s_), s_, f"{cid} {cls}")
            _close(v[0], o[cls]["point"] - k[cls]["point"], f"{cid} {cls} delta", s_)
            m.add_ci(f"DeltaCom{T.class_tok(cls)}Ghana{tok}", v, T.f_signed_pp1)
    yf = doc.get("young_farm") or {}
    fsy = (yf.get("sets") or {}).get("field_sets")
    if fsy:
        m.val("YfRemoved", fsy["n_units_removed"], T.f_int)
        m.add_ci(
            "YfSiteBefore",
            _tf_ci({"threshold_free": {"x": fsy["before"]["site_auroc"]}}, "x"),
            f_auc,
        )
        m.add_ci(
            "YfSiteAfter", _tf_ci({"threshold_free": {"x": fsy["after"]["site_auroc"]}}, "x"), f_auc
        )
    out["e4m" if p == "olmo" else f"e4m_{p}"] = s_
    out.setdefault("e4m_docs", {})[p] = (doc, s_)  # for the figure kalischek_diff


# E4 (AEF) and E4m (TESSERA, OlmoEarth): paired differences to the Kalischek map, top to bottom
KAL_DIFF_ROWS = (
    ("aef", "own", "AEF\nat own target share"),
    ("tessera", "own", "TESSERA\nat own target share"),
    ("tessera", "kal", "TESSERA\nat Kalischek 0.65 area"),
    ("olmo", "own", "OlmoEarth\nat own target share"),
    ("olmo", "kal", "OlmoEarth\nat Kalischek 0.65 area"),
)


def _kal_diff_cmp(out: dict, p: str, op: str, wk: str) -> tuple[dict, str] | None:
    """The comparison block of one row: E4's AEF at its area-matched threshold against the
    Kalischek map at the same mapped area (own share), or E4m's product map at its own target
    share against the Kalischek map at that share (own) or both at the cocoa area of the
    Kalischek map at 0.65 (kal)."""
    if p == "aef":
        e4 = out.get("e4_doc")
        if not e4 or op != "own":
            return None
        doc, s_ = e4
        return req(doc, "comparisons", f"w{wk}_matched_vs_kal_matched", src=s_), s_
    e4m = (out.get("e4m_docs") or {}).get(p)
    if not e4m:
        return None
    doc, s_ = e4m
    key = f"w{wk}_own_vs_kal_own" if op == "own" else f"w{wk}_kal065share_vs_kal_065"
    return req(doc, "comparisons", key, src=s_), s_


def kalischek_diff_figure(out: dict, figures: Path) -> None:
    """Figure kalischek_diff.pdf: our map minus the Kalischek map in the detection rate of the
    field-set cocoa sites and the false-positive rate of the surveyed non-cocoa sites of Ghana,
    percentage points with the 95% interval of the paired block bootstrap (E4 for AEF, E4m for
    TESSERA and OlmoEarth), per window (marker), one row per product and operating point."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import o1_curves as oc

    wins = {"2019-2021": ("o", 1.0), "2023-2025": ("s", 0.0)}  # marker, fill (1 = filled)
    panels = (
        ("detection_field_set_cocoa_units", "Detection rate,\nfield-set cocoa sites"),
        ("commission_ghana_other_land_use_units", "False-positive rate,\nGhana non-cocoa sites"),
    )
    srcs: set[str] = set()
    rows = []
    for p, op, label in KAL_DIFF_ROWS:
        got = {wk: _kal_diff_cmp(out, p, op, wk) for wk in wins}
        if all(g is None for g in got.values()):
            continue
        rows.append((p, label, got))
        srcs |= {g[1] for g in got.values() if g}
    if not rows:
        return
    with plt.rc_context(FIG_RC):
        fig, axes = plt.subplots(
            1, 2, figsize=(FIG_TEXT_W, 0.8 + 0.5 * len(rows)), sharey=True, layout="constrained"
        )
        for ax, (key, title) in zip(axes, panels, strict=True):
            ax.axvline(0, color=oc.C_INK, lw=0.9)
            for r, (p, _, got) in enumerate(rows):
                c = oc.PRODUCT_COLORS[PNAME[p]]
                for k, (wk, (mk, fill)) in enumerate(wins.items()):
                    g = got[wk]
                    if g is None:
                        continue
                    v = _pci3(req(g[0], key, src=g[1]))
                    if v is None:
                        continue
                    _hbar(
                        ax,
                        v,
                        r + (k - 0.5) * 0.36,
                        100,
                        fmt=mk,
                        ms=5,
                        color=c,
                        mfc=c if fill else "white",
                        mew=1.2,
                    )
            for r in range(len(rows) - 1):
                if rows[r][0] != rows[r + 1][0]:
                    ax.axhline(r + 0.5, color=oc.GRID_C, lw=0.8)
            ax.grid(axis="x", color=oc.GRID_C, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.tick_params(axis="y", length=0)
            ax.set_title(title)
            ax.margins(x=0.06)
        fig.supxlabel("Our map minus Kalischek map (percentage points)", fontsize=9)
        axes[0].set_yticks(range(len(rows)), [x[1] for x in rows])
        handles = [
            plt.Line2D(
                [], [], marker=mk, ls="", ms=5, color=oc.C_INK, mfc=oc.C_INK if f else "white"
            )
            for mk, f in wins.values()
        ]
        fig.legend(
            handles,
            [f"Applied to {wk.replace('-', chr(8211))}" for wk in wins],
            loc="outside upper center",
            ncol=2,
            frameon=False,
        )
        _save_figure(fig, out, figures, KAL_DIFF_FIGURE, sorted(srcs))
        plt.close(fig)


R6_HEADS = {"xgb": "Xgb", "lrtuned": "Lrtuned", "mlp": "Mlp", "knn": "Knn"}
R6_PAIRS = {
    "aef-tessera": "AefMinusTess",
    "aef-olmo": "AefMinusOlmo",
    "tessera-olmo": "TessMinusOlmo",
}


def r6_section(m: Macros, src: Sources, out: dict) -> None:
    """Revision (2026-11-24): product differences per classifier on the common test
    sites, paired on the stored draws (scripts/supplement/r6_head_pairs.py)."""
    d = src.path_for("r6", src.section("r6"), None)
    if d is None:
        return
    f = d / "r6_result.json"
    doc, s_ = load_json(f), T.rel(f)
    m.group(
        "Product differences per classifier (site AUROC, common test sites, paired, R6); "
        "the xgb rows must reproduce the GS pairs",
        prefix="rqRefPair",
        srcs=[s_],
    )
    for head, ht in R6_HEADS.items():
        hb = (doc.get("heads") or {}).get(head)
        if hb is None:
            raise ResultError(f"{s_}: no head {head}")
        for w, wt in REF_EXTRA_WINS:
            for st, stt in REF_EXTRA_SETS:
                b = hb[w][st]
                for pair, pt in R6_PAIRS.items():
                    x = b["pairs"][pair]
                    m.add_ci(
                        f"{ht}{pt}{stt}{wt}", (x["delta"], x["ci95"][0], x["ci95"][1]), f_signed_auc
                    )
                for p in MAIN3:
                    a = b["auroc"][p]
                    m.add_ci(
                        f"{ht}{PTOK[p]}SiteAuroc{stt}{wt}",
                        (a["point"], a["ci95"][0], a["ci95"][1]),
                        f_auc,
                    )
    out["r6"] = s_


R6D_HEADS = {"lrtuned_deq": ("lrtuned", "Lrtuned"), "knn_deq": ("knn", "Knn")}
R6D_PAIRS = {"aef-tessera": "AefMinusTess", "aef-olmo": "AefMinusOlmo"}


def r6d_section(m: Macros, src: Sources, out: dict) -> None:
    """Revision (2026-11-26): the per-classifier product differences of R6 with AEF on its
    dequantised embedding (scripts/supplement/r6_head_pairs.py --heads lrtuned_deq,knn_deq; AEF runs
    h200_rd/RHDS_aef and RHKDS_aef, ref_heads.py --dequantise-aef on the common units; TESSERA
    and OlmoEarth are the R6 runs, unchanged). Macros \\rqRefDeqPair<Head>..., parallel to
    \\rqRefPair<Head>...: AEF minus TESSERA and AEF minus OlmoEarth (site AUROC, paired, same
    draws), the dequantised AEF site AUROC, and the AEF run's chosen C or k and t*.
    Guards (stop otherwise): the TESSERA and OlmoEarth inputs are R6's files (same sha256) and
    give R6's AUROCs and TESSERA minus OlmoEarth exactly, on the same sites and draws; the AEF
    input is another file, its sha256 matches, its reference input is aef_dequantised, it uses
    the common units and the GS draws, and it ran the same grid as the quantised AEF run."""
    d = src.path_for("r6d", src.section("r6d"), None)
    if d is None:
        return
    r6_dir = src.path_for("r6", src.section("r6"), None)
    if r6_dir is None:
        raise ResultError("r6d needs the r6 source (TESSERA and OlmoEarth are R6's runs)")
    f = d / "r6_result.json"
    doc, s_ = load_json(f), T.rel(f)
    r6 = load_json(r6_dir / "r6_result.json")
    if set(doc.get("heads") or {}) != set(R6D_HEADS):
        raise ResultError(
            f"{s_}: heads {sorted(doc.get('heads') or {})}, expected {sorted(R6D_HEADS)}"
        )
    m.group(
        "Product differences per classifier with AEF dequantised (site AUROC, common test "
        "sites, paired, R6D); TESSERA and OlmoEarth must reproduce R6",
        prefix="rqRefDeqPair",
        srcs=[s_, T.rel(r6_dir / "r6_result.json")],
    )
    for head, (base, ht) in R6D_HEADS.items():
        ins, ins6 = doc["inputs"][head], r6["inputs"][base]
        for p in ("tessera", "olmo"):
            for k, v in ins[p].items():
                if v["sha256"] != ins6[p][k]["sha256"]:
                    raise ResultError(f"{s_}: {head} {p} {k} is not R6's input")
        aef = ins["aef"]
        if aef["result"]["sha256"] == ins6["aef"]["result"]["sha256"]:
            raise ResultError(f"{s_}: {head} AEF input is R6's quantised run")
        rp = Path(aef["result"]["path"])
        if hashlib.sha256(rp.read_bytes()).hexdigest() != aef["result"]["sha256"]:
            raise ResultError(f"{s_}: {rp} changed since R6D")
        run = load_json(rp)
        q_run = load_json(Path(ins6["aef"]["result"]["path"]))
        if run.get("reference_input") != "aef_dequantised":
            raise ResultError(f"{rp}: reference input {run.get('reference_input')}")
        if not run.get("units_from") or Path(run["results"]).name != "GS_aef":
            raise ResultError(f"{rp}: not on the common units with the GS_aef draws")
        cfg_key = {"lrtuned": "lrtuned", "knn": "knn"}[base]
        cfg, q_cfg = run["config"][cfg_key], q_run["config"][cfg_key]
        if list(cfg["grid"]) != list(q_cfg["grid"]):
            raise ResultError(f"{rp}: {base} grid {cfg['grid']}, quantised run {q_cfg['grid']}")
        for key in ("seed", "head_seed", "n_rows", "n_splits", "bootstrap", "matched_share"):
            if run.get(key) != q_run.get(key):
                raise ResultError(f"{rp}: {key} {run.get(key)} differs from the quantised run")
        if base == "knn" and cfg.get("standardise") != q_cfg.get("standardise"):
            raise ResultError(f"{rp}: kNN standardise differs from the quantised run")
        m.val(f"{ht}{'C' if base == 'lrtuned' else 'K'}", cfg["C" if base == "lrtuned" else "k"],
              lambda x: f"{x:g}")  # fmt: skip
        m.val(f"{ht}TStar", cfg["t_star"], lambda x: f"{x:.3f}")
        for w, wt in REF_EXTRA_WINS:
            for st, stt in REF_EXTRA_SETS:
                b, b6 = doc["heads"][head][w][st], r6["heads"][base][w][st]
                for k in ("n_sites", "n_cells", "draws_fingerprint"):
                    if b[k] != b6[k]:
                        raise ResultError(f"{s_}: {head} {w} {st} {k} differs from R6")
                for p in ("tessera", "olmo"):
                    if b["auroc"][p] != b6["auroc"][p]:
                        raise ResultError(f"{s_}: {head} {w} {st} {p} AUROC differs from R6")
                if b["pairs"]["tessera-olmo"] != b6["pairs"]["tessera-olmo"]:
                    raise ResultError(f"{s_}: {head} {w} {st} TESSERA minus OlmoEarth != R6")
                a = b["auroc"]["aef"]
                m.add_ci(f"{ht}AefSiteAuroc{stt}{wt}", (a["point"], *a["ci95"]), f_auc)
                for pair, pt in R6D_PAIRS.items():
                    x = b["pairs"][pair]
                    m.add_ci(f"{ht}{pt}{stt}{wt}", (x["delta"], *x["ci95"]), f_signed_auc)
    out["r6d"] = s_


def ref_heads_section(m: Macros, src: Sources, gs: dict, gh: dict, out: dict) -> None:
    """Tuned LR (RH, RHS) and kNN (RHK, RHKS; RH's k 5-50 kNN as a note), per product."""
    dirs = {
        (kind, units): src.per_product(
            {"lr_knn": "rh", "knn_wide": "rk"}[kind] + ("s" if units == "common" else ""),
            MAIN3,
            "ref_heads",
            kind,
            units,
        )
        for kind in ("lr_knn", "knn_wide")
        for units, _ in REF_UNITS
    }
    out["ref"] = {}
    for p in MAIN3:
        pt = PTOK[p]
        ghr, gsr = gh.get(p), gs.get(p)
        docs: dict[tuple[str, str], tuple[dict, str]] = {}
        for (kind, units), dd in dirs.items():
            d = dd[p]
            if d is None:
                continue
            f = d / "ref_heads_result.json"
            doc, s_ = load_json(f), T.rel(f)
            base = ghr if units == "own" else gsr
            grid = KNN_NARROW if kind == "lr_knn" else KNN_WIDE
            _ref_guard(doc, s_, src, p, units, base, ghr, grid, with_lr=kind == "lr_knn")
            docs[kind, units] = (doc, s_)
        # own and common runs fit the same rows: the same choices and t*; the wide grid repeats
        # the narrow grid's CV scores
        for kind in ("lr_knn", "knn_wide"):
            if (kind, "own") in docs and (kind, "common") in docs:
                (a, sa), (b, _sb) = docs[kind, "own"], docs[kind, "common"]
                for c in ("ref:knn", "ref:lrtuned") if kind == "lr_knn" else ("ref:knn",):
                    for k in ("t_star", "k", "C"):
                        if k in a["configs"][c] and a["configs"][c][k] != b["configs"][c][k]:
                            raise ResultError(f"{sa}: {c} {k} differs from the common-unit run")
        for units, _ in REF_UNITS:
            if ("lr_knn", units) in docs and ("knn_wide", units) in docs:
                (a, sa), (b, sb) = docs["lr_knn", units], docs["knn_wide", units]
                for k in KNN_NARROW:
                    if abs(_cv(a, sa, "knn", k)[0] - _cv(b, sb, "knn", k)[0]) > 1e-9:
                        raise ResultError(f"{sb}: kNN CV at k={k} differs from {sa}")
        srcs = [s_ for _, s_ in docs.values()]
        m.group(
            f"Reference heads, {PNAME[p]}: tuned LR (RH, RHS), kNN k 5-200 (RHK, RHKS; "
            "evaluation only), kNN k 5-50 (RH, note)",
            prefix="rqRef",
            srcs=srcs,
        )
        lr = docs.get(("lr_knn", "own")) or docs.get(("lr_knn", "common"))
        kw = docs.get(("knn_wide", "own")) or docs.get(("knn_wide", "common"))
        # tuned LR: chosen C, t*, CV
        if lr:
            doc, s_ = lr
            cv = req(doc, "config", "lrtuned", "cv", src=s_)
            c = float(req(cv, "chosen", src=s_))
            ws = [_cv(doc, s_, "lrtuned", v)[0] for v in doc["config"]["lrtuned"]["grid"]]
        m.val(f"{pt}LrC", lr and c, lambda x: f"{x:g}")
        m.val(f"{pt}LrTStar", lr and lr[0]["config"]["lrtuned"]["t_star"], lambda x: f"{x:.3f}")
        m.val(f"{pt}LrCvAuroc", lr and _cv(lr[0], lr[1], "lrtuned", c)[0], f_sd)
        m.val(f"{pt}LrCvAurocUnweighted", lr and _cv(lr[0], lr[1], "lrtuned", c)[1], f_sd)
        m.val(f"{pt}LrCvAurocRange", lr and max(ws) - min(ws), f_sd)
        if (
            lr and max(ws) - min(ws) >= 1e-3
        ):  # Methods: "changes little with C (by less than 0.001)"
            raise ResultError(f"{lr[1]}: fold AUROC range over C {max(ws) - min(ws):.4f} >= 0.001")
        # kNN, wide grid (main)
        kk = kw and int(req(kw[0], "config", "knn", "cv", "chosen", src=kw[1]))
        m.val(f"{pt}KnnK", kk, str)
        m.val(f"{pt}KnnTStar", kw and kw[0]["config"]["knn"]["t_star"], lambda x: f"{x:.3f}")
        m.val(f"{pt}KnnCvAuroc", kw and _cv(kw[0], kw[1], "knn", kk)[0], f_sd)
        m.val(f"{pt}KnnCvAurocUnweighted", kw and _cv(kw[0], kw[1], "knn", kk)[1], f_sd)
        for k in KNN_WIDE:
            m.val(f"{pt}KnnCvAurocK{k_tok(k)}", kw and _cv(kw[0], kw[1], "knn", k)[0], f_sd)
        m.val(f"{pt}KnnAtGridEdge", kw and ("yes" if kk == KNN_WIDE[-1] else "no"), str)
        m.val(f"{pt}KnnRefRows", kw and kw[0]["config"]["knn"]["reference_set"]["n_rows"], f_int)
        # kNN, narrow grid (RH; note only)
        kn = lr and int(req(lr[0], "config", "knn", "cv", "chosen", src=lr[1]))
        m.val(f"{pt}KnnNarrowK", kn, str)
        m.val(f"{pt}KnnNarrowAtGridEdge", lr and ("yes" if kn == KNN_NARROW[-1] else "no"), str)
        m.val(f"{pt}KnnNarrowCvAuroc", lr and _cv(lr[0], lr[1], "knn", kn)[0], f_sd)
        # held-out scores and paired deltas
        for ht, kind, cfg in (*REF_HEADS, ("KnnNarrow", "lr_knn", "ref:knn")):
            for units, ut in REF_UNITS:
                dc = docs.get((kind, units))
                c_ = req(dc[0], "configs", cfg, src=dc[1]) if dc else None
                for w in WINS2:
                    wt = window_tok(*w)
                    for s, st in SETS:
                        blk = (
                            req(c_, "windows", f"{w[0]}-{w[-1]}", "sets", s, src=dc[1])
                            if dc
                            else None
                        )
                        sm = blk["summary"] if blk else None
                        for lvl, lt in (("unit_mean", "Site"), ("pixel", "Pix")):
                            if ht == "KnnNarrow" and lvl == "pixel":
                                continue
                            v = sm_tf(sm, dc[1], lvl) if sm else None
                            m.add_ci(f"{pt}{ht}{ut}{lt}Auroc{st}{wt}", v, f_auc)
                            out["ref"][p, ht, units, win_key(w), s, lvl] = v
                        if ht == "KnnNarrow":
                            continue
                        for vs, vt in (("xgb", "Xgb"), ("lr", "Lr")):
                            if units == "common" and vs == "lr":
                                continue
                            for lvl, lt in (("unit_mean", "Site"), ("pixel", "Pix")):
                                d = None
                                if blk is not None:
                                    dl = req(blk, f"delta_vs_all_{vs}", src=dc[1])
                                    if dl.get("same_composition") is not True:
                                        raise ResultError(
                                            f"{dc[1]}: {cfg} delta vs {vs} {w} {s} not on the "
                                            "same units"
                                        )
                                    d = _pc(
                                        req(dl, "delta", "threshold_free", lvl, "auroc", src=dc[1])
                                    )
                                m.add_ci(f"{pt}{ht}{ut}Minus{vt}{lt}{st}{wt}", d, f_signed_auc)
                                out["ref"][p, ht, units, win_key(w), s, lvl, vs] = d
    m.group("Reference heads: role of the kNN baseline", prefix="rqRef", srcs=[])
    m.add("KnnRole", "evaluation only (not eligible as map head)")


# ---------------------------------------------------------------------------- O2 operating threshold


O2_OPS = (
    ("t_op", "Op"),
    ("own_t_star", "Ts"),
    ("matched_area", "Ma"),
    ("youden_j", "Youden"),
    ("oof_recall_90", "RNinety"),
    ("oof_recall_95", "RNinetyFive"),
)
O2_SENS = ("youden_j", "oof_recall_90", "oof_recall_95")
O2_MAP_CLASSES = (("forest", "Forest"), ("worldcover", "Worldcover"))
O2_FORTY = (("primary", "Primary"), ("naturally_regenerating", "Regen"))
LEVEL_WORDS = {"unit_primary": "unit primary", "unit_vote": "unit vote", "unit_mean": "unit mean"}
O2_NOTE = (
    "rqOp: operating threshold t_op = argmin (1 - pi) FPR_w + pi FNR_w on the weighted pixel OOF "
    "probabilities of the 2019-2021 window xgb (0.01 grid, ties to higher t; "
    "scripts/operating_threshold.py), pi = Kalischek 2023 P >= 0.65 share of the AOI sample. "
    "Held-out rates on each product's OWN units with the GH draws (o2_eval.json; own t* "
    "point and bootstrap fingerprint equal GH), at the set's primary level read from the json "
    "(field sets unit_primary, COLD-CI unit_vote). Pix<Forest|Worldcover> = map-derived "
    "pixels called cocoa per class; Forest<Primary|Regen> = ForTy forest pixels. ShareMapOp "
    "= c2_maps at t_op over the valid study-area pixels (all three products). "
    "Caveat (plan 4g, corrected 2026-11-24): the 2023-2025 FPRs are an upper bound on the "
    "commission error only where the background labels predate cocoa planted after them "
    "(COLD-CI, ForTy forest, WorldCover); the field-set non-cocoa sites date from 2024-2025."
)


def _o2_eval_rates(sm: dict, op: str, s_: str) -> tuple[str, dict]:
    lvl = req(sm, "primary_level", src=s_)
    return lvl, req(sm, op, lvl, src=s_)


def prec_f1_at_pi(
    recall: float | None, fpr: float | None, pi: float
) -> tuple[float | None, float | None]:
    """Precision and F1 expected at the prevalence of cocoa P_cocoa (pi in the code; point
    values only): the test sets hold far more cocoa than the study area, so their own
    precision would be too high. prec = pi R / (pi R + (1 - pi) FPR),
    F1 = 2 prec R / (prec + R). None if an input is None
    or nothing is called cocoa."""
    if recall is None or fpr is None:
        return None, None
    called = pi * recall + (1 - pi) * fpr
    if called <= 0:
        return None, None
    prec = pi * recall / called
    return prec, 2 * prec * recall / (prec + recall)


def f_two(x: float) -> str:
    return f"{x:.2f}"


def operating_section(m: Macros, src: Sources, gh: dict, out: dict) -> None:
    """O2: pi, t_op per product (OOF), held-out rates at t_op and the sensitivity thresholds
    (own units, GH draws), and the AOI shares of the t_op maps."""
    sec = src.section("operating")
    pi_path = src.path_for("o2_pi", req(sec, "pi", src=src.src), file=True)
    pi_doc, pi_s = load_json(pi_path), T.rel(pi_path)
    pi = float(req(pi_doc, "pi", src=pi_s))
    _close(req(pi_doc, "check_against", "value", src=pi_s), pi, "check_against value", pi_s, 1e-12)
    tops = src.per_product("o2_top", MAIN3, "operating", "t_op", file=True)
    evals = src.per_product("o2_eval", MAIN3, "operating", "eval")
    maps_path = src.path_for("o2_maps", req(sec, "maps", src=src.src), file=True)
    mp_doc, mp_s = load_json(maps_path), T.rel(maps_path)
    aoi_path = src.path_for("map_aoi", src.section("maps", "aoi_shares")) / "map_aoi_shares.json"
    aoi, aoi_s = load_json(aoi_path), T.rel(aoi_path)
    map_jobs = src.section("maps", "jobs")
    tiles = list(req(mp_doc, "tiles", src=mp_s))
    if len(set(tiles)) != len(tiles) or req(mp_doc, "n_tiles", src=mp_s) != len(tiles):
        raise ResultError(f"{mp_s}: tile list holds a duplicate or n_tiles disagrees")
    if set(tiles) != set(req(aoi, "tiles", src=aoi_s)):
        raise ResultError(f"{mp_s}: tiles differ from {aoi_s}")

    m.group("O2 operating threshold: pi (Kalischek 2023 share of the AOI sample)", "rqOp", [pi_s])
    m.add("Pi", f_pct1_tex(pi))
    m.add("PiKalischekP", f"{float(req(pi_doc, 'threshold', src=pi_s)):.2f}")
    m.add("PiNSample", f_int(req(pi_doc, "n_sample", src=pi_s)))
    m.add("PiNValid", f_int(req(pi_doc, "n_valid", src=pi_s)))
    out["o2"] = {"t_op": {}, "rows": {}, "pi": pi}
    levels: dict[str, set[str]] = {s: set() for s, _ in SETS}
    eval_srcs: list[str] = []
    for p in MAIN3:
        pt, ghr = PTOK[p], gh.get(p)
        tf_, ed = tops[p], evals[p]
        if (tf_ is None) != (ed is None):
            raise ResultError(f"O2 {p}: t_op file and eval must both be given or both be null")
        top = top_s = ev = ev_s = None
        if tf_ is not None:
            top, top_s = load_json(tf_), T.rel(tf_)
            if req(top, "product", src=top_s) != p:
                raise ResultError(f"{top_s}: product {top['product']} is not {p}")
            _close(req(top, "pi", src=top_s), pi, "pi", top_s, 1e-12)
            if req(top, "pi_doc", "aoi_sample_sha256", src=top_s) != pi_doc["aoi_sample_sha256"]:
                raise ResultError(f"{top_s}: pi from another AOI sample")
            if req(top, "oof_t_star_check", "status", src=top_s) != "passed":
                raise ResultError(f"{top_s}: the OOF t* check did not pass")
            if req(top, "config_key", src=top_s) != "2019-2021_xgb":
                raise ResultError(f"{top_s}: config {top['config_key']} is not 2019-2021_xgb")
            if ghr is not None:
                if norm_run(req(top, "run", src=top_s)) != norm_run(ghr.get("run")):
                    raise ResultError(f"{top_s}: run {top['run']} is not the GH_{p} run")
                _close(req(top, "own_t_star", "threshold", src=top_s), _gh_tstar(ghr), "t*", top_s)
            # t_op is the grid argmin of the stated loss (ties to the higher t)
            cur = req(top, "curve", src=top_s)
            t_op = float(req(top, "t_op", "threshold", src=top_s))
            best = min(
                range(len(cur["loss"])), key=lambda i: (cur["loss"][i], -cur["threshold"][i])
            )
            _close(cur["threshold"][best], t_op, "t_op (curve argmin)", top_s, 1e-12)
            i = best
            _close(
                (1 - pi) * cur["fpr_w"][i] + pi * (1 - cur["recall_w"][i]),
                cur["loss"][i],
                "loss at t_op",
                top_s,
            )
            ev_path = ed / "o2_eval.json"
            ev, ev_s = load_json(ev_path), T.rel(ev_path)
            eval_srcs.append(ev_s)
            if Path(req(ev, "t_op_file", src=ev_s)).name != tf_.name:
                raise ResultError(f"{ev_s}: t_op file {ev['t_op_file']} is not {tf_.name}")
            _close(req(ev, "t_op", "threshold", src=ev_s), t_op, "t_op", ev_s, 1e-12)
            _close(req(ev, "pi", src=ev_s), pi, "pi", ev_s, 1e-12)
            if sorted(req(ev, "drop_classes", src=ev_s)) != sorted(src.drop) or sorted(
                req(ev, "class_drop", "classes", src=ev_s)
            ) != sorted(src.drop):
                raise ResultError(f"{ev_s}: drop classes are not {src.drop}")
            if ev.get("units_from") is not None or ev.get("units_restriction") is not None:
                raise ResultError(f"{ev_s}: not on the own units (units_from set)")
            if Path(req(ev, "results", src=ev_s)).name != f"GH_{p}":
                raise ResultError(f"{ev_s}: results {ev['results']} is not GH_{p}")
            if ghr is not None and norm_run(req(ev, "run", src=ev_s)) != norm_run(ghr.get("run")):
                raise ResultError(f"{ev_s}: run {ev['run']} is not the GH_{p} run")
        m.group(
            f"O2 operating threshold, {PNAME[p]}: t_op and OOF rates (weighted pixel OOF)",
            "rqOp",
            [top_s] if top_s else [],
        )
        out["o2"]["t_op"][p] = top and float(top["t_op"]["threshold"])
        m.val(f"{pt}TOp", top and top["t_op"]["threshold"], f_thr)
        m.val(f"{pt}TStar", top and top["own_t_star"]["threshold"], lambda x: f"{x:.3f}")
        m.val(f"{pt}OofRecallOp", top and top["t_op"]["recall_w"], f_pct1_tex)
        m.val(f"{pt}OofFprOp", top and top["t_op"]["fpr_w"], f_pct1_tex)
        m.val(f"{pt}OofRecallTs", top and top["own_t_star"]["recall_w"], f_pct1_tex)
        m.val(f"{pt}OofFprTs", top and top["own_t_star"]["fpr_w"], f_pct1_tex)
        for key, kt in O2_OPS:
            if key not in O2_SENS:
                continue
            blk = req(top, "sensitivity", key, src=top_s) if top else None
            m.val(f"{pt}T{kt}", blk and blk["threshold"], f_thr)
            out["o2"].setdefault("thr", {})[p, key] = blk and float(blk["threshold"])
            m.val(f"{pt}OofRecall{kt}", blk and blk["recall_w"], f_pct1_tex)
            m.val(f"{pt}OofFpr{kt}", blk and blk["fpr_w"], f_pct1_tex)
        out["o2"]["rows"][p, "oof"] = top and (top["t_op"]["recall_w"], top["t_op"]["fpr_w"])
        # held-out
        m.group(
            f"O2 held-out rates, {PNAME[p]} (own units, GH draws; primary level of each set)",
            "rqOp",
            [ev_s] if ev_s else [],
        )
        for w in WINS2:
            wk, wt = f"{w[0]}-{w[-1]}", window_tok(*w)
            wb = req(ev, "windows", wk, src=ev_s) if ev else None
            if wb is not None:
                th = req(wb, "thresholds", src=ev_s)
                want = {
                    "t_op": top["t_op"]["threshold"],
                    "own_t_star": top["own_t_star"]["threshold"],
                }
                want |= {k: top["sensitivity"][k]["threshold"] for k in O2_SENS}
                for k, v in want.items():
                    _close(req(th, k, src=ev_s), v, f"{wk} threshold {k}", ev_s)
                if ghr is not None:
                    res = ghr.window("xgb", w)
                    _close(
                        th["matched_area"], res.threshold("matched_area"), "matched area t", ev_s
                    )
                    for s, _ in SETS:
                        sm = req(wb, "sets", s, "summary", src=ev_s)
                        _lvl, r = _o2_eval_rates(sm, "own_t_star", ev_s)
                        _close(
                            req(r, "recall", "point", src=ev_s),
                            res.rate(s, "own_t_star", "recall")[0],
                            f"{wk} {s} own-t* recall (vs {res.src})",
                            ev_s,
                        )
                        fp = req(wb, "sets", s, "bootstrap", "fingerprint", src=ev_s)
                        if fp != res.set(s)["bootstrap"].get("fingerprint", fp):
                            raise ResultError(f"{ev_s}: {wk} {s} draws are not the GH draws")
            m.val(f"{pt}{wt}TMa", wb and wb["thresholds"]["matched_area"], f_thr)
            for s, st in SETS:
                sm = req(wb, "sets", s, "summary", src=ev_s) if wb else None
                if sm:
                    levels[s].add(sm["primary_level"])
                for key, kt in O2_OPS:
                    r = _o2_eval_rates(sm, key, ev_s)[1] if sm else None
                    for metric, mt in (("recall", "Recall"), ("fpr", "Fpr")):
                        v = _pc(req(r, metric, src=ev_s)) if r else None
                        m.add_ci(f"{pt}{st}{wt}{kt}{mt}", v, f_pct_tex)
                        out["o2"]["rows"][p, wk, s, key, metric] = v
                    rec = out["o2"]["rows"][p, wk, s, key, "recall"]
                    fpr = out["o2"]["rows"][p, wk, s, key, "fpr"]
                    pr, f1 = prec_f1_at_pi(rec and rec[0], fpr and fpr[0], pi)
                    m.val(f"{pt}{st}{wt}{kt}PrecPi", pr, f_two)
                    m.val(f"{pt}{st}{wt}{kt}FOnePi", f1, f_two)
                    out["o2"]["rows"][p, wk, s, key, "prec_pi"] = pr
                    out["o2"]["rows"][p, wk, s, key, "f1_pi"] = f1
            md = req(wb, "sets", "map_derived", src=ev_s) if wb else None
            for key, kt in O2_OPS:
                pcc = (
                    req(md, "summary", key, "pixel", "per_class_called_cocoa", src=ev_s)
                    if md
                    else None
                )
                for cls, ct in O2_MAP_CLASSES:
                    v = _pc(req(pcc, cls, src=ev_s)) if pcc else None
                    m.add_ci(f"{pt}{wt}{kt}Pix{ct}", v, f_pct1_tex)
                    out["o2"]["rows"][p, wk, "map_derived", key, cls] = v
                ff = (
                    req(md, "forest_forty_class", "operating_points", key, "fpr", src=ev_s)
                    if md
                    else None
                )
                for cls, ct in O2_FORTY:
                    v = _pc(req(ff, cls, src=ev_s)) if ff else None
                    m.add_ci(f"{pt}{wt}{kt}Forest{ct}", v, f_pct1_tex)
        # maps at t_op
        jobs = {}
        for w in WINS2:
            jk = f"{p}/{win_key(w)}"
            job = mp_doc["jobs"].get(jk)
            if job is None:
                continue
            if top is None or map_jobs.get(p) is None:
                raise ResultError(f"{mp_s}: job {jk} without its t_op file or c2_maps job")
            if Path(req(job, "t_op_file", src=mp_s)).name != tops[p].name:
                raise ResultError(f"{mp_s}: {jk} t_op file is not {tops[p].name}")
            _close(req(job, "t_op", src=mp_s), out["o2"]["t_op"][p], f"{jk} t_op", mp_s, 1e-12)
            if tail(req(job, "dir", src=mp_s)) != tail(src.maps_root / map_jobs[p] / win_key(w)):
                raise ResultError(f"{mp_s}: {jk} dir {job['dir']} is not the c2_maps job")
            man = src.maps_root / map_jobs[p] / win_key(w) / "manifest.json"
            if job["manifest_sha256"] != hashlib.sha256(man.read_bytes()).hexdigest():
                raise ResultError(f"{mp_s}: {T.rel(man)} changed since the t_op maps were made")
            if ghr is not None and norm_run(str(Path(job["model_path"]).parent)) != norm_run(
                ghr.get("run")
            ):
                raise ResultError(f"{mp_s}: {jk} model is not from the GH_{p} run")
            if ghr is not None:
                _close(
                    job["t_matched"], ghr.window("xgb", w).threshold("matched_area"), "t_m", mp_s
                )
            a = req(aoi, "jobs", jk, src=aoi_s)
            if a["n_valid_aoi"] != job["n_valid_aoi"] or a["n_tstar"] != job["n_tstar"]:
                raise ResultError(f"{mp_s}: {jk} pixel counts differ from {aoi_s}")
            _close(job["share_op"], job["n_op"] / job["n_valid_aoi"], f"{jk} share_op", mp_s)
            jobs[win_key(w)] = job
        if jobs and len(jobs) != len(WINS2):
            raise ResultError(f"{mp_s}: {p} has t_op maps for {sorted(jobs)} only")
        if not jobs and map_jobs.get(p) is not None and top is not None:
            raise ResultError(f"{mp_s}: no t_op maps for {p}, which has c2_maps jobs")
        m.group(
            f"O2 maps at t_op, {PNAME[p]}" + ("" if jobs else " (no maps: n/a)"),
            "rqOp",
            [mp_s, aoi_s] if jobs else [],
        )
        for w in WINS2:
            job = jobs.get(win_key(w))
            m.val(f"{pt}{window_tok(*w)}ShareMapOp", job and job["share_op"], f_pct_tex)
            m.val(f"{pt}{window_tok(*w)}MapTOp", job and job["t_op"], f_thr)
            out["o2"]["rows"][p, f"{w[0]}-{w[-1]}", "map_share"] = job and job["share_op"]
    m.group("O2 primary level per set (from o2_eval.json)", "rqOp", eval_srcs)
    out["o2"]["srcs"] = list(eval_srcs)
    for s, st in SETS:
        if len(levels[s]) > 1:
            raise ResultError(f"O2: primary level of {s} differs across products {levels[s]}")
        lv = next(iter(levels[s]), None)
        m.val(f"Level{st}", lv, lambda x: LEVEL_WORDS.get(x, x.replace("_", " ")))


O2U_CONFIGS = (("update_100_s0", "Hundred", None), ("update_25", "TwentyFive", (0, 1, 2)))
O2U_MD = "map_derived_h10"


def op_range_macros(m: Macros, out: dict) -> None:
    """Ranges over the three products quoted in the operational chapter: t_op, the 2019-2021
    field-set detection rate at t_op, and the 2023-2025 expected precision at t_op."""
    o2 = out["o2"]
    m.group("O2 ranges over the products (operational chapter text)", "rqOp", o2.get("srcs", []))

    def rng(name: str, vals: list, fmt: Any) -> None:
        ok = [v for v in vals if v is not None]
        full = len(ok) == len(vals)
        m.val(f"{name}Min", min(ok) if full else None, fmt)
        m.val(f"{name}Max", max(ok) if full else None, fmt)

    rng("RangeTOp", [o2["t_op"].get(p) for p in MAIN3], f_thr)
    rec = [o2["rows"].get((p, "2019-2021", "field_sets", "t_op", "recall")) for p in MAIN3]
    rng("RangeFieldRecallNineteenTwentyOne", [r and r[0] for r in rec], f_pct_tex)
    pr = [o2["rows"].get((p, "2023-2025", "field_sets", "t_op", "prec_pi")) for p in MAIN3]
    rng("RangeFieldPrecPiTwentyThreeTwentyFive", pr, f_two)


def update_operating_section(m: Macros, src: Sources, out: dict) -> None:
    """O2U: the updated models (U1 configs) at their own operating threshold (same rule and pi
    as O2, t_op from each config's own OOF predictions, scripts/u1_operating.py), scored on the
    2023-2025 held-out sets of the U1 run. f = 100 % one fit; f = 25 % three cell draws (range).
    Macros \\rqOp<P>Upd<F>...; rows out["o2"]["rows"][p, "upd", ...] for the O2 table."""
    sec = src.section("operating")
    if "update" not in sec:
        return
    pi = out["o2"]["pi"]
    dirs = src.per_product("o2u", MAIN3, "operating", "update")
    files = {p: (d / "eval.json" if d else None) for p, d in dirs.items()}
    u1_dirs = src.per_product("u1", MAIN3, "update")
    for p in MAIN3:
        pt = PTOK[p]
        f = files[p]
        doc = load_json(f) if f else None
        s_ = T.rel(f) if f else ""
        m.group(f"O2U updated models at their own t_op, {PNAME[p]}", "rqOp", [s_] if f else [])
        if doc is not None:
            if req(doc, "product", src=s_) != p or req(doc, "target_window", src=s_) != "2023-2025":
                raise ResultError(f"{s_}: not the {p} 2023-2025 evaluation")
            _close(req(doc, "pi", src=s_), pi, "pi", s_, 1e-12)
            if u1_dirs.get(p) is None or tail(req(doc, "u1_dir", src=s_)) != tail(u1_dirs[p]):
                raise ResultError(
                    f"{s_}: U1 run {doc['u1_dir']} is not the configured {u1_dirs[p]}"
                )
        for cfg, ft, seeds in O2U_CONFIGS:
            names = [cfg] if seeds is None else [f"{cfg}_s{k}" for k in seeds]
            vals: dict[str, list[float]] = {}
            for name in names:
                c = req(doc, "configs", name, src=s_) if doc else None
                if c is None:
                    continue
                if not str(req(c, "line_up", src=s_)).startswith("passed"):
                    raise ResultError(f"{s_}: {name} line-up check did not pass")
                top_path = Path(req(c, "t_op_file", src=s_))
                top = load_json(top_path)
                t_op = float(req(c, "thresholds", "t_op", src=s_))
                _close(req(top, "t_op", "threshold", src=T.rel(top_path)), t_op, "t_op", s_, 1e-12)
                row = {"t_op": t_op, "oof_recall": top["t_op"]["recall_w"],
                       "oof_fpr": top["t_op"]["fpr_w"]}  # fmt: skip
                for st_name in ("field_sets", "coldci"):
                    sm = req(c, "sets", st_name, "summary", src=s_)
                    lvl = req(sm, "primary_level", src=s_)
                    for metric in ("recall", "fpr"):
                        row[f"{st_name}_{metric}"] = float(
                            req(sm, "t_op", lvl, metric, "point", src=s_)
                        )
                pr, f1 = prec_f1_at_pi(row["field_sets_recall"], row["field_sets_fpr"], pi)
                row["field_sets_prec_pi"], row["field_sets_f1_pi"] = pr, f1
                pcc = req(c, "sets", O2U_MD, "summary", "t_op", "pixel", "per_class_called_cocoa",
                          src=s_)  # fmt: skip
                for cls in ("forest", "worldcover"):
                    row[cls] = float(req(pcc, cls, "point", src=s_))
                for k, v in row.items():
                    vals.setdefault(k, []).append(v)
            n = len(vals.get("t_op", []))
            if n not in (0, len(names)):
                raise ResultError(f"{s_}: {cfg} has {n} of {len(names)} draws")
            out["o2"]["rows"][p, "upd", ft] = (
                {k: (min(v), max(v)) for k, v in vals.items()} if n else None
            )
            fmt = {"t_op": f_thr, "field_sets_prec_pi": f_two, "field_sets_f1_pi": f_two,
                   "oof_recall": f_pct1_tex, "oof_fpr": f_pct1_tex,
                   "forest": f_pct1_tex, "worldcover": f_pct1_tex}  # fmt: skip
            toks = {"t_op": "TOp", "oof_recall": "OofRecall", "oof_fpr": "OofFpr",
                    "field_sets_recall": "FieldRecall", "field_sets_fpr": "FieldFpr",
                    "field_sets_prec_pi": "FieldPrecPi", "field_sets_f1_pi": "FieldFOnePi",
                    "coldci_recall": "ColdciRecall", "coldci_fpr": "ColdciFpr",
                    "forest": "PixForest", "worldcover": "PixWorldcover"}  # fmt: skip
            for k, tk in toks.items():
                fn = fmt.get(k, f_pct_tex)
                v = vals.get(k)
                if seeds is None:
                    m.val(f"{pt}Upd{ft}{tk}", v and v[0], fn)
                else:
                    m.val(f"{pt}Upd{ft}{tk}Min", v and min(v), fn)
                    m.val(f"{pt}Upd{ft}{tk}Max", v and max(v), fn)


def o2_table(out: dict, header: str) -> str:
    o2 = out["o2"]
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Operating threshold $t_{\mathrm{op}}$, XGBoost trained on 2019--2021, own "
        r"test sites. Rates in \%; out-of-fold: pixel recall and FPR; field sets and COLD-CI: "
        r"site detection rate (DR) and FPR; Mapped: share of the study area. Updated: 2023--2025 "
        r"update with all Ghana training blocks, own threshold; forest and WorldCover rates "
        r"without squares with tree cover loss. $^\dagger$At the prevalence of cocoa, "
        r"illustrative only (Section~\ref{sec:methods-operational}).}",
        r"\label{tab:v2-o2-operating}",
        r"\begin{tabular}{@{}llr" + "r" * 11 + r"@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Out-of-fold} & \multicolumn{4}{c}{Field sets} & "
        r"\multicolumn{2}{c}{COLD-CI} & \multicolumn{2}{c}{FPR pixels} & \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
        r"Product & Applied to & $t_{\mathrm{op}}$ & Recall & FPR & DR & FPR & "
        r"Prec.$^\dagger$ & F1$^\dagger$ & DR & FPR & Forest & "
        r"\begin{tabular}[b]{@{}c@{}}World\\Cover\end{tabular} & Mapped \\",
        r"\midrule",
    ]

    def pc(v: tuple | None, one: bool = False) -> str:
        if v is None:
            return "n/a"
        x = v[0] if isinstance(v, tuple) else v
        return f"{100 * x:.1f}" if one else f_pct(x)

    for p in MAIN3:
        t = o2["t_op"].get(p)
        oof = o2["rows"].get((p, "oof"))
        for w in WINS2:
            wk = f"{w[0]}-{w[-1]}"
            first = w == WINS2[0]
            cells = [PNAME[p] if first else "", wlabel(w)]
            # the same model and t_op in both windows (checked in operating_section)
            cells.append(f_thr(t) if t is not None else "n/a")
            if first:
                cells += [pc(oof[0], True), pc(oof[1], True)] if oof else ["n/a", "n/a"]
            else:
                cells += ["", ""]
            for s in ("field_sets", "coldci"):
                for metric in ("recall", "fpr"):
                    cells.append(pc(o2["rows"].get((p, wk, s, "t_op", metric))))
                if s == "field_sets":
                    for metric in ("prec_pi", "f1_pi"):
                        v = o2["rows"].get((p, wk, s, "t_op", metric))
                        cells.append("n/a" if v is None else f_two(v))
            for cls in ("forest", "worldcover"):
                cells.append(pc(o2["rows"].get((p, wk, "map_derived", "t_op", cls)), True))
            cells.append(pc(o2["rows"].get((p, wk, "map_share"))))
            lines.append(" & ".join(cells) + r" \\")
        upd = o2["rows"].get((p, "upd", "Hundred"))
        if upd is not None:
            g = {k: v[0] for k, v in upd.items()}
            cells = ["", r"Updated", f_thr(g["t_op"]),
                     f"{100 * g['oof_recall']:.1f}", f"{100 * g['oof_fpr']:.1f}",
                     f_pct(g["field_sets_recall"]), f_pct(g["field_sets_fpr"]),
                     f_two(g["field_sets_prec_pi"]), f_two(g["field_sets_f1_pi"]),
                     f_pct(g["coldci_recall"]), f_pct(g["coldci_fpr"]),
                     f"{100 * g['forest']:.1f}", f"{100 * g['worldcover']:.1f}", "n/a"]  # fmt: skip
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _youden_caption_guard(o2: dict, p: str, thr: dict) -> None:
    """The o2_youden caption says that Youden's J sets a lower threshold than t_op and raises
    both the detection rate and the false-positive rate in every row (point estimates of
    each window and set); stop the build when a row does not show it."""
    if thr["t_op"] is None or thr["youden_j"] is None or not thr["youden_j"] < thr["t_op"]:
        raise ResultError(f"O2 Youden caption: {p} threshold {thr} not lower than t_op")
    for w in WINS2:
        wk = f"{w[0]}-{w[-1]}"
        for s in ("field_sets", "coldci"):
            for metric in ("recall", "fpr"):
                a = o2["rows"].get((p, wk, s, "t_op", metric))
                b = o2["rows"].get((p, wk, s, "youden_j", metric))
                if a is None or b is None or not b[0] > a[0]:
                    raise ResultError(
                        f"O2 Youden caption: {p} {wk} {s} {metric} not higher with J ({a}, {b})"
                    )


def o2_youden_table(out: dict, header: str) -> str:
    """Supplement: the operating threshold t_op against the threshold of Youden's J (both
    from the out-of-fold pixels of the 2019-2021 model): threshold, detection and
    false-positive rate [95 % interval] of the field sets and the COLD-CI set, each product
    on its own test sites (the rqOp<P><Set><Win><Op|Youden><Recall|Fpr> macros)."""
    o2 = out["o2"]
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{The threshold that maximises Youden's $J$ is lower than the operating "
        r"threshold $t_{\mathrm{op}}$ and raises both the detection rate and the false-positive "
        r"rate in every row. Both thresholds are chosen on the weighted out-of-fold pixels of "
        r"the 2019--2021 model ($J$: out-of-fold pixel recall minus pixel false-positive rate, "
        r"the operating rule with $P_{\mathrm{cocoa}} = 0.5$); XGBoost trained on 2019--2021, "
        r"each product on "
        r"its own test sites: threshold, detection rate (DR) and false-positive rate (FPR) of "
        r"the test sites in \% [95\% interval].}",
        r"\label{tab:v2-o2-youden}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}lllrrrrr@{}}",
        r"\toprule",
        r" & & & & \multicolumn{2}{c}{Field sets} & \multicolumn{2}{c}{COLD-CI} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Product & Applied to & Threshold & $t$ & DR & FPR & DR & FPR \\",
        r"\midrule",
    ]

    def pc(v: tuple | None) -> str:
        if v is None:
            return "n/a"
        return rf"{f_pct(v[0])} {{\tiny[{f_pct(v[1])}, {f_pct(v[2])}]}}"

    rules = (("t_op", r"$t_{\mathrm{op}}$"), ("youden_j", r"Youden's $J$"))
    for p in MAIN3:
        thr = {"t_op": o2["t_op"].get(p), "youden_j": o2.get("thr", {}).get((p, "youden_j"))}
        _youden_caption_guard(o2, p, thr)
        for w in WINS2:
            wk = f"{w[0]}-{w[-1]}"
            for key, label in rules:
                first = w == WINS2[0] and key == "t_op"
                cells = [
                    PNAME[p] if first else "",
                    wlabel(w) if key == "t_op" else "",
                    label,
                    "n/a" if thr[key] is None else f_thr(thr[key]),
                ]
                cells += [
                    pc(o2["rows"].get((p, wk, s, key, metric)))
                    for s in ("field_sets", "coldci")
                    for metric in ("recall", "fpr")
                ]
                lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- O1 curves


O1_TARGETS = ((0.9, "RNinety"), (0.95, "RNinetyFive"))
O1_OPS = (("t_op", "Op"), ("own_t_star", "Ts"), ("matched_area", "Ma"))
O1_FIGURE = "o1_curves_sites.pdf"
O1_NOTE = (
    "rqCurve: O1 site FPR against site recall on the common units (GS, scripts/o1_curves.py), "
    "a site called cocoa when its mean probability >= t (one rule for points and polygons, so "
    "the marked points can differ slightly from the GS table's unit-vote rows); FprAt<R> = "
    "FPR at the highest 0.001-grid t whose recall reaches R, 95 % band from the GS draws."
)


def curves_section(m: Macros, src: Sources, gs: dict, out: dict, figures: Path) -> None:
    """O1: site FPR at 90 / 95 % recall and the marked operating points, per product, window
    and set (GS common units); the figure is drawn into the paper's figure folder from the
    same curve and point CSVs with o1_curves.plot (the paper's labels; the O1 folder's own
    PDF is not used)."""
    d = src.path_for("o1", src.section("curves"))
    meta_p, curves_p, points_p = d / "o1_meta.json", d / "o1_curves.csv", d / "o1_points.csv"
    meta, ms = load_json(meta_p), T.rel(meta_p)
    for f in (curves_p, points_p):
        if not f.is_file():
            raise ResultError(f"O1: missing {f}")
    cs, ps = T.rel(curves_p), T.rel(points_p)
    curves = list(csv.DictReader(curves_p.open(encoding="utf-8")))
    points = list(csv.DictReader(points_p.open(encoding="utf-8")))
    if req(meta, "config", src=ms) != "2019-2021_xgb":
        raise ResultError(f"{ms}: config {meta['config']} is not 2019-2021_xgb")
    prods = req(meta, "products", src=ms)
    present = [p for p in MAIN3 if gs.get(p) is not None]
    if set(prods) != {PNAME[p] for p in present}:
        raise ResultError(f"{ms}: products {sorted(prods)} are not the GS products {present}")
    n_grid = {
        len([r for r in curves if (r["product"], r["window"], r["set"]) == k])
        for k in {(r["product"], r["window"], r["set"]) for r in curves}
    }
    if len(n_grid) != 1:
        raise ResultError(f"{cs}: curves differ in their number of recall levels {n_grid}")
    m.group(
        "O1 curves: site FPR at recall levels and marked points (GS common units)",
        "rqCurve",
        [ms, cs, ps],
    )
    out["o1"] = {}
    for p in MAIN3:
        pt, name, run = PTOK[p], PNAME[p], gs.get(p)
        if run is not None:
            if tail(prods[name]) != tail(run.root):
                raise ResultError(f"{ms}: {name} is {prods[name]}, not the configured GS_{p}")
            t_op = out.get("o2", {}).get("t_op", {}).get(p)
            if t_op is not None:
                _close(req(meta, "t_op", name, src=ms), t_op, f"{name} t_op", ms, 1e-12)
        for w in WINS2:
            wk, wt = f"{w[0]}-{w[-1]}", window_tok(*w)
            if run is not None:
                per = req(meta, "per", f"{name}/{wk}", src=ms)
                res = run.window("xgb", w)
                for op in ("own_t_star", "matched_area"):
                    _close(req(per, "thresholds", op, src=ms), res.threshold(op), f"{wk} {op}", ms)
                for s, _ in SETS:
                    n = out["main_n"].get(s)
                    if n and req(per, "n_units", s, src=ms) != n[0]:
                        raise ResultError(f"{ms}: {name} {wk} {s} units differ from the GS tables")
            for s, st in SETS:
                rows = (
                    [r for r in curves if (r["product"], r["window"], r["set"]) == (name, wk, s)]
                    if run
                    else []
                )
                if run is not None and (
                    not rows or {(r["level"], r["recall_from"]) for r in rows} != {("sites", s)}
                ):
                    raise ResultError(f"{cs}: no site curve of {name} {wk} {s}")
                for target, tt in O1_TARGETS:
                    hit = [r for r in rows if abs(float(r["recall_target"]) - target) < 1e-9]
                    if run is not None and len(hit) != 1:
                        raise ResultError(f"{cs}: {len(hit)} rows for {name} {wk} {s} r={target}")
                    r = hit[0] if hit else None
                    v = r and (float(r["fpr"]), float(r["fpr_lo"]), float(r["fpr_hi"]))
                    m.add_ci(f"{pt}{st}{wt}FprAt{tt}", v, f_pct_tex)
                    m.val(
                        f"{pt}{st}{wt}ThrAt{tt}", r and float(r["threshold"]), lambda x: f"{x:.3f}"
                    )
                    out["o1"][p, wk, s, target] = v
                for op, ot in O1_OPS:
                    hit = (
                        [
                            r
                            for r in points
                            if (r["product"], r["window"], r["set"], r["level"], r["op"])
                            == (name, wk, s, "sites", op)
                        ]
                        if run
                        else []
                    )
                    if run is not None and len(hit) != 1:
                        raise ResultError(f"{ps}: {len(hit)} rows for {name} {wk} {s} {op}")
                    r = hit[0] if hit else None
                    if r and op == "t_op":
                        _close(float(r["threshold"]), meta["t_op"][name], "t_op point", ps, 1e-12)
                    for metric, mt in (("recall", "Recall"), ("fpr", "Fpr")):
                        v = r and tuple(float(r[f"{metric}{x}"]) for x in ("", "_lo", "_hi"))
                        m.add_ci(f"{pt}{st}{wt}{ot}{mt}", v, f_pct_tex)
    import o1_curves  # matplotlib only when the figure is drawn
    import pandas as pd

    figures.mkdir(parents=True, exist_ok=True)
    dest = figures / O1_FIGURE
    o1_curves.plot(pd.read_csv(curves_p), pd.read_csv(points_p), "sites", dest, png=False)
    out["figures"][f"{figures.name}/{O1_FIGURE}"] = (
        [cs, ps],
        dest,
        hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


# ---------------------------------------------------------------------------- U1 yearly update


U1_FRACS = ((0.01, "One", (0, 1, 2)), (0.05, "Five", (0, 1, 2)), (0.25, "TwentyFive", (0, 1, 2)))
U1_FRACS += ((1.0, "Hundred", (0,)),)
U1_SETS = (("field_sets", "Field"), ("coldci", "Coldci"))
U1_MAPSETS = (
    ("map_derived", "HZero", 0.0),
    ("map_derived_h01", "HOne", 0.01),
    ("map_derived_h05", "HFive", 0.05),
    ("map_derived_h10", "HTen", 0.1),
)
U1_BG = {"field_sets": ("oil_palm", "open_degraded_forest", "rubber"), "coldci": ("background",)}
U1_MAP_BG = ("forest", "worldcover")
U1_COUNTS = (
    ("ghana_polygons", "NPolygons"),
    ("ghana_points", "NPoints"),
    ("ghana_cells", "NCells"),
)
U1_COUNTS += (("ghana_units", "NUnits"),)
U1_AGG = (
    ("SiteAuroc", "site_auroc"),
    ("PixAuroc", "pixel_auroc"),
    ("RecallTs", "recall_own_t_star"),
    ("FprTs", "fpr_own_t_star"),
    ("FprAtRNinety", "site_fpr_at_recall_90"),
    ("FprAtRNinetyFive", "site_fpr_at_recall_95"),
)
U1_NOTE = (
    "rqUpdate: U1 yearly update on 2023-2025 (scripts/u1_yearly_update.py), xgb, each product on "
    "its own units. Reembed = 2019-2021 labels re-embedded in 2023-2025, no Ghana rows (f = 0); "
    "F<f>S<seed> = plus every Ghana row of a draw of f of the candidate H3 cells (seed = cell "
    "draw); F<f> Mean/Min/Max over the seeds; Gh = the G model unchanged; TargetOnly = GT4 "
    "(trained on 2023-2025 only, a reference). Rates at each model's own t*, primary level; "
    "FprAt<R> = site FPR at R site recall (unit mean); MapFprH<x> = map-derived FPR with the "
    "blocks of Hansen loss share >= x dropped (HZero: no filter); N<...> = added Ghana sites. "
    "Caveat (plan 4g, corrected 2026-11-24): the 2023-2025 FPRs are an upper bound on the "
    "commission error only where the background labels predate cocoa planted after them "
    "(COLD-CI, ForTy forest, WorldCover); the field-set non-cocoa sites date from 2024-2025."
)


def u1_configs() -> list[tuple[str, str]]:
    """(config key in u1_result.json, macro token), every config a complete run holds."""
    cfgs = [("reembed_0", "Reembed")]
    for f, ft, seeds in U1_FRACS:
        cfgs += [(f"update_{round(100 * f)}_s{s}", f"F{ft}S{words(s)}") for s in seeds]
    return [*cfgs, ("gh", "Gh"), ("target_only", "TargetOnly")]


def _u1_guard(
    doc: dict, s_: str, src: Sources, p: str, ghr: RunV2 | None, gtr: RunV2 | None
) -> None:
    check_drop(doc, s_, src.drop)
    if "elapsed_s" not in doc:
        raise ResultError(f"{s_}: no elapsed_s (an unfinished U1 run)")
    if (req(doc, "training_window", src=s_), req(doc, "target_window", src=s_)) != (
        "2019-2021",
        "2023-2025",
    ):
        raise ResultError(f"{s_}: windows are not 2019-2021 -> 2023-2025")
    if [float(x) for x in req(doc, "fractions", src=s_)] != [f for f, _, _ in U1_FRACS]:
        raise ResultError(f"{s_}: fractions {doc['fractions']} (partial U1 design)")
    if list(req(doc, "cell_seeds", src=s_)) != [0, 1, 2]:
        raise ResultError(f"{s_}: cell seeds {doc['cell_seeds']} != [0, 1, 2] (partial U1 design)")
    if [float(x) for x in req(doc, "hansen_filter", "eval_shares", src=s_)] != [
        h for _, _, h in U1_MAPSETS
    ]:
        raise ResultError(f"{s_}: Hansen evaluation shares {doc['hansen_filter']['eval_shares']}")
    want = {f"{k}:xgb" for k, _ in u1_configs()}
    got = set(req(doc, "configs", src=s_))
    if got != want:
        raise ResultError(
            f"{s_}: partial U1 run, configs missing {sorted(want - got)} / extra {sorted(got - want)}"
        )
    sets_needed = {s for s, _ in U1_SETS} | {s for s, _, _ in U1_MAPSETS}
    for key in sorted(want):
        sets = req(doc, "configs", key, "windows", "2023-2025", "sets", src=s_)
        if not sets_needed <= set(sets):
            raise ResultError(
                f"{s_}: partial U1 run, {key} lacks {sorted(sets_needed - set(sets))}"
            )
        check_no_class({k: v["summary"] for k, v in sets.items()}, s_, src.drop)
    for f, _ft, seeds in U1_FRACS:
        for s in seeds:
            c = doc["configs"][f"update_{round(100 * f)}_s{s}:xgb"]
            if abs(float(c["update_fraction"]) - f) > 1e-12 or c["cell_seed"] != s:
                raise ResultError(
                    f"{s_}: config update_{round(100 * f)}_s{s} is f={c['update_fraction']}"
                )
    if float(doc["configs"]["reembed_0:xgb"]["update_fraction"]) != 0.0:
        raise ResultError(f"{s_}: reembed_0 adds Ghana rows")
    if Path(req(doc, "gh_results", src=s_)).name != f"GH_{p}":
        raise ResultError(f"{s_}: gh_results {doc['gh_results']} is not GH_{p}")
    if Path(req(doc, "target_window_only_reference", "results", src=s_)).name != f"GT4_{p}":
        raise ResultError(f"{s_}: the target-only reference is not GT4_{p}")
    cg = doc["configs"]["gh:xgb"]
    ct = doc["configs"]["target_only:xgb"]
    if ghr is not None:
        if norm_run(req(doc, "g_run", src=s_)) != norm_run(ghr.get("run")):
            raise ResultError(f"{s_}: g_run {doc['g_run']} is not the GH_{p} run")
        _close(cg["t_star"], _gh_tstar(ghr), "gh t*", s_)
    for cfg, run, train in ((cg, ghr, None), (ct, gtr, [2023, 2024, 2025])):
        if run is None:
            continue
        if cfg is ct and norm_run(cfg["run"]) != norm_run(run.get("run")):
            raise ResultError(f"{s_}: target_only run {cfg['run']} is not the GT4_{p} run")
        res = run.window("xgb", LAST, train=train)
        for s, _ in U1_SETS:
            sm = req(cfg, "windows", "2023-2025", "sets", s, "summary", src=s_)
            mine, ref = sm_tf(sm, s_, "unit_mean"), tf(res, s, "unit_mean")
            if mine is None or any(abs(a - b) > 1e-9 for a, b in zip(mine, ref, strict=True)):
                raise ResultError(
                    f"{s_}: {cfg['config']} site AUROC {s} does not reproduce {res.src}"
                )


def _u1_vals(sm: dict, s_: str) -> dict[str, tuple[float, float, float] | None]:
    lvl = req(sm, "primary_level", src=s_)
    op = req(sm, "operating_points", "own_t_star", lvl, src=s_)
    v: dict[str, tuple[float, float, float] | None] = {
        "SiteAuroc": sm_tf(sm, s_, "unit_mean"),
        "PixAuroc": sm_tf(sm, s_, "pixel"),
    }
    for metric, mt in (("recall", "RecallTs"), ("fpr", "FprTs")):
        lo, hi = op["ci95"][metric]
        pt = op["point"][metric]
        v[mt] = None if pt is None or lo is None else (float(pt), float(lo), float(hi))
    far = req(sm, "fpr_at_recall", src=s_)
    for key, mt in (("recall_90", "FprAtRNinety"), ("recall_95", "FprAtRNinetyFive")):
        b = req(far, key, src=s_)
        pt, ci = b["point"]["fpr"], b["ci95"]["fpr"]
        v[mt] = None if pt is None or ci[0] is None else (float(pt), float(ci[0]), float(ci[1]))
    bg = req(sm, "fpr_by_background_class", "own_t_star", src=s_)
    ul = req(sm, "fpr_by_background_class", "unit_level", src=s_)
    for cls in req(sm, "fpr_by_background_class", "classes", src=s_):
        v[f"Cls{T.class_tok(cls)}"] = _pc(req(bg, ul, cls, src=s_))
    return v


def update_section(m: Macros, src: Sources, gh: dict, gt: dict, out: dict, tables: Path) -> None:
    """U1: per product and config the 2023-2025 scores of the updated models; a product whose
    run is not there yet (null in the sources) is n/a; a partial run is refused."""
    dirs = src.per_product("u1", MAIN3, "update")
    out["u1"] = {}
    rows = []
    for p in MAIN3:
        pt, d = PTOK[p], dirs[p]
        doc = s_ = None
        if d is not None:
            f = d / "u1_result.json"
            doc, s_ = load_json(f), T.rel(f)
            _u1_guard(doc, s_, src, p, gh.get(p), gt.get(p))
            # the run's own seed ranges agree with the per-config values
            for fr, _ft, seeds in U1_FRACS:
                mm = req(doc, "min_max_over_seeds", f"update:xgb:{fr}", src=s_)
                for s, _ in U1_SETS:
                    xs = [
                        sm_tf(
                            doc["configs"][f"update_{round(100 * fr)}_s{x}:xgb"]["windows"][
                                "2023-2025"
                            ]["sets"][s]["summary"],
                            s_,
                            "unit_mean",
                        )[0]
                        for x in seeds
                    ]
                    lo, hi = req(mm, s, "site_auroc", src=s_)
                    if abs(lo - min(xs)) > 1e-12 or abs(hi - max(xs)) > 1e-12:
                        raise ResultError(f"{s_}: min_max_over_seeds f={fr} {s} disagrees")
        m.group(
            f"U1 yearly update, {PNAME[p]} (U1_{p})" + ("" if doc else " (no run yet: n/a)"),
            "rqUpdate",
            [s_] if s_ else [],
        )
        vals: dict[str, dict] = {}
        for key, ct in u1_configs():
            c = req(doc, "configs", f"{key}:xgb", src=s_) if doc else None
            sets = c["windows"]["2023-2025"]["sets"] if c else None
            m.val(f"{pt}{ct}TStar", c and c["t_star"], lambda x: f"{x:.3f}")
            vv: dict[str, Any] = {}
            for s, st in U1_SETS:
                v = _u1_vals(sets[s]["summary"], s_) if sets else {}
                for mt in ("SiteAuroc", "PixAuroc"):
                    m.add_ci(f"{pt}{ct}{st}{mt}", v.get(mt), f_auc)
                for mt in ("RecallTs", "FprTs", "FprAtRNinety", "FprAtRNinetyFive"):
                    m.add_ci(f"{pt}{ct}{st}{mt}", v.get(mt), f_pct_tex)
                for cls in U1_BG[s]:
                    k = f"Cls{T.class_tok(cls)}"
                    if sets and k not in v:
                        raise ResultError(f"{s_}: {key} {s} has no background class {cls}")
                    m.add_ci(f"{pt}{ct}{st}{k}", v.get(k), f_pct_tex)
                vv[s] = v
            for ms_, ht, _h in U1_MAPSETS:
                sm = sets[ms_]["summary"] if sets else None
                r = T._sm_rate(sm, "own_t_star", "fpr", s_) if sm else None
                m.add_ci(f"{pt}{ct}MapFpr{ht}", r, f_pct_tex)
                vv[ms_] = r
                bgv = _u1_vals(sm, s_) if sm else {}
                for cls in U1_MAP_BG:
                    m.add_ci(
                        f"{pt}{ct}Map{ht}Cls{T.class_tok(cls)}",
                        bgv.get(f"Cls{T.class_tok(cls)}"),
                        f_pct_tex,
                    )
            if key not in ("gh", "target_only"):
                for ck, nt in U1_COUNTS:
                    m.val(f"{pt}{ct}{nt}", c and req(c, ck, src=s_), f_int)
                    vv[ck] = c and int(c[ck])
            vals[key] = vv
        # per fraction: mean and range over the cell seeds
        for fr, ft, seeds in U1_FRACS:
            keys = [f"update_{round(100 * fr)}_s{x}" for x in seeds]
            m.val(f"{pt}F{ft}NSeeds", doc and len(keys), str)
            for s, st in U1_SETS:
                for mt, _ in U1_AGG:
                    xs = [vals[k][s][mt][0] for k in keys if vals[k][s].get(mt)] if doc else []
                    if doc and len(xs) != len(keys):
                        raise ResultError(f"{s_}: f={fr} {s} {mt} is null for a seed")
                    fmt = f_auc if mt.endswith("Auroc") else f_pct_tex
                    m.val(f"{pt}F{ft}{st}{mt}Mean", sum(xs) / len(xs) if xs else None, fmt)
                    m.val(f"{pt}F{ft}{st}{mt}Min", min(xs) if xs else None, fmt)
                    m.val(f"{pt}F{ft}{st}{mt}Max", max(xs) if xs else None, fmt)
                    out["u1"][p, fr, s, mt] = xs or None
            for ms_, ht, _h in U1_MAPSETS:
                xs = [vals[k][ms_][0] for k in keys if vals[k][ms_]] if doc else []
                if doc and len(xs) != len(keys):
                    raise ResultError(f"{s_}: f={fr} {ms_} FPR is null for a seed")
                m.val(f"{pt}F{ft}MapFpr{ht}Mean", sum(xs) / len(xs) if xs else None, f_pct_tex)
                m.val(f"{pt}F{ft}MapFpr{ht}Min", min(xs) if xs else None, f_pct_tex)
                m.val(f"{pt}F{ft}MapFpr{ht}Max", max(xs) if xs else None, f_pct_tex)
            for ck, nt in U1_COUNTS:
                xs = [vals[k][ck] for k in keys] if doc else []
                m.val(
                    f"{pt}F{ft}{nt}Mean", sum(xs) / len(xs) if xs else None, lambda x: f"{x:,.0f}"
                )
                m.val(f"{pt}F{ft}{nt}Min", min(xs) if xs else None, f_int)
                m.val(f"{pt}F{ft}{nt}Max", max(xs) if xs else None, f_int)
        for key, _ct in u1_configs():
            if key.startswith("update_") or not doc:
                continue
            for s, _ in U1_SETS:
                out["u1"][p, key, s] = vals[key][s]
        if doc:
            for s, _ in U1_SETS:
                series = [("reembed_0", 0.0, ["reembed_0"])]
                series += [
                    (
                        f"update_{round(100 * fr)}",
                        fr,
                        [f"update_{round(100 * fr)}_s{x}" for x in seeds],
                    )
                    for fr, _ft, seeds in U1_FRACS
                ]
                series += [("gh", None, ["gh"]), ("target_only", None, ["target_only"])]
                for name, fr, keys in series:
                    row: dict[str, Any] = {
                        "product": p,
                        "set": s,
                        "config": name,
                        "fraction": "" if fr is None else fr,
                        "n_seeds": len(keys),
                    }
                    for mt, col in (("SiteAuroc", "site_auroc"), ("FprAtRNinety", "fpr90")):
                        xs = [vals[k][s][mt][0] for k in keys if vals[k][s].get(mt)]
                        row[f"{col}_mean"] = sum(xs) / len(xs) if xs else ""
                        row[f"{col}_min"] = min(xs) if xs else ""
                        row[f"{col}_max"] = max(xs) if xs else ""
                    rows.append(row)
    path = tables / "u1_curve.csv"
    cols = ["product", "set", "config", "fraction", "n_seeds"]
    cols += [f"{c}_{a}" for c in ("site_auroc", "fpr90") for a in ("mean", "min", "max")]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w_ = csv.DictWriter(fh, fieldnames=cols)
        w_.writeheader()
        w_.writerows(rows)
    out["files"]["tables_v2/u1_curve.csv"] = ([str(d) for d in dirs.values() if d], path)


def u1_table(out: dict, header: str) -> str:
    u1 = out["u1"]
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Yearly update on 2023--2025 (Section~\ref{sec:methods-operational}), "
        r"XGBoost, field sets, each product on its own test sites: site AUROC and the "
        r"false-positive rate at 90\% detection (FPR$_{90}$, \% of the test sites). "
        r"Re-embedded: the training pixels from C\^ote d'Ivoire with their 2019--2021 and "
        r"2023--2025 embeddings; $f$: plus a share $f$ of the Ghana training blocks (mean over three block "
        r"draws, range of the draws in brackets, not a 95\% interval). Trained on 2023--2025 "
        r"only: for comparison.}",
        r"\label{tab:v2-u1-update}",
        r"\begin{tabular}{@{}l" + "rr" * len(MAIN3) + r"@{}}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{PNAME[p]}}}" for p in MAIN3) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(MAIN3))),
        "Model & " + " & ".join(r"Site AUROC & FPR$_{90}$" for _ in MAIN3) + r" \\",
        r"\midrule",
    ]

    def single(v: dict | None, mt: str) -> str:
        x = v and v.get(mt)
        if not x:
            return "n/a"
        return f_auc(x[0]) if mt == "SiteAuroc" else f_pct(x[0])

    def agg(xs: list | None, mt: str) -> str:
        if not xs:
            return "n/a"
        f = f_auc if mt == "SiteAuroc" else f_pct
        if len(xs) == 1:
            return f(xs[0])
        return (
            rf"\begin{{tabular}}[t]{{@{{}}r@{{}}}}{f(sum(xs) / len(xs))}\\[-2pt]"
            rf"{{\tiny[{f(min(xs))}, {f(max(xs))}]}}\end{{tabular}}"
        )

    body = [("No update (2019--2021 model)", "gh"), ("Re-embedded, $f = 0$", "reembed_0")]
    body += [(f"$f = {round(100 * fr)}\\%$", fr) for fr, _, _ in U1_FRACS]
    body += [("Trained on 2023--2025 only", "target_only")]
    for label, key in body:
        cells = [label]
        for p in MAIN3:
            for mt in ("SiteAuroc", "FprAtRNinety"):
                if isinstance(key, float):
                    cells.append(agg(u1.get((p, key, "field_sets", mt)), mt))
                else:
                    cells.append(single(u1.get((p, key, "field_sets")), mt))
        lines.append(" & ".join(cells) + r" \\")
        if key in ("reembed_0", 1.0):
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


U1_VS_CIV_SETS = (("field_sets", "Field"), ("coldci", "Coldci"))


def u1_reembed_vs_civ_section(m: Macros, src: Sources, out: dict, tables: Path) -> None:
    """U1 re-embedded model (reembed_0, f = 0: the Ivorian labels, 2019-2021 rows plus the
    same labels re-embedded in 2023-2025, no Ghana rows) minus the RQ3 Ivorian-only model
    (XG civ, 2019-2021 rows only), both applied to 2023-2025: paired site AUROC and site
    detection rate at a fixed 10 % site FPR on the field sets and the COLD-CI set, from the
    saved per-site predictions of both runs (mean probability per site). Guards: same G run,
    same Ivorian base rows, same sites (unit_id, y, cell), the rebuilt draws carry both runs'
    fingerprints, and the recomputed site AUROC point and interval equal both stored values.
    Writes tables_v2/u1_reembed_vs_civ.csv."""
    import compass_eval as ce

    xdirs = src.per_product("rq3", MAIN3, "rq3")
    udirs = src.per_product("u1", MAIN3, "update")
    wk = f"{LAST[0]}-{LAST[-1]}"
    rows: list[dict] = []
    csv_srcs: list[str] = []
    for p in MAIN3:
        pt, xd, ud = PTOK[p], xdirs[p], udirs[p]
        ok = xd is not None and ud is not None
        x2 = u1 = xs_ = us_ = None
        xu = uu = None
        if ok:
            x2, xs_ = load_json(xd / "x2_result.json"), T.rel(xd / "x2_result.json")
            u1, us_ = load_json(ud / "u1_result.json"), T.rel(ud / "u1_result.json")
            xu, uu = xd / f"units_civ_xgb_{wk}.parquet", ud / f"units_reembed_0_xgb_{wk}.parquet"
            csv_srcs += [str(xu), str(ud / "u1_result.json"), str(xd / "x2_result.json"), str(uu)]
            if norm_run(req(u1, "g_run", src=us_)) != norm_run(req(x2, "b1_run", src=xs_)):
                raise ResultError(f"{us_}: g_run is not the base run of {xs_}")
            cu = req(u1, "configs", "reembed_0:xgb", src=us_)
            cx = req(x2, "configs", "civ:xgb", src=xs_)
            if float(cu["update_fraction"]) != 0.0 or int(cu["ghana_rows"]) != 0:
                raise ResultError(f"{us_}: reembed_0 adds Ghana rows")
            if int(req(cu, "n_base_rows", src=us_)) != int(req(cx, "n_rows", src=xs_)):
                raise ResultError(f"{us_}: reembed_0 base rows are not the XG civ rows")
            if req(u1, "bootstrap", src=us_) != req(x2, "bootstrap", src=xs_):
                raise ResultError(f"{us_}: bootstrap settings differ from {xs_}")
            bs = x2["bootstrap"]
        m.group(
            f"U1 re-embedded model (f = 0) minus the RQ3 Ivorian-only model, both on {wk}, "
            f"{PNAME[p]} (U1_{p}, XG_{p}), xgb: site AUROC and detection rate at a fixed "
            f"{FIXED_FPR:.0%} site FPR (site mean probability), paired cluster bootstrap",
            "rqUpdate",
            [xs_, us_, T.rel(xu), T.rel(uu)] if ok else [],
        )
        m.val(f"{pt}ReembedNRows", cu["n_rows"] if ok else None, lambda x: f_int(int(x)))
        m.val(
            f"{pt}ReembedNRowsReembedded",
            cu["n_added_reembedded_rows"] if ok else None,
            lambda x: f_int(int(x)),
        )
        for s, st in U1_VS_CIV_SETS:
            res: dict[str, dict[str, _Scored]] = {}
            if ok:
                a, b = _site_table(uu, s), _site_table(xu, s)
                _same_sites(a, b, f"{us_} / {xs_} {s}")
                draws = ce.make_draws(b["cell"].astype(str), int(bs["n_draws"]), int(bs["seed"]))
                for tab, doc, cfg, s0, key in (
                    (a, u1, "reembed_0", us_, "reembed"),
                    (b, x2, "civ", xs_, "civ"),
                ):
                    sm = req(
                        doc, "configs", f"{cfg}:xgb", "windows", wk, "sets", s, "summary", src=s0
                    )
                    if req(sm, "bootstrap", "fingerprint", src=s0) != draws.fingerprint:
                        raise ResultError(
                            f"{s0}: {cfg} {s} stored draws differ from the rebuilt ones"
                        )
                    what = f"{s0}: {cfg} {wk} {s}"
                    au = _score_sites(tab, draws, "auroc", what)
                    for x, y in zip((au.pt, au.lo, au.hi), sm_tf(sm, s0, "unit_mean"), strict=True):
                        _close(x, y, f"{cfg} {s} site AUROC", s0)
                    res[key] = {"auroc": au, "det": _score_sites(tab, draws, "det", what)}
                    rows.append(
                        _csv_row(
                            p,
                            wk,
                            s,
                            cfg,
                            "site_auroc",
                            au,
                            n_cells=int(draws.cells.size),
                            draws_fingerprint=draws.fingerprint,
                        )
                    )
                    rows.append(
                        _csv_row(
                            p,
                            wk,
                            s,
                            cfg,
                            "det_at_fpr10",
                            res[key]["det"],
                            n_pos=int(tab["y"].sum()),
                            n_neg=int((tab["y"] == 0).sum()),
                            n_cells=int(draws.cells.size),
                            draws_fingerprint=draws.fingerprint,
                        )
                    )
            for metric, mt, fmt in (
                ("auroc", "SiteAuroc", f_signed_auc),
                ("det", FIXED_FPR_TOK, f_signed_pp),
            ):
                dv = None
                if res:
                    dv, le0 = _paired(res["reembed"][metric], res["civ"][metric])
                    out.setdefault("u1_vs_civ", {})[p, s, metric] = dv
                    rows.append(
                        _csv_row(
                            p,
                            wk,
                            s,
                            "reembed_0",
                            "site_auroc_diff" if metric == "auroc" else "det_at_fpr10_diff",
                            minus_config="civ",
                            value=dv[0],
                            lo=dv[1],
                            hi=dv[2],
                            frac_draws_le0=le0,
                            n_cells=int(draws.cells.size),
                            draws_fingerprint=draws.fingerprint,
                        )
                    )
                if metric == "det":
                    v = res["reembed"]["det"] if res else None
                    m.add_ci(
                        f"{pt}Reembed{st}{FIXED_FPR_TOK}",
                        (v.pt, v.lo, v.hi) if v else None,
                        f_pct_tex,
                    )
                m.add_ci(f"{pt}ReembedMinusCiv{st}{mt}", dv, fmt)
    path = tables / "u1_reembed_vs_civ.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w_ = csv.DictWriter(fh, fieldnames=FIXED_FPR_COLS)
        w_.writeheader()
        w_.writerows(rows)
    out["files"]["tables_v2/u1_reembed_vs_civ.csv"] = (csv_srcs, path)


# Results, yearly update: whether the paired interval of the U1 re-embedded model minus the RQ3
# Ivorian-only model (site AUROC, field sets, 2023-2025) lies above zero, for classifier seeds
# 0, 1 and 2 of the Ivorian-only model. The sentence says: above zero for AEF (it gives seed
# 0); "For TESSERA the paired interval includes zero; for OlmoEarth it includes zero with
# classifier seed 0 of the Ivorian model, but not with seeds 1 and 2". On the COLD-CI set
# "every paired interval lies above zero" (all three seeds; the draft discusses three seeds
# just before, so the sentence reads as all nine COLD-CI intervals, 3 products x 3 seeds).
U1_SEED_ABOVE_ZERO: dict[tuple[str, str], tuple[bool, ...]] = {
    ("aef", "field_sets"): (True, True, True),
    ("tessera", "field_sets"): (False, False, False),
    ("olmo", "field_sets"): (False, True, True),
    ("aef", "coldci"): (True, True, True),
    ("tessera", "coldci"): (True, True, True),
    ("olmo", "coldci"): (True, True, True),
}
SEED_TOK = {1: "SeedOne", 2: "SeedTwo"}


def _u1_seed_claims(ivs: dict[tuple[str, str], list[tuple[float, float, float]]], s_: str) -> None:
    """The U1 sentence against the paired intervals per seed (delta, lo, hi; seeds 0, 1, 2):
    'above zero' is lo > 0, 'includes zero' is lo <= 0 <= hi (U1_SEED_ABOVE_ZERO)."""
    for (p, s), want in U1_SEED_ABOVE_ZERO.items():
        got = ivs.get((p, s))
        if got is None or len(got) < len(want):
            raise ResultError(f"{s_}: no paired intervals for {p} {s}")
        for n, (above, (_, lo, hi)) in enumerate(zip(want, got, strict=False)):
            ok = lo > 0 if above else lo <= 0 <= hi
            if not ok:
                raise ResultError(
                    f"{s_}: {p} {s} seed {n}: re-embedded minus Ivorian [{lo:+.4f}, {hi:+.4f}]; "
                    f"the sentence says it {'lies above' if above else 'includes'} zero"
                )


COLDCI_SEED_HI_NEAR_ZERO = 0.005  # "near zero": |upper end| <= 0.5 percentage points


def _coldci_seed_claims(diffs: dict[str, list[tuple[float, float, float]]], s_: str) -> float:
    """App. C sentence on the COLD-CI set (2019-2021, detection at a 10 % site FPR, base minus
    Ivorian-only model, both with seed n; App. C review CD-F1, 2026-12-16): "the labels from
    Ghana change detection by less than one percentage point for every product and classifier
    seed (AEF <seed 0 interval>), and for TESSERA and OlmoEarth the upper ends of the intervals
    lie within <hi> percentage points of zero for every seed". Guards: every point estimate of
    seeds 0-2 prints below one percentage point in absolute value (as f_signed_pp rounds it);
    no interval lies above zero (the sentence reports no gain); every TESSERA and OlmoEarth
    upper end of seeds 0-2 lies within COLDCI_SEED_HI_NEAR_ZERO of zero. The sentence counts no
    intervals that exclude zero, because several upper ends lie within one bootstrap draw of
    zero. Returns the largest |upper end| of TESSERA and OlmoEarth over seeds 0-2."""
    his: list[float] = []
    for p in MAIN3:
        ivs = diffs[p]
        if len(ivs) != 3:
            raise ResultError(f"{s_}: {p} has {len(ivs)} seeds, not 3")
        if any(lo > 0 for _, lo, _ in ivs):
            raise ResultError(f"{s_}: {p} a base minus Ivorian interval lies above zero")
        for n, (d, _, hi) in enumerate(ivs):
            if not abs(round(100.0 * d, 1)) < 1:
                raise ResultError(
                    f"{s_}: {p} seed {n} base minus Ivorian {d:+.4f} is not under 1 pp"
                )
            if p == "aef":
                continue
            if abs(hi) > COLDCI_SEED_HI_NEAR_ZERO:
                raise ResultError(
                    f"{s_}: {p} seed {n} upper end {hi:+.4f} is not within "
                    f"{COLDCI_SEED_HI_NEAR_ZERO} of zero"
                )
            his.append(abs(hi))
    return max(his)


def seed_interval_section(m: Macros, src: Sources, out: dict) -> None:
    """Paired intervals over classifier (head) seeds 0, 1 and 2 for two sentences that now rest
    on seed 0 plus a seed statement (2026-12-16). Seed n of the RQ3 one-country models from
    the seed_spread sources (rq3/<p>/hs<n>); seed n of the base model from the G seed runs
    (sources key seeds, G_<p>_hs<n>, units_2019-2021_xgb_window_<w>.parquet; seed 0 is the XG
    run's own 'all' units, the x2 'all' config reuses the seed-0 base model in every XGH run).
    Same draws as the seed-0 sections (the XG run's bootstrap on the set's cells), same sites.
    1. U1 re-embedded model minus the Ivorian-only model of seed n, site AUROC, 2023-2025, field
       sets and COLD-CI set (as u1_reembed_vs_civ_section): \\rqUpdate<P>ReembedMinusCivSeed
       {One,Two}{Field,Coldci}SiteAuroc[Lo|Hi]; guard U1_SEED_ABOVE_ZERO.
    2. RQ3 base model minus Ivorian-only model, both of seed n, detection rate at a 10 % site
       FPR, COLD-CI set, 2019-2021 (as rq3_fixed_fpr_section): \\rqThree<P>AllMinusCivXgb
       WinNineteenTwentyOneColdciDetAtFprTenSeed{One,Two}[Lo|Hi], and \\rqThreeAllMinusCivXgb
       WinNineteenTwentyOneColdciDetAtFprTenTessOlmoHiAbsMax (largest |upper end| of TESSERA
       and OlmoEarth over seeds 0-2); guard _coldci_seed_claims.
    Guards: seed 0 reproduces the seed-0 sections' paired values; each seed run has that head
    seed, the XG run's training rows and bootstrap settings, and stored draws equal to the
    rebuilt ones; the G seed files list G_<p>, G_<p>_hs1, G_<p>_hs2 with head seeds 0-2, and G_<p> (seed 0)
    gives the XG run's base-model mean probabilities on the COLD-CI sites."""
    import compass_eval as ce

    rel_path = src.cfg.get("seed_spread")
    path = src.path_for("seed_spread", rel_path, file=True) if rel_path else None
    doc = load_json(path) if path else None
    s_ = T.rel(path) if path else ""
    xdirs = src.per_product("rq3", MAIN3, "rq3")
    udirs = src.per_product("u1", MAIN3, "update")
    gfiles = src.per_product("seeds", MAIN3, "seeds", file=True)
    g0dirs = src.per_product("seeds_base0", MAIN3, "seeds_base0")
    ok = doc is not None and all(
        d is not None
        for d in (*xdirs.values(), *udirs.values(), *gfiles.values(), *g0dirs.values())
    )
    wl, wf = f"{LAST[0]}-{LAST[-1]}", f"{WINS2[0][0]}-{WINS2[0][-1]}"
    wft = window_tok(*WINS2[0])

    def seed_x2(p: str, n: int, cfg: str, x2_0: dict, xs0: str) -> tuple[Path, dict, str]:
        d = _seed_run_dir(doc, src, p, n, s_)
        if n == 0 and d.resolve() != xdirs[p].resolve():
            raise ResultError(f"{s_}: rq3/{p}/hs0 is not the XG run {xdirs[p]}")
        x2, xs = load_json(d / "x2_result.json"), T.rel(d / "x2_result.json")
        c, c0 = (
            req(x2, "configs", f"{cfg}:xgb", src=xs),
            req(x2_0, "configs", f"{cfg}:xgb", src=xs0),
        )
        if int(req(c, "head_seed", src=xs)) != n:
            raise ResultError(f"{xs}: {cfg}:xgb is not head seed {n}")
        if int(req(c, "n_rows", src=xs)) != int(req(c0, "n_rows", src=xs0)):
            raise ResultError(f"{xs}: {cfg}:xgb training rows differ from {xs0}")
        if req(x2, "bootstrap", src=xs) != req(x2_0, "bootstrap", src=xs0):
            raise ResultError(f"{xs}: bootstrap settings differ from {xs0}")
        return d, x2, xs

    def stored_fp(x2: dict, xs: str, cfg: str, wk: str, s: str, draws: Any) -> None:
        sm = req(x2, "configs", f"{cfg}:xgb", "windows", wk, "sets", s, "summary", src=xs)
        if req(sm, "bootstrap", "fingerprint", src=xs) != draws.fingerprint:
            raise ResultError(f"{xs}: {cfg} {wk} {s} stored draws differ from the rebuilt ones")

    def same0(got: tuple, ref: tuple | None, what: str) -> None:
        if ref is None or any(abs(a - b) > 1e-12 for a, b in zip(got, ref, strict=True)):
            raise ResultError(f"{s_}: seed 0 {what} {got} differs from the seed-0 section {ref}")

    # 1. U1 re-embedded minus Ivorian-only model of seed n
    u1_ivs: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for p in MAIN3:
        pt = PTOK[p]
        m.group(
            f"U1 re-embedded model (f = 0) minus the RQ3 Ivorian-only model of head seed 1 and "
            f"2, both on {wl}, {PNAME[p]}, xgb, site AUROC, paired cluster bootstrap",
            "rqUpdate",
            [s_] if ok else [],
        )
        if ok:
            x2_0, xs0 = load_json(xdirs[p] / "x2_result.json"), T.rel(xdirs[p] / "x2_result.json")
            uu = udirs[p] / f"units_reembed_0_xgb_{wl}.parquet"
            bs = req(x2_0, "bootstrap", src=xs0)
            runs = [seed_x2(p, n, "civ", x2_0, xs0) for n in (0, 1, 2)]
        for s, st in U1_VS_CIV_SETS:
            ivs: list[tuple[float, float, float]] = []
            if ok:
                a = _site_table(uu, s)
                draws = None
                for n, (d, x2, xs) in enumerate(runs):
                    b = _site_table(d / f"units_civ_xgb_{wl}.parquet", s)
                    _same_sites(a, b, f"{T.rel(uu)} / {xs} {s}")
                    if draws is None:
                        draws = ce.make_draws(
                            b["cell"].astype(str), int(bs["n_draws"]), int(bs["seed"])
                        )
                    stored_fp(x2, xs, "civ", wl, s, draws)
                    dv, _ = _paired(
                        _score_sites(a, draws, "auroc", f"{T.rel(uu)} {s}"),
                        _score_sites(b, draws, "auroc", f"{xs} civ {s}"),
                    )
                    if n == 0:
                        same0(dv, (out.get("u1_vs_civ") or {}).get((p, s, "auroc")),
                              f"{p} {s} re-embedded minus Ivorian")  # fmt: skip
                    ivs.append(dv)
                u1_ivs[p, s] = ivs
            for n, tok in SEED_TOK.items():
                m.add_ci(
                    f"{pt}ReembedMinusCiv{tok}{st}SiteAuroc", ivs[n] if ivs else None, f_signed_auc
                )
    if ok:
        _u1_seed_claims(u1_ivs, s_)

    # 2. RQ3 base minus Ivorian-only model, both of seed n, COLD-CI, first window
    diffs: dict[str, list[tuple[float, float, float]]] = {}
    for p in MAIN3:
        pt = PTOK[p]
        m.group(
            f"RQ3 base model minus Ivorian-only model, both of head seed 1 and 2, {PNAME[p]}, "
            f"xgb, {wf}, COLD-CI set, detection rate at a {FIXED_FPR:.0%} site FPR, paired "
            "cluster bootstrap",
            "rqThree",
            [s_, T.rel(gfiles[p])] if ok else [],
        )
        civ_ivs: list[tuple[float, float, float]] = []
        if ok:
            x2_0, xs0 = load_json(xdirs[p] / "x2_result.json"), T.rel(xdirs[p] / "x2_result.json")
            bs = req(x2_0, "bootstrap", src=xs0)
            ref = _site_table(xdirs[p] / f"units_all_xgb_{wf}.parquet", "coldci")
            draws = ce.make_draws(ref["cell"].astype(str), int(bs["n_draws"]), int(bs["seed"]))
            stored_fp(x2_0, xs0, "all", wf, "coldci", draws)
            gdoc, gs_ = load_json(gfiles[p]), T.rel(gfiles[p])
            gruns = [Path(r).name for r in req(gdoc, "runs", src=gs_)]
            if gruns != [f"G_{p}", f"G_{p}_hs1", f"G_{p}_hs2"] or list(
                req(gdoc, "head_seeds", src=gs_)
            ) != [0, 1, 2]:
                raise ResultError(f"{gs_}: runs {gruns} are not G_{p} with head seeds 1 and 2")
            for n in (0, 1, 2):
                d, x2, xs = seed_x2(p, n, "civ", x2_0, xs0)
                civ = _site_table(d / f"units_civ_xgb_{wf}.parquet", "coldci")
                _same_sites(civ, ref, f"{xs} civ coldci")
                stored_fp(x2, xs, "civ", wf, "coldci", draws)
                if n == 0:
                    base = ref
                    # names only: the seed file lists the server paths; the real guard is the
                    # mean-probability check below
                    if g0dirs[p].name != gruns[0]:
                        raise ResultError(f"{gs_}: seed 0 run {gruns[0]} is not {g0dirs[p]}")
                    g0 = _g_site_table(g0dirs[p] / f"units_2019-2021_xgb_window_{wf}.parquet", ref)
                    if not np.allclose(g0["mean_prob"], ref["mean_prob"], rtol=0, atol=1e-9):
                        raise ResultError(f"{gs_}: G_{p} is not the base model of {xs0}")
                else:
                    gp = gfiles[p].parent / gruns[n] / f"units_2019-2021_xgb_window_{wf}.parquet"
                    base = _g_site_table(gp, ref)
                dv, _ = _paired(
                    _score_sites(base, draws, "det", f"base seed {n} {p}"),
                    _score_sites(civ, draws, "det", f"{xs} civ coldci"),
                )
                if n == 0:
                    same0(dv, (out.get("rq3_fixed_fpr_diff") or {}).get(
                        (p, "AllMinusCiv", wf, "coldci")), f"{p} base minus Ivorian")  # fmt: skip
                civ_ivs.append(dv)
            diffs[p] = civ_ivs
        for n, tok in SEED_TOK.items():
            m.add_ci(
                f"{pt}AllMinusCivXgb{wft}Coldci{FIXED_FPR_TOK}{tok}",
                civ_ivs[n] if civ_ivs else None,
                f_signed_pp,
            )
    hi_near = _coldci_seed_claims(diffs, s_) if ok else None
    m.group(
        f"RQ3 base minus Ivorian-only model on the COLD-CI set, {wf}, detection at a "
        f"{FIXED_FPR:.0%} site FPR, head seeds 0-2 (both models with seed n): largest absolute "
        "upper end of the paired intervals of TESSERA and OlmoEarth, percentage points",
        "rqThree",
        [s_] if ok else [],
    )
    m.val(
        f"AllMinusCivXgb{wft}Coldci{FIXED_FPR_TOK}TessOlmoHiAbsMax",
        hi_near,
        lambda x: f"{100.0 * x:.1f}",
    )


def _g_site_table(path: Path, ref: Any) -> Any:
    """The sites of `ref` (unit_id, y, cell) from a G run's units parquet (no set column; one
    row per unit refused otherwise), sorted by unit_id, with their mean probability."""
    import pandas as pd

    if not path.is_file():
        raise ResultError(f"site table {path} missing")
    u = pd.read_parquet(path, columns=["config_key", "unit_id", "y", "cell", "mean_prob"])
    if set(u["config_key"]) != {"2019-2021_xgb"} or u["unit_id"].duplicated().any():
        raise ResultError(f"{T.rel(path)}: not one 2019-2021_xgb row per unit")
    u = u[u["unit_id"].isin(set(ref["unit_id"]))]
    u = u.drop(columns="config_key").sort_values("unit_id", kind="stable").reset_index(drop=True)
    _same_sites(u, ref, T.rel(path))
    return u


# ---------------------------------------------------------------- Ghana test blocks (common sites)


def ghana_blocks_section(m: Macros, gs: dict[str, RunV2 | None]) -> None:
    """Held-out blocks of the Ghana set on the common test sites (GS units parquet of the
    window model, 2019-2021): blocks with surveyed non-cocoa sites, with Ghana farms, with
    both. Guards: the same counts in every product (common sites), and the totals equal the
    GS composition of the Ghana set (sites, blocks, non-cocoa sites)."""
    import pandas as pd

    seen: dict[tuple, str] = {}
    srcs = []
    for p in MAIN3:
        run = gs.get(p)
        if run is None:
            continue
        f = Path(run.root) / f"units_2019-2021_xgb_window_{TRAIN[0]}-{TRAIN[-1]}.parquet"
        if not f.is_file():
            raise ResultError(f"Ghana blocks: {f} missing")
        srcs.append(T.rel(f))
        u = pd.read_parquet(f, columns=["component", "unit_id", "y", "cell"])
        g = u[u["component"].isin(["ghana_cocoa_holdout", "ghana_bg_holdout"])]
        nc, co = set(g.loc[g["y"] == 0, "cell"]), set(g.loc[g["y"] == 1, "cell"])
        comp = req(run.window("xgb", TRAIN).set("ghana"), "composition", src=run.src)
        want = (
            req(comp, "n_units", src=run.src),
            req(comp, "n_cells", src=run.src),
            req(comp, "by_label", "background", "n_units", src=run.src),
        )
        got = (len(g), g["cell"].nunique(), int((g["y"] == 0).sum()))
        if got != want:
            raise ResultError(f"Ghana blocks: {T.rel(f)} has {got}, the GS composition {want}")
        seen[(*got, len(nc), len(co), len(nc & co))] = p
    if len(seen) > 1:
        raise ResultError(f"Ghana blocks differ between the products (not common sites): {seen}")
    v = next(iter(seen)) if seen else None
    m.group(
        "Set-up: held-out blocks of the Ghana set on the common test sites (GS units, window "
        "model 2019-2021): with surveyed non-cocoa sites, with Ghana farms, with both",
        "rqSetup",
        srcs,
    )
    m.val("NCellsBackgroundGhana", v and v[3], f_int)
    m.val("NCellsCocoaGhana", v and v[4], f_int)
    m.val("NCellsBothGhana", v and v[5], f_int)


# ---------------------------------- mining-site label change (Appendix E, app:mining, AEF)

MINE_YEARS = tuple(range(2019, 2026))
MINE_CLASSES = (
    ("Galamsey", "Mining"),
    ("Oil Palm", "OilPalm"),
    ("Rubber", "Rubber"),
    ("Open/Degraded Forest", "OpenDegradedForest"),
    ("Cocoa", "Cocoa"),
)
MINE_YEAR_HEAD = re.compile(r"^\s*" + r"\s+".join(str(y) for y in MINE_YEARS) + r"\s*$")
MINE_ROW = re.compile(r"^(\S.*?)\s+((?:\d+\.\d+\s+){6}\d+\.\d+)\s*$")
MINE_GROUPS = (  # table title -> (key, title regex)
    ("all", re.compile(r"^all mining points \(n (\d+)\): predicted class per year$")),
    ("held", re.compile(r"^held-out mining points \(n (\d+)\): predicted class per year$")),
    (
        "cell",
        re.compile(r"^mining points in cell ([0-9a-f]{15}) \(n (\d+)\): predicted class per year$"),
    ),
)


def _mine_tables(text: str, s_: str) -> dict[str, dict[str, list[str]]]:
    """Every table of analyse_centre.txt with a 2019..2025 year header, keyed by its title
    line (the line above the header): {title: {row label: seven value strings}}."""
    lines = text.splitlines()
    tabs: dict[str, dict[str, list[str]]] = {}
    for i, ln in enumerate(lines):
        if not MINE_YEAR_HEAD.match(ln):
            continue
        if i == 0 or not lines[i - 1].strip():
            raise ResultError(f"{s_}: year header in line {i + 1} has no title")
        rows: dict[str, list[str]] = {}
        for r in lines[i + 1 :]:
            if not r.strip():
                break
            mm = MINE_ROW.match(r)
            if mm is None:
                raise ResultError(f"{s_}: row {r!r} is not a label and seven values")
            rows[mm.group(1).strip()] = mm.group(2).split()
        tabs[lines[i - 1].strip()] = rows
    return tabs


MINE_EXTRACT = REPO / "scripts/supplement/galamsey_change_extract.py"
MINE_ANALYSE = REPO / "scripts/supplement/galamsey_change_analyse.py"


def _mine_script_constants(k: int, deg: str) -> tuple[int, int]:
    """Cocoa sample size and fold count of the mining check, from the tracked copies of the
    two scripts (code unchanged from the archived run, see their docstrings). The k and the
    block size in these copies must equal those printed in analyse_centre.txt, so a changed
    copy stops the build instead of feeding the prose another run's constants."""
    ext = MINE_EXTRACT.read_text(encoding="utf-8")
    ana = MINE_ANALYSE.read_text(encoding="utf-8")
    coc = re.findall(r"coc\.sample\((\d+), random_state=0\)", ext)
    fold = re.findall(r"cat\.codes\.to_numpy\(\) % (\d+)$", ana, re.MULTILINE)
    loop = re.findall(r"^for f in range\((\d+)\):$", ana, re.MULTILINE)
    kk = re.findall(r"KNeighborsClassifier\((\d+), metric=\"cosine\"\)", ana)
    dd = re.findall(r"np\.floor\(lat / ([\d.]+)\)", ana)
    if len(coc) != 1 or len(fold) != 1 or loop != fold or kk != [str(k)] or dd != [deg]:
        raise ResultError(
            f"{MINE_EXTRACT.name}/{MINE_ANALYSE.name}: constants of the mining check not found "
            f"or not those of analyse_centre.txt (sample {coc}, folds {fold}/{loop}, "
            f"k {kk} vs {k}, block {dd} vs {deg})"
        )
    return int(coc[0]), int(fold[0])


def mining_change_section(m: Macros, src: Sources) -> None:
    """Appendix E (app:mining): change at the Ghana point labels (AEF, centre pixel), from the
    archived
    analyse_centre.txt (scripts/supplement/galamsey_change_analyse.py; sources key
    galamsey_change, {path, sha256}; absent = no macros). A 15-NN (cosine) on the 2025
    embeddings, 0.1 degree block CV, applied to every year: share of the points of each class
    predicted as their own class (each year scored out-of-fold: every fold's 2025 model
    predicts only its own test points, on that year's embeddings), and the predicted classes
    of all, the held-out and the one-block mining points, all as percentages. Refuses any
    other file layout. The cocoa sample size and the number of folds come from the tracked
    copies of the two scripts (_mine_script_constants), so that the prose takes them from
    macros too. Macros \rqSetupMiningChange..."""
    entry = src.cfg.get("galamsey_change")
    if not entry:
        return
    path = _hashed_file(src, "galamsey_change", entry)
    s_ = str(path)
    text = path.read_text(encoding="utf-8")
    head = re.search(r"^centre: (\d+) of (\d+) points with all 7 years$", text, re.MULTILINE)
    knn = re.search(
        r"^\(B\) kNN \(k=(\d+)\) on 2025 embeddings, ([\d.]+) deg block CV;", text, re.MULTILINE
    )
    if head is None or knn is None:
        raise ResultError(f"{s_}: not the analyse.py centre output (header lines missing)")
    tabs = _mine_tables(text, s_)
    own = tabs.get("share predicted as own class:")
    if own is None or set(own) != {c for c, _ in MINE_CLASSES}:
        raise ResultError(f"{s_}: no own-class table with the five classes")
    groups: dict[str, tuple[re.Match, dict[str, list[str]]]] = {}
    for key, rx in MINE_GROUPS:
        hit = [(rx.match(t), rows) for t, rows in tabs.items() if rx.match(t)]
        if len(hit) != 1 or set(hit[0][1]) != {c for c, _ in MINE_CLASSES}:
            raise ResultError(f"{s_}: table '{key}' missing, repeated or not the five classes")
        groups[key] = hit[0]
    n_all, n_held = int(groups["all"][0].group(1)), int(groups["held"][0].group(1))
    n_cell = int(groups["cell"][0].group(2))
    if not n_cell <= n_held <= n_all:
        raise ResultError(f"{s_}: mining point counts {n_cell}, {n_held}, {n_all} out of order")
    for key, (_, rows) in groups.items():
        for i in range(len(MINE_YEARS)):
            if abs(sum(float(v[i]) for v in rows.values()) - 1) > 0.01:
                raise ResultError(f"{s_}: '{key}' shares of year {MINE_YEARS[i]} do not sum to 1")
    if own["Galamsey"] != groups["all"][1]["Galamsey"]:
        raise ResultError(f"{s_}: mining own-class row differs from the all-points row")
    n_coc, n_fold = _mine_script_constants(int(knn.group(1)), knn.group(2))
    m.group(
        "Set-up: change at the Ghana point labels, AEF centre pixel, 15-NN on the 2025 "
        "embeddings applied to every year (Appendix E, app:mining; analyse_centre.txt)",
        "rqSetup",
        [s_],
    )
    m.val("MiningChangeNPoints", int(head.group(2)), f_int)
    m.val("MiningChangeNPointsAllYears", int(head.group(1)), f_int)
    m.val("MiningChangeKnnK", int(knn.group(1)), str)
    m.add("MiningChangeBlockDeg", knn.group(2))
    m.val("MiningChangeNMining", n_all, f_int)
    m.val("MiningChangeNMiningHeld", n_held, f_int)
    m.val("MiningChangeNMiningOneCell", n_cell, f_int)
    m.val("MiningChangeNCocoaSample", n_coc, f_int)
    m.add("MiningChangeNFolds", words(n_fold).lower())
    for cls, ct in MINE_CLASSES:  # own-class agreement, as % like the As macros below
        for i, y in enumerate(MINE_YEARS):
            m.val(f"MiningChangeAgree{ct}{T.year_tok(y)}", float(own[cls][i]), f_pct1_tex)
    for key, gt in (("all", ""), ("held", "Held"), ("cell", "OneCell")):
        rows = groups[key][1]
        for cls, ct in MINE_CLASSES:
            for i, y in enumerate(MINE_YEARS):
                m.val(f"MiningChange{gt}As{ct}{T.year_tok(y)}", float(rows[cls][i]), f_pct1_tex)


WEIGHT_RULE_MIN = -0.01  # Methods: weights kept only if the lower bound lies above this


def weighting_rule_section(m: Macros, src: Sources) -> None:
    """Outcome of the source-weighting rule (Methods, Appendix A): the pre-run C3-a ablation
    (scripts/l_ablation.py --only/axes incl. weighting, AEF, with the mining sites), sources key
    weighting_rule, {path, sha256}; absent = no macros. Paired difference in site AUROC,
    b1-shares weighted minus unweighted (the base config), XGBoost trained on 2019-2021 and
    applied to 2019-2021, Ghana test sites (\\rqSetupWeightRuleAefSiteGhanaDelta{,Lo,Hi}).
    Guards: training window 2019-2021, the weighted config is b1-shares and the base config
    unweighted, both XGBoost, the same test-site composition, and the lower bound above
    WEIGHT_RULE_MIN (the paper says the rule kept the weights)."""
    entry = src.cfg.get("weighting_rule")
    if not entry:
        return
    path = _hashed_file(src, "weighting_rule", entry)
    s_ = str(path)
    doc = load_json(path)
    if req(doc, "training_window", src=s_) != TRAIN_YEARS:
        raise ResultError(f"{s_}: training window {doc['training_window']} is not 2019-2021")
    w = req(doc, "configs", "w_b1shares:xgb", src=s_)
    base = req(doc, "configs", "base:xgb", src=s_)
    if (w.get("weighting"), w.get("head"), base.get("head")) != ("b1-shares", "xgb", "xgb"):
        raise ResultError(f"{s_}: w_b1shares:xgb / base:xgb are not the weighted / base XGBoost")
    if base.get("weighting") not in (None, "none"):
        raise ResultError(f"{s_}: base config is weighted ({base.get('weighting')})")
    blk = req(w, "windows", "2019-2021", "sets", "ghana", "delta_vs_base", src=s_)
    if req(blk, "same_composition", src=s_) is not True:
        raise ResultError(f"{s_}: weighted and base models were scored on different Ghana sites")
    a = req(blk, "delta", "threshold_free", "unit_mean", "auroc", src=s_)
    v = (float(a["point"]), *map(float, a["ci95"]))
    if not v[1] > WEIGHT_RULE_MIN:
        raise ResultError(f"{s_}: lower bound {v[1]:.4f} not above {WEIGHT_RULE_MIN}: weights fail")
    m.group(
        "Set-up: source-weighting rule, pre-run ablation C3-a (AEF, mining sites kept), XGBoost "
        "2019-2021, Ghana test sites, site AUROC weighted minus unweighted",
        "rqSetup",
        [s_],
    )
    m.add_ci("WeightRuleAefSiteGhanaDelta", v, f_signed_auc)


# ------------------------------------------------------------- guards for numbers the prose types


def prose_guards(m: Macros) -> None:
    """Stops the build when a number the paper writes by hand no longer holds: the map
    classifier is XGBoost for all three products, and the 10, 25 and 50 % ladder steps
    (rqThree) and the 1, 5 and 25 % yearly-update steps (rqUpdate) have three draws each."""
    vals = {n: v for _, items in m.groups for n, v in items}
    heads = {n: v for n, v in vals.items() if re.fullmatch(r"rqOneHeads(Aef|Tess|Olmo)MapHead", n)}
    if len(heads) != 3 or set(heads.values()) != {"XGBoost"}:
        raise ResultError(
            f"prose: the map classifier is not XGBoost for all three products {heads}"
        )
    seeds = {
        n: v
        for n, v in vals.items()
        if re.fullmatch(r"rqThree(Aef|Tess|Olmo)Ladder(Ten|TwentyFive|Fifty)Xgb\w*NSeeds", n)
        or re.fullmatch(r"rqUpdate(Aef|Tess|Olmo)F(One|Five|TwentyFive)NSeeds", n)
    }
    bad = {n: v for n, v in seeds.items() if v != "3"}
    if not seeds or bad:
        raise ResultError(f"prose: steps with other than three draws {bad or 'none found'}")
    appendix_a_guards(vals)


def _num(s: str) -> float:
    """The number of a macro value ('\\ensuremath{+0.012}', '263', '25\\%')."""
    mm = re.search(r"[-+]?\d+(\.\d+)?", s)
    if mm is None:
        raise ResultError(f"prose: no number in macro value {s!r}")
    return float(mm.group(0))


def appendix_a_guards(vals: dict[str, str]) -> None:
    """Claims of Appendix A (and of the main text that shares them) written without a macro:
    OlmoEarth above AEF in every robustness variant (field sets, 2019-2021); no variant of AEF
    minus TESSERA with an interval that excludes zero; the 0-0.5 km interval of AEF minus
    OlmoEarth includes zero; the map-head rule ends in a tie for TESSERA (XGBoost first) and
    OlmoEarth (logistic regression first), decided for XGBoost by its lower predict CPU time;
    tuning C changes the logistic regression's site AUROC most for AEF. Silent for any claim
    whose macros read n/a."""
    rob = "rqOneRobust{}FieldWinNineteenTwentyOne{}"
    names = {
        "same": rob.format("AefMinusOlmo", "SameSign"),
        "nvar": rob.format("AefMinusOlmo", "NVariants"),
        "nsig": rob.format("AefMinusTess", "NSig"),
        "lo": rob.format("AefMinusOlmo", "DistZeroHalfLo"),
        "hi": rob.format("AefMinusOlmo", "DistZeroHalfHi"),
    }
    v = {k: vals.get(n, NA) for k, n in names.items()}
    if NA not in v.values():
        if v["same"] != v["nvar"]:
            raise ResultError(f"prose: OlmoEarth above AEF in {v['same']} of {v['nvar']} variants")
        if v["nsig"] != "0":
            raise ResultError(f"prose: {v['nsig']} variants of AEF - TESSERA exclude zero")
        if not _num(v["lo"]) <= 0 <= _num(v["hi"]):
            raise ResultError("prose: AEF - OlmoEarth within 0.5 km excludes zero")
    for pt, first in (("Tess", "XGBoost"), ("Olmo", "logistic regression")):
        r = {k: vals.get(f"rqOneHeads{pt}Rule{k}", NA) for k in
             ("Tie", "First", "XgbPredictCpu", "LrPredictCpu")}  # fmt: skip
        if NA in r.values():
            continue
        if r["Tie"] != "yes" or r["First"] != first:
            raise ResultError(f"prose: {pt} map-head rule is not a tie with {first} first ({r})")
        if not _num(r["XgbPredictCpu"]) < _num(r["LrPredictCpu"]):
            raise ResultError(f"prose: {pt} XGBoost does not predict faster than LR ({r})")
    lr = [vals.get(f"rqRef{PTOK[p]}LrOwnMinusLrSiteFieldWinNineteenTwentyOne", NA) for p in MAIN3]
    if NA not in lr and any(abs(_num(x)) > abs(_num(lr[0])) for x in lr[1:]):
        raise ResultError(f"prose: tuning C does not change the site AUROC most for AEF ({lr})")


# ---------------------------------------------------------------------------- C1 cost


COST_MAP_FIT = "2019-2021_xgb"  # the model behind the maps (G, XGBoost, concatenated window)
COST_N_FITS = 12  # 2 windows x {concat, pooled} x {lr, rf, xgb}
COST_SERVER = "server"
COST_WORKSTATION = "workstation"
COST_CLOUD_RATE = 1e9  # B/s, an assumed transfer rate inside the cloud next to the S2 archive
# share sample runs scaled to the full maps, allowed relative error: both windows summed, and
# per window (the share's speed varied by ~40% between the two TESSERA map jobs)
COST_SAMPLE_CHECK = 0.15
COST_SAMPLE_CHECK_WIN = 0.25


def f_h(x: float) -> str:
    return f"{x / 3600:.1f}"


def f_min(x: float) -> str:
    return f"{x / 60:.1f}"


def f_min0(x: float) -> str:
    return f"{x / 60:.0f}"


def f_h0(x: float) -> str:
    return f"{x / 3600:.0f}"


def f_gib(x: float) -> str:
    return f"{x:.0f}"


def _same_model(model_path: str, fit: dict, s_: str) -> bool:
    """The map's model file is the one the timed fit saved: same run folder and file name,
    from the fit log's 'Model saved to' line (the hosts' path prefixes differ)."""
    log = Path(req(fit, "log", src=s_))
    if not log.is_file():
        raise ResultError(f"{s_}: fit log {log} not found")
    saved = re.findall(rf"Model saved to (\S*model_{COST_MAP_FIT}\.joblib)", log.read_text())
    if len(saved) != 1:
        raise ResultError(f"{log}: expected one saved {COST_MAP_FIT} model, found {len(saved)}")
    return tail(saved[0]) == tail(model_path)


def _build_local(bl: dict, p: str, build: dict, s_: str) -> float | None:
    """Estimated wall-clock time of the full training-data build from the local disk (seconds;
    scale_build.py est_full_local_s), or None without the source. Guards: the sample build
    ended with exit 0; the share build it was scaled against is the cost table's build log (same
    file name, CPU time within 1 s)."""
    if not bl:
        return None
    b = req(bl, p, src=s_)
    if req(b, "sample_exit", src=s_) != 0:
        raise ResultError(f"{s_}: {p} sample build did not end with exit 0")
    if Path(req(b, "share_log", src=s_)).name != Path(build["log"]).name:
        raise ResultError(f"{s_}: {p} scaled against {b['share_log']}, not {build['log']}")
    if abs(float(req(b, "share_full_cpu_s", src=s_)) - build["process"]["cpu_s"]) > 1:
        raise ResultError(f"{s_}: {p} share build CPU time differs from the cost log")
    return float(req(b, "est_full_local_s", src=s_))


def cost_section(m: Macros, src: Sources, out: dict) -> None:
    """C1: wall-clock and peak memory per pipeline stage and product from
    data/results/C1_G/cost.json (scripts/c1_cost_table.py, parsed from the job logs). Checks
    that the parsed logs are those of the runs the other sections read (GH eval, maps, U1).
    The training-data build and the maps read from the network share, so their wall-clock
    measures the share: the build is reported as CPU time, the maps as the from-memory time of
    sample tiles (map_sample.json, scripts/c1_map_sample.py) scaled to the full maps' pixels.
    The share runs of the same tiles, scaled the same way, must match the measured full-map
    time within COST_SAMPLE_CHECK (summed) and COST_SAMPLE_CHECK_WIN (each window). Macros \\rqCost<P>...; rows out["cost"][p] for the table."""
    d = src.path_for("cost", src.section("cost"))
    f = d / "cost.json"
    doc = load_json(f)
    s_ = T.rel(f)
    fs = d / "map_sample.json"
    samp = req(load_json(fs), "products", src=T.rel(fs))
    # build_local (2026-12-16): the training-data build timed on the local disk, a build of the
    # three sample tiles x 7 years scaled stage by stage to the full build (C1_build_local_*/
    # scale_build.py, README there); replaces the CPU time of the share build in the table
    bl_rel = src.cfg.get("build_local")
    bl_path = src.root / bl_rel if bl_rel else None
    bl = load_json(bl_path) if bl_path else {}
    bl_s = T.rel(bl_path) if bl_path else ""
    prods = req(doc, "products", src=s_)
    heads = src.per_product("heads", MAIN3, "heads")
    maps = src.per_product("maps", MAIN3, "maps", "jobs", maps=True)
    upd = src.per_product("u1", MAIN3, "update")
    rows: dict[str, dict] = {}
    for p in MAIN3:
        pt = PTOK[p]
        pc = req(prods, p, src=s_)
        sw = req(pc, "sweep", src=s_)
        logs = req(sw, "logs", src=s_)
        build = [g for g in logs if Path(g["log"]).name.endswith("_build.log")]
        if len(build) != 1 or build[0]["host"] != COST_WORKSTATION or build[0]["process"] is None:
            raise ResultError(f"{s_}: {p} needs one build log on {COST_WORKSTATION}")
        if req(sw, "build_host", src=s_) != COST_WORKSTATION:
            raise ResultError(f"{s_}: {p} build not on {COST_WORKSTATION}")
        fits = req(sw, "fits", src=s_)
        if len(fits) != COST_N_FITS:
            raise ResultError(f"{s_}: {p} has {len(fits)} fits, expected {COST_N_FITS}")
        mf = req(fits, COST_MAP_FIT, src=s_)
        fit_logs = [g for g in logs if g is not build[0]]
        fit_rss = [g["process"]["max_rss_gib"] for g in fit_logs if g["process"]]
        fit_hosts = sorted({x["host"] for x in fits.values()})
        ev = req(pc, "eval", src=s_)
        if heads[p] is None or tail(ev["log"], 2)[0] != heads[p].name:
            raise ResultError(f"{s_}: {p} eval log {ev['log']} is not from {heads[p]}")
        if ev["host"] != COST_SERVER:
            raise ResultError(f"{s_}: {p} eval not on {COST_SERVER}")
        u = req(pc, "stages", "U1", src=s_)
        if upd[p] is None or tail(u["log"], 2)[0] != upd[p].name or u["host"] != COST_SERVER:
            raise ResultError(f"{s_}: {p} U1 log {u['log']} is not from {upd[p]}")
        mp = pc.get("maps") or {}
        if maps[p] is None:
            if mp:
                raise ResultError(f"{s_}: {p} has map costs but no configured map jobs")
            map_wall = map_rss = map_read = map_mem = map_err = map_err_win = map_px_frac = None
        else:
            if sorted(mp) != ["window_2019-2021", "window_2023-2025"]:
                raise ResultError(f"{s_}: {p} map jobs {sorted(mp)}, expected both windows")
            for w, j in mp.items():
                if tail(j["log"], 3)[0] != maps[p].name or j["host"] != COST_WORKSTATION:
                    raise ResultError(f"{s_}: {p} map log {j['log']} is not from {maps[p]}")
                if j["head"] != "xgb" or j["input"] != w:
                    raise ResultError(f"{s_}: {p} map job {w} is not the XGBoost map of {w}")
                man = load_json(maps[p] / w / "manifest.json")
                if not _same_model(req(man, "model_path", src=s_), mf, s_):
                    raise ResultError(
                        f"{s_}: {p} map {w} uses {man['model_path']}, not the timed map model"
                    )
            map_wall = sum(j["wall_s"] for j in mp.values())
            map_rss = max(j["peak_rss_mib"] for j in mp.values()) / 1024
            map_read = min(j["read_frac"] for j in mp.values())
            sp = req(samp, p, src=T.rel(fs))
            st = sp["settings"]
            man = load_json(maps[p] / "window_2019-2021" / "manifest.json")
            for k in ("model_path", "n_jobs", "read_threads", "input", "head"):
                if str(man.get(k)) != st[k]:  # AEF maps have no read_threads (None both sides)
                    raise ResultError(
                        f"{T.rel(fs)}: {p} sample {k} {st[k]} is not the map's {man.get(k)}"
                    )
            if st["host"] != COST_WORKSTATION:
                raise ResultError(f"{T.rel(fs)}: {p} sample not on {COST_WORKSTATION}")
            px = sum(j["n_pixels_predicted"] for j in mp.values())
            share = px * sp["totals"]["share"]["s_per_gpx"] / 1e9
            if abs(share / map_wall - 1) > COST_SAMPLE_CHECK:
                raise ResultError(
                    f"{T.rel(fs)}: {p} share samples scale to {share / 3600:.1f} h, "
                    f"measured {map_wall / 3600:.1f} h"
                )
            map_err_win = 0.0
            for w, j in mp.items():
                e = abs(
                    j["n_pixels_predicted"] * sp["totals"]["share"]["s_per_gpx"] / 1e9 / j["wall_s"]
                    - 1
                )
                if e > COST_SAMPLE_CHECK_WIN:
                    raise ResultError(f"{T.rel(fs)}: {p} share samples miss {w} by {100 * e:.0f}%")
                map_err_win = max(map_err_win, e)
            map_mem = px * sp["totals"]["memory"]["s_per_gpx"] / 1e9
            map_err = abs(share / map_wall - 1)
            map_px_frac = sp["totals"]["memory"]["n_pixels"] / px
        r = {
            "build_s": req(sw, "build_wall_s", src=s_),
            "build_cpu_s": build[0]["process"]["cpu_s"],
            "build_local_s": _build_local(bl, p, build[0], bl_s),
            "build_rss": build[0]["process"]["max_rss_gib"],
            "map_fit_s": mf["wall_s"],
            "map_fit_host": mf["host"],
            "map_fit_rows": mf["n_train_rows"],
            "fits_s": sum(x["wall_s"] for x in fits.values()),
            "fit_hosts": fit_hosts,
            "fit_rss_partial": any(g["process"] is None for g in fit_logs),
            "fit_rss": max(fit_rss) if fit_rss else None,
            "eval_s": ev["totals"]["wall_s"],
            "maps_s": map_wall,
            "maps_mem_s": map_mem,
            "maps_sample_err": map_err,
            "maps_sample_err_win": map_err_win,
            "maps_sample_px_frac": map_px_frac,
            "maps_rss": map_rss,
            "maps_read": map_read,
            "u1_s": u["totals"]["wall_s"],
            "u1_n": u["per_kind"]["fit"]["n"],
            "u1_rss": u["totals"]["peak_rss_mib"] / 1024,
        }
        # embeddings to maps: build at its CPU time, map fit, maps from memory
        b_s = r["build_local_s"] if r["build_local_s"] is not None else r["build_cpu_s"]
        r["chain_s"] = b_s + r["map_fit_s"] + map_mem if map_mem is not None else None
        rows[p] = r
        m.group(f"C1 cost, {PNAME[p]}", "rqCost", [s_, T.rel(fs), *([bl_s] if bl_s else [])])
        m.val(f"{pt}BuildH", r["build_s"], f_h)
        m.val(f"{pt}BuildCpuH", r["build_cpu_s"], f_h)
        m.val(f"{pt}BuildLocalH", r["build_local_s"], f_h)
        m.val(f"{pt}BuildRss", r["build_rss"], f_gib)
        m.val(f"{pt}MapFitMin", r["map_fit_s"], f_min0)
        m.val(f"{pt}FitsH", r["fits_s"], f_h)
        m.val(f"{pt}FitRss", r["fit_rss"], f_gib)
        m.val(f"{pt}EvalMin", r["eval_s"], f_min)
        m.val(f"{pt}MapsH", r["maps_s"], f_h)
        m.val(f"{pt}MapsMemH", r["maps_mem_s"], f_h)
        m.val(f"{pt}MapsRss", r["maps_rss"], f_gib)
        m.val(f"{pt}UpdateH", r["u1_s"], f_h)
        m.val(f"{pt}ChainH", r["chain_s"], f_h0)  # mixes CPU and wall time: whole hours
    m.group("C1 cost, ranges and comparators", "rqCost", [s_, T.rel(fs), *([bl_s] if bl_s else [])])

    def rng(name: str, key: str, fmt: Callable, ps: tuple[str, ...] = MAIN3) -> None:
        vals = [rows[p][key] for p in ps]
        ok = all(v is not None for v in vals)
        m.val(f"{name}Min", min(vals) if ok else None, fmt)
        m.val(f"{name}Max", max(vals) if ok else None, fmt)

    rng("MapFitMin", "map_fit_s", f_min0)
    srv = [rows[p]["map_fit_s"] for p in MAIN3 if rows[p]["map_fit_host"] == COST_SERVER]
    m.val("MapFitServerMinMin", min(srv) if srv else None, f_min0)
    m.val("MapFitServerMinMax", max(srv) if srv else None, f_min0)
    rng("FitRss", "fit_rss", f_gib)
    rng("BuildRss", "build_rss", f_gib)
    # all three products have maps since 2026-12-16 (AEF: data/maps/aef_gh)
    rng("MapsRss", "maps_rss", f_gib)
    # largest step of the map path (training data, map classifier, maps): the cost paragraph
    # says no step needs more than this, less than half the workstation's RAM
    fit_rss = out.get("map_fit_rss")
    path = [rows[p][k] for p in MAIN3 for k in ("build_rss", "maps_rss")]
    path_max = None
    if fit_rss and all(v is not None for v in path):
        path_max = max([*path, *fit_rss.values()])
        if not path_max < WORKSTATION_RAM_GIB / 2:
            raise ResultError(
                f"map path peak {path_max:.1f} GiB is not below half of {WORKSTATION_RAM_GIB} GiB"
            )
    m.val("MapPathRssMax", path_max, lambda x: f"{math.ceil(x)}")  # an upper bound: round up
    # the yearly update also ran on the server (cost paragraph)
    upd = [rows[p]["u1_rss"] for p in MAIN3]
    m.val(
        "UpdateRssMax",
        max(upd) if all(v is not None for v in upd) else None,
        lambda x: f"{math.ceil(x)}",
    )
    rng("ChainH", "chain_s", f_h0)
    rng("BuildCpuH", "build_cpu_s", f_h)
    rng("BuildLocalH", "build_local_s", f_h)
    rng("MapsMemH", "maps_mem_s", f_h)
    rng("MapsShareH", "maps_s", f_h)
    errs = [rows[p]["maps_sample_err"] for p in MAIN3]
    m.val(
        "MapsSampleErrPct", max(errs) if None not in errs else None, lambda x: f"{100 * x:.0f}\\%"
    )
    ew = [rows[p]["maps_sample_err_win"] for p in MAIN3]
    m.val("MapsSampleErrWinPct", max(ew) if None not in ew else None, lambda x: f"{100 * x:.0f}\\%")
    rng(
        "MapsSamplePxPct",
        "maps_sample_px_frac",
        lambda x: f"{100 * x:.1f}\\%",
    )
    # products without maps have no sample; the range macros above are then n/a
    st = [len(req(samp, p, "tiles", src=T.rel(fs))) for p in MAIN3 if maps[p] is not None]
    m.val("SampleTiles", min(st) if len(set(st)) == 1 else None, f_int)
    rows_srv = [rows[p]["map_fit_rows"] for p in MAIN3 if rows[p]["map_fit_host"] == COST_SERVER]
    # rows of the map-model fit: sum of the 5 validation folds = all training rows
    m.val("MapFitRowsMMin", min(rows_srv) if rows_srv else None, lambda x: f"{x / 1e6:.0f}")
    m.val("MapFitRowsMMax", max(rows_srv) if rows_srv else None, lambda x: f"{x / 1e6:.0f}")
    reads = [rows[p]["maps_read"] for p in MAIN3]
    m.val(
        "MapsReadPctMin",
        min(reads) if None not in reads else None,
        lambda x: f"{100 * x:.0f}\\%",
    )
    ev = req(doc, "eval", src=s_)
    m.val("ServerCores", req(ev, "cpu_count", src=s_), f_int)
    mp_t = (req(prods, "tessera", src=s_).get("maps") or {}).get("window_2019-2021") or {}
    m.val("WorkstationCores", mp_t.get("cpu_count"), f_int)
    acq = req(doc, "acquisition", src=s_)
    m.val("AefVolumeTb", req(acq, "volume_bytes", src=s_), lambda x: f"{x / 1e12:.1f}")
    m.val("AefDownloadH", req(acq, "download_full_set_extrapolated_s", src=s_), f_h0)
    m.val(
        "AefDownloadRateMbs",
        req(acq, "download", "bytes_per_s", src=s_),
        lambda x: f"{x / 1e6:.0f}",
    )
    fa = d / "s2_archive.json"
    s2 = load_json(fa)
    s2_ = T.rel(fa)
    aef_tiles = sorted(
        req(load_json(Path(req(acq, "manifest", src=s_))), "summary", "years_per_tile", src=s_)
    )
    if req(s2, "tiles", src=s2_) != aef_tiles:
        raise ResultError(f"{s2_}: tiles differ from the AEF manifest {acq['manifest']}")
    if req(s2, "years", src=s2_) != req(acq, "years", src=s_):
        raise ResultError(f"{s2_}: years {s2['years']} are not the AEF years {acq['years']}")
    m.group("C1 cost, Sentinel-2 L2A archive of the study area", "rqCost", [s2_])
    s2_b = req(s2, "bytes", src=s2_)
    m.val("STwoVolumeTb", s2_b, lambda x: f"{x / 1e12:.0f}")
    m.val("STwoProducts", req(s2, "n_products", src=s2_), f_int)
    m.val(
        "STwoDownloadDays",
        s2_b / req(acq, "download", "bytes_per_s", src=s_),
        lambda x: f"{x / 86400:.0f}",
    )
    m.val("STwoCloudRateGbs", COST_CLOUD_RATE, lambda x: f"{x / 1e9:.0f}")
    m.val("STwoCloudH", s2_b / COST_CLOUD_RATE, f_h0)
    per = req(s2, "per_tile_year", src=s2_)
    empty = [t for t in aef_tiles if not any(per[f"{t}_{y}"]["n_products"] for y in s2["years"])]
    m.val("STwoTilesEmpty", len(empty), f_int)  # AEF tile names with no S2 tile of that name
    m.val("STwoTilesAll", len(aef_tiles), f_int)
    # Comparators as the papers state them: the constants of scripts/c1_cost_table.py (quotes
    # and sources there), not the copy in cost.json, which predates the corrected Orlowski
    # model count (20, not 25: five per EO input for four inputs, orlowski2026submetre
    # Section 2.5.2, pp. 13-14; cost.json of C1_G was written at f3f784d).
    import c1_cost_table as c1  # the comparator constants (quotes and sources there)

    cs_ = "scripts/c1_cost_table.py"  # its COMPARATORS constant
    m.group("C1 cost, comparators as the papers state them", "rqCost", [cs_])
    k = req(c1.COMPARATORS, "kalischek2023cocoa", src=cs_)
    m.val("KalischekRuns", req(k, "runs", src=cs_), f_int)
    m.val("KalischekDays", req(k, "days_per_run", src=cs_), f_int)
    m.val("KalischekHours", req(k, "train_hours_lower_bound", src=cs_), f_int)
    o = req(c1.COMPARATORS, "orlowski2026submetre", src=cs_)
    m.val("OrlowskiModels", req(o, "models", src=cs_), f_int)
    m.val("OrlowskiEpochs", req(o, "max_epochs", src=cs_), f_int)
    out["cost"] = rows


def cost_table(out: dict, header: str) -> str:
    rows = out.get("cost")
    if not rows:
        return header + "\n% no cost source\n"
    off_map = {p for p in MAIN3 if rows[p]["map_fit_host"] != COST_SERVER}
    off_all = {p for p in MAIN3 if rows[p]["fit_hosts"] != [COST_SERVER]}
    part = {p for p in MAIN3 if rows[p]["fit_rss_partial"]}
    mark, mark_b = r"\textsuperscript{a}", r"\textsuperscript{b}"

    def cell(
        p: str, key: str, fmt: Callable, rss: str | None = None, off: set | None = None
    ) -> str:
        v = rows[p][key]
        if v is None:
            return "n/a"
        s = fmt(v) + (mark if off and p in off else "")
        if rss and rows[p][rss] is not None:
            b = mark_b if rss == "fit_rss" and p in part else ""
            s += f" ({f_gib(rows[p][rss])}{b})"
        return s

    def names(ps: set) -> str:
        return " and ".join(PNAME[p] for p in MAIN3 if p in ps)

    notes = ""
    if off_all:
        notes += rf" {mark}Some {names(off_all)} fits ran on the workstation"
        notes += rf" (the {names(off_map)} map classifier among them)." if off_map else "."
    if part:
        notes += rf" {mark_b}Server runs only; the workstation fits were not measured."

    body = [
        (
            "Training data",
            "W",
            lambda p: cell(
                p,
                "build_local_s" if rows[p]["build_local_s"] is not None else "build_cpu_s",
                f_h,
                "build_rss",
            ),
        ),
        (
            "Map classifier, cross-validated",
            "S",
            lambda p: cell(p, "map_fit_s", f_min0, off=off_map),
        ),
        (
            f"All {COST_N_FITS} classifiers",
            "S",
            lambda p: cell(p, "fits_s", f_h, "fit_rss", off=off_all),
        ),
        ("Held-out prediction", "S", lambda p: cell(p, "eval_s", f_min)),
        ("Maps of both windows", "W", lambda p: cell(p, "maps_mem_s", f_h, "maps_rss")),
        ("Yearly update", "S", lambda p: cell(p, "u1_s", f_h, "u1_rss")),
    ]
    local = all(rows[p]["build_local_s"] is not None for p in MAIN3)
    units = ("h" if local else "CPU-h", "min", "h", "min", "h", "h")
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        # the stage definitions (training data as CPU time, what each stage covers) are in
        # the body text of Section sec:methods-cost; the caption keeps two lines
        r"\caption{Time of each pipeline stage ("
        + (
            r"training data: time scaled from a build of three tiles read from the local disk, "
            r"peak memory from the full build; maps: scaled from sample chunks held in memory"
            if local
            else r"training data: CPU time; maps: scaled from sample chunks"
        )
        + r"; other stages: wall-clock time), with the peak memory in GiB in "
        r"brackets. W: workstation, "
        r"S: server (Section~\ref{sec:methods-cost}).}",
        r"\label{tab:v2-c1-cost}",
        FIT_OPEN,  # the table notes below take the width of the table
        r"\begin{tabular}{@{}llr" + "r" * len(MAIN3) + r"@{}}",
        r"\toprule",
        "Stage & Machine & Unit & " + " & ".join(PNAME[p] for p in MAIN3) + r" \\",
        r"\midrule",
    ]
    for (label, mach, fn), unit in zip(body, units, strict=True):
        lines.append(" & ".join([label, mach, unit] + [fn(p) for p in MAIN3]) + r" \\")
    # scaled down only if wider than the text; the notes then take the text width
    lines += [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE]
    lines += [r"\ifdim\wd0>\linewidth\wd0=\linewidth\fi"]
    if notes:
        lines += [
            r"\par\smallskip",
            r"\parbox{\wd0}{\footnotesize\raggedright" + notes + "}",
        ]
    lines += [r"\end{table}", ""]
    return "\n".join(lines)


# ============================================================================ RQ2 WorldCover classes (R13)


WC_CLASSES = (
    ("shrubland", "Shrubland", "Shrubland"),
    ("grassland", "Grassland", "Grassland"),
    ("cropland", "Cropland", "Cropland"),
    ("built-up", "BuiltUp", "Built-up"),
    ("bare/sparse", "BareSparse", "Bare or sparse vegetation"),
    ("water", "Water", "Water"),
)
WC_TIE = ("tie (no majority class)", "Tie", "Tie between classes")  # [0]: the R13 csv key
WC_ALL = ("all WorldCover", "All", "All WorldCover test sites")
WC_NOCLASS = ("no class", "NoClass", "No class")  # sites without a classified pixel (table only)
WC_KAL_GROUPS = (("called", "Called"), ("not called", "NotCalled"))
WC_LOCATION = {"aef": "s2c_aef_location_summary.json"}
WC_LOCATION |= {p: f"s3_{p}_location_summary.json" for p in ("tessera", "olmo")}


def f_pct_small(x: float) -> str:
    """Share as percent with one decimal, two under 0.1 % (so a few pixels do not read 0.0)."""
    p = 100.0 * x
    return (f"{p:.2f}" if 0 < p < 0.1 else f"{p:.1f}") + r"\%"


# sources that the paper's build read from this repository's data/results, not from root
LOCAL_KINDS = {"r13", "r4", "capressa", "ghana_replant", "holdout_cells"}


def rel_here(p: Path) -> str:
    """A source in this repository (R13, R4) as <repo name>/<path>, so it cannot be mistaken
    for a file under root (the results of the runs, which T.rel prints as data/results/...).
    A path outside this repository is printed as given."""
    try:
        return f"{REPO.name}/{Path(p).resolve().relative_to(REPO.resolve())}"
    except ValueError:
        return str(p)


def worldcover_section(m: Macros, src: Sources, gs: dict[str, RunV2 | None], out: dict) -> None:
    """R13: WorldCover test sites called cocoa per WorldCover class (data/results/
    R13_worldcover_classes, scripts/supplement/r13_worldcover_classes/), the GS models at the shared
    matched-area threshold on the common units, unit vote. Guards: per product and window
    the R13 threshold equals the GS threshold, and its all-WorldCover row (per_class_rates.csv)
    and forest site rate (s4_checks.json) equal the GS map_derived per_class_called_cocoa at
    matched_area, unit_vote (point and interval, 1e-9); the class rows plus the tie row plus
    the sites without a located pixel add up to all sites; the Kalischek counts of called
    shrubland sites equal the class row."""
    sec = src.section("r13")
    d = src.path_for("r13", sec) if sec is not None else None
    out["wc"] = {}
    if d is None:
        rows: list[dict] = []
        kal: list[dict] = []
        checks: dict = {}
        locs: dict = {}
        srcs: list[str] = []
    else:
        files = {
            k: d / f
            for k, f in (
                ("rates", "per_class_rates.csv"),
                ("kal", "kalischek_called_vs_not.csv"),
                ("checks", "s4_checks.json"),
            )
        }
        for f in files.values():
            if not f.is_file():
                raise ResultError(f"R13: missing {f}")
        rows = list(csv.DictReader(files["rates"].open(encoding="utf-8")))
        kal = list(csv.DictReader(files["kal"].open(encoding="utf-8")))
        checks = load_json(files["checks"])
        locs = {p: load_json(d / f) for p, f in WC_LOCATION.items()}
        srcs = [rel_here(f) for f in files.values()]
        srcs += [rel_here(d / f) for f in WC_LOCATION.values()]
    rs, cks = (rel_here(files["rates"]), rel_here(files["checks"])) if d else ("", "")

    def row(p: str, wk: str, cls: str) -> dict:
        hit = [r for r in rows if (r["product"], r["window"], r["class"]) == (p, wk, cls)]
        if len(hit) != 1:
            raise ResultError(f"{rs}: {len(hit)} rows for {p} {wk} {cls}")
        return hit[0]

    m.group(
        "RQ2 WorldCover classes (R13): WorldCover sites called cocoa per class, GS models, "
        "shared matched-area threshold, common units, unit vote",
        "rqTwo",
        srcs,
    )
    for p in MAIN3:
        pt, run = PTOK[p], gs.get(p)
        have = d is not None and run is not None
        comp_seen = []
        for w in WINS2:
            wk, wt = f"{w[0]}-{w[-1]}", window_tok(*w)
            if have:
                res = run.window("xgb", w)
                if res.level("map_derived") != "unit_vote":
                    raise ResultError(f"{res.src}: map_derived primary level is not unit_vote")
                gcls = res.classes("map_derived", "matched_area")
                comp = req(checks, f"{p}|{wk}|composition", src=cks)
                comp_seen.append(comp)
                r_all = row(p, wk, WC_ALL[0])
                for r in rows:
                    if (r["product"], r["window"]) == (p, wk):
                        t_ = res.threshold("matched_area")
                        _close(float(r["threshold"]), t_, f"{p} {wk} {r['class']} threshold", rs)
                for key, mine in (
                    ("worldcover", (r_all["site_rate"], r_all["site_lo"], r_all["site_hi"])),
                    ("forest", (req(checks, f"{p}|{wk}|forest", "unit", src=cks)[0],
                                *req(checks, f"{p}|{wk}|forest", "unit", src=cks)[1])),
                ):  # fmt: skip
                    for a, b in zip(mine, req(gcls, key, src=res.src), strict=True):
                        _close(float(a), b, f"{p} {wk} {key} site rate", f"{rs} / {cks}")
                n_cls = sum(int(row(p, wk, c)["n_sites"]) for c, _, _ in (*WC_CLASSES, WC_TIE))
                n_all = int(r_all["n_sites"])
                if n_cls + int(req(comp, "sites_without_located_pixel", src=cks)) != n_all:
                    raise ResultError(f"{rs}: {p} {wk} class rows do not add up to {n_all} sites")
                if int(row(p, wk, WC_TIE[0])["n_sites"]) != int(comp["sites_majority_tie"]):
                    raise ResultError(f"{rs}: {p} {wk} tie row differs from {cks}")
            for cls, ct, _ in (*WC_CLASSES, WC_TIE, WC_ALL):
                r = row(p, wk, cls) if have else None
                v = r and (float(r["site_rate"]), float(r["site_lo"]), float(r["site_hi"]))
                m.add_ci(f"Wc{pt}{ct}Ma{wt}", v, f_pct_tex)
                m.val(f"Wc{pt}{ct}Ma{wt}NSites", r and int(r["n_sites"]), f_int)
                m.val(f"Wc{pt}{ct}Ma{wt}NCalled", r and int(r["n_sites_called"]), f_int)
                out["wc"][p, wk, cls] = (v, r and int(r["n_sites"]))
        if len({json.dumps(c, sort_keys=True) for c in comp_seen}) > 1:
            raise ResultError(f"{cks}: {p} site composition differs between the windows")
        out["wc"][p, "composition"] = comp_seen[0] if comp_seen else None

    # ranges over the three products for the prose, from the unrounded site rates
    m.group(
        "RQ2 WorldCover classes (R13): min and max over AEF, TESSERA and OlmoEarth of the "
        "site rates per class",
        "rqTwo",
        srcs,
    )
    for w in WINS2:
        wk, wt = f"{w[0]}-{w[-1]}", window_tok(*w)
        for cls, ct, _ in (*WC_CLASSES, WC_TIE, WC_ALL):
            vs = [(out["wc"].get((p, wk, cls)) or (None, None))[0] for p in MAIN3]
            xs = None if None in vs else [v[0] for v in vs]
            for stat, f in (("Min", min), ("Max", max)):
                m.val(f"Wc{ct}Ma{wt}{stat}", xs and f(xs), f_pct_tex)

    m.group(
        "RQ2 WorldCover classes (R13): Kalischek probability of the sites where shrubland is "
        "the most common class, "
        "called and not called (site mean over located pixels)",
        "rqTwo",
        srcs,
    )
    ks = rel_here(files["kal"]) if d else ""
    kmed: dict[tuple[str, str], dict[str, float | None]] = {}
    for p in MAIN3:
        pt, have = PTOK[p], d is not None and gs.get(p) is not None
        for w in WINS2:
            wk, wt = f"{w[0]}-{w[-1]}", window_tok(*w)
            for grp, gt in WC_KAL_GROUPS:
                hit = [
                    r
                    for r in kal
                    if (r["product"], r["window"], r["level"], r["group"])
                    == (p, wk, "site|shrubland", grp)
                ]
                if have and len(hit) != 1:
                    raise ResultError(f"{ks}: {len(hit)} rows for {p} {wk} shrubland {grp}")
                k = hit[0] if have else None
                if k and grp == "called":
                    called = int(row(p, wk, "shrubland")["n_sites_called"])
                    if int(k["n"]) != called:
                        raise ResultError(f"{ks}: {p} {wk} called shrubland n {k['n']} != {called}")
                tok = f"WcKal{pt}Shrubland{gt}{wt}"
                m.val(f"{tok}Median", k and float(k["median_P"]), lambda x: f"{x:.2f}")
                kmed.setdefault((wt, gt), {})[p] = k and float(k["median_P"])
                out.setdefault("wc_kal", {})[p, wk, grp] = k and float(k["median_P"])
                m.val(f"{tok}GeSixtyFive", k and float(k["share_P_ge_0.65"]), f_pct_tex)
                m.val(f"{tok}N", k and int(k["n"]), f_int)
    # ranges over the three products for the prose, from the unrounded medians
    for (wt, gt), per in kmed.items():
        xs = [per.get(p) for p in MAIN3]
        xs = None if None in xs else xs
        for stat, f in (("Min", min), ("Max", max)):
            m.val(f"WcKalShrubland{gt}{wt}Median{stat}", xs and f(xs), lambda x: f"{x:.2f}")

    m.group(
        "Set-up: R13 WorldCover class coverage (location summaries: cached rows located on "
        "the product grid, two-class rows left out of the class vote; s4_checks: evaluated "
        "sites and pixels)",
        "rqSetup",
        srcs,
    )
    n_sites = set()
    for p in MAIN3:
        pt, loc = PTOK[p], locs.get(p)
        ls = rel_here(d / WC_LOCATION[p]) if d else ""
        n_rows = loc and int(req(loc, "rows", src=ls))
        n_loc = loc and int(req(loc, "located" if p == "aef" else "matched", src=ls))
        n_amb = loc and int(req(loc, "wc_ambiguous", src=ls))
        m.val(f"Wc{pt}Rows", n_rows, f_int)
        m.val(f"Wc{pt}Located", n_loc, f_int)
        m.val(f"Wc{pt}LocatedShare", loc and n_loc / n_rows, f_pct1_tex)
        m.val(f"Wc{pt}AmbiguousRows", n_amb, f_int)
        m.val(f"Wc{pt}AmbiguousShare", loc and n_amb / n_rows, f_pct1_tex)
        c = out["wc"].get((p, "composition"))
        if c:
            n_sites.add(int(c["sites"]))
        m.val(f"Wc{pt}NSitesMixed", c and int(c["sites_mixed_classes"]), f_int)
        m.val(
            f"Wc{pt}MixedMajorityShareMedian",
            c and float(c["median_majority_share_mixed"]),
            lambda x: f"{x:.2f}",
        )
        m.val(f"Wc{pt}NSitesTie", c and int(c["sites_majority_tie"]), f_int)
        m.val(f"Wc{pt}NSitesNoLocatedPixel", c and int(c["sites_without_located_pixel"]), f_int)
        m.val(f"Wc{pt}NPix", c and int(c["pixels"]), f_int)
        m.val(f"Wc{pt}NPixUnlocated", c and int(c["pixels_unlocated"]), f_int)
        m.val(f"Wc{pt}PixUnlocatedShare", c and c["pixels_unlocated"] / c["pixels"], f_pct_small)
        m.val(f"Wc{pt}NPixAmbiguous", c and int(c["pixels_ambiguous_class"]), f_int)
        m.val(
            f"Wc{pt}PixAmbiguousShare", c and c["pixels_ambiguous_class"] / c["pixels"], f_pct_small
        )
    if len(n_sites) > 1:
        raise ResultError(f"R13: WorldCover site counts differ across products {n_sites}")
    m.val("WcNSites", n_sites.pop() if n_sites else None, f_int)


def worldcover_table(out: dict, header: str) -> str:
    wc = out.get("wc", {})

    def cell(p: str, wk: str, cls: str) -> str:
        v = (wc.get((p, wk, cls)) or (None, None))[0]
        if v is None:
            return "n/a"
        return stack(f_pct(v[0]), f"[{f_pct(v[1])}, {f_pct(v[2])}]")

    def n_cell(p: str, cls: str) -> str:
        ns = {(wc.get((p, f"{w[0]}-{w[-1]}", cls)) or (None, None))[1] for w in WINS2}
        if None in ns:
            return "n/a"
        if len(ns) != 1:
            raise ResultError(f"R13: {p} {cls} site counts differ between the windows")
        return f_int(ns.pop())

    def comp(p: str, key: str) -> float | None:
        c = wc.get((p, "composition"))
        return c and c[key] / c["pixels"]

    def shares(key: str) -> str:
        vals = [(PNAME[p], comp(p, key)) for p in MAIN3]

        def one(v: float | None) -> str:
            return "n/a" if v is None else ("none" if v == 0 else f_pct_small(v))

        return ", ".join(f"{n} {one(v)}" for n, v in vals)

    no_px = {
        p: (wc.get((p, "composition")) or {}).get("sites_without_located_pixel") for p in MAIN3
    }
    no_px_txt = "; ".join(
        f"{PNAME[p]}: {f_int(n)} site{'s have' if n != 1 else ' has'} no classified pixel and "
        f"{'are' if n != 1 else 'is'} listed as No class"
        for p, n in no_px.items()
        if n
    )
    kal = out.get("wc_kal") or {}
    w1 = f"{WINS2[0][0]}-{WINS2[0][-1]}"

    def kal_list(grp: str) -> str:
        vals = [(PNAME[p], kal.get((p, w1, grp))) for p in MAIN3]
        return ", ".join(f"{n} {'n/a' if v is None else f'{v:.2f}'}" for n, v in vals)

    kal_txt = (
        r"Median Kalischek probability of the sites where shrubland is the most common class, in "
        r"2019--2021 (per "
        r"site the mean over its pixels with a WorldCover class): sites called cocoa "
        + kal_list("called")
        + "; sites not called "
        + kal_list("not called")
        + r". The Kalischek map is itself a model, built from 2018--2021 imagery "
        r"\citep{kalischek2023cocoa}; the medians are its values at the sites, not a "
        r"ground reference."
    )
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{WorldCover test sites called cocoa per WorldCover 2021 class: share of the "
        r"sites in \% [95\% interval], XGBoost trained on 2019--2021, at the area-matched "
        r"threshold with the shared target share, on the common test sites (held-out blocks); "
        r"intervals from the cluster bootstrap over the held-out blocks. Sites: number of "
        r"sites of the class (the same in 2019--2021 and 2023--2025). A site's class is the "
        r"most common WorldCover class of its pixels. Pixels that overlap two WorldCover "
        r"classes are left out of this count (" + shares("pixels_ambiguous_class") + r" of "
        r"the pixels); sites with a tie between two classes are listed in a separate row. "
        r"Pixels of the product whose WorldCover class could not be read, because they do "
        r"not match a pixel of the AEF WorldCover sample ("
        + shares("pixels_unlocated")
        + r" of the pixels), count when the site is called cocoa or not but have no class, "
        r"so the class "
        r"counts differ between the products"
        + (f" ({no_px_txt})" if no_px_txt else "")
        + r". "
        + kal_txt
        + "}",
        r"\label{tab:v2-worldcover-classes}",
        FIT_OPEN,  # scaled down only if wider than the text
        r"\begin{tabular}{@{}l" + "rrr" * len(MAIN3) + r"@{}}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{PNAME[p]}}}" for p in MAIN3) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(MAIN3))),
        "WorldCover class & "
        + " & ".join("Sites & 2019--2021 & 2023--2025" for _ in MAIN3)
        + r" \\",
        r"\midrule",
    ]
    for p in MAIN3:  # the class rows, the tie row and the sites without a class add up to All
        parts = [n_cell(p, c) for c, _, _ in (*WC_CLASSES, WC_TIE)]
        tot = n_cell(p, WC_ALL[0])
        if "n/a" not in parts and tot != "n/a" and no_px.get(p) is not None:
            got = sum(int(x.replace(",", "")) for x in parts) + int(no_px[p])
            if got != int(tot.replace(",", "")):
                raise ResultError(f"R13: {PNAME[p]} class rows sum to {got}, not {tot}")
    for cls, _, label in (*WC_CLASSES, WC_TIE, WC_NOCLASS, WC_ALL):
        if cls == WC_ALL[0]:
            lines.append(r"\midrule")
        if cls == WC_NOCLASS[0]:  # sites without a classified pixel: a count, no rates
            cells = [label]
            for p in MAIN3:
                n = no_px.get(p)
                cells += ["n/a" if n is None else f_int(n), "--", "--"]
            lines.append(" & ".join(cells) + r" \\")
            continue
        cells = [label]
        for p in MAIN3:
            cells.append(n_cell(p, cls))
            cells += [cell(p, f"{w[0]}-{w[-1]}", cls) for w in WINS2]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ============================================================================ RQ4 on the common sites (R4)


R4_CONTRASTS = (("olmo", "aef"), ("olmo", "tessera"))
R4_SHARE, R4_SHARE_TOK = "share5", "ShareFive"
R4_SEEDS = (0, 1, 2)


def r4_section(m: Macros, src: Sources, gs: dict[str, RunV2 | None], out: dict) -> None:
    """R4: the RQ4 share models (AG) of the three products rescored on the GS common
    field-set sites (data/results/R4_common_sites, scripts/supplement/r4_common_sites.py), paired
    cluster bootstrap with the GS draws. Macros: OlmoEarth with 5 % of the training units
    (mean site AUROC of the three unit draws, per replicate) minus the AEF and the TESSERA
    base model (all units), and each draw. Guards: the R4 GS runs are the configured GS runs,
    its sites, cells and draw fingerprint are those of the GS field sets, its GS site AUROC
    and interval equal the GS files (1e-9), the AG base probabilities equal GS (max diff 0),
    its base-minus-base differences equal the PG pair deltas, the three-draw mean equals
    the mean of the draws, and excludes_zero agrees with the interval."""
    sec = src.section("r4")
    d = src.path_for("r4", sec) if sec is not None else None
    doc = s_ = None
    if d is not None:
        doc = load_json(d / "r4_result.json")
        s_ = rel_here(d / "r4_result.json")
        for p, path in req(doc, "gs_runs", src=s_).items():
            run = gs.get(p)
            if run is None or tail(path) != tail(run.root):
                raise ResultError(f"{s_}: GS run {p} is {path}, not the configured GS_{p}")
    m.group(
        "RQ4 share models on the common test sites (R4): field sets, site AUROC, paired with "
        "the base models (all units)",
        "rqFour",
        [s_] if s_ else [],
    )
    for w in WINS2:
        wk, wt = f"{w[0]}-{w[-1]}", window_tok(*w)
        blk = req(doc, "windows", wk, src=s_) if doc else None
        if blk:
            n_units, n_cells = out["main_n"]["field_sets"]
            if (int(blk["n_sites"]), int(blk["n_cells"])) != (int(n_units), int(n_cells)):
                raise ResultError(f"{s_}: {wk} sites or cells differ from the GS field sets")
            for p in MAIN3:
                res = gs[p].window("xgb", w)
                bs = req(res.set("field_sets"), "bootstrap", src=res.src)
                fp, nd = req(bs, "fingerprint", src=res.src), req(bs, "n_draws", src=res.src)
                if req(blk, "draws_fingerprint", src=s_) != fp or req(blk, "n_draws", src=s_) != nd:
                    raise ResultError(f"{s_}: {wk} draws differ from {res.src}")
                g = req(blk, "gs_main", p, src=s_)
                for a, b in zip((g["point"], *g["ci95"]), tf(res, "field_sets", "unit_mean"),
                                strict=True):  # fmt: skip
                    _close(a, b, f"{wk} GS {p} site AUROC", s_)
                if float(req(blk, "ag_base_vs_gs_mean_prob_maxabs", p, src=s_)) != 0.0:
                    raise ResultError(f"{s_}: {wk} AG base of {p} is not the GS model")
            for a, b in (("aef", "tessera"), ("aef", "olmo"), ("tessera", "olmo")):
                pg = out["pairs"][a, b, win_key(w), "field_sets"][0][0]
                mine = req(blk, "diffs", f"{b}:base - {a}:base", "delta", src=s_)
                _close(-float(mine), pg, f"{wk} {b} - {a} base delta (PG pair)", s_)
        for a, b in R4_CONTRASTS:
            diffs = req(blk, "diffs", src=s_) if blk else {}

            def diff(cfg: str, a=a, b=b, diffs=diffs, blk=blk) -> tuple[float, float, float] | None:
                if not blk:
                    return None
                x = req(diffs, f"{a}:{cfg} - {b}:base", src=s_)
                lo, hi = x["ci95"]
                if bool(x["excludes_zero"]) != (lo > 0 or hi < 0):
                    raise ResultError(f"{s_}: excludes_zero of {a}:{cfg} - {b}:base")
                return float(x["delta"]), float(lo), float(hi)

            tok = f"Common{PTOK[a]}{R4_SHARE_TOK}"
            mean = diff(f"{R4_SHARE}_meanauroc")
            draws = [diff(f"{R4_SHARE}_s{s}") for s in R4_SEEDS]
            if blk:
                sc = req(blk, "scores", a, src=s_)
                pts = [float(req(sc, f"{R4_SHARE}_s{s}", "point", src=s_)) for s in R4_SEEDS]
                mp = float(req(sc, f"{R4_SHARE}_meanauroc", "point", src=s_))
                _close(mp, sum(pts) / len(pts), f"{wk} {a} three-draw mean", s_, 1e-12)
                ms = req(sc, f"{R4_SHARE}_meanauroc", src=s_)
                if f"rqFour{tok}{wt}FieldSiteAurocMean" not in m.names:
                    ci = (mp, *map(float, ms["ci95"]))
                    m.add_ci(f"{tok}{wt}FieldSiteAurocMean", ci, f_auc)
            elif f"rqFour{tok}{wt}FieldSiteAurocMean" not in m.names:
                m.add_ci(f"{tok}{wt}FieldSiteAurocMean", None, f_auc)
            bt = f"Minus{PTOK[b]}Base"
            m.add_ci(f"{tok}{wt}FieldSiteAurocMean{bt}", mean, f_signed_auc)
            for s, v in zip(R4_SEEDS, draws, strict=True):
                m.add_ci(f"{tok}S{words(s)}{wt}FieldSiteAuroc{bt}", v, f_signed_auc)
            nx = None if not blk else sum(v[1] > 0 or v[2] < 0 for v in draws if v)
            m.val(f"{tok}{wt}FieldSiteAuroc{bt}NSeedsExclZero", nx, str)
            m.val(f"{tok}{wt}FieldSiteAuroc{bt}NSeeds", blk and len(draws), str)


# ============================================================================ pooled-year models (supplement)


POOLED_YEARS = (2019, 2020, 2021)
POOLED_SITES_JSON = "pooled_years_sites.json"
POOLED_OBS_JSON = "pooled_years_obs.json"
POOLED_FIGURE = "pooled_years_zoom.pdf"
POOLED_RHO_PAIR = "2021-2022"  # Sentinel-1B lost (December 2021)
POOLED_SIZES = (("1-4 px", "OneFour"), (">100", "OverHundred"))


def _pooled_figure(src: Sources, fig: dict, sites: dict, out: dict, figures: Path) -> None:
    """The supplement figure: one zoom window, the EOxCloudless 2021 mosaic, then per product
    the stacked 2019-2021 map and the pooled-year maps of 2019, 2020, 2021 (drawn with
    pooled_years_fig.plot). Guards: every map job is the GH model of its product and input
    (config, input, embedding, thresholds_from) with the threshold of pooled_years_sites.json;
    the stacked TESSERA and OlmoEarth maps are the configured paper map jobs."""
    s_ = src.src
    sites_p = src.path_for("pooled_sites", req(fig, "sites", src=s_), file=True)
    tiles = src.path_for("pooled_tiles", req(fig, "basemap_tiles", src=s_))
    name = req(fig, "window", src=s_)
    hits = [x for x in req(load_json(sites_p), "sites", src=T.rel(sites_p)) if x["name"] == name]
    if len(hits) != 1:
        raise ResultError(f"{T.rel(sites_p)}: {len(hits)} zoom windows named {name}")
    site = hits[0]
    jobs = req(src.cfg, "maps", "jobs", src=s_)
    maps_cfg = req(fig, "maps", src=s_)
    panels: dict[str, dict] = {}
    for p in MAIN3:
        spec = req(maps_cfg, p, src=s_)
        rec = sites["products"][p]
        stacked = src.path_for("pooled_map", req(spec, "stacked", src=s_), p, maps=True)
        if p in jobs and jobs[p] is not None and stacked.parent.name != Path(jobs[p]).name:
            raise ResultError(f"{s_}: stacked {PNAME[p]} map {stacked} is not the job {jobs[p]}")
        years = {
            y: src.path_for("pooled_map", f"{req(spec, 'years', src=s_)}/year_{y}", p, maps=True)
            for y in POOLED_YEARS
        }
        for key, d in (("stacked", stacked), *years.items()):
            man = load_json(d / "manifest.json")
            ms = T.rel(d / "manifest.json")
            if key == "stacked":
                want = ("2019-2021_xgb", "window_2019-2021", "2019-2021_xgb/window_2019-2021.json")
                t = rec["stacked"]["2019-2021"]["t_matched"]
            else:
                want = (
                    "2019-2021_pooled_xgb",
                    f"pooled_{key}",
                    f"2019-2021_pooled_xgb/pooled_{key}.json",
                )
                t = rec["years"][str(key)]["t_matched"]
            if (man.get("config_key"), man.get("input")) != want[:2]:
                raise ResultError(
                    f"{ms}: map of {man.get('config_key')} {man.get('input')}, not {want[:2]}"
                )
            if man.get("embedding", "aef") != p:
                raise ResultError(f"{ms}: {man.get('embedding', 'aef')} map, not {p}")
            if not str(req(man, "thresholds_from", src=ms)).endswith(f"GH_{p}/{want[2]}"):
                raise ResultError(
                    f"{ms}: thresholds from {man['thresholds_from']}, not GH_{p}/{want[2]}"
                )
            _close(float(req(man, "t_matched", src=ms)), t, f"{key} t_matched", ms)
            if not (d / f"prob_{site['tile']}.tif").is_file():
                raise ResultError(f"{ms}: no prob_{site['tile']}.tif")
        panels[p] = {"stacked": stacked, "years": years}
    import pooled_years_fig  # matplotlib only when the figure is drawn

    overlays = pooled_years_fig.load_overlays(tuple(site["bounds"]))
    figures.mkdir(parents=True, exist_ok=True)
    dest = figures / POOLED_FIGURE
    pooled_years_fig.plot(panels, site["bounds"], site["tile"], tiles, dest, overlays)
    srcs = [T.rel(sites_p), T.rel(tiles)]
    srcs += [T.rel(d) for v in panels.values() for d in (v["stacked"], *v["years"].values())]
    import compass_common as cc  # loaded by load_overlays

    srcs += [str(cc.GHANA_COCOA_GPKG), str(cc.COLDCI_FULL_GPKG), "scripts/pooled_years_fig.py"]
    out["figures"][f"{figures.name}/{POOLED_FIGURE}"] = (
        srcs,
        dest,
        hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


def pooled_years_section(m: Macros, src: Sources, out: dict, figures: Path) -> None:
    """Pooled-year models against the stacked model (supplement; check of 2026-12-09).
    Reads <root>/POOLED_years (sources key
    pooled_years.results): pooled_years_sites.json (scripts/supplement/pooled_years_sites.py) and
    pooled_years_obs.json (scripts/supplement/pooled_years_obs_flicker.py); draws the figure when
    pooled_years.figure is set. Macros (each product on its own held-out sites, GH models):
        \\rqPooled<P>FieldYear<YY><DetMa|FprMa>[Lo|Hi]  field-set detection rate and FPR of
            the pooled-year model applied to year YY (2019-2021) at that year's area-matched
            threshold (own target share), \\rqPooled<P>Year<YY>TMa the threshold,
            \\rqPooledFieldDetMa<Min|Max> over products and the three years (the stacked
            values are \\rqOp<P>FieldWinNineteenTwentyOneMa<Recall|Fpr>)
        \\rqPooled<P>Flip<Field|Coldci><Cocoa|NonCocoa>  share of sites whose call is not the
            same in 2019, 2020 and 2021, \\rqPooledFlipFieldNonCocoa<Min|Max> over products
        \\rqPooled<P>FlipSize<OneFour|OverHundred>  the same share for sites of 1-4 and more
            than 100 pixels (all held-out sets, both classes), \\rqPooledFlipSize<...><Min|Max>
            over products and the two classes (cocoa, non-cocoa)
        \\rqPooled<P>RhoSOneTwentyOneTwentyTwo  Spearman rho of |change of the site mean
            probability| against |change of the Sentinel-1 observation count| from 2021 to
            2022 (field-set sites and the COLD-CI sample of pooled_years_obs_counts.py)
    Guards: the GH folders are the configured heads, each GH result file has the SHA256 that
    pooled_years_sites.json recorded, one target share per product for every year and the
    stacked model, the stacked rates equal the O2 matched-area rates (GH draws), the field
    flip counts cover the field sites of the rates, and both JSONs read the same unit tables."""
    sec = src.section("pooled_years")
    d = src.path_for("pooled_years", req(sec, "results", src=src.src)) if sec else None
    sites = obs = None
    srcs: list[str] = []
    if d is not None:
        sp, op = d / POOLED_SITES_JSON, d / POOLED_OBS_JSON
        sites, obs = load_json(sp), load_json(op)
        ss, os_ = T.rel(sp), T.rel(op)
        srcs = [ss, os_]
        heads = req(src.cfg, "heads", src=src.src)
        for p in MAIN3:
            gh = req(sites, "gh_results", p, src=ss)
            if heads.get(p) is None or tail(gh) != tail(src.root / heads[p]):
                raise ResultError(f"{ss}: GH folder of {p} is {gh}, not the configured heads")
            rec = req(sites, "products", p, src=ss)
            blocks = [*(req(rec, "years", str(y), src=ss) for y in POOLED_YEARS)]
            blocks.append(req(rec, "stacked", "2019-2021", src=ss))
            for b in blocks:
                f = Path(req(b, "result_json", src=ss))
                if (
                    not f.is_file()
                    or hashlib.sha256(f.read_bytes()).hexdigest() != b["result_json_sha256"]
                ):
                    raise ResultError(f"{ss}: {f} changed since the pooled-year outputs were made")
            if len({round(float(b["target_share"]), 12) for b in blocks}) != 1:
                raise ResultError(
                    f"{ss}: {p} target shares differ between years and the stacked model"
                )
            o2 = out.get("o2", {}).get("rows", {})
            for metric, key in (("recall", "det"), ("fpr", "fpr")):
                v = o2.get((p, "2019-2021", "field_sets", "matched_area", metric))
                if v is not None:
                    _close(blocks[-1][key], v[0], f"{p} stacked field {metric} (O2)", ss, 1e-9)
            fl = req(rec, "flip_2019_2021", "field", src=ss)
            for b in blocks:  # the three years and the stacked model: the same field sites
                if (fl["cocoa"]["n"], fl["non_cocoa"]["n"]) != (b["n_cocoa"], b["n_non_cocoa"]):
                    raise ResultError(f"{ss}: {p} field flip sites differ from the rate sites")
            req(obs, "products", p, "pairs", POOLED_RHO_PAIR, "rho_absdprob_absds1", src=os_)
        both = set(req(sites, "inputs", src=ss)) & set(req(obs, "inputs", src=os_))
        if not any(k.endswith(".parquet") for k in both):
            raise ResultError(f"{os_}: reads none of the unit tables of {ss}")
        for k in both:
            if sites["inputs"][k] != obs["inputs"][k]:
                raise ResultError(f"{os_}: {k} differs from the file {ss} read")
    m.group(
        "Pooled-year models (supplement): field-set rates per year, call changes 2019-2021, "
        "Sentinel-1 loss 2021-2022 (own held-out sites, GH models)",
        "rqPooled",
        srcs,
    )
    out["pooled"] = pooled = {}
    dets, flips_nc, sizes = [], [], {t: [] for _, t in POOLED_SIZES}
    for p in MAIN3:
        pt = PTOK[p]
        rec = sites["products"][p] if sites else None
        for y in POOLED_YEARS:
            b = rec["years"][str(y)] if rec else None
            yt = f"Year{T.year_tok(y)}"
            for key, mt in (("det", "DetMa"), ("fpr", "FprMa")):
                v = b and (float(b[key]), *map(float, b[f"{key}_ci95"]))
                m.add_ci(f"{pt}Field{yt}{mt}", v, f_pct_tex)
                pooled[p, y, key] = v
            m.val(f"{pt}{yt}TMa", b and float(b["t_matched"]), f_thr)
            if b:
                dets.append(float(b["det"]))
        st = rec["stacked"]["2019-2021"] if rec else None
        for key in ("det", "fpr"):
            pooled[p, "stacked", key] = st and (float(st[key]), *map(float, st[f"{key}_ci95"]))
        pooled[p, "n"] = st and (st["n_cocoa"], st["n_non_cocoa"])
        for set_key, stt in (("field", "Field"), ("COLD-CI", "Coldci")):
            for cls, ct in (("cocoa", "Cocoa"), ("non_cocoa", "NonCocoa")):
                v = rec and float(rec["flip_2019_2021"][set_key][cls]["share"])
                m.val(f"{pt}Flip{stt}{ct}", v, f_pct_tex)
                pooled[p, "flip", set_key, cls] = v
        if rec:
            flips_nc.append(pooled[p, "flip", "field", "non_cocoa"])
        for b_key, bt in POOLED_SIZES:
            blk = rec and rec["flip_2019_2021_by_size"][b_key]
            m.val(f"{pt}FlipSize{bt}", blk and float(blk["all"]["share"]), f_pct_tex)
            if blk:
                sizes[bt] += [float(blk[c]["share"]) for c in ("cocoa", "non_cocoa")]
        rho = obs and float(obs["products"][p]["pairs"][POOLED_RHO_PAIR]["rho_absdprob_absds1"])
        m.val(f"{pt}RhoSOneTwentyOneTwentyTwo", rho, lambda x: _nozero(f"{x:.2f}", "0.00"))
    for name, vals in (
        ("FieldDetMa", dets),
        ("FlipFieldNonCocoa", flips_nc),
        *((f"FlipSize{bt}", sizes[bt]) for _, bt in POOLED_SIZES),
    ):
        m.val(f"{name}Min", min(vals) if vals else None, f_pct_tex)
        m.val(f"{name}Max", max(vals) if vals else None, f_pct_tex)
    fig = sec and sec.get("figure")
    if fig and sites:
        _pooled_figure(src, fig, sites, out, figures)


def pooled_years_table(out: dict, header: str) -> str:
    pooled = out.get("pooled", {})

    def rate(p: str, key: str, col: Any) -> str:
        v = pooled.get((p, col, key))
        return "n/a" if v is None else stack(f_pct(v[0]), f"[{f_pct(v[1])}, {f_pct(v[2])}]")

    def flip(p: str, cls: str) -> str:
        v = pooled.get((p, "flip", "field", cls))
        return "n/a" if v is None else f_pct(v)

    cols = ["stacked", *POOLED_YEARS]
    sub = ["Stacked", *map(str, POOLED_YEARS)]
    counts = "; ".join(
        f"{PNAME[p]} {f_int(n[0])} cocoa and {f_int(n[1])} non-cocoa sites"
        for p in MAIN3
        if (n := pooled.get((p, "n")))
    )
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Stacked model and pooled-year model on the field sets, in \% [95\% "
        r"interval]. Stacked: XGBoost on the 2019, 2020 and 2021 embeddings concatenated (the "
        r"base model). 2019, 2020, 2021: the pooled-year model (XGBoost trained on the three "
        r"years' embeddings as separate samples) applied to the embedding of one year. Each "
        r"product is scored on its own held-out test sites ("
        + (counts or "n/a")
        + r"). Each model and year has its own area-matched threshold, set so that its map "
        r"labels the product's own target share of the study-area sample as cocoa; intervals "
        r"from the cluster bootstrap over the held-out blocks. Class changed: share of the "
        r"field-set test sites that the pooled-year model does not classify the same way in all "
        r"three years 2019, 2020 and 2021.}",
        r"\label{tab:v2-pooled-years}",
        FIT_OPEN,
        r"\begin{tabular}{@{}l" + "r" * (2 * len(cols) + 2) + r"@{}}",
        r"\toprule",
        r" & \multicolumn{"
        + str(len(cols))
        + r"}{c}{Detection rate} & \multicolumn{"
        + str(len(cols))
        + r"}{c}{False-positive rate} & \multicolumn{2}{c}{Class changed} \\",
        rf"\cmidrule(lr){{2-{1 + len(cols)}}}\cmidrule(lr){{{2 + len(cols)}-{1 + 2 * len(cols)}}}"
        rf"\cmidrule(lr){{{2 + 2 * len(cols)}-{3 + 2 * len(cols)}}}",
        "Product & " + " & ".join(sub + sub) + r" & Cocoa & Non-cocoa \\",
        r"\midrule",
    ]
    for p in MAIN3:
        cells = [PNAME[p]]
        cells += [rate(p, "det", c) for c in cols] + [rate(p, "fpr", c) for c in cols]
        cells += [flip(p, "cocoa"), flip(p, "non_cocoa")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}%", FIT_CLOSE, r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- AEF-only analyses


AEF_ONLY_RE = re.compile(r"^(rq(?:One|Two|Three|Four))")


def aef_only_section(m: Macros, src: Sources, gh: dict, out: dict | None = None) -> None:
    """E4, T3, E2, Kalischek band/share, trajectory (RQ2) and X5 (RQ3) exist for AEF only:
    built with the rq1_paper_tables functions on the AEF GH run and renamed rq<N>AefOnly....
    The E4 pixels and sites dropped where the Kalischek map has no value go to
    out["sampling"]["kal_nodata"] (sampling details table)."""
    sec = src.section("aef_only")
    ghr = gh.get("aef")
    if ghr is None:
        raise ResultError("the AEF-only analyses need the AEF GH run")
    gh_run = norm_run(ghr.get("run"))
    d = T.Design(
        train=TRAIN,
        forward=[list(w) for w in WINDOWS[1:]],
        ceiling=LAST,
        heads=list(HEADS3),
        years=list(ghr.get("cached_years")),
    )

    def need(kind: str, fname: str) -> tuple[Path, dict, str]:
        p = src.path_for(kind, req(sec, kind, src=src.src))
        f = p / fname
        return p, load_json(f), T.rel(f)

    def check_run(doc: dict, s_: str, *keys: str) -> None:
        r = req(doc, *keys, src=s_)
        if norm_run(r) != gh_run:
            raise ResultError(f"{s_}: run {r} is not the AEF GH run {ghr.get('run')}")

    builders: list[tuple[str, list[str], Callable[[T.Macros], Any]]] = []
    kb, kmeta, ks = need("kband", "meta.json")
    check_run(kmeta, ks, "run")
    if kmeta.get("drop_classes") != src.drop:
        raise ResultError(f"{ks}: drop_classes {kmeta.get('drop_classes')} != {src.drop}")
    builders.append(
        (
            "Kalischek band and share check",
            [str(kb)],
            lambda mm: T.kalischek_macros(mm, kb, band_dir=kb),
        )
    )
    yb, ydoc, ys = need("yft", "trajectory_tables.json")
    t_ref = ghr.window("xgb", TRAIN).threshold("own_t_star")
    if abs(req(ydoc, "meta", "window_t_star", src=ys) - t_ref) > 1e-12:
        raise ResultError(f"{ys}: window t* is not that of the AEF GH run")
    builders.append(
        (
            "Young-farm trajectory",
            [ys],
            lambda mm: T.trajectory_macros(mm, yb / "trajectory_tables.json"),
        )
    )
    eb, edoc, es = need("e4", "e4_result.json")
    if out is not None:
        out["e4_doc"] = (edoc, es)  # for the figure kalischek_diff
    if (edoc.get("class_drop") or {}).get("classes") != src.drop:
        raise ResultError(f"{es}: class_drop is not {src.drop}")
    if edoc.get("holdout_cells_hash") != ghr.holdout:
        raise ResultError(f"{es}: held-out cells differ from the AEF GH run")
    builders.append(
        (
            "E4 Kalischek map on the held-out units",
            [es],
            lambda mm: T.e4_macros(mm, eb / "e4_result.json", TRAIN_YEARS),
        )
    )
    if out is not None:
        out.setdefault("sampling", {})["kal_nodata"] = {
            s: (
                req(edoc, "sets", s, "matched_units", "n_pixels_nodata", src=es),
                req(edoc, "sets", s, "matched_units", "n_units_dropped", src=es),
            )
            for s in ("field_sets", "coldci")
        }
    _, tdoc, ts = need("t3", "t3_result.json")
    if (tdoc.get("class_drop") or {}).get("classes") != src.drop:
        raise ResultError(f"{ts}: class_drop is not {src.drop}")
    if tail(req(tdoc, "data_paths", "b1_results", src=ts), 1) != tail(ghr.root, 1):
        raise ResultError(f"{ts}: results are not GH_aef")

    def t3(mm: T.Macros) -> None:
        T.t3_check_before(tdoc, ts, ghr, d)
        T.young_farm_macros(mm, tdoc, ts, ghr, d)

    builders.append(("T3 young-farm flag", [ts], t3))
    _, e2doc, e2s = need("e2", "e2_result.json")
    check_run(e2doc, e2s, "run")
    if e2doc.get("drop_classes") != src.drop:
        raise ResultError(f"{e2s}: drop_classes is not {src.drop}")
    builders.append(
        (
            "E2/E3 shade strata",
            [e2s],
            lambda mm: T.rq2_shade_macros(mm, e2doc, e2s, list(req(e2doc, "heads", src=e2s))),
        )
    )
    _, xdoc, xs = need("x5", "x5_result.json")
    check_run(xdoc, xs, "run")
    if xdoc.get("drop_classes") != src.drop:
        raise ResultError(f"{xs}: drop_classes is not {src.drop}")
    builders.append(
        (
            "X5 distance to the nearest training label",
            [xs],
            lambda mm: T.rq3_distance_macros(mm, xdoc, xs),
        )
    )

    for title, srcs, build in builders:
        tmp = T.Macros()
        tmp.group(title)
        build(tmp)
        for comment, items in tmp.groups:
            if not items:
                continue
            m.group(f"AEF only: {comment}", prefix="", srcs=srcs)
            for name, value in items:
                new = AEF_ONLY_RE.sub(r"\1AefOnly", name)
                if new == name:
                    raise ResultError(f"unexpected macro name {name} from {title}")
                m.add_full(new, value.replace(T.PENDING, NA))


UTM_BOUNDARIES = (-6.0, 0.0)  # UTM zone 29/30 and 30/31 boundaries (degrees longitude)
UTM_STRIP_HALF = 0.5  # degrees: no strip width is stated for the AEF mosaic (assumption)


def utm_strip_section(m: Macros, src: Sources, gs: dict[str, RunV2 | None], out: dict) -> None:
    """Common test sites (GS field sets and COLD-CI set) within UTM_STRIP_HALF degrees of a
    UTM zone boundary (-6 or 0 degrees), where the AEF mosaic averages the files of two zones.
    The paper states no width of that overlap, so the strip is an assumption (half-width
    macro \\rqSetupUtmStripHalfWidth). Site coordinates from the X5 site table (AEF GH units,
    lon/lat per unit); every common site must be in it. Macros
    \\rqSetupUtmStrip<Set><NSites|NTotal|Share>."""
    import pandas as pd

    x5 = src.path_for("x5", req(src.section("aef_only"), "x5", src=src.src))
    run = gs.get("aef")
    if run is None:
        raise ResultError("the UTM strip count needs the AEF GS run")
    tab = run.root / f"units_2019-2021_xgb_window_{TRAIN[0]}-{TRAIN[-1]}.parquet"
    xs_ = T.rel(x5 / "units.parquet")
    xy = pd.read_parquet(x5 / "units.parquet", columns=["unit_id", "component", "lon", "lat"])
    if xy.duplicated(["component", "unit_id"]).any():
        raise ResultError(f"{xs_}: duplicate (component, unit_id)")
    u = pd.read_parquet(tab, columns=["component", "unit_id"])
    m.group(
        f"Set-up: common test sites within {UTM_STRIP_HALF} degrees of a UTM zone boundary "
        "(-6, 0 degrees; strip width assumed, not stated for the AEF mosaic)",
        "rqSetup",
        [xs_, T.rel(tab)],
    )
    m.add("UtmStripHalfWidth", f"{UTM_STRIP_HALF:g}")
    n_in: dict[str, int] = {}
    for s, st in SETS:
        res = run.window("xgb", TRAIN)
        keys = list(req(res.set(s), "components", src=res.src))
        us = u[u["component"].isin(keys)].merge(xy, on=["component", "unit_id"], how="left")
        if us["lon"].isna().any():
            raise ResultError(f"{xs_}: {int(us['lon'].isna().sum())} common {s} sites missing")
        if len(us) != out["main_n"][s][0]:
            raise ResultError(f"{T.rel(tab)}: {s} has {len(us)} sites, GS says {out['main_n'][s]}")
        dist = pd.concat([(us["lon"] - b).abs() for b in UTM_BOUNDARIES], axis=1).min(axis=1)
        n = int((dist <= UTM_STRIP_HALF).sum())
        m.add(f"UtmStrip{st}NSites", f_int(n))
        m.add(f"UtmStrip{st}NTotal", f_int(len(us)))
        m.add(f"UtmStrip{st}Share", f_pct_tex(n / len(us)))
        n_in[s] = n
    utm_strip_check_macros(m, src, gs, n_in, x5 / "units.parquet")


UTM_CHECK_WINDOWS = ((2019, 2021), (2023, 2025))
UTM_CHECK_OTHERS = (("tessera", "Tess"), ("olmo", "Olmo"))


def utm_strip_check_macros(
    m: Macros, src: Sources, gs: dict[str, RunV2 | None], n_in: dict[str, int], x5: Path
) -> None:
    """Site AUROC inside vs outside the UTM strip (scripts/supplement/utm_strip_check.py,
    utm_strip_check.json, sources key utm_strip_check relative to root; absent = no macros).
    COLD-CI set, per window: paired AEF minus TESSERA / OlmoEarth, inside minus outside.
    olmo64 is not part of the check (only the three products of the comparison).
    Guards: same strip constants, config, GS dirs and X5 file (sha256) as this generator; per
    set and window the draws fingerprint and every product's full-set site AUROC equal the GS
    run JSON (so a rerun of a GS run makes the JSON stale loudly); inside counts equal the
    UtmStrip counts. The Limitations sentences hold: the COLD-CI sites inside the strip all lie
    nearest -6 and sites outside lie on both sides of it; the field-set sites inside all lie
    nearest 0 and are all cocoa (so no AUROC); no inside-minus-outside interval lies wholly
    below zero; in 2019-2021 both lower bounds are above -0.01 and the OlmoEarth one is the lower
    (the text no longer names it; kept as a sanity check); in 2023-2025 both intervals lie above zero. Macros \\rqSetupUtmStripColdciAefMinus<Tess|Olmo>InMinusOut<Win>[Lo|Hi],
    \\rqSetupUtmStripFieldInsideNCells."""
    rel_path = src.cfg.get("utm_strip_check")
    if not rel_path:
        return
    path = src.path_for("utm_strip_check", rel_path, file=True)
    doc = load_json(path)
    s_ = T.rel(path)
    if req(doc, "strip_half_width_deg", src=s_) != UTM_STRIP_HALF:
        raise ResultError(f"{s_}: strip half-width differs from UTM_STRIP_HALF")
    if tuple(req(doc, "boundaries_lon", src=s_)) != UTM_BOUNDARIES:
        raise ResultError(f"{s_}: boundaries differ from UTM_BOUNDARIES")
    if req(doc, "config", src=s_) != f"{TRAIN[0]}-{TRAIN[1]}_xgb":
        raise ResultError(f"{s_}: config {doc['config']} is not the XGBoost of {TRAIN}")
    prods = [p for p in gs if p != "olmo64"]
    for p in prods:
        run = gs[p]
        if run is None or Path(req(doc, "sources", p, src=s_)).resolve() != run.root.resolve():
            raise ResultError(f"{s_}: source of {p} is not the GS run of this generator")
    if req(doc, "x5_sha256", src=s_) != hashlib.sha256(x5.read_bytes()).hexdigest():
        raise ResultError(f"{s_}: X5 site table changed since the check was run")
    res = req(doc, "results", src=s_)
    m.group(
        f"Set-up: site AUROC inside vs outside the {UTM_STRIP_HALF} degree UTM strip, "
        "COLD-CI set, AEF minus the other products (utm_strip_check.json)",
        "rqSetup",
        [s_],
    )
    b_w, b_e = (f"{b:g}" for b in UTM_BOUNDARIES)
    field_cells = set()
    for a, b in UTM_CHECK_WINDOWS:
        wk = f"{a}-{b}"
        for s, _ in SETS:
            blk = req(res, wk, s, src=s_)
            for p in prods:
                rj = gs[p].window("xgb", [a, b])
                if req(blk, "draws_fingerprint", src=s_) != req(
                    rj.set(s), "bootstrap", "fingerprint", src=rj.src
                ):
                    raise ResultError(f"{s_}: {wk} {s} draws differ from {rj.src}")
                ref = req(rj.set(s), "threshold_free", "unit_mean", "point", "auroc", src=rj.src)
                if abs(req(blk, "full_set_site_auroc", p, src=s_) - ref) > 1e-9:
                    raise ResultError(f"{s_}: {wk} {s} {p} site AUROC differs from {rj.src}")
            ins = req(blk, "inside", src=s_)
            if req(ins, "n_sites", src=s_) != n_in[s]:
                raise ResultError(f"{s_}: {wk} {s} inside count differs from the UtmStrip count")
        cold, fld = req(res, wk, "coldci", src=s_), req(res, wk, "field_sets", src=s_)
        if req(cold, "inside", "n_sites_by_nearest_boundary", b_w, src=s_) != n_in["coldci"]:
            raise ResultError(f"{s_}: {wk} not all COLD-CI strip sites lie near {b_w}")
        if min(req(cold, "outside_n_west_east_of_inside", src=s_)) <= 0:
            raise ResultError(f"{s_}: {wk} COLD-CI sites outside the strip not on both sides")
        if req(fld, "inside", "n_sites_by_nearest_boundary", b_e, src=s_) != n_in["field_sets"]:
            raise ResultError(f"{s_}: {wk} not all field-set strip sites lie near {b_e}")
        if req(fld, "inside", "n_background", src=s_) != 0:
            raise ResultError(f"{s_}: {wk} field-set sites inside the strip are not all cocoa")
        field_cells.add(req(fld, "inside", "n_cells", src=s_))
        for q, qt in UTM_CHECK_OTHERS:
            d = req(cold, f"aef_minus_{q}_inside_minus_outside", src=s_)
            pt, (lo, hi) = float(d["point"]), (float(d["ci95"][0]), float(d["ci95"][1]))
            if hi < 0:
                raise ResultError(f"{s_}: {wk} AEF minus {q} lower inside the strip")
            if (a, b) == (2019, 2021) and lo <= -0.01:
                raise ResultError(f"{s_}: {wk} AEF minus {q} lower bound below -0.01")
            if (a, b) == (2023, 2025) and lo <= 0:
                raise ResultError(f"{s_}: {wk} AEF minus {q} interval inside-outside includes 0")
            m.add_ci(
                f"UtmStripColdciAefMinus{qt}InMinusOut{T.window_tok(a, b)}",
                (pt, lo, hi),
                f_signed_auc,
            )
    los = {
        q: float(
            req(res, "2019-2021", "coldci", f"aef_minus_{q}_inside_minus_outside", src=s_)["ci95"][
                0
            ]
        )
        for q, _ in UTM_CHECK_OTHERS
    }
    if los["olmo"] > los["tessera"]:
        raise ResultError(f"{s_}: 2019-2021 OlmoEarth lower bound is not the lowest")
    if len(field_cells) != 1:
        raise ResultError(f"{s_}: field-set strip cells differ between windows {field_cells}")
    m.add("UtmStripFieldInsideNCells", f_int(field_cells.pop()))


def aef_halfpixel_section(m: Macros, src: Sources) -> None:
    """AEF half-pixel georeferencing (decision R5, reopened 2026-11-25): the AEF base model
    (G run, XGBoost 2019-2021, not refitted) scored on the field-set test pixels read at the
    declared and at the corrected positions, paired on the same draws
    (data/results/R5_aef_halfpixel/paired.json in the compass repo; sources key aef_halfpixel;
    absent = no macros). Guards: the draws of both runs are the paper's (fingerprints equal),
    and |delta| < 0.001 site AUROC in both windows (the text says "less than 0.001").
    Macros \\rqSetupAefHalfPixelSiteField<Win>[Lo|Hi] (corrected minus declared)."""
    rel_path = src.cfg.get("aef_halfpixel")
    if not rel_path:
        return
    path = src.path_for("aef_halfpixel", rel_path, file=True)
    doc = load_json(path)
    s_ = T.rel(path)
    m.group(
        "Set-up: AEF half-pixel georeferencing, corrected minus declared positions, field sets "
        "(R5 paired.json)",
        "rqSetup",
        [s_],
    )
    bound = 0.0
    fpr_by_window: list[tuple[int, int, dict]] = []
    for a, b in ((2019, 2021), (2023, 2025)):
        blk = req(doc, f"window_{a}-{b}", "field_sets", src=s_)
        if req(blk, "fingerprint_before_run", src=s_) != req(blk, "fingerprint_after_run", src=s_):
            raise ResultError(f"{s_}: {a}-{b} draws differ between the two runs")
        d = req(blk, "site_auroc_after_minus_before", src=s_)
        pt, (lo, hi) = float(d["delta"]), (float(d["pct95"][0]), float(d["pct95"][1]))
        if abs(pt) >= 1e-3:
            raise ResultError(f"{s_}: {a}-{b} half-pixel effect {pt:+.4f} not below 0.001")
        m.add_ci(f"AefHalfPixelSiteField{T.window_tok(a, b)}", (pt, lo, hi), f_signed_auc)
        bound = max(bound, abs(lo), abs(hi))
        if len(set(req(blk, "threshold_matched_area", src=s_))) != 1:
            raise ResultError(f"{s_}: {a}-{b} the two runs use different matched-area thresholds")
        fpr_by_window.append((a, b, req(blk, "rates_matched_area", "fpr", src=s_)))
    # the text: "paired 95% intervals within +-<bound>" (bound rounded up to 0.001)
    m.add("AefHalfPixelCiBound", f"{math.ceil(bound * 1000) / 1000:.3f}")
    # field-set site FPR at the area-matched threshold (same threshold in both runs, as in the
    # file), corrected minus declared positions, percentage points with one decimal
    for a, b, f in fpr_by_window:
        wt = T.window_tok(a, b)
        dlt, (dlo, dhi) = float(f["delta"]), (float(x) for x in f["delta_ci95"])
        _close(dlt, float(f["after"]) - float(f["before"]), f"{a}-{b} FPR delta", s_)
        m.add_ci(f"AefHalfPixelFprField{wt}", (dlt, dlo, dhi), T.f_signed_pp1)
        m.val(f"AefHalfPixelFprFieldBefore{wt}", float(f["before"]), f_pct1_tex)
        m.val(f"AefHalfPixelFprFieldAfter{wt}", float(f["after"]), f_pct1_tex)


OUTSIDE_SOURCES = (("forest", "Forest", "ForTy forest"), ("worldcover", "Wc", "WorldCover"))


def outside_tiles_section(m: Macros, src: Sources, out: dict) -> None:
    """R14: training rows of the ForTy forest and WorldCover sources in the GH base runs whose
    2 km square is centred outside the 44 AEF tiles (scripts/supplement/sampling_outside_tiles.py,
    outside_tiles.json, sources key outside_tiles; absent = no macros, table says not
    recorded). Guards: AEF below 1% (squares straddling a tile edge only), and the TESSERA and
    OlmoEarth shares within the range the Methods sentence prints (Min/Max macros).
    Macros \\rqSetupOutside<Forest|Wc><Aef|Tess|Olmo>Share, \\rqSetupOutsideTessOlmoShare<Min|Max>;
    out["sampling"]["outside_tiles"] for the sampling-details table."""
    rel_path = src.cfg.get("outside_tiles")
    if not rel_path:
        return
    path = src.path_for("outside_tiles", rel_path, file=True)
    doc = load_json(path)
    s_ = T.rel(path)
    prods = req(doc, "products", src=s_)
    m.group(
        "Set-up: ForTy forest and WorldCover training rows outside the AEF tiles (R14)",
        "rqSetup",
        [s_],
    )
    shares: dict[tuple[str, str], float] = {}
    for p in MAIN3:
        for key, tok, _ in OUTSIDE_SOURCES:
            blk = req(prods, p, key, src=s_)
            sh = float(req(blk, "share_rows_outside", src=s_))
            if abs(sh - req(blk, "rows_outside", src=s_) / req(blk, "rows", src=s_)) > 1e-12:
                raise ResultError(f"{s_}: {p} {key} share does not match its counts")
            shares[p, key] = sh
            m.add(f"Outside{tok}{PTOK[p]}Share", f_pct1_tex(sh))
    if max(shares["aef", k] for k, _, _ in OUTSIDE_SOURCES) >= 0.01:
        raise ResultError(f"{s_}: AEF rows outside its own tiles at 1% or more")
    other = [shares[p, k] for p in ("tessera", "olmo") for k, _, _ in OUTSIDE_SOURCES]
    m.add("OutsideTessOlmoShareMin", f_pct1_tex(min(other)))
    m.add("OutsideTessOlmoShareMax", f_pct1_tex(max(other)))
    cells = "; ".join(
        f"{PNAME[p]} "
        + ", ".join(f"{lab} {100 * shares[p, k]:.1f}\\%" for k, _, lab in OUTSIDE_SOURCES)
        for p in MAIN3
    )
    out.setdefault("sampling", {})["outside_tiles"] = (
        f"Training pixels in squares centred outside the AEF tiles: {cells} (for AEF only squares "
        "that straddle a tile edge, with their pixels inside the tile)"
    )


def tessera_share_section(m: Macros, src: Sources) -> None:
    """R15: effect of setting the shared target share on TESSERA's valid sample pixels, shown
    with the AEF and OlmoEarth base models (scripts/supplement/tessera_share_effect.py,
    tessera_share_effect.json, sources key tessera_share; absent = no macros). Guards: the
    target share is the paper's; in every model and window the pixels without a TESSERA
    embedding are mapped more often than those with one, and the subset threshold maps more of
    the full sample (the Methods sentence says so). Macros (over AEF and OlmoEarth)
    \\rqSetupTessShareMissingMapped<Win><Min|Max>, \\rqSetupTessShareValidMapped<Win><Min|Max>,
    \\rqSetupTessShareExtraPp<Win><Min|Max> (percentage points of the full sample)."""
    rel_path = src.cfg.get("tessera_share")
    if not rel_path:
        return
    path = src.path_for("tessera_share", rel_path, file=True)
    doc = load_json(path)
    s_ = T.rel(path)
    if abs(float(req(doc, "target_share", src=s_)) - src.ref_share) > 1e-9:
        raise ResultError(f"{s_}: target share {doc['target_share']} is not {src.ref_share}")
    prods = req(doc, "products", src=s_)
    m.group(
        "Set-up: shared target share set on TESSERA's valid sample pixels, effect on the AEF "
        "and OlmoEarth base models (R15)",
        "rqSetup",
        [s_],
    )
    dts: list[float] = []
    for a, b in ((2019, 2021), (2023, 2025)):
        miss, val, extra = [], [], []
        for p in ("aef", "olmo"):
            blk = req(prods, p, f"window_{a}-{b}", src=s_)
            mi = float(req(blk, "share_tessera_missing_at_threshold_full", src=s_))
            va = float(req(blk, "share_tessera_valid_at_threshold_full", src=s_))
            ex = float(req(blk, "share_change_full_sample", src=s_))
            if not (mi > va and ex > 0):
                raise ResultError(f"{s_}: {p} {a}-{b} does not show the stated direction")
            dt = float(req(blk, "threshold_change_valid_minus_full", src=s_))
            if not -0.04 - 1e-9 <= dt <= -0.01 + 1e-9:  # text: "0.01 to 0.04 lower"
                raise ResultError(f"{s_}: {p} {a}-{b} threshold change {dt} outside -0.04..-0.01")
            miss.append(mi)
            val.append(va)
            extra.append(ex)
        wt = T.window_tok(a, b)
        m.add(f"TessShareMissingMapped{wt}Min", f_pct_tex(min(miss)))
        m.add(f"TessShareMissingMapped{wt}Max", f_pct_tex(max(miss)))
        m.add(f"TessShareValidMapped{wt}Min", f_pct_tex(min(val)))
        m.add(f"TessShareValidMapped{wt}Max", f_pct_tex(max(val)))
        lo_, hi_ = f_pct_tex(min(val)), f_pct_tex(max(val))
        m.add(f"TessShareValidMapped{wt}", lo_ if lo_ == hi_ else f"{lo_[:-2]}--{hi_}")
        dts.extend(
            float(req(prods, q, f"window_{a}-{b}", "threshold_change_valid_minus_full", src=s_))
            for q in ("aef", "olmo")
        )
        m.add(f"TessShareExtraPp{wt}Min", f"{100 * min(extra):.1f}")
        m.add(f"TessShareExtraPp{wt}Max", f"{100 * max(extra):.1f}")
    if dts and (round(min(dts), 2) != -0.04 or round(max(dts), 2) != -0.01):
        raise ResultError(f"{s_}: threshold changes {dts} no longer span the stated 0.01 to 0.04")


def e4_class_delta_macros(m: Macros, src: Sources) -> None:
    """E4 paired per-class differences on the Ghana set, AEF minus the Kalischek map, share
    of the surveyed non-cocoa sites of each class called cocoa (comparisons.<key>.by_set.ghana
    .per_class, the set's primary level). Macros
    \\rqTwoAefOnlyKalDeltaCom<Class>Ghana[<Win>]<Ma|Ts>[Lo|Hi] (no window token for 2019-2021,
    as the rqTwoAefOnlyKalDeltaCom<Set> macros). Guard: each delta equals AEF minus Kalischek
    of the headline per-class rates (1e-9)."""
    d = src.path_for("e4", req(src.section("aef_only"), "e4", src=src.src))
    doc, s_ = load_json(d / "e4_result.json"), T.rel(d / "e4_result.json")
    head = req(doc, "sets", "ghana", "headline", src=s_)
    m.group(
        "AEF only: E4 paired per-class differences, AEF minus Kalischek, Ghana set (share of "
        "the surveyed non-cocoa sites called cocoa)",
        prefix="rqTwoAefOnlyKal",
        srcs=[s_],
    )
    for key, c in req(doc, "comparisons", src=s_).items():
        mm = re.fullmatch(r"w(\d{4})-(\d{4})_(matched|tstar)_vs_kal_(matched|065)", key)
        if not mm:
            raise ResultError(f"{s_}: unexpected comparison {key!r}")
        a, b = int(mm.group(1)), int(mm.group(2))
        ct = "" if [a, b] == TRAIN else window_tok(a, b)
        ct += "Ma" if mm.group(3) == "matched" else "Ts"
        ours_op = "matched_area" if mm.group(3) == "matched" else "own_t_star"
        kal_op = "matched_area" if mm.group(4) == "matched" else "kalischek_065"
        g = req(c, "by_set", "ghana", src=s_)
        if g.get("same_composition") is not True:
            raise ResultError(f"{s_}: {key} Ghana units differ between AEF and Kalischek")
        o = req(head, f"ours_{a}-{b}", ours_op, "per_class_called_cocoa", src=s_)
        k = req(head, "kalischek", kal_op, "per_class_called_cocoa", src=s_)
        for cls in RQ3_CLASSES:
            v = _pc_req(req(g, "per_class", cls, src=s_), s_, f"{key} {cls}")
            _close(v[0], o[cls]["point"] - k[cls]["point"], f"{key} {cls} delta", s_)
            m.add_ci(f"DeltaCom{T.class_tok(cls)}Ghana{ct}", v, f_signed_pp)
            # one-decimal twin, as the OlmoEarth and TESSERA per-class deltas (Table
            # tab:app-kalischek-classes prints all of them with one decimal)
            m.add_ci(f"DeltaCom{T.class_tok(cls)}Ghana{ct}OneDec", v, f_signed_pp1)


# ------------------------------------------------- Kalischek comparison tables (Appendix B)

# rows of Tables tab:app-kalischek and tab:app-kalischek-classes: (block title, product token,
# operating point); the AEF model is compared at its own target share only (E4), the released
# OlmoEarth and TESSERA maps also at the cocoa area of the Kalischek map at 0.65 (E4m)
KAL_TABLE_BLOCKS = (
    ("AEF model, own target share", "aef", "Own"),
    ("OlmoEarth map, own target share", "Olmo", "Own"),
    ("OlmoEarth map, area of Kalischek {thr}", "Olmo", "KalSixtyFive"),
    ("TESSERA map, own target share", "Tess", "Own"),
    ("TESSERA map, area of Kalischek {thr}", "Tess", "KalSixtyFive"),
)
KAL_TABLE_WINS = (
    ("2019--2021", "WinNineteenTwentyOne"),
    ("2023--2025", "WinTwentyThreeTwentyFive"),
)


def _kal_names(p: str, op: str, wt: str) -> dict[str, Any]:
    """Macro names of one table row (product p, operating point op, window token wt)."""
    w2 = "" if wt == KAL_TABLE_WINS[0][1] else wt  # 2019-2021 carries no token in some names
    if p == "aef":
        a = "rqTwoAefOnlyKal"
        return {
            "thr": (f"{a}ThrOurs{wt}Ma", f"{a}ThrMa"),
            "area": f"{a}RefShareOneDec",
            "det": (f"{a}DetOurs{wt}Ma", f"{a}DetMa"),
            "ddet": f"{a}DeltaDet{w2}MaOneDec",
            "fpr": (f"{a}ComOurs{wt}Ma", f"{a}ComMa"),
            "dfpr": f"{a}DeltaCom{w2}MaOneDec",
            "verdict": f"{a}Verdict{w2}Ma",
            "auroc": f"{a}DeltaAurocFieldSets{w2}Ma",
            "cls": [f"{a}DeltaCom{T.class_tok(c)}Ghana{w2}MaOneDec" for c in RQ3_CLASSES],
        }
    a, tok = f"rqTwo{p}MapKal", f"{wt}{op}"
    own = op == "Own"
    return {
        "thr": (f"{a}ThrOwn{w2}", f"{a}KalThrOwn")
        if own
        else (f"{a}ThrKalShare{w2}", "rqTwoAefOnlyKalThrSixtyFive"),
        "area": f"{a}OwnShareOneDec" if own else f"{a}KalShareSixtyFive",
        "det": (f"{a}DetOurs{tok}", f"{a}DetKal{tok}"),
        "ddet": f"{a}DeltaDet{tok}",
        "fpr": (f"{a}ComOurs{tok}", f"{a}ComKal{tok}"),
        "dfpr": f"{a}DeltaCom{tok}",
        "verdict": f"{a}Verdict{tok}",
        # pixel AUROC needs no threshold: printed once per map and window (own-share row)
        "auroc": f"{a}DeltaAuroc{tok}" if own else None,
        "cls": [f"{a}DeltaCom{T.class_tok(c)}Ghana{tok}" for c in RQ3_CLASSES],
    }


def _kal_lookup(out: dict) -> Callable[[str], str]:
    mv = out.get("macro_values") or {}

    def v(name: str) -> str:
        if name not in mv:
            raise ResultError(f"Kalischek tables: macro {name} is not defined")
        if mv[name] == NA:
            raise ResultError(f"Kalischek tables: macro {name} is not available")
        return mv[name]

    return v


def _kal_ci(v: Callable[[str], str], name: str) -> str:
    return f"{v(name)} [{v(name + 'Lo')}, {v(name + 'Hi')}]"


def _kal_table(
    header: str, caption: str, label: str, cols: str, head: list[str], body: list[str]
) -> str:
    return "\n".join(
        [
            header,
            r"\begin{table}[htbp]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\sbox0{%",
            rf"\begin{{tabular}}{{{cols}}}",
            r"\toprule",
            *head,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}}%",
            r"\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\usebox0}\else\usebox0\fi",
            r"\end{table}",
            "",
        ]
    )


def kalischek_rates_table(out: dict, header: str) -> str:
    """Table tab:app-kalischek (Appendix B): rates and paired differences of the AEF model
    (E4) and of the OlmoEarth and TESSERA maps (E4m) against the Kalischek map, built from the
    macros of e4 (rqTwoAefOnlyKal) and e4m (rqTwo<Olmo|Tess>MapKal)."""
    v = _kal_lookup(out)
    thr = v("rqTwoAefOnlyKalThrSixtyFive")
    body: list[str] = []
    for i, (title, p, op) in enumerate(KAL_TABLE_BLOCKS):
        if i:
            body.append(r"\addlinespace")
        body.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{title.format(thr=thr)}}}}} \\")
        for wl, wt in KAL_TABLE_WINS:
            n = _kal_names(p, op, wt)
            verdict = v(n["verdict"])
            cells = [
                wl,
                f"{v(n['thr'][0])} / {v(n['thr'][1])}",
                v(n["area"]),
                f"{v(n['det'][0])} / {v(n['det'][1])}",
                _kal_ci(v, n["ddet"]),
                f"{v(n['fpr'][0])} / {v(n['fpr'][1])}",
                _kal_ci(v, n["dfpr"]),
                verdict[:1].upper() + verdict[1:],
            ]
            body.append(" & ".join(cells) + r" \\")
    caption = (
        r"The AEF model, the released OlmoEarth maps and the TESSERA maps compared with the "
        rf"Kalischek map on the {v('rqTwoOlmoMapKalNUnitsField')} test sites of the field sets, on "
        r"the same pixels and bootstrap draws (TESSERA rows: the "
        rf"{v('rqTwoTessMapKalNUnitsField')} of these sites with a TESSERA value; "
        r"Section~\ref{sec:methods-eval}): detection rate (DR) on the cocoa test sites and "
        r"false-positive rate (FPR) on the surveyed non-cocoa sites of Ghana, in \%. Own target "
        r"share: the AEF model or our map at its own target share and the Kalischek map at the "
        r"threshold that maps the same cocoa area; area of Kalischek "
        rf"{thr}: our map at the mapped cocoa area of the Kalischek map at its published "
        rf"threshold {thr}. Mapped area: the target share of mapped cocoa area on the "
        r"study-area sample, the same for both windows. "
        r"Differences: model or map minus the Kalischek map, paired, in percentage points, with "
        r"95\% intervals. Verdict: the decision rule of Section~\ref{sec:methods-eval}."
    )
    head = [
        r" & Thresholds & Mapped & DR & & FPR & & \\",
        r"Applied to & (ours / Kal.) & area & (ours / Kal.) & $\Delta$ DR & (ours / Kal.) & "
        r"$\Delta$ FPR & Verdict \\",
    ]
    cols = r"@{}lllllll>{\raggedright\arraybackslash}p{7em}@{}"
    return _kal_table(header, caption, "tab:app-kalischek", cols, head, body)


def kalischek_classes_table(out: dict, header: str) -> str:
    """Table tab:app-kalischek-classes (Appendix B): paired differences in pixel AUROC (once
    per map and window) and in false-positive rate per class of the surveyed non-cocoa sites
    of Ghana, all rate differences with one decimal."""
    v = _kal_lookup(out)
    thr = v("rqTwoAefOnlyKalThrSixtyFive")
    body: list[str] = []
    for i, (title, p, op) in enumerate(KAL_TABLE_BLOCKS):
        if i:
            body.append(r"\addlinespace")
        body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title.format(thr=thr)}}}}} \\")
        for wl, wt in KAL_TABLE_WINS:
            n = _kal_names(p, op, wt)
            auc = _kal_ci(v, n["auroc"]) if n["auroc"] else ""
            body.append(" & ".join([wl, auc, *(_kal_ci(v, c) for c in n["cls"])]) + r" \\")
    caption = (
        r"The comparisons of Table~\ref{tab:app-kalischek}: paired difference in pixel AUROC and "
        r"in false-positive rate per class of the surveyed non-cocoa sites of Ghana, model or map "
        r"minus the Kalischek map, with 95\% intervals (percentage points; pixel AUROC in AUROC "
        r"units). Pixel AUROC needs no threshold, so it is given once per map and window, in the "
        r"rows of the own target share."
    )
    head = [r"Applied to & $\Delta$ pixel AUROC & Oil palm & Rubber & Open or degraded forest \\"]
    return _kal_table(header, caption, "tab:app-kalischek-classes", "@{}lllll@{}", head, body)


# ---------------------------------------------------------------------------- generate


def _rel_with(data_repo: Path | None) -> Callable[[Path], str]:
    """rq1_paper_tables.rel, falling back to paths relative to the repository that holds the
    results (root = <repo>/data/results), so the headers and provenance read data/results/...
    when the build runs from another checkout."""
    orig = T.rel

    def rel(p: Path) -> str:
        r = orig(p)
        if data_repo is None or not Path(r).is_absolute():
            return r
        try:
            return str(Path(p).resolve().relative_to(data_repo.resolve()))
        except ValueError:
            return r

    return rel


def generate(
    sources: Path,
    out_tex: Path,
    tables: Path,
    root: Path | None = None,
    maps_root: Path | None = None,
    figures: Path | None = None,
) -> dict[str, Path]:
    src = Sources(sources, root, maps_root)
    data_repo = src.root.parents[1] if src.root.parts[-2:] == ("data", "results") else None
    orig_rel = T.rel
    T.rel = _rel_with(data_repo)
    try:
        return _generate(sources, out_tex, tables, root, maps_root, figures or DEFAULT_FIGURES)
    finally:
        T.rel = orig_rel


def _generate(
    sources: Path,
    out_tex: Path,
    tables: Path,
    root: Path | None,
    maps_root: Path | None,
    figures: Path,
) -> dict[str, Path]:
    paper_old = REPO / "paper_srs"
    if out_tex.name in OLD_OUTPUTS or out_tex.resolve() in {
        (paper_old / n).resolve() for n in OLD_OUTPUTS
    }:
        raise ResultError(f"refusing to overwrite the old output {out_tex}")
    if tables.resolve() == (paper_old / "tables").resolve() or tables.name == "tables":
        raise ResultError(f"refusing to write into the old tables folder {tables}")
    if figures.resolve() == (paper_old / "figures").resolve() or figures.name == "figures":
        raise ResultError(f"refusing to write into the old figures folder {figures}")
    src = Sources(sources, root, maps_root)
    tables.mkdir(parents=True, exist_ok=True)
    git = T.git_info()
    m = Macros()
    out: dict[str, Any] = {"files": {}, "figures": {}}

    gs = main_section(m, src, out)
    setup_section(m, gs)
    sampling_section(m, src, gs, out)
    gs_dirs = {p: (r.root if r else None) for p, r in gs.items()}
    seeds_section(m, src, gs)
    pair_section(m, src, gs_dirs, out)
    gh = heads_section(m, src, gs_dirs, out)
    gt = upper_section(m, src, gh, out)
    r5_section(m, src, gh, gt, out)
    same_holdout({**{f"GS_{k}": v for k, v in gs.items()}, **{f"GH_{k}": v for k, v in gh.items()}})
    sensitivity_section(m, src, out)
    rq3_section(m, src, gh, out, tables)
    rq3_transfer_figure(out, figures)
    rq4_section(m, src, gh, out, tables)
    maps_section(m, src, gs, gh)
    seam_section(m, src)
    margin_section(m, src)
    capressa_section(m, src, out)
    ghana_replant_section(m, src)
    holdout_area_section(m, src, gs)
    ref_heads_section(m, src, gs, gh, out)
    ref_extra_section(m, src, gs, gh, out)
    e4m_section(m, src, out)
    mem_map_fit_section(m, src, out)
    r6_section(m, src, out)
    r6d_section(m, src, out)
    operating_section(m, src, gh, out)
    op_range_macros(m, out)
    update_operating_section(m, src, out)
    curves_section(m, src, gs, out, figures)
    update_section(m, src, gh, gt, out, tables)
    cost_section(m, src, out)
    aef_only_section(m, src, gh, out)
    kalischek_diff_figure(out, figures)  # E4 (from aef_only_section) and E4m
    e4_class_delta_macros(m, src)
    utm_strip_section(m, src, gs, out)
    aef_halfpixel_section(m, src)
    outside_tiles_section(m, src, out)
    tessera_share_section(m, src)
    worldcover_section(m, src, gs, out)
    r4_section(m, src, gs, out)
    rq3_fixed_fpr_section(m, src, out, tables)
    seed_spread_section(m, src, out)  # after rq3_fixed_fpr_section: checks seed 0 against it
    u1_reembed_vs_civ_section(m, src, out, tables)
    seed_interval_section(m, src, out)  # after the rq3_fixed_fpr and u1_reembed_vs_civ sections
    ghana_blocks_section(m, gs)
    mining_change_section(m, src)
    weighting_rule_section(m, src)
    pooled_years_section(m, src, out, figures)
    prose_guards(m)

    # the macro values, for the tables built from macros (the Kalischek tables of Appendix B)
    out["macro_values"] = {n: v for _, items in m.groups for n, v in items}
    written: dict[str, Path] = {}
    prov_tables: dict[str, list[str]] = {}
    sec_src = {k: sorted(set(v)) for k, v in src.used.items()}

    def write(name: str, text: str, kinds: list[str]) -> None:
        path = tables / name
        path.write_text(text, encoding="utf-8")
        written[f"tables_v2/{name}"] = path
        prov_tables[f"{tables.name}/{name}"] = sorted(
            {s for k in kinds for s in sec_src.get(k, [])}
        )
        print(f"wrote {path}")

    def head(kinds: list[str]) -> str:
        rel = rel_here if set(kinds) <= LOCAL_KINDS else T.rel
        files = sorted({rel(Path(s)) for k in kinds for s in sec_src.get(k, [])})
        return T.header_comment(files, git)

    for name, fn, kinds in (
        ("rq1_main.tex", rq1_main_table, ["gs"]),
        ("rq2_ghana_classes.tex", ghana_classes_table, ["gs"]),
        (
            "sampling_details.tex",
            sampling_table,
            ["gs", "run_config", "e4", "build_log", "aoi_json", "outside_tiles"],
        ),
        ("rq1_pairs.tex", rq1_pairs_table, ["robust", "pair"]),
        ("rq1_robust.tex", rq1_robust_table, ["robust"]),
        ("rq1_heads.tex", rq1_heads_table, ["heads"]),
        ("rq1_upper.tex", rq1_upper_table, ["heads", "upper", "r5"]),
        ("rq1_sensitivity.tex", rq1_sensitivity_table, ["gs", "S", "SU"]),
        ("rq3_transfer.tex", rq3_table, ["rq3"]),
        ("rq3_classes.tex", rq3_classes_table, ["rq3"]),
        ("rq4_ablation.tex", rq4_table, ["rq4", "gs"]),  # the per-polygon limit from GS
        ("o2_operating.tex", o2_table, ["o2_pi", "o2_top", "o2_eval", "o2_maps", "o2u"]),
        ("o2_youden.tex", o2_youden_table, ["o2_top", "o2_eval"]),
        ("u1_update.tex", u1_table, ["u1"]),
        ("c1_cost.tex", cost_table, ["cost"]),
        ("r13_worldcover_classes.tex", worldcover_table, ["r13"]),
        ("pooled_years.tex", pooled_years_table, ["pooled_years"]),
        ("app_kalischek.tex", kalischek_rates_table, ["e4", "e4m"]),
        ("app_kalischek_classes.tex", kalischek_classes_table, ["e4", "e4m"]),
    ):
        write(name, fn(out, head(kinds)), kinds)
    for name, (srcs, path) in out["files"].items():
        written[name] = path
        prov_tables[f"{tables.name}/{Path(name).name}"] = sorted(srcs)
        print(f"wrote {path}")
    prov_figures = {}
    for name, (srcs, path, sha) in out["figures"].items():
        written[name] = path
        prov_figures[name] = {"sources": sorted(srcs), "sha256": sha}
        print(f"wrote {path}")

    header = T.header_comment([T.rel(sources)], git)
    text = m.render(header).replace(T.PENDING_DEF, NA_DEF)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(text, encoding="utf-8")
    written[out_tex.name] = out_tex
    print(f"wrote {out_tex} ({len(m.names)} macros)")
    prov = {
        "generated_by": "scripts/rq1_paper_tables.py v2",
        "git": git,
        "sources_file": T.rel(sources),
        "root": str(src.root),
        "maps_root": str(src.maps_root),
        "drop_classes": src.drop,
        "sources": sec_src,
        "tables": prov_tables,
        "figures": prov_figures,
        "notes": [MAP_NOTE, REF_NOTE, O2_NOTE, O1_NOTE, U1_NOTE],
        "macros": {n: m.src_of[n] for n in sorted(m.names)},
    }
    pp = out_tex.with_name(out_tex.stem + "_provenance.json")
    pp.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written[pp.name] = pp
    print(f"wrote {pp}")
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rq1_paper_tables.py v2", description=__doc__.split("\n")[0])
    ap.add_argument(
        "--sources",
        type=Path,
        default=DEFAULT_SOURCES,
        help="YAML with every source path (see paper_srs/results_v2_sources.yaml)",
    )
    ap.add_argument("--root", type=Path, default=None, help="override the sources file's root")
    ap.add_argument("--maps-root", type=Path, default=None, help="override its maps_root")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="macro file (results_v2.tex)")
    ap.add_argument("--tables", type=Path, default=DEFAULT_TABLES, help="table folder (tables_v2)")
    ap.add_argument(
        "--figures", type=Path, default=DEFAULT_FIGURES, help="figure folder (figures_v2)"
    )
    a = ap.parse_args(argv)
    generate(a.sources, a.out, a.tables, a.root, a.maps_root, a.figures)
