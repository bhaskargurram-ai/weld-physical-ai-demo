"""Custom Mosaico ontology for cotton ginning (docs/GIN.md section 2).

Same pattern as ``mosaico_io/ontology.py``: each ``Serializable`` subclass is a typed Arrow struct that
auto-registers in the SDK's ontology registry and gets a ``.Q`` proxy for server-side queries, e.g.::

    QueryOntologyCatalog(PlasticTrialResult.Q.pct_removed.gt(80.0))

Every measured value is optional and nullable: the USDA tables write missing values as ``.``, and those stay
null here (never filled, never interpolated). Field descriptions carry the units from the sources' column
descriptions.
"""
from __future__ import annotations

from typing import Optional

from mosaicolabs import MosaicoField, MosaicoType, Serializable


def _opt(description: str):
    return MosaicoField(default=None, nullable=True, description=description)


class GinLotSettings(Serializable):
    """Gin + lint-cleaner setup and lot-level results of one ginning test lot (topic /gin/settings).
    Field names are the original USDA column names (LengthUniformity.csv)."""

    lot: MosaicoType.int64 = MosaicoField(description="Test lot number")
    trt: MosaicoType.int64 = MosaicoField(description="Treatment number (gin + lint-cleaner setup, 1-7)")
    rep: MosaicoType.int64 = MosaicoField(description="Replicate number of the treatment")
    cultivar: MosaicoType.string = MosaicoField(description="Cotton cultivar code (e.g. DG3385)")
    setup: Optional[MosaicoType.string] = _opt("Treatment description from ColumnDescriptions.txt")
    gin_type: Optional[MosaicoType.string] = _opt("saw | roller (from the treatment description)")
    site: Optional[MosaicoType.string] = _opt("NM | MS | GA (from the treatment description)")
    roomtemp: Optional[MosaicoType.float64] = _opt("Ambient temperature in the gin plant at lot start [degF]")
    roomrh: Optional[MosaicoType.float64] = _opt("Ambient relative humidity in the gin plant at lot start [%]")
    sclotwt: Optional[MosaicoType.float64] = _opt("Seed cotton weight of the lot [kg]")
    sgdensit: Optional[MosaicoType.float64] = _opt("Saw gin seed roll density [value]")
    sgload: Optional[MosaicoType.float64] = _opt("Saw gin motor load [% of full load]")
    sgfrsped: Optional[MosaicoType.float64] = _opt("Saw gin feeder speed [% of full speed]")
    ginspeed: Optional[MosaicoType.float64] = _opt("Saw gin saw or roller gin roller speed [rpm]")
    rgrksped: Optional[MosaicoType.float64] = _opt("Roller gin rotary knife speed [rpm]")
    rgrkpwr: Optional[MosaicoType.float64] = _opt("Roller gin rotary knife power [W]")
    rgoutput: Optional[MosaicoType.float64] = _opt("Roller gin seed cotton feed output [%]")
    lcfrsped: Optional[MosaicoType.float64] = _opt("Lint cleaner feed roller speed [rpm]")
    lcspeed: Optional[MosaicoType.float64] = _opt("Lint cleaner saw- or pin-cylinder speed [rpm]")
    seedump: Optional[MosaicoType.float64] = _opt("Seed scale dumps per lot (10 lb per dump)")
    gintime: Optional[MosaicoType.float64] = _opt("Ginning time of the lot (unit not stated in the source)")
    lintwt: Optional[MosaicoType.float64] = _opt("Lint produced [kg]")
    turnout: Optional[MosaicoType.float64] = _opt("Lint turnout, lint / seed cotton by weight [%]")
    ginrateb: Optional[MosaicoType.float64] = _opt("Ginning rate [bales/h, 480 lb bale basis]")
    gintrash: Optional[MosaicoType.float64] = _opt("Feeder, gin stand, lint cleaner, separator and condenser wastes [g]")
    sedsamwt: Optional[MosaicoType.float64] = _opt("Seed sample weight after ginning [lb]")


class SeedCottonSample(Serializable):
    """Seed-cotton foreign matter and moisture at one sampling point (topic /gin/seed_cotton).
    ``location``: ``wagon`` (raw from the field, columns wag*) or ``before_gin`` (after seed-cotton cleaning,
    columns ovr*)."""

    lot: MosaicoType.int64 = MosaicoField(description="Test lot number")
    location: MosaicoType.string = MosaicoField(description="wagon | before_gin")
    hull_pct: Optional[MosaicoType.float64] = _opt("Hulls [%]")
    stick_pct: Optional[MosaicoType.float64] = _opt("Sticks [%]")
    mote_pct: Optional[MosaicoType.float64] = _opt("Motes (immature seed/fiber) [%]")
    fine_pct: Optional[MosaicoType.float64] = _opt("Fine trash [%]")
    twist_pct: Optional[MosaicoType.float64] = _opt("Spindle twists [%]")
    total_pct: Optional[MosaicoType.float64] = _opt("Total foreign matter [%]")
    moisture_db_pct: Optional[MosaicoType.float64] = _opt("Moisture content [% dry basis]")
    sample_wt_lb: Optional[MosaicoType.float64] = _opt("Sample weight [lb]")


class LintQuality(Serializable):
    """Lint fiber quality at one stage (topic /gin/lint_quality): ``after_cleaning`` (HVI + AFIS + MDTA3 +
    lint moisture) or ``before_cleaning`` (HVI + AFIS, the *BC columns). Units from ColumnDescriptions.txt."""

    lot: MosaicoType.int64 = MosaicoField(description="Test lot number")
    stage: MosaicoType.string = MosaicoField(description="after_cleaning | before_cleaning")
    # HVI
    hvi_staple: Optional[MosaicoType.float64] = _opt("HVI staple length [1/32 in]")
    hvi_micronaire: Optional[MosaicoType.float64] = _opt("HVI micronaire")
    hvi_strength: Optional[MosaicoType.float64] = _opt("HVI strength [g/tex]")
    hvi_leaf: Optional[MosaicoType.float64] = _opt("HVI leaf grade")
    hvi_color_a: Optional[MosaicoType.float64] = _opt("HVI color grade, subsample A")
    hvi_color_b: Optional[MosaicoType.float64] = _opt("HVI color grade, subsample B")
    hvi_oldcolor: Optional[MosaicoType.float64] = _opt("HVI colour A & B as continuous variable, averaged")
    hvi_rd: Optional[MosaicoType.float64] = _opt("HVI reflectance Rd")
    hvi_plusb: Optional[MosaicoType.float64] = _opt("HVI yellowness +b")
    hvi_trash: Optional[MosaicoType.float64] = _opt("HVI trash area [% area]")
    hvi_length: Optional[MosaicoType.float64] = _opt("HVI upper half mean length [in]")
    hvi_uniformity: Optional[MosaicoType.float64] = _opt("HVI length uniformity index [%]")
    # AFIS
    afis_nepsize: Optional[MosaicoType.float64] = _opt("AFIS mean nep size [um]")
    afis_neps: Optional[MosaicoType.float64] = _opt("AFIS neps [count/g]")
    afis_lw: Optional[MosaicoType.float64] = _opt("AFIS mean length by weight [in]")
    afis_lwcv: Optional[MosaicoType.float64] = _opt("AFIS CV of length by weight [%]")
    afis_uqlw: Optional[MosaicoType.float64] = _opt("AFIS upper quartile length by weight [in]")
    afis_sfcw: Optional[MosaicoType.float64] = _opt("AFIS short fiber content (<0.5 in) by weight [%]")
    afis_ln: Optional[MosaicoType.float64] = _opt("AFIS mean length by number [in]")
    afis_lncv: Optional[MosaicoType.float64] = _opt("AFIS CV of length by number [%]")
    afis_sfcn: Optional[MosaicoType.float64] = _opt("AFIS short fiber content by number [%]")
    afis_l5n: Optional[MosaicoType.float64] = _opt("AFIS 5% length by number [in]")
    afis_tottrsh: Optional[MosaicoType.float64] = _opt("AFIS non-lint particles [count/g]")
    afis_trshsiz: Optional[MosaicoType.float64] = _opt("AFIS mean non-lint particle size [um]")
    afis_dust: Optional[MosaicoType.float64] = _opt("AFIS dust-size particles (<500 um) [count/g]")
    afis_trsh: Optional[MosaicoType.float64] = _opt("AFIS trash-size particles (>500 um) [count/g]")
    afis_vfm: Optional[MosaicoType.float64] = _opt("AFIS visible foreign matter [% by weight]")
    afis_scnsiz: Optional[MosaicoType.float64] = _opt("AFIS mean seed-coat nep size [um]")
    afis_scn: Optional[MosaicoType.float64] = _opt("AFIS seed-coat neps [count/g]")
    afis_fine: Optional[MosaicoType.float64] = _opt("AFIS fineness [millitex]")
    afis_ifc: Optional[MosaicoType.float64] = _opt("AFIS immature fiber content [%]")
    afis_matrat: Optional[MosaicoType.float64] = _opt("AFIS maturity ratio")
    # MDTA3 + lint sample (after cleaning only)
    mdta3_lint: Optional[MosaicoType.float64] = _opt("MDTA3 lint content [%]")
    mdta3_trash: Optional[MosaicoType.float64] = _opt("MDTA3 trash content [%]")
    mdta3_frag: Optional[MosaicoType.float64] = _opt("MDTA3 fiber fragment content [%]")
    mdta3_dust: Optional[MosaicoType.float64] = _opt("MDTA3 dust content [%]")
    moisture_db_pct: Optional[MosaicoType.float64] = _opt("Lint moisture after ginning and lint cleaning [% dry basis]")
    sample_wt_lb: Optional[MosaicoType.float64] = _opt("Lint sample weight after ginning and lint cleaning [lb]")


class PlasticTrialResult(Serializable):
    """One row of the plastic-extraction trials (topic /gin/plastic_trial): a machine run on seed cotton seeded
    with one plastic type and size. Trash / seed-cotton loss / rate / moisture were measured once per test run
    and are null in the other 120 rows (as in the source)."""

    row: MosaicoType.int64 = MosaicoField(description="Row number in PlasticExtraction_0.csv (1-135)")
    test_run: MosaicoType.int64 = MosaicoField(description="TestRun (1-15)")
    treatment: MosaicoType.string = MosaicoField(description="Machine & airflow combination")
    machine: MosaicoType.string = MosaicoField(description="GLCC | SM (stick machine) | CC (6-cylinder cleaner)")
    airflow: Optional[MosaicoType.string] = _opt("GLCC airflow setting Low | Med | High (null for SM/CC)")
    airflow_cfm: Optional[MosaicoType.float64] = _opt("GLCC airflow [ft3/min], from the column descriptions")
    rep: MosaicoType.int64 = MosaicoField(description="Replication of the treatment")
    plastic: MosaicoType.string = MosaicoField(description="Plastic type added to the test cotton")
    size: MosaicoType.string = MosaicoField(description="Plastic piece size")
    pct_removed: Optional[MosaicoType.float64] = _opt("Plastic pieces removed [%]")
    trash_removed_lb_bale: Optional[MosaicoType.float64] = _opt("Non-cotton material removed [lb/bale equivalent]")
    seed_cotton_lost_lb_bale: Optional[MosaicoType.float64] = _opt("Seed cotton removed with the plastic [lb/bale]")
    ginning_rate_lb_hr_ft: Optional[MosaicoType.float64] = _opt("Processing rate [lb per ft machine width per h]")
    moisture_wb_pct: Optional[MosaicoType.float64] = _opt("Test cotton moisture [% wet basis]")


class GinCameraLabel(Serializable):
    """Hand label + the USDA authors' model outputs for one gin-stream camera image (topic /gin/camera/label).
    ``ND`` in the source (no determination) is null here."""

    image_name: MosaicoType.string = MosaicoField(description="IMAGE_NAME in image_dataset.csv")
    true_class: MosaicoType.string = MosaicoField(description="Hand label: Cotton | Plastic | Empty-Tray | HIE")
    pred_class: Optional[MosaicoType.string] = _opt("USDA authors' classifier output (PRED_CLASS)")
    empty_class: Optional[MosaicoType.string] = _opt("USDA empty-tray model output (EMPTY_CLASS)")
    vit4_class: Optional[MosaicoType.string] = _opt("USDA 4-class ViT output (ViT4_CLASS)")
    vit2_class: Optional[MosaicoType.string] = _opt("USDA 2-class ViT output (ViT2_CLASS)")
    is_classed: Optional[MosaicoType.bool] = _opt("IS_CLASSED")
    used_in_classifier: Optional[MosaicoType.bool] = _opt("USED_IN_CLASSIFIER (in the authors' training set)")
    has_image: MosaicoType.bool = MosaicoField(description="Image file present on /gin/camera/frame at the same timestamp")
    image: Optional[MosaicoType.string] = _opt("Image path relative to the generated/<seq>/ record (frames/<folder>/<file>); "
                                               "the same path is listed in the /gin/camera/frame topic metadata")


TOPIC_SETTINGS = "/gin/settings"
TOPIC_SEED_COTTON = "/gin/seed_cotton"
TOPIC_LINT_QUALITY = "/gin/lint_quality"
TOPIC_PLASTIC_TRIAL = "/gin/plastic_trial"
TOPIC_CAMERA_LABEL = "/gin/camera/label"
TOPIC_CAMERA_FRAME = "/gin/camera/frame"
TOPIC_VIDEO_FRAME = "/video/frame"
