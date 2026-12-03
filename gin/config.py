"""Paths and source registry shared by every gin.* module (docs/GIN.md)."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """GIN_DATA_DIR, default <repo>/gin/data (gitignored)."""
    return Path(os.environ.get("GIN_DATA_DIR") or REPO_ROOT / "gin" / "data")


def raw_dir() -> Path:
    return data_dir() / "raw"


def generated_dir() -> Path:
    return data_dir() / "generated"


def export_dir() -> Path:
    return data_dir() / "export"


def curated_dir() -> Path:
    return data_dir() / "curated"


def cache_dir() -> Path:
    """Cosmos results. worldmodels.cache writes under <DATA_DIR>/cache/worldmodels, so gin code sets
    DATA_DIR=<gin data dir> before calling worldmodels (see use_gin_data_dir)."""
    return data_dir() / "cache"


def use_gin_data_dir() -> Path:
    """Point the shared worldmodels package (cache, replay) at the gin data dir."""
    d = data_dir()
    os.environ["DATA_DIR"] = str(d)
    return d


# Every dataset the demo uses. internal_only = licence forbids commercial use or derivatives (CC BY-NC-ND):
# fine for this internal demo, must be dropped before any external/commercial use.
SOURCES: dict[str, dict] = {
    "usda_gin_camera": {
        "title": "Vision-Transformer (ViT) model validation dataset: gin-stream camera images",
        "authors": "Pelletier M. G., Wanjura J. D., Holt G. A. (USDA-ARS, Lubbock TX)",
        "url": "https://zenodo.org/records/12104349", "doi": "10.5281/zenodo.12104349",
        "license": "CC BY 4.0", "internal_only": False, "kind": "images",
    },
    "usda_lint_cleaner": {
        "title": "Data from: Evaluation of alternative-design cotton gin lint cleaning machines on fiber length uniformity index",
        "authors": "Armijo C. B., Whitelock D. P., Tumuluru J. S., Delhom C. D., Yeater K. M., Wanjura J. D., Holt G. A. (USDA-ARS)",
        "url": "https://agdatacommons.nal.usda.gov/articles/dataset/27098038", "doi": "10.15482/USDA.ADC/27098038.v1",
        "license": "CC0 1.0", "internal_only": False, "kind": "table",
    },
    "usda_plastic_trials": {
        "title": "Data from: Performance of a cotton gin machine that removes plastic contamination from seed cotton",
        "authors": "Whitelock D., Armijo C., Funk P. A. (USDA-ARS)",
        "url": "https://agdatacommons.nal.usda.gov/articles/dataset/24857553", "doi": "10.15482/USDA.ADC/1529765",
        "license": "U.S. Public Domain", "internal_only": False, "kind": "table",
    },
    "usda_film_1919": {
        "title": "Cotton Ginning and Marketing (1919)",
        "authors": "U.S. Department of Agriculture, Federal Extension Service (National Archives ID 7051)",
        "url": "https://archive.org/details/33-2_20241120", "doi": None,
        "license": "Public Domain Mark 1.0", "internal_only": False, "kind": "video",
    },
    "usda_nrcs_harvest_2020": {
        "title": "Cotton harvest and module building, Ernie Schirmer Farms, Batesville TX (2020)",
        "authors": "USDA NRCS, Lance Cheung (USDA Media) via Wikimedia Commons",
        "url": "https://commons.wikimedia.org/wiki/File:Harvest_(20200822-NRCS-LSC-1119).webm", "doi": None,
        "license": "Public domain (U.S. federal work)", "internal_only": False, "kind": "video",
    },
    "hoefler_film_1948": {
        "title": "Cotton Picking and Ginning (1948), Paul Hoefler Productions with the National Cotton Council",
        "authors": "Paul Hoefler Productions; Periscope Film via Internet Archive",
        "url": "https://archive.org/details/51884-cotton-picking-and-ginning-vwr", "doi": None,
        "license": "CC BY-NC-ND 4.0", "internal_only": True, "kind": "video",
    },
}


def attribution(source_id: str) -> str:
    s = SOURCES[source_id]
    bits = [s["authors"], s["title"], f"DOI {s['doi']}" if s.get("doi") else s["url"], f"licensed {s['license']}"]
    out = ". ".join(b for b in bits if b) + "."
    return out + (" Internal use only." if s["internal_only"] else "")


# Direct download URLs (checked 2026-12-03). Wikimedia's Special:FilePath redirect is rate-limited for scripts,
# so the upload.wikimedia.org paths are pinned. Sizes in bytes for resumable/idempotent downloads.
VIDEO_FILES: dict[str, list[dict]] = {
    "usda_film_1919": [
        {"name": "usda_1919.mp4", "url": "https://archive.org/download/33-2_20241120/33-2.mp4", "size": 159893671,
         "seq": "VID_USDA1919", "year": 1919, "color": False,
         "scene": "Cotton is weighed, cleaned, ginned, compressed into bales, stacked in a warehouse and sold in New "
                  "Orleans; contrasts crude and modern (1919) baling and hauling (National Archives description)."},
    ],
    "hoefler_film_1948": [
        {"name": "hoefler_1948.mp4",
         "url": "https://archive.org/download/51884-cotton-picking-and-ginning-vwr/51884%20Cotton%20Picking%20And%20Ginning_vwr.mp4",
         "size": 67022847, "seq": "VID_HOEFLER1948", "year": 1948, "color": False,
         "scene": "Educational film made with the National Cotton Council: the story of cotton from harvest to mill - "
                  "picking, the gin plant, ginning and baling (Internet Archive description)."},
    ],
    "usda_nrcs_harvest_2020": [
        {"name": f"nrcs_{n}.webm", "url": f"https://upload.wikimedia.org/wikipedia/commons/{p}/Harvest_%2820200822-NRCS-LSC-{n}%29.webm",
         "seq": f"VID_NRCS_{n}", "year": 2020, "color": True, "scene": s}
        for n, p, s in [
            ("1119", "6/62", "Wide side view of a cotton module builder (stomper) compressing cotton into a 32 ft module with a hydraulic ram and tramper beam, then pulling a protective tarp over it."),
            ("1127", "0/09", "Basket-type cotton pickers unload seed cotton into a module builder, seen through its screened gate."),
            ("1313", "5/55", "Aerial view of a module builder compressing cotton and pulling away from a finished, tarped module."),
            ("1077", "7/73", "Operator's platform view of a module builder (stomper) at work."),
            ("2035", "b/b5", "Operator view of a module builder compressing seed cotton into a module."),
            ("1135", "4/4e", "Night operator view of a module builder compressing cotton."),
            ("1116", "0/03", "Workers secure a protective cover on a finished cotton module."),
            ("1115", "7/70", "A tractor pulls the module builder forward and away from a completed cotton module."),
            ("1108", "9/98", "Farm crew working the cotton harvest."),
        ]
    ] + [{"name": "nrcs_2986_timelapse.webm",
          "url": "https://upload.wikimedia.org/wikipedia/commons/8/88/20200822-NRCS-LSC-2986_TL.webm",
          "seq": "VID_NRCS_2986TL", "year": 2020, "color": True,
          "scene": "Time-lapse of the module-building area during the cotton harvest."}],
}
