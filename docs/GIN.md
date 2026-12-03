# GinWorld: data contract

GinWorld is the WeldWorld chain applied to cotton ginning, on real public data, for an **internal demo**:

```
gin.fetch  ->  gin.mosaico ingest  ->  gin.mosaico export  ->  gin.curate  ->  gin.cosmos warm  ->  gin.copilot
 (raw/)         (Mosaico + generated/)     (export/)            (curated/)       (cache/)            (web UI)
```

Everything lives under `GIN_DATA_DIR` (default `gin/data/`, gitignored). `gin/config.py` holds the paths and
the source registry (`SOURCES`, `attribution()`); every record carries its source id so the UI can credit it.
`internal_only: true` sources (CC BY-NC-ND) are fine here but must be dropped before any external use.

Rule from the welding demo: **never invent data.** If a value is not in a source, it is absent (null), and
the copilot says so. No simulated sensor streams.

## 1. Sources (`gin.fetch` -> `raw/<source_id>/`)

| source id | what | raw files |
|---|---|---|
| `usda_gin_camera` | 6,301 hand-labelled 640x480 PNGs from plastic-detection cameras over the seed-cotton stream at commercial gins, 2022-11 to 2023-12. Classes `Cotton`, `Plastic`, `Empty-Tray`, `HIE` (hand in view). `image_dataset.csv`: `IMAGE_NAME, TRUE_CLASS, IS_CLASSED, USED_IN_CLASSIFIER, PRED_CLASS, EMPTY_CLASS, ViT4_CLASS, ViT2_CLASS, DATE_TIME` (PRED/ViT columns = the USDA authors' own models) | Zenodo 12104349 `final_dataSet.tar.xz` (2.6 GB) -> `raw/usda_gin_camera/final_dataSet/{image_dataset.csv, Cotton/, Plastic/, Empty-Tray/, HIE/}` (folder names as in the archive) |
| `usda_lint_cleaner` | 84 ginning test lots (7 gin + lint-cleaner setups x 4 cultivars x 3 reps): settings, seed-cotton trash and moisture at wagon / before gin / after lint cleaning, HVI + AFIS + MDTA3 fiber quality. Missing values are `.` | `LengthUniformity.csv`, `ColumnDescriptions.txt` (figshare files 49409836, 49409839) |
| `usda_plastic_trials` | 135 runs: machine (GLCC / SM stick machine / CC 6-cylinder cleaner) x airflow x plastic type x size, % plastic removed. Trash / seed-cotton loss / ginning rate / moisture only in 15 runs | `PlasticExtraction_0.csv`, `Column Descriptions.txt` (figshare 44541251, 44541254) |
| `usda_film_1919` | USDA film, B/W silent, 9.6 min 720x480: wagons at the gin, gin saws, lint, baling, warehouse | `https://archive.org/download/33-2_20241120/33-2.mp4` |
| `usda_nrcs_harvest_2020` | 10 USDA NRCS 1080p clips: pickers unloading into module builders, module compression and covers (the step before the gin, where module-wrap plastic comes from) | direct upload.wikimedia.org URLs pinned in `gin/config.py` `VIDEO_FILES` (with names, sequence names and the source descriptions) |
| `hoefler_film_1948` | 1948 educational film, B/W, 10.8 min: picking, gin plant, gin stands, baling (internal only) | `https://archive.org/download/51884-cotton-picking-and-ginning-vwr/51884%20Cotton%20Picking%20And%20Ginning_vwr.mp4` |

Downloads are resumable and idempotent (skip when size matches). Wikimedia rate-limits: send a descriptive
User-Agent and back off on 429/403. `--max-images N` keeps a class-balanced subset for laptops (the tar.xz must
still be streamed; extract only the selected members).

## 2. Generated records (`gin.mosaico ingest` writes `generated/<sequence_name>/` AND a Mosaico sequence)

Every record dir has `meta.json` with these flat keys (also the Mosaico sequence user metadata):
`sequence_name, kind, source_id, source_license, internal_only, title, t0_ns, date` plus the kind's keys below.

| kind | sequence_name | files | kind keys in meta.json |
|---|---|---|---|
| `camera_day` | `CAM_YYYY-MM-DD` | `frames.parquet` (`t_ns, image, true_class, pred_class, vit4_class, vit2_class`; `image` relative to the record dir), `frames/` (image files, symlinks to raw allowed) | `n_frames, n_cotton, n_plastic, n_empty_tray, n_hand` |
| `lint_lot` | `LOT_<lot:03d>_T<trt>_<cultivar>` | `lot.json`: `{"settings":{...}, "seed_cotton":{"wagon":{...},"before_gin":{...}}, "lint_after_cleaning":{"hvi":{...},"afis":{...},"mdta3":{...}}, "lint_before_cleaning":{"hvi":{...},"afis":{...}}, "plant":{"room_temp_f","room_rh_pct"}}` - original column names kept inside each group, null for `.` | `lot, trt, setup` (text, from ColumnDescriptions), `gin_type` (saw/roller), `site` (NM/MS/GA), `cultivar, rep, uniformity, length_in, neps, sfc_w, leaf, turnout_pct, ginrate_bph, moisture_before_gin_pct` |
| `plastic_run` | `PLASTIC_RUN_<n:03d>` | `run.json` (all CSV columns, null for `.`) | `machine` (GLCC/SM/CC), `machine_name`, `airflow, plastic, size, pct_removed`, `seed_cotton_lost_lb_bale` (null in 120 of 135 runs) |
| `video` | `VID_<source short>_<n>` e.g. `VID_USDA1919`, `VID_NRCS_1119`, `VID_HOEFLER1948` | `video.mp4` (H.264 yuv420p, <=1280 wide, faststart, audio dropped), `poster.jpg` | `duration_s, width, height, fps, year, color` (bool), `scene` (one line: what the video shows, from the source description, never invented) |

Mosaico: custom ontology classes in `gin/mosaico/ontology.py` (`GinLotSettings`, `SeedCottonSample`,
`LintQuality`, `PlasticTrialResult`, `GinCameraLabel`), images and video frames on `CompressedImage` topics like
the weld demo's `/camera/bead/photo`. Topics: `/gin/settings`, `/gin/seed_cotton`, `/gin/lint_quality`,
`/gin/plastic_trial`, `/gin/camera/label`, `/gin/camera/frame`, `/video/frame` (video frames decimated, e.g. 2 fps).
`gin.mosaico.query` offers the same answers online (mosaicod) and offline (reads `generated/`), switch by
`MOSAICO_OFFLINE` like `mosaico_io`.

## 3. Export (`gin.mosaico export` -> `export/`, the curate input contract of `curate/common.py`)

- **video items**: `export/<clip_id>.mp4` + `<clip_id>.json`, one per video record (the whole video; curation cuts it).
- **image items**: photo-only sidecars `export/<clip_id>.json` with `media_type: "image"`, `photos: [relative paths]`,
  one per selected camera frame. Default selection: class-balanced, up to `--max-images 400` across all days.

Sidecar keys (both): `clip_id, sequence_name, kind, media_type, t0_s, t1_s, source` (`{id,title,authors,url,doi,license,internal_only,attribution}`),
`labels` (`{"true_class": ..., "usda_model_class": ...}` for images; `{}` for videos), `scene` (videos), `captured_at` (images).

## 4. Curation (`gin.curate` -> `curated/`)

`--backend curator-next` (real NVIDIA Cosmos Curator for the videos: cut, transcode, caption with its VLM,
embed; images through the lite image path) or `--backend lite` (CPU). Output = the weld manifest format plus gin keys:
`curated/manifest.jsonl` rows: `clip_id, media_type, clip_uri (relative to curated/), sequence_name, kind, t0_s, t1_s,
kept, reject_reason, quality, caption, caption_model, labels, source`; `curated/clips/`, `curated/lance`,
`curated/dataset_card.md`, `curated/curator_skipped_stages.json` when a Curator stage was skipped.
Filters must not reject B/W film or the bright, low-contrast cotton frames for being what they are.

## 5. Cosmos 3 (`gin.cosmos warm` -> `cache/`)

Through the shared `worldmodels` package (call `gin.config.use_gin_data_dir()` first so its cache lands in
`gin/data/cache/worldmodels`). Results always carry `source` (`cosmos3-local` / `nim` / `cache` /
`heuristic-fallback`); placeholders are never shown as real.
- **classify**: Reasoner on each curated camera frame -> `{class: cotton|plastic|empty_tray|hand, confidence, plastic_visible, notes}`;
  `cache/gin/eval.json` = accuracy + confusion matrix vs the hand labels, next to the USDA authors' own model on the same frames.
- **describe**: Reasoner on each curated video clip -> which ginning / harvest step it shows, equipment, safety notes.
- **what-if**: Generator from real frames, e.g. a module-builder frame with module wrap tearing into the cotton;
  a gin-camera frame with a plastic strip entering the stream; the 1919 gin stand restaged as a modern gin.
- `cache/gin/warm_report.json` lists every result with path, source and latency.

## 6. Copilot (`gin.copilot`, port 7860, `python -m gin.copilot`)

Tabs: How it works (the 5 steps with live counts), Gin camera (frames by class/day, hand label vs Cosmos 3 vs USDA model,
confusion matrix), Videos (films and harvest clips, Curator captions, Cosmos descriptions, what-ifs), Gin trials
(lint-cleaner lots and plastic runs with real numbers and the n of each), Chat (Claude with tools over the data;
scripted answers when no key). Data & credits modal lists every source, licence and internal-only flag.
