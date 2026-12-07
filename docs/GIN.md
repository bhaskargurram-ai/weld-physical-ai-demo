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

## 7. GinSim: simulated gin sensors for illustration, paired with real footage

No public gin sensor recording exists (USDA-ARS holds gin power logs and module-feeder video, on request only).
Until real streams arrive, **GinSim** generates sensor streams **for illustration** so the demo can show the same
replay / anomaly / Curator / world-model experience as WeldWorld. Rules:

- Every GinSim record has `synthetic: true`, `source_id: "ginsim"` (`gin.config.SOURCES["ginsim"]`, licence
  "synthetic (generated by this repo)") and the UI shows a **SIMULATED SIGNALS** badge wherever its numbers appear.
  The copilot must say "simulated" when it quotes them and never mixes them into the real USDA statistics.
- The camera feed of a session is **real archival footage** cut from the downloaded films/clips (`video` records).
  The signals were **not recorded with that footage**: `meta.video_note` says so and the UI shows it under the player.
- Calibrated to real numbers where they exist (from the USDA lint-cleaner trials unless noted), documented in
  `meta.calibration`: gin-stand motor load 62–70 % of full load (`sgload`), saw speed ~684 rpm (`ginspeed` of the saw
  gin), feeder speed 41–66 % (`sgfrsped`), lint-cleaner saw 640–1,103 rpm (`lcspeed`), seed-cotton moisture before the
  gin 4.1–10.6 % (`ovrmois`, mean 6.6), lint moisture 3.2–9.4 % (`premois`), turnout 30–44 %, plant ~39.5 kWh per bale
  (USDA-ARS 2009 energy audit average for saw gins). Values without a source (dryer air temperature, fan static
  pressure) are labelled `assumed` in `meta.calibration`.
- Seeded and deterministic (`--seed`).

### Record kind `gin_session` (`generated/SIM_<nn>_<video seq>/`)

| file | content |
|---|---|
| `meta.json` | flat keys of section 2 plus `kind: "gin_session"`, `synthetic: true`, `duration_s`, `video_seq` (the real video record used), `video_t0_s` (offset into it), `video_source_id`, `video_note`, `scenario` (one line), `anomaly_types`, `n_anomalies`, `calibration{signal: {range, unit, basis: "USDA lint-cleaner trials: sgload" / "USDA-ARS 2009 energy audit" / "assumed"}}` |
| `signals.parquet` | 10 Hz, `t_ns` (session time from 0) + columns below |
| `events.jsonl` | ground truth, one per line: `{type, t_start, t_end, severity: low/med/high, signals: [...], note, camera_frame?}` |
| `video.mp4` | H.264 excerpt of the real footage, same length as the session, faststart (cut, not re-timed) |
| `camera_frames/` | for `plastic_contamination` events: REAL USDA gin-camera frames with hand label Plastic (hard links), referenced by `events.jsonl` `camera_frame` |

Signals (units in the column name): `gin_stand_load_pct`, `saw_rpm`, `feeder_speed_pct`, `seed_cotton_moisture_pct`,
`lint_moisture_pct`, `dryer_air_temp_f`, `lint_cleaner_rpm`, `lint_cleaner_amps`, `fan_static_inwc`, `plant_power_kw`,
`lint_flow_lb_min`, `bale_count`, `plastic_detected` (0/1), `air_knife_fired` (0/1).

Anomaly types (each changes the signals the way the note says, so the plots show it):
`gin_stand_choke` (load climbs past ~95 %, saw rpm sags, feeder stops), `high_moisture` (seed-cotton moisture > 8.5 %
for minutes, load rises, lint flow drops), `over_drying` (moisture < 4.5 % with dryer temp high: static, fiber damage risk),
`plastic_contamination` (camera detection + air knife; a real Plastic frame is attached), `idle_running` (saws turn,
no cotton: power without lint flow), `lint_cleaner_overload` (lint-cleaner amps spike).

### Pipeline

- `python -m gin.sim [--sessions 8] [--seconds 90] [--seed 7]` writes the sessions (needs the video records and the
  gin-camera frames from `gin.mosaico ingest`; skips cleanly when a film is missing). Footage windows are chosen
  from parts of the films that show gin machinery and plant activity (fixed, documented list per film), never title cards.
- `gin.mosaico ingest` also pushes `gin_session` records: topics `/sim/gin_stand`, `/sim/moisture`, `/sim/plant`,
  `/sim/camera_event`, `/video/frame`, sequence metadata `synthetic: true`.
- `gin.mosaico export` adds one video item per session; its sidecar carries `synthetic_signals: true`, `signal_stats`
  and `events` (the anomaly windows), like the weld sidecars carry defects.
- `gin.curate` handles them like any video item; template captions say the signals are simulated and the footage archival.
- `gin.cosmos warm` adds **explain**: for each anomaly window, the Reasoner gets the clip plus the signal summary and
  is asked what happened and what an operator should check (`kind: "explain"` results), and what-ifs from session footage.
- `gin.run_pipeline` gains a `simulate` stage between `ingest` and `export` (ingest runs again for the new records).
- The copilot gains a **Gin replay** tab: pick a session, the real footage plays with synced signal plots, anomaly
  bands and a timeline strip (like the WeldWorld replay), event list with the Cosmos explanation, the real plastic
  frame shown at plastic events, and SIMULATED badges everywhere the signals appear.
