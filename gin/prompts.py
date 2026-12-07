"""Cosmos 3 prompts for GinWorld (docs/GIN.md section 5) and their strict-JSON parsers.

Reasoner
  * classify: one gin-stream camera frame -> ``{class, confidence, plastic_visible, notes}``
  * describe: one curated video clip -> ``{step, equipment, what_happens, safety_notes, era_note}``
  * explain:  one GinSim anomaly window: the overlapping curated clip (real archival footage) + a compact summary of
              the SIMULATED signals in the window and their baseline -> ``{what_happened, likely_cause,
              operator_checks[], confidence, note}``. The prompt says the signals are simulated and the footage
              was not recorded with them; the ground-truth anomaly type is never in the prompt.
The hand label is never put in a prompt: the camera/scene context is, the answer is not.

Generator
  ``gin_scene_prompt()`` builds the Cosmos3 JSON-upsampled prompt (same schema as
  ``worldmodels.prompts.weld_scene_prompt``: subjects, background_setting, lighting, aesthetics,
  cinematography, style_medium, actions, temporal_caption, resolution, duration, fps) for the
  gin scenes; ``WHAT_IF_JOBS`` / ``TRANSFER_JOBS`` are the warm-cache jobs, each conditioned on a
  real curated frame / clip picked by ``gin.cosmos``.

Parsers reuse ``worldmodels.parsing`` (``split_think``, ``extract_json``) and raise
:class:`GinParseError` when an answer cannot be used, so a real-but-unusable output is never
mistaken for a class.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from worldmodels.parsing import extract_json, split_think

PROMPT_VERSION = "gin-v1"

CLASSES = ("cotton", "plastic", "empty_tray", "hand")
STEPS = ("harvest", "module_building", "module_transport", "gin_feeding", "seed_cotton_cleaning", "ginning",
         "lint_cleaning", "bale_press", "warehouse", "other")


class GinParseError(ValueError):
    """The model answered, but not with a usable JSON object in the requested schema."""


# ================================================================== class labels
_CLASS_SYNONYMS = {
    "cotton": "cotton", "seed cotton": "cotton", "seed_cotton": "cotton", "clean cotton": "cotton",
    "cotton only": "cotton", "lint": "cotton",
    "plastic": "plastic", "plastic contamination": "plastic", "contaminated": "plastic", "contamination": "plastic",
    "plastic_cotton": "plastic", "module wrap": "plastic", "wrap": "plastic", "film": "plastic",
    "empty_tray": "empty_tray", "empty tray": "empty_tray", "empty-tray": "empty_tray", "empty": "empty_tray",
    "tray": "empty_tray", "no cotton": "empty_tray", "emptytray": "empty_tray",
    "hand": "hand", "hie": "hand", "hand in view": "hand", "hand_in_view": "hand", "hand-in-view": "hand",
    "hands": "hand", "arm": "hand", "glove": "hand", "person": "hand",
}


def norm_class(v: Any) -> Optional[str]:
    """Any spelling of a gin-camera class -> cotton|plastic|empty_tray|hand, or None.

    Accepts the dataset folder names (``Cotton``, ``Plastic``, ``Empty-Tray``, ``HIE``), the USDA model
    outputs (``COTTON``, ``PLASTIC``, ``EMPTY_TRAY``, ``HIE``; ``ND`` = not determined -> None) and model
    spellings. ``PLASTIC_COTTON`` (the USDA empty-tray model's "not empty") is not a 4-class answer -> None.
    """
    if v is None:
        return None
    s = str(v).strip().lower().replace("-", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" .")
    if not s or s in ("nd", "none", "null", "n/a", "na", "unknown", "plastic cotton"):
        return None
    if s.replace(" ", "_") in CLASSES:
        return s.replace(" ", "_")
    return _CLASS_SYNONYMS.get(s) or _CLASS_SYNONYMS.get(s.replace(" ", "_"))


# ================================================================== classify (Reasoner, image)
CLASSIFY_SYSTEM = """You are a cotton-ginning process engineer reviewing images from a plastic-contamination \
camera at a commercial U.S. cotton gin. The camera is fixed above the stream of seed cotton (cotton lint \
still on the seed, with some leaf, stem and bur trash) as it moves through the gin. Frames are 640x480 \
colour images; most are bright, low-contrast and slightly motion-blurred because the cotton is white and \
moving. Plastic contamination comes mostly from torn module wrap and covers (yellow, pink, green, blue, \
white or clear film), bags, twine and shreds; it is often small and partly buried in the cotton.
Classify what the image shows, be calibrated, and always answer with the requested JSON object only."""

CLASSIFY_SCHEMA_HINT = """{
  "class": "cotton" | "plastic" | "empty_tray" | "hand",
  "confidence": number 0.0-1.0,
  "plastic_visible": true | false,
  "notes": "one short sentence on the visual evidence"
}"""

CLASSIFY_TEXT = """Classify this frame from the gin-stream camera into exactly one class:
- "cotton": seed cotton (with normal leaf/stem/bur trash) and no plastic anywhere in view.
- "plastic": any piece of plastic (film, wrap, bag, twine, shreds) is visible, even a small one partly \
covered by cotton.
- "empty_tray": no seed cotton, or only a few scattered locks; the tray, belt or machine surface is what \
you see.
- "hand": a human hand, glove or arm is in view (this takes precedence over the other classes).
Set "plastic_visible" to whether you can see plastic, independently of the class. "confidence" is your \
probability that the class is right. Do not guess plastic from colour casts or trash: only report plastic \
you can actually see.

Answer with ONLY this JSON object, no other text:
""" + CLASSIFY_SCHEMA_HINT

CLASSIFY_RETRY_TEXT = ("Your previous answer could not be used. Look at the image again and reply with ONLY "
                       "the JSON object " + CLASSIFY_SCHEMA_HINT.replace("\n", " "))

CLASSIFY_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "class": {"type": "string", "enum": list(CLASSES)},
        "confidence": {"type": "number"},
        "plastic_visible": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": ["class", "confidence", "plastic_visible"],
}


def classify_messages(retry: bool = False) -> list[dict]:
    """OpenAI messages for one frame (the image is attached by ``worldmodels.reason.chat_meta``)."""
    return [{"role": "system", "content": CLASSIFY_SYSTEM},
            {"role": "user", "content": CLASSIFY_RETRY_TEXT if retry else CLASSIFY_TEXT}]


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        m = re.search(r"-?\d+(?:\.\d+)?", x)
        if m:
            v = float(m.group(0))
            return v / 100.0 if "%" in x else v
    return None


def _bool(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("true", "yes", "y", "1", "visible", "present"):
            return True
        if s in ("false", "no", "n", "0", "none", "not visible", "absent"):
            return False
    return None


def _answer_obj(text: str, reasoning: str = "") -> tuple[Any, str]:
    think, answer = split_think(text or "")
    obj = extract_json(answer) if answer else None
    if obj is None:
        obj = extract_json(text or "")
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        obj = obj[0]
    if not isinstance(obj, dict):
        raise GinParseError("no JSON object found in model output")
    return obj, (reasoning or think or "").strip()


def parse_classification(text: str, reasoning: str = "") -> dict:
    """Reasoner answer -> ``{class, confidence, plastic_visible, notes, reasoning, warnings}``.

    Raises :class:`GinParseError` when no JSON object or no recognisable class is found.
    """
    obj, think = _answer_obj(text, reasoning)
    low = {str(k).lower().strip(): v for k, v in obj.items()}
    raw_cls = low.get("class", low.get("label", low.get("category", low.get("classification"))))
    cls = norm_class(raw_cls)
    if cls is None:
        raise GinParseError(f"missing/invalid class: {raw_cls!r}")
    warnings: list[str] = []
    conf = _num(low.get("confidence", low.get("probability", low.get("score"))))
    if conf is None:
        warnings.append("missing confidence")
    else:
        if conf > 1.0:
            conf = conf / 100.0 if conf <= 100 else 1.0
        conf = round(min(1.0, max(0.0, conf)), 3)
    pv = _bool(low.get("plastic_visible", low.get("plastic")))
    if pv is None:
        pv = cls == "plastic"
        warnings.append("missing plastic_visible, derived from class")
    if cls == "plastic" and pv is False:
        warnings.append("class plastic but plastic_visible false")
    notes = low.get("notes", low.get("note", low.get("evidence", low.get("reason", ""))))
    if isinstance(notes, list):
        notes = "; ".join(str(n) for n in notes)
    return {"class": cls, "confidence": conf, "plastic_visible": bool(pv), "notes": str(notes or "").strip(),
            "reasoning": think, "warnings": warnings}


# ================================================================== describe (Reasoner, video)
DESCRIBE_SYSTEM = """You are a cotton-ginning engineer and safety officer annotating archive and field \
footage of the cotton chain: harvest, module building and transport, and the gin plant (feeding, seed-cotton \
cleaning and drying, gin stands, lint cleaning, bale press) up to the bale warehouse. Describe only what is \
visible in the clip; if something cannot be seen, say so instead of guessing. Old films are black-and-white \
and grainy; judge equipment by its shape and use. Always answer with the requested JSON object only."""

STEP_HELP = {
    "harvest": "picking cotton in the field (by hand or with pickers/strippers)",
    "module_building": "seed cotton unloaded into a module builder and compressed, modules covered",
    "module_transport": "modules, trailers or wagons moving seed cotton to the gin",
    "gin_feeding": "unloading wagons/modules into the gin: suction telescope, module feeder, feed control",
    "seed_cotton_cleaning": "dryers, cylinder cleaners, stick machines, extractors removing trash",
    "ginning": "gin stands: saws or rollers pulling lint off the seed",
    "lint_cleaning": "lint cleaners and condensers after the gin stand",
    "bale_press": "tramping and pressing lint into bales, wrapping and tying bales",
    "warehouse": "bale storage, sampling, weighing, hauling or selling bales",
    "other": "anything else (title cards, people, buildings, scenes not in this list)",
}

DESCRIBE_SCHEMA_HINT = """{
  "step": one of %s,
  "equipment": ["short names of machines / tools you can see"],
  "what_happens": "one or two sentences on what happens in the clip",
  "safety_notes": ["visible hazards or unsafe practices (exposed saws, belts, loose clothing, no guards ...); empty if none visible"],
  "era_note": "how this differs from (or matches) a modern U.S. gin or harvest, from what is visible"
}""" % (" | ".join(f'"{s}"' for s in STEPS))


def describe_text(context: Optional[dict] = None) -> str:
    """User text for one clip. ``context`` may carry ``title``, ``year``, ``color`` and the source's
    ``scene`` (a description of the WHOLE video, which the clip may not match)."""
    c = context or {}
    bits = []
    if c.get("title"):
        bits.append(f'The clip is a 5-second excerpt of "{c["title"]}"')
    if c.get("year"):
        bits.append(f"filmed in {c['year']}")
    if c.get("color") is not None:
        bits.append("in colour" if c["color"] else "in black and white")
    head = (", ".join(bits) + ".") if bits else "The clip is a 5-second excerpt of cotton-chain footage."
    if c.get("scene"):
        head += (f" The archive's description of the WHOLE video (not necessarily this excerpt): "
                 f"\"{c['scene']}\"")
    steps = "\n".join(f'- "{k}": {v}' for k, v in STEP_HELP.items())
    return (f"{head}\n\nWhich step of the cotton chain does this clip show? Steps:\n{steps}\n\n"
            "Answer with ONLY this JSON object, no other text:\n" + DESCRIBE_SCHEMA_HINT)


def describe_messages(context: Optional[dict] = None) -> list[dict]:
    return [{"role": "system", "content": DESCRIBE_SYSTEM}, {"role": "user", "content": describe_text(context)}]


_STEP_SYNONYMS = {
    "picking": "harvest", "harvesting": "harvest", "cotton picking": "harvest", "field": "harvest",
    "module": "module_building", "module builder": "module_building", "module building": "module_building",
    "stomper": "module_building", "module transport": "module_transport", "transport": "module_transport",
    "hauling": "module_transport", "wagon": "module_transport", "feeding": "gin_feeding",
    "module feeder": "gin_feeding", "suction": "gin_feeding", "unloading": "gin_feeding",
    "cleaning": "seed_cotton_cleaning", "seed cotton cleaning": "seed_cotton_cleaning", "drying": "seed_cotton_cleaning",
    "gin stand": "ginning", "gin": "ginning", "saw gin": "ginning", "roller gin": "ginning",
    "lint cleaner": "lint_cleaning", "lint cleaning": "lint_cleaning", "baling": "bale_press", "bale": "bale_press",
    "press": "bale_press", "bale press": "bale_press", "storage": "warehouse", "warehouse": "warehouse",
    "marketing": "warehouse", "sale": "warehouse",
}


def norm_step(v: Any) -> Optional[str]:
    s = re.sub(r"\s+", " ", str(v or "").strip().lower().replace("-", " ").replace("_", " ")).strip(" .")
    if not s:
        return None
    if s.replace(" ", "_") in STEPS:
        return s.replace(" ", "_")
    if s in _STEP_SYNONYMS:
        return _STEP_SYNONYMS[s]
    for k in sorted(_STEP_SYNONYMS, key=len, reverse=True):
        if k in s:
            return _STEP_SYNONYMS[k]
    return "other"


def _str_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [] if v.strip().lower() in ("", "none", "n/a", "none visible") else [v.strip()]
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return [str(v)]


def parse_description(text: str, reasoning: str = "") -> dict:
    """Reasoner answer -> ``{step, equipment[], what_happens, safety_notes[], era_note, reasoning, warnings}``."""
    obj, think = _answer_obj(text, reasoning)
    low = {str(k).lower().strip(): v for k, v in obj.items()}
    raw = low.get("step", low.get("stage", low.get("process_step")))
    step = norm_step(raw)
    if step is None:
        raise GinParseError(f"missing step: {raw!r}")
    warnings = [] if str(raw).strip().lower() in STEPS else [f"step {raw!r} normalised to {step}"]
    what = low.get("what_happens", low.get("description", low.get("summary", "")))
    return {"step": step, "equipment": _str_list(low.get("equipment")),
            "what_happens": str(what or "").strip(),
            "safety_notes": _str_list(low.get("safety_notes", low.get("safety"))),
            "era_note": str(low.get("era_note", low.get("era", "")) or "").strip(),
            "reasoning": think, "warnings": warnings}


# ================================================================== explain (Reasoner, GinSim anomaly window)
EXPLAIN_SYSTEM = """You are a cotton-gin process engineer helping a gin operator read plant sensor trends. You will see \
a short clip of ARCHIVAL gin footage and a summary of SENSOR SIGNALS. The signals are SIMULATED (generated for \
illustration by a gin simulator) and were NOT recorded with the footage: use the clip only to see what kind of \
machinery is involved, and base your explanation on the signal summary. Be concrete and calibrated, say when \
the data cannot tell, and always answer with the requested JSON object only."""

EXPLAIN_SCHEMA_HINT = """{
  "what_happened": "one or two sentences: what the signals show in the window, compared with the baseline",
  "likely_cause": "the most likely process cause in a saw-gin plant (choke, wet or over-dried cotton, plastic, \
running empty, lint-cleaner overload, sensor fault ...)",
  "operator_checks": ["2-5 short, concrete things an operator should check or do"],
  "confidence": number 0.0-1.0,
  "note": "one sentence; mention that the signals are simulated"
}"""

SIGNAL_HELP = {
    "gin_stand_load_pct": "gin-stand motor load, % of full load",
    "saw_rpm": "gin saw speed, rpm",
    "feeder_speed_pct": "gin-stand feeder speed, % of full speed",
    "seed_cotton_moisture_pct": "seed-cotton moisture before the gin stand, %",
    "lint_moisture_pct": "lint moisture after lint cleaning, %",
    "dryer_air_temp_f": "tower-dryer air temperature, degF",
    "lint_cleaner_rpm": "lint-cleaner saw speed, rpm",
    "lint_cleaner_amps": "lint-cleaner motor current, A",
    "fan_static_inwc": "conveying-fan static pressure, in. w.c.",
    "plant_power_kw": "plant electrical power, kW",
    "lint_flow_lb_min": "lint flow to the press, lb/min",
    "bale_count": "cumulative bale counter",
    "plastic_detected": "plastic-detection camera flag (0/1)",
    "air_knife_fired": "air-knife ejection command (0/1)",
}


def explain_text(summary: dict, context: Optional[dict] = None) -> str:
    """User text for one anomaly window. ``summary`` = ``gin.cosmos.window_summary`` output: ``{t_start, t_end,
    duration_s, baseline_window, signals: {name: {baseline, window_min, window_max, window_mean, t_extreme}},
    flags: {...}}``. ``context`` may carry the footage ``title``/``year``/``shows``."""
    c = context or {}
    lines = []
    for name, v in (summary.get("signals") or {}).items():
        lines.append(f"- {name} ({SIGNAL_HELP.get(name, '')}): baseline {v.get('baseline')}, in window min "
                     f"{v.get('window_min')} / mean {v.get('window_mean')} / max {v.get('window_max')}"
                     + (f", extreme at {v['t_extreme']} s" if v.get("t_extreme") is not None else ""))
    for name, v in (summary.get("flags") or {}).items():
        lines.append(f"- {name} ({SIGNAL_HELP.get(name, '')}): {v}")
    foot = (f'The clip is archival footage from "{c["title"]}"' + (f" ({c['year']})" if c.get("year") else "")
            + (f"; the footage window shows: {c['shows']}" if c.get("shows") else "") + ".") if c.get("title") else \
        "The clip is archival gin footage."
    return (f"{foot} It was NOT recorded with the signals below.\n\n"
            f"SIMULATED sensor signals of a saw-gin plant (10 Hz, for illustration), anomaly window "
            f"{summary.get('t_start')}-{summary.get('t_end')} s ({summary.get('duration_s')} s); baseline = "
            f"{summary.get('baseline_window')}:\n" + "\n".join(lines) +
            "\n\nExplain what happened in this window, the likely cause, and what the operator should check. "
            "Answer with ONLY this JSON object, no other text:\n" + EXPLAIN_SCHEMA_HINT)


def explain_messages(summary: dict, context: Optional[dict] = None) -> list[dict]:
    return [{"role": "system", "content": EXPLAIN_SYSTEM}, {"role": "user", "content": explain_text(summary, context)}]


def parse_explanation(text: str, reasoning: str = "") -> dict:
    """Reasoner answer -> ``{what_happened, likely_cause, operator_checks[], confidence, note, reasoning, warnings}``.
    Raises :class:`GinParseError` when there is no JSON object or neither what_happened nor likely_cause."""
    obj, think = _answer_obj(text, reasoning)
    low = {str(k).lower().strip(): v for k, v in obj.items()}
    what = str(low.get("what_happened", low.get("what happened", low.get("summary", low.get("description", "")))) or "").strip()
    cause = str(low.get("likely_cause", low.get("cause", low.get("root_cause", ""))) or "").strip()
    if not what and not cause:
        raise GinParseError("explanation has neither what_happened nor likely_cause")
    warnings: list[str] = []
    checks = _str_list(low.get("operator_checks", low.get("checks", low.get("actions", low.get("recommended_actions")))))
    if not checks:
        warnings.append("no operator_checks")
    conf = _num(low.get("confidence", low.get("probability")))
    if conf is None:
        warnings.append("missing confidence")
    else:
        if conf > 1.0:
            conf = conf / 100.0 if conf <= 100 else 1.0
        conf = round(min(1.0, max(0.0, conf)), 3)
    if not what:
        warnings.append("missing what_happened")
    if not cause:
        warnings.append("missing likely_cause")
    return {"what_happened": what, "likely_cause": cause, "operator_checks": checks, "confidence": conf,
            "note": str(low.get("note", low.get("notes", "")) or "").strip(), "reasoning": think, "warnings": warnings}


# ================================================================== Curator caption prompt (cosmos3 captioner)
GIN_CURATOR_CAPTION_PROMPT = (
    "Describe this cotton-chain video clip for a training dataset in 2-4 factual sentences: which step it "
    "shows (harvest, module building, module transport, gin feeding, seed-cotton cleaning, ginning, lint "
    "cleaning, bale press, warehouse), the machines and people visible, what moves and changes, the camera "
    "view, and whether the footage is black-and-white archive film or modern colour video. Mention any "
    "visible plastic (module wrap, covers, bags). Do not guess what is not visible.")


# ================================================================== Generator prompts
GIN_SCENES: dict[str, dict] = {
    "gin_camera": {
        "background": ("Inside a commercial cotton gin: a stream of fluffy white seed cotton with small leaf and "
                       "stem trash moving under a fixed inspection camera, lit by bright LED panels."),
        "subject": "Seed cotton tumbling past an overhead plastic-detection camera in a cotton gin",
        "camera": {"camera_motion": "Static, camera fixed above the cotton stream", "framing": "Close-up filling the frame with cotton",
                   "camera_angle": "Top-down", "depth_of_field": "Medium", "focus": "Sharp on the cotton surface",
                   "lens_focal_length": "Industrial machine-vision camera, 4:3"},
        "lighting": "Bright, even LED illumination; white cotton close to overexposure",
        "style": "Realistic machine-vision camera footage, slight motion blur, low contrast",
        "context": "Plastic-contamination monitoring in a U.S. cotton gin (USDA-ARS camera system)",
        "colors": "White and cream cotton, brown trash specks",
    },
    "module_builder": {
        "background": ("A cotton field edge at harvest time: a module builder (stomper) with a hydraulic tramper, "
                       "basket cotton pickers unloading seed cotton, a finished module under a tarp, Texas sky."),
        "subject": "A cotton module builder compressing freshly picked seed cotton into a module",
        "camera": {"camera_motion": "Static tripod shot", "framing": "Medium-wide shot of the module builder",
                   "camera_angle": "Eye level, side view", "depth_of_field": "Deep", "focus": "Sharp on the module builder",
                   "lens_focal_length": "35mm equivalent"},
        "lighting": "Natural daylight, late-summer sun",
        "style": "Realistic documentary video, 1080p colour",
        "context": "Cotton harvest and module building, south Texas (USDA NRCS footage)",
        "colors": "White cotton, yellow and green machinery, blue sky, brown soil",
    },
    "gin_stand_archive": {
        "background": ("The gin-stand floor of an early-20th-century cotton gin: a row of saw gin stands with belts and "
                       "line shafts, seed cotton fed from above, lint blown to the condenser, workers in hats."),
        "subject": "A saw gin stand separating cotton lint from the seed",
        "camera": {"camera_motion": "Static", "framing": "Medium shot of the gin stand and the worker",
                   "camera_angle": "Eye level", "depth_of_field": "Medium", "focus": "Sharp on the saws",
                   "lens_focal_length": "Period film camera"},
        "lighting": "Dim interior with daylight from windows",
        "style": "Black-and-white silent archive film, grain and flicker",
        "context": "Cotton ginning in the United States, 1919-1948 educational films",
        "colors": "Monochrome greys",
    },
    "modern_gin": {
        "background": ("The gin-stand floor of a modern high-capacity U.S. cotton gin: enclosed stainless and "
                       "painted saw gin stands with guards and feeders, lint ducts, LED lighting, clean concrete floor."),
        "subject": "A modern enclosed saw gin stand processing seed cotton",
        "camera": {"camera_motion": "Static", "framing": "Medium shot of the gin stand",
                   "camera_angle": "Eye level", "depth_of_field": "Medium", "focus": "Sharp on the gin stand",
                   "lens_focal_length": "35mm equivalent"},
        "lighting": "Bright even LED industrial lighting",
        "style": "Realistic modern colour industrial video",
        "context": "A modern U.S. cotton gin plant",
        "colors": "Painted steel, white cotton, safety yellow guards",
    },
}


def gin_scene_prompt(description: str, *, scene: str = "gin_camera", seconds: float = 5.0, fps: float = 24.0,
                     width: int = 832, height: int = 480, appearance: str = "", state_changes: str = "",
                     for_transfer: bool = False, style_override: Optional[str] = None,
                     background_override: Optional[str] = None) -> dict:
    """Cosmos3 JSON-style prompt for a gin scene (``scene`` in :data:`GIN_SCENES`)."""
    sc = GIN_SCENES[scene]
    subject = {
        "description": f"{sc['subject']}. {description}".strip(),
        "appearance_details": appearance or sc["colors"],
        "relationship": "Part of the cotton chain from field to bale",
        "location": "Centre of frame",
        "relative_size": "Large within frame",
        "orientation": "As in the conditioning frame",
        "pose": "Machinery running",
        "action": description,
        "state_changes": state_changes or description,
        "number_of_subjects": 1,
    }
    prompt = {
        "subjects": [subject],
        "background_setting": background_override or sc["background"],
        "lighting": {"conditions": sc["lighting"], "direction": "As in the conditioning frame",
                     "shadows": "Natural", "illumination_effect": sc["lighting"]},
        "aesthetics": {"composition": "Same framing as the conditioning frame", "color_scheme": sc["colors"],
                       "mood_atmosphere": "Industrial, documentary"},
        "cinematography": dict(sc["camera"]),
        "style_medium": "Live-action video",
        "artistic_style": style_override or sc["style"],
        "context": sc["context"],
        "actions": [{"time": f"0:00-0:{int(round(seconds)):02d}", "description": description}],
        "temporal_caption": description,
        "resolution": {"W": int(width), "H": int(height)},
        "aspect_ratio": "16,9" if abs(width / height - 16 / 9) < 0.05 else ("4,3" if abs(width / height - 4 / 3) < 0.05
                                                                             else f"{width},{height}"),
        "duration": f"{int(round(seconds))}s",
        "fps": fps,
    }
    if for_transfer:
        prompt["context"] += "; photoreal rendering that follows the structure of the provided control video exactly"
    return prompt


# Warm-cache jobs. ``frame`` says which real curated item conditions the job (gin.cosmos picks it):
#   kind=image  -> a kept gin-camera frame with this hand label
#   source/seq  -> a kept video clip from this source (preferred sequences first), middle frame
#   step        -> a kept film clip whose real Cosmos description has this step (else --gin-stand-clip)
WHAT_IF_JOBS: list[dict] = [
    {"id": "module_wrap_tear", "title": "Torn module wrap goes into the module",
     "scene": "module_builder", "frame": {"source": "usda_nrcs_harvest_2020",
                                           "prefer_seq": ["VID_NRCS_1127", "VID_NRCS_1119", "VID_NRCS_2035", "VID_NRCS_1077"]},
     "description": ("A strip of torn yellow plastic module wrap blows across the module builder, lands on the "
                     "freshly dumped seed cotton and is tramped down into the module with the cotton."),
     "appearance": "A bright yellow, wind-torn strip of polyethylene module wrap against the white cotton",
     "seconds": 5, "seed": 0},
    {"id": "plastic_strip_in_stream", "title": "A plastic strip enters the gin stream",
     "scene": "gin_camera", "frame": {"kind": "image", "true_class": "cotton"}, "resolution": "736x544",
     "description": ("A thin strip of yellow plastic film tumbles into view with the seed cotton, partly buried in "
                     "the lint, and moves across the frame with the cotton stream."),
     "appearance": "A narrow, crumpled yellow plastic strip, partly covered by white cotton locks",
     "seconds": 5, "seed": 0},
    {"id": "gin_stand_modern", "title": "The archive gin stand as a modern gin plant",
     "scene": "modern_gin", "frame": {"step": "ginning", "sources": ["usda_film_1919", "hoefler_film_1948"]},
     "description": ("The same gin stand and room, restaged as a modern high-capacity gin plant in colour: enclosed, "
                     "guarded gin stands, automatic feeders, lint ducts and bright LED lighting, while seed cotton "
                     "keeps flowing into the stand."),
     "seconds": 5, "seed": 0},
]

TRANSFER_JOBS: list[dict] = [
    {"id": "gin_stand_modern_transfer", "title": "Archive gin-stand footage re-rendered as a modern gin (edge control)",
     "scene": "modern_gin", "clip": {"step": "ginning", "sources": ["usda_film_1919", "hoefler_film_1948"]},
     "kinds": ["edge"],
     "description": ("Photoreal modern colour footage of a cotton gin stand floor with the same layout and motion as "
                     "the control video: painted steel machinery, guards, white seed cotton, LED lighting."),
     "seed": 0},
]
