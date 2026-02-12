#!/usr/bin/env python3
"""
move_by_ckpt.py

Organize ComfyUI (and A1111) output images by the *checkpoint/model name* found in PNG metadata.

Commands:
  - detect <image>             : print detected model/checkpoint name (or fail)
  - move <images...>           : move each image into ./<model_name>/ (relative to CWD)
                                 (supports globs expanded by your shell)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from PIL import Image  # pillow
from PIL.PngImagePlugin import PngInfo


# ----------------------------
# Helpers
# ----------------------------

INVALID_FS_CHARS = r'<>:"/\|?*\x00-\x1F'
INVALID_FS_RE = re.compile(f"[{INVALID_FS_CHARS}]")
WHITESPACE_RE = re.compile(r"\s+")


def safe_name(name: str, max_len: int = 80) -> str:
    """
    Make a string safe for folder names across Windows/macOS/Linux.
    """
    name = name.strip()
    name = INVALID_FS_RE.sub("_", name)
    name = WHITESPACE_RE.sub(" ", name)
    name = name.strip(" .")
    if not name:
        name = "unknown_model"
    if len(name) > max_len:
        name = name[:max_len].rstrip(" .")
    return name


def unique_path(path: Path) -> Path:
    """
    If path exists, append (1), (2) ... before suffix.
    """
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    i = 1
    while True:
        candidate = parent / f"{stem} ({i}){suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def load_png_text_chunks(img_path: Path) -> Dict[str, str]:
    """
    Read PNG textual metadata into a dict.
    Pillow exposes these in Image.info (tEXt / zTXt / iTXt).
    """
    try:
        with Image.open(img_path) as im:
            if im.format != "PNG":
                return {}
            info = im.info or {}
            # Keep only str values (text chunks)
            out: Dict[str, str] = {}
            for k, v in info.items():
                if isinstance(v, str):
                    out[k] = v
            return out
    except Exception:
        return {}


def try_parse_json(s: str) -> Optional[Any]:
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


# ----------------------------
# Detect logic (2 ways):
# 1) A1111: "parameters" chunk contains "Model:" or "Model hash:" etc.
# 2) ComfyUI: "prompt" (json) and "workflow" chunks; infer checkpoint from nodes.
# ----------------------------

A1111_MODEL_RE = re.compile(r"(?mi)^\s*Model\s*:\s*(.+?)\s*$")


def detect_from_a1111(chunks: Dict[str, str]) -> Optional[str]:
    """
    A1111 typically stores:
      - parameters: big text block with lines like "Model: xxx"
    """
    params = chunks.get("parameters") or chunks.get("Parameters")
    if not params:
        return None

    m = A1111_MODEL_RE.search(params)
    if not m:
        return None

    model = m.group(1).strip()
    # User asked: remove all ".safetensors"
    model = re.sub(r"\.safetensors\s*$", "", model, flags=re.IGNORECASE)
    return model or None


def normalize_ckpt_value(v: Any) -> Optional[str]:
    """
    Normalize a checkpoint/model value from ComfyUI prompt/workflow JSON.
    Commonly a filename like "something.safetensors" or a path.
    """
    if v is None:
        return None
    if isinstance(v, (int, float, bool)):
        return None
    if not isinstance(v, str):
        return None

    s = v.strip()
    if not s:
        return None

    # If it's a path, keep only last component
    s = s.replace("\\", "/")
    s = s.split("/")[-1].strip()

    # remove .safetensors always
    s = re.sub(r"\.safetensors\s*$", "", s, flags=re.IGNORECASE)

    return s or None


# Common field names we’ll try in ComfyUI JSON inputs
CKPT_KEYS = {
    "ckpt_name",
    "checkpoint",
    "checkpoint_name",
    "model",
    "model_name",
    "base_model",
    "unet_name",
    "diffusion_model",
    "diffusion_model_name",
}


def detect_from_comfyui_prompt_json(prompt_obj: Any) -> Optional[str]:
    """
    ComfyUI 'prompt' chunk is typically JSON of nodes:
      {
        "3": {"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"..."}},
        ...
      }
    We'll look for any node inputs with known keys, and prefer those coming from
    checkpoint loader type nodes.
    """
    if not isinstance(prompt_obj, dict):
        return None

    best: Optional[str] = None

    # Prefer checkpoint loader nodes if found
    preferred_class_types = {
        "CheckpointLoaderSimple",
        "CheckpointLoader",
        "UNETLoader",
        "UNETLoaderGGUF",
        "CheckpointLoaderGGUF",
    }

    # First pass: preferred nodes
    for _, node in prompt_obj.items():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if class_type in preferred_class_types and isinstance(inputs, dict):
            for k in CKPT_KEYS:
                if k in inputs:
                    val = normalize_ckpt_value(inputs.get(k))
                    if val:
                        return val  # strongest signal

    # Second pass: any node with known keys
    for _, node in prompt_obj.items():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for k in CKPT_KEYS:
            if k in inputs:
                val = normalize_ckpt_value(inputs.get(k))
                if val:
                    best = best or val

    return best


def detect_from_comfyui_workflow_json(workflow_obj: Any) -> Optional[str]:
    """
    Some ComfyUI variants store 'workflow' JSON which may contain nodes with
    'type'/'class_type' and 'widgets_values' etc.
    We'll try a few patterns.
    """
    if not isinstance(workflow_obj, dict):
        return None

    nodes = workflow_obj.get("nodes")
    if not isinstance(nodes, list):
        return None

    # Heuristics:
    # - node.get("type") or node.get("class_type") includes CheckpointLoader...
    # - node.get("widgets_values") contains ckpt name at some index
    preferred_type_hints = ("CheckpointLoader", "UNETLoader")

    # Preferred nodes first
    for node in nodes:
        if not isinstance(node, dict):
            continue
        t = str(node.get("type") or node.get("class_type") or "")
        if any(h in t for h in preferred_type_hints):
            # Try explicit properties
            for key in ("ckpt_name", "checkpoint", "model", "model_name"):
                if key in node:
                    val = normalize_ckpt_value(node.get(key))
                    if val:
                        return val
            # Try widgets_values
            wv = node.get("widgets_values")
            if isinstance(wv, list):
                # look for any string that ends with safetensors or looks like a model file
                for item in wv:
                    val = normalize_ckpt_value(item)
                    if val:
                        return val

    # Any nodes fallback
    for node in nodes:
        if not isinstance(node, dict):
            continue
        # widgets_values fallback
        wv = node.get("widgets_values")
        if isinstance(wv, list):
            for item in wv:
                val = normalize_ckpt_value(item)
                if val:
                    return val

    return None


def detect_model(img_path: Path) -> Optional[str]:
    chunks = load_png_text_chunks(img_path)
    if not chunks:
        return None

    # 1) A1111
    model = detect_from_a1111(chunks)
    if model:
        return model

    # 2) ComfyUI: try "prompt" then "workflow"
    prompt_raw = chunks.get("prompt")
    if prompt_raw:
        prompt_obj = try_parse_json(prompt_raw)
        model = detect_from_comfyui_prompt_json(prompt_obj)
        if model:
            return model

    workflow_raw = chunks.get("workflow")
    if workflow_raw:
        workflow_obj = try_parse_json(workflow_raw)
        model = detect_from_comfyui_workflow_json(workflow_obj)
        if model:
            return model

    # Some tools store JSON under other keys; scan any json-ish chunk as fallback
    for k, v in chunks.items():
        if k.lower() in {"prompt", "workflow", "parameters"}:
            continue
        if not isinstance(v, str):
            continue
        vv = v.strip()
        if vv.startswith("{") and vv.endswith("}"):
            obj = try_parse_json(vv)
            if obj is None:
                continue
            # Try as prompt-like
            model = detect_from_comfyui_prompt_json(obj)
            if model:
                return model
            # Try as workflow-like
            model = detect_from_comfyui_workflow_json(obj)
            if model:
                return model

    return None


# ----------------------------
# Commands
# ----------------------------

def cmd_detect(image: Path) -> int:
    model = detect_model(image)
    if not model:
        print(f"FAIL: no model detected -> {image.name}", file=sys.stderr)
        return 2
    print(model)
    return 0


def cmd_move(images: list[Path], dry_run: bool = False) -> int:
    rc = 0
    for img in images:
        if not img.exists():
            print(f"SKIP: {img} not found", file=sys.stderr)
            rc = 1
            continue

        model = detect_model(img)
        if not model:
            print(f"FAIL: no model detected -> {img.name}", file=sys.stderr)
            rc = 1
            continue

        folder = Path(safe_name(model))
        target_dir = folder
        target_path = unique_path(target_dir / img.name)

        if dry_run:
            print(f"DRY: {img} -> {target_path}")
            continue

        target_dir.mkdir(parents=True, exist_ok=True)
        img.rename(target_path)
        print(f"OK: {img.name} -> {target_path}")

    return rc


# ----------------------------
# CLI
# ----------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="move_by_ckpt.py")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_detect = sub.add_parser("detect", help="Detect model/checkpoint from one image")
    p_detect.add_argument("image", type=Path)

    p_move = sub.add_parser("move", help="Move one or more images into ./<model_name>/")
    p_move.add_argument("images", nargs="+", type=Path)  # accept many
    p_move.add_argument("--dry-run", action="store_true", help="Print actions without moving files")

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "detect":
        return cmd_detect(args.image)

    if args.cmd == "move":
        return cmd_move(args.images, dry_run=args.dry_run)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
