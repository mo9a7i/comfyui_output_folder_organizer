# comfyui_output_folder_organizer

A simple Python CLI tool that organizes **ComfyUI** and **Automatic1111** output images by reading embedded PNG metadata and grouping images by the model or checkpoint used.

If you're starting to learn ComfyUI like me, your `output` folder will be messy very quickly. This tool should help you tiddy up the `output` folder quickly.

## Features

- Works with **ComfyUI** and **A1111** PNG metadata
- Detects model / checkpoint / UNet automatically
- Strips `.safetensors` and path prefixes
- No external dependencies (standard library only)
- Safe file moving (no overwrites)

## Requirements

- Python **3.9+**

## Usage

Detect model/checkpoint:

```bash
cd C:/your_comfyui_documents_path/output
python move_by_ckpt.py detect ComfyUI_00000.png
````

Move a single image:

```bash
cd C:/your_comfyui_documents_path/output
python move_by_ckpt.py move ComfyUI_00000.png
```

Move all PNGs in the folder:

```bash
cd C:/your_comfyui_documents_path/output
python move_by_ckpt.py move *.png
```

## Result

```text
zimage_model/ComfyUI_00000.png
```

## Notes

* Supports both **ComfyUI workflow JSON** and **A1111 parameters**
* Images without detectable metadata are skipped

---

Minimal, fast, and designed for real-world ComfyUI output folders.