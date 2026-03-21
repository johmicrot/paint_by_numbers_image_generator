# Paint-by-Numbers Generator

Converts a photo into a numbered, segmented paint-by-numbers image ready for printing.

---

## Setup

```bash
pip install -r requirements.txt
```

Or install as a package (enables the `paint-by-numbers` command):

```bash
pip install -e .
```

---

## Quick Start

```bash
# Run as a module
python -m paint_by_numbers --input images/my_photo.jpg --save

# Or if installed as a package
paint-by-numbers --input images/my_photo.jpg --save
```

---

## Project Structure

```
paint_by_numbers/           # Core Python package
├── __init__.py
├── __main__.py             # python -m paint_by_numbers
├── cli.py                  # CLI argument parsing and grid-search loop
├── pipeline.py             # Single-config pipeline orchestration
├── segmentation.py         # Felzenszwalb segmentation + merging
├── color_reduction.py      # KMeans colour quantisation (skin-tone aware)
├── postprocessing.py       # Morphology: connectivity, thickness, hole fill
├── labeling.py             # Draws numbered labels onto output images
├── palette.py              # Colour palette PNG + CSV generation
├── utils.py                # Timer, formatting, colour averaging helpers
tools/                      # Standalone CLI scripts
├── divider.py              # Split output into A4 printable pages
├── square_drawer.py        # 1cm grid overlay for 70x100cm canvas
├── explore_gridsearch.py   # Streamlit app to browse grid-search results
```

---

## Parameters

### `python -m paint_by_numbers`

All list parameters accept one or more space-separated values; every combination is run.

| Parameter | Default | Description |
|---|---|---|
| `--input` | `images/input.jpg` | Path to the source image. |
| `--outdir` | `results/GS1-zoom-{current_zoom}` | Output folder template. |
| `--prezoom` | `3` | Pre-zoom factor(s). |
| `--scale` | `5` | Felzenszwalb `scale` parameter(s). Higher = larger, fewer segments. |
| `--sigma_values` | `0 1 2` | Gaussian blur sigma(s) before segmentation. |
| `--threshold` | `1 10` | RAG merge threshold(s). |
| `--min_size_factor` | `0.000001 10 100` | Minimum segment size (fraction or absolute). |
| `--colors` | `50` | Number of palette colours (KMeans clusters). |
| `--min_thickness` | `3` | Minimum segment width in pixels. |
| `--border` | `50,50,50` | RGB boundary colour between segments. |
| `--label_scale_factor` | `2` | Upscale factor for labeled output. |
| `--save` | off | Save all intermediate files (palette, labels, .npy). |
| `--debug` | off | Enable verbose debug logging. |
| `--preview` | off | Crop a small region before processing for fast parameter tuning. |
| `--preview_crop` | `0.2` | Fraction of image area to keep in preview mode (0.2 = 20%). |
| `--preview_center` | `0.5,0.33` | Center of preview crop as `X,Y` fractions. Default is center of top third. |

### Preview Mode

Use `--preview` to run the full pipeline on a small crop instead of the whole image. Great for quickly dialling in parameters before committing to a full run.

```bash
# Default: 20% area, centered on top-third (faces are usually there)
python -m paint_by_numbers --input photo.jpg --preview

# Larger crop, custom center point
python -m paint_by_numbers --input photo.jpg --preview --preview_crop 0.4 --preview_center 0.6,0.25
```

### `tools/divider.py` (standalone)

```bash
python tools/divider.py -i result.png -o output/pbn_print.png --overlap_mm 5 --border_px 50
```

### `tools/explore_gridsearch.py`

```bash
streamlit run tools/explore_gridsearch.py
```

---

## Typical Workflow

1. **Preview** -- Run with `--preview` to quickly test parameters on a small crop.
2. **Grid search** -- Run without `--preview` on the full image with your best parameter ranges.
3. **Browse results** -- Use the Streamlit explorer to compare outputs.
4. **Full save** -- Re-run with `--save` for your chosen parameters.
5. **Print prep** -- Run `tools/divider.py` to split into A4 pages.
