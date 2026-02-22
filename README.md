# Paint-by-Numbers Generator

Converts a photo into a numbered, segmented paint-by-numbers image ready for printing.

---

## Quick start

```bash
pip install numpy scikit-image scikit-learn scipy pillow imageio opencv-python streamlit pandas
python main.py --input images/my_photo.jpg --save True
```

---

## Files

| File | Purpose |
|---|---|
| `main.py` | CLI entry point. Parses args and runs the parameter grid search. |
| `runner.py` | Single-config pipeline: segment → colour-reduce → post-process → label. |
| `main_utils.py` | Shared helpers: segmentation ops, morphology, colour averaging, logging. |
| `color_reduction.py` | KMeans colour quantisation (skin-tone aware). |
| `segmentation.py` | Fast segment merging via connected-component labeling. |
| `labeling.py` | Draws numbered labels onto the output image. |
| `palette.py` | Generates a colour-palette PNG + CSV. |
| `divider.py` | Splits the final image into A4-sized printable pages. |
| `square_drawer.py` | Overlays a 1 cm grid for a 70 × 100 cm canvas. |
| `explore_gridsearch.py` | Streamlit app for browsing and filtering grid-search results. |

---

## Parameters

### `main.py`

All list parameters accept one or more space-separated values; every combination is run.

| Parameter | Default | Description |
|---|---|---|
| `--input` | `images/…jpg` | Path to the source image. |
| `--outdir` | `results-try4/GS1-zoom-{current_zoom}` | Output folder template. `{current_zoom}` is replaced per zoom level. |
| `--prezoom` | `4` | Pre-zoom factor(s). `2` doubles linear resolution (4× pixels). Higher zoom = more segment detail but much slower. |
| `--scale` | `5` | Felzenszwalb `scale` parameter(s). Higher → larger, fewer segments. |
| `--sigma_values` | `0 1 2` | Gaussian blur sigma(s) applied before segmentation. Higher → smoother edges. |
| `--threshold` | `1 10` | RAG merge threshold(s). Higher → more regions merged together. |
| `--min_size_factor` | `0.000001 10 100` | Minimum segment size. Values `< 1` are a fraction of image pixels; values `≥ 1` are absolute pixel counts. |
| `--colors` | `50` | Number of palette colours (KMeans clusters). |
| `--min_thickness` | `3` | Minimum segment width in pixels. Thinner sections are absorbed by neighbours. |
| `--border` | `50,50,50` | RGB colour of the boundary lines drawn between segments. |
| `--label_scale_factor` | `2` | Upscale factor when rendering the numbered label image. |
| `--save` | `False` | When `True`, saves all intermediate files (simplified image, `.npy` arrays, palette, labeled output). When `False`, only the KMeans preview PNG is written — much faster for grid search. |

### `explore_gridsearch.py`

Interactive Streamlit app for browsing grid-search results. Displays images in a 3-column grid with sidebar sliders to filter by any parameter.

```bash
streamlit run explore_gridsearch.py
```

Then open `http://localhost:8501` in your browser. Use the sidebar to set the results directory and filter by zoom, scale, sigma, threshold, min size, and colour count.

### `divider.py` (standalone)

Splits a finished PBN image into overlapping A4 pages for printing.

```bash
python divider.py -i result.png -o output/pbn_print.png \
    --overlap_mm 5 --border_px 50
```

| Parameter | Default | Description |
|---|---|---|
| `--target_width` | `700` | Reference canvas width in mm (used for scaling). |
| `--target_height` | `1000` | Reference canvas height in mm. |
| `--a4_width_mm` | `210` | A4 page width in mm. |
| `--a4_height_mm` | `297` | A4 page height in mm. |
| `--overlap_mm` | `5` | Overlap between pages in mm (helps alignment when assembling prints). |
| `--border_px` | `50` | White padding (px) added around the image before splitting. |

---

## Typical workflow

1. **Grid search** — Run `main.py` with multiple parameter values to find the best look.
2. **Browse results** — Run `streamlit run explore_gridsearch.py` and filter interactively.
3. **Full save** — Re-run `main.py` with `--save True` for your chosen parameters.
4. **Print prep** — Run `divider.py` to split into A4 pages.
5. *(Optional)* `square_drawer.py` — Preview a 1 cm grid overlay for the 70 × 100 cm canvas.