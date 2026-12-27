# Paint-by-Numbers Generator

Converts a photo into a numbered, outlined paint-by-numbers sheet (PNG and SVG), plus a colour sheet listing every paint number.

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

Outputs land in `results/GS1/runs/<params>/`.

---

## How it works

1. **Edge-preserving smoothing** (mean shift). Flattens texture, noise and JPEG block artefacts into locally constant patches while keeping real edges. This is what stops region boundaries from following noise. Big photos are smoothed at `--work_width` and upsampled, so this step takes a few seconds regardless of input size.
2. **Palette fit + quantisation.** KMeans in CIELAB on the smoothed image. Any two palette colours closer than `--min_palette_delta_e` are merged, since a painter could not tell them apart, and the freed slot is re-spent by splitting the cluster with the largest colour error. Every pixel is then assigned its nearest palette colour. The palette is sorted dark to light. Pixels inside a `--focus` box count `--focus_weight` times in this step, which moves paints from the background to the subject.
3. **Graph-cut relabelling.** Nearest-colour assignment decides each pixel on its own, so textured areas come out as speckle. A graph cut (Potts model, alpha-expansion) re-chooses the labels to minimise colour error plus `--gc_lambda` per pixel of region boundary. Speckle whose colour gain is smaller than its boundary cost dissolves into its surroundings, wiggly edges straighten, and real colour edges stay put.
4. **Region cleanup.** Boundaries are rounded off, parts narrower than `--min_width_mm` are reassigned, and every region smaller than a `--min_size_mm` square is merged into the adjacent region with the closest colour. Both limits are millimetres on the printed sheet, converted using the print width, so every remaining region is big enough to paint at the size you print. Inside a `--focus` box the smaller `--focus_min_size_mm` and `--focus_min_width_mm` apply instead, so eyes and noses keep their shape.
5. **Sheet generation** (with `--save`). Each region's outline is traced as a simplified polygon, its number is placed at the point farthest from any edge and sized to fit. A region too small for a 2 mm number gets the largest number down to `--small_number_mm` whose text fits inside it, placed where it fits best. The result is written as labeled PNGs and SVGs.

**Optional colour boost.** With `--saturation`, `--contrast` or `--brightness` the photo is adjusted before step 1, and every step above then works from the adjusted photo. See [Colour boost](#colour-boost).

**Optional paint set.** With `--paint_set` every palette colour of step 2 is replaced by the closest colour the tubes of that set can mix, and the colour sheet shows the recipe. See [Mixing recipes](#mixing-recipes).

Labels on the sheet match the colour sheet. By default every paint has one character, because one character fits a small region where a two-digit number does not: 1 to 9, then capital letters, then lower-case letters. Look-alikes such as I and O and the widest letters such as M and W are left out, which gives 40 labels; paints beyond that keep their number. `--labels numbers` gives 1, 2, 3, ... instead.

---

## Project Structure

```
paint_by_numbers/           # Core Python package
├── __main__.py             # python -m paint_by_numbers
├── cli.py                  # CLI argument parsing and grid-search loop
├── pipeline.py             # Single-config pipeline orchestration
├── adjust.py               # Optional saturation, contrast and brightness boost of the photo
├── smoothing.py            # Mean-shift edge-preserving smoothing
├── focus.py                # Focus boxes around the subject
├── color_reduction.py      # KMeans palette fit (optional focus / skin boost) + quantisation
├── regions.py              # Boundary smoothing, min width, small-region absorption
├── labeling.py             # Outline tracing, number placement, labeled PNGs
├── svg_export.py           # Outline / colour SVG sheets
├── palette.py              # Colour sheet PNG + CSV
├── mixing.py               # Paint mixing: colour of a mix of tubes, recipe for a colour
├── paint_sets/             # One file per paint set: absorption and scattering of every tube
├── fidelity.py             # Colour error score + heatmap versus the photo
├── utils.py                # Timer, formatting, font loading
tools/                      # Standalone CLI scripts
├── divider.py              # Split output into A4 printable pages
├── square_drawer.py        # 1cm grid overlay for 70x100cm canvas
├── explore_gridsearch.py   # Streamlit app to browse grid-search results
├── fit_paint_set.py        # Fit a paint set file to mixes of known colour
├── paint_data/             # Those mixes, one file per paint set
```

---

## Parameters

### `python -m paint_by_numbers`

Grid parameters accept one or more space-separated values; every combination is run.

| Parameter | Default | Grid | Description |
|---|---|---|---|
| `--input` | `images/crete.jpg` | | Path to the source image. |
| `--outdir` | `results/GS1` | | Output folder. Each run goes in `<outdir>/runs/<params>/`. |
| `--colors` | `50` | yes | Number of palette colours (2 to 255). |
| `--smooth` | `22` | yes | Mean-shift colour radius. Higher merges more texture into flat patches; `0` disables smoothing. Try 10 to 40. |
| `--min_size_mm` | `10` | yes | Smallest region on the printed sheet, as the side of a square of equal area in mm. Smaller regions are merged into their closest-coloured neighbour. |
| `--gc_lambda` | `8` | yes | Graph-cut boundary cost in delta E per boundary pixel. Higher dissolves more speckle and straightens edges; `0` disables the graph cut. Try 4 to 16. |
| `--boundary_sigma` | `1.5` | yes | Blur radius (px) used to round off region edges. `0` disables. |
| `--min_width_mm` | `2` | yes | Narrowest part of any region on the printed sheet, in mm. Narrower parts are reassigned to the nearest neighbour. |
| `--saturation` | `1` | yes | Saturation boost of the photo before anything else. `1` leaves it unchanged; try 1.2 to 1.5. |
| `--contrast` | `1` | yes | Contrast boost of the photo before anything else: light tones get lighter and dark tones darker, black and white stay in place. `1` leaves it unchanged; try 1.1 to 1.3. |
| `--brightness` | `1` | yes | Brightness boost of the photo before anything else: everything between black and white gets lighter, mid tones the most. `1` leaves it unchanged; try 1.15 to 1.3. |
| `--focus_weight` | `8` | yes | How many times a pixel inside `--focus` counts when the palette is chosen. `1` has no effect. Ignored without `--focus`. |
| `--focus_min_size_mm` | `2` | yes | Smallest region inside the `--focus` boxes, in mm. Never larger than `--min_size_mm`. |
| `--focus_min_width_mm` | `1` | yes | Narrowest part of any region inside the `--focus` boxes, in mm. Never larger than `--min_width_mm`. |
| `--spatial_radius` | auto (1% of working width) | | Mean-shift spatial window in px. Larger is flatter and slower. |
| `--work_width` | `1400` | | Smoothing runs at this width when the photo is wider, then the flat result is upsampled. Keeps run time bounded on big photos. `0` forces full resolution. |
| `--gc_cycles` | `1` | | Graph-cut passes over the palette. The first pass does nearly all the work; a second changes well under 1% of pixels. |
| `--min_palette_delta_e` | `4.0` | | Minimum CIEDE2000 distance between any two palette colours. Closer pairs are merged and re-spent where the error is largest. If the image has fewer distinguishable colours than `--colors`, the palette comes out shorter. `0` disables. |
| `--focus` | | | One or more boxes around the subject as `X0,Y0,X1,Y1` (left, top, right, bottom), in fractions of the full image or in pixels. Without it the palette is unweighted. |
| `--skin-boost` | off | | Oversample light skin tones and seed skin colours into the palette. Use for portraits. |
| `--label_scale_factor` | `2` | | Upscale factor for the labeled PNGs. |
| `--labels` | `letters` | | `letters`: one character per paint (1 to 9, then letters). `numbers`: 1, 2, 3, ... The colour sheet shows the same labels. |
| `--paint_set` | | | Limit the paints to colours a set of tubes can mix and print a recipe per paint on the colour sheet. Available: `golden-intro-6` (Golden Heavy Body intro set of 6). Without it any colour is allowed and there are no recipes. |
| `--small_number_mm` | `1.3` | | Smallest number height. A region too small for a 2 mm number gets the largest size down to this one that fits inside it. `0` restores the old rule: every number at least 2 mm, and none in regions under 2 mm across. |
| `--border` | `50,50,50` | | RGB outline colour. |
| `--print_width_cm` | `70` | | Width of the printed sheet. Sets the pixels-per-mm scale that the `_mm` parameters, the number sizes and the SVG page size are derived from. |
| `--paper` | | | Paper preset (`a5` to `a0`, `letter`, `tabloid`) that sets the print width from the image orientation: a portrait photo fills the short side. Overrides `--print_width_cm`. |
| `--seed` | `0` | | Random seed for palette fitting. Same seed, same palette. |
| `--save` | off | | Write the colour sheet, labeled PNGs and SVGs. Without it only the quantised preview is written. |
| `--debug` | off | | Verbose logging plus the smoothed, raw-quantised, graph-cut and palette-joins images. |
| `--no-cache` | off | | Recompute even if this configuration's results already exist. |
| `--grid-crop` | off | | Process only the centre of the image, preserving aspect ratio. `0.25` keeps the centre 25% of the area. |
| `--preview` | off | | Process a small square crop at a chosen point. |
| `--preview_crop` | `0.2` | | Fraction of image area kept by `--preview`. |
| `--preview_center` | `0.5,0.33` | | Centre of the preview crop as `X,Y` fractions. |

### Print size and paintability

Everything that decides whether a region can be painted is set in millimetres on the printed sheet and converted to pixels for each run: `--min_size_mm`, `--min_width_mm`, the number height (2 to 7 mm, down to `--small_number_mm` where a region is too small for that) and the outline width (0.2 mm). The scale is pixels per mm = image width / print width, from `--print_width_cm` or `--paper`. The same photo at `--paper a4` therefore gets far fewer, larger regions than at 70 cm, because a 10 mm patch covers many more pixels on A4. Each run's stats record `px_per_mm` and the pixel values used, the summary reports region sizes in mm, and the run name ends in `pw<cm>` so runs at different print sizes never collide. Crops (`--grid-crop`, `--preview`) keep the full image's scale, so their region sizes match the final run.

### Focus region

A face covers few pixels, so it gets few of the paints, and its eyes and nose are small enough to be merged away by the size limits. `--focus` takes a box around the subject and does two things inside it: the pixels count `--focus_weight` times when the palette is chosen, and regions may be as small as `--focus_min_size_mm` (2 mm) and as narrow as `--focus_min_width_mm` (1 mm):

```bash
# one box, as fractions of the image: left,top,right,bottom
python -m paint_by_numbers --input images/lucky2.jpg --paper a4 --colors 40 --focus 0.38,0.17,0.70,0.55

# two faces, one box each
python -m paint_by_numbers --input images/cats.png --paper a4 --colors 40 --focus 0.07,0.12,0.45,0.34 0.50,0.03,0.90,0.29
```

The number of colours stays the same, and outside the boxes `--min_size_mm` and `--min_width_mm` apply as before. A region belongs to the box when most of it lies inside. Runs with a focus region end in `fw<weight>_fms<size>_fmw<width>_fb<id>`, where the id stands for the boxes. To compare, run the same command without `--focus`. To change only the palette, set the two focus limits to the same values as `--min_size_mm` and `--min_width_mm`.

### Colour boost

A flat-colour painting gives every patch one paint, and a limited palette shares paints between surfaces, so orange fur drifts towards beige and brown leather towards grey. `--saturation` and `--contrast` adjust the photo before anything else, which pulls those colours apart so the palette keeps them apart. `--brightness` is for white fur in shade, which the photo records as a mid grey and a flat paint shows as exactly that grey.

```bash
python -m paint_by_numbers --input images/cats.png --paper a4 --colors 40 --saturation 1.25 --contrast 1.15 --brightness 1.15

# each accepts several values, like the other grid parameters
python -m paint_by_numbers --input images/cats.png --paper a4 --colors 40 --saturation 1 1.25 1.5 --contrast 1 1.15 1.3
```

- `--saturation` multiplies the colourfulness and keeps hue and lightness. A colour that becomes too saturated to display is held at the most saturated colour of the same lightness.
- `--contrast` is an S-curve on lightness around mid grey. It adds regions, about 10% at 1.15 on the two test photos, because lightness steps that used to share a paint now get two. Saturation can move the region count either way.
- `--brightness` is a gamma curve on lightness, applied before the contrast curve. Black and white stay in place; at 1.3 a mid grey of lightness 58 (of 100) becomes 66. Dark areas get lighter too, so a dark subject loses some depth.
- With all three at `1` (the default) the photo is used as it is and the results are the same as without the options.
- The fidelity score and heatmap compare against the boosted photo, since that is what the paints are chosen to match. `--save` and `--debug` write it as `adjusted_<params>.png`.
- Runs with a boost carry `sat<value>_con<value>` in their name, followed by `bri<value>` when the brightness is not 1.

### Mixing recipes

Without a paint set the program picks any colour it likes, and you have to match every paint by eye. `--paint_set` names the tubes you own. Every paint then becomes a colour those tubes can mix, and the colour sheet shows how.

```bash
python -m paint_by_numbers --input images/cats.png --paper a4 --colors 40 --paint_set golden-intro-6 --save
```

`golden-intro-6` is the Golden Heavy Body intro set: Titanium White (W), Benzimidazolone Yellow Medium (Y), Naphthol Red Light (R), Ultramarine Blue (B), Permanent Green Light (G) and Carbon Black (K).

- **Reading a recipe.** `W 100 + Y 50 + R 8 + K 4` means 100 parts white, 50 yellow, 8 red and 4 black, by volume. The tube there is most of always has 100. Start with that tube and add the others in the order given.
- **Small amounts.** An amount under 1 is a trace: the tip of a toothpick in a pea of paint. For a steadier hand, thin the strong tube first, for example 1 part black in 9 parts white, and add ten times as much of that.
- **Expect to adjust.** The colours come from a model of how these paints mix, and a hand-measured part is rarely exact. Mix a little, compare it with the swatch and correct it before mixing the full amount. Red and black are strong: a little too much moves the colour a lot.
- **Which recipe.** Usually several mixes give nearly the same colour. The program takes the one that should land closest in practice: close to the wanted colour, forgiving when an amount is 25% off, and with few tubes. A recipe never has more than four tubes.
- **What changes in the result.** The paints move to the nearest mixable colour, usually by less than you can see (about 1 delta E on the test photos). A colour outside the reach of the tubes moves further; the six tubes have no violet or magenta, so lavender and pink come out duller. Two paints that end up closer than `--min_palette_delta_e` are merged into one.
- **Colours on screen.** The sheet shows colours relative to the tubes: the white tube is white and the black tube is black.
- Runs with a paint set carry `ps<set>` at the end of their name. Without `--paint_set` the results are the same as before.

**Where the numbers come from.** `paint_sets/golden-intro-6.json` holds an absorption and a scattering value per tube in 12 bands of the spectrum. A mix is predicted with the Kubelka-Munk model: both values add up by volume, and their ratio gives the reflectance. The values were fitted with `tools/fit_paint_set.py` to 75 two-tube mixes at volume ratios from 99:1 to 1:99, read from the Mix Preview on Golden's product pages (`tools/paint_data/golden_intro_6_mixes.json`). The fit reproduces those mixes with a mean error of 0.5 delta E 2000 (2.2 at most), and mixes left out of the fit with 0.8 (3.1 at most). Three four-tube recipes entered in Golden's online mixer came out 1.3 to 1.5 delta E from the prediction.

To add another set, write its mixes to a file like `tools/paint_data/golden_intro_6_mixes.json` and run:

```bash
python tools/fit_paint_set.py tools/paint_data/<set>_mixes.json <set-id>
```

### Output files (per run)

| File | When | Contents |
|---|---|---|
| `quantized_<params>.png` | always | Final flat-colour image. This is what the explorer shows. |
| `index_<params>.png`, `palette_<params>.npy` | always | Cache: 8-bit palette index map and palette colours. |
| `stats_<params>.json` | always | Region count, final palette size and merges, smallest and median region area, colour error (mean, 95th percentile, max delta E 2000), run time. With `--focus` also the regions, colours used and mean colour error inside the boxes. |
| `smoothed_<params>.png`, `quantized_raw_<params>.png`, `graphcut_<params>.png` | `--debug` | The image after each stage: smoothing, nearest-colour quantisation, graph-cut relabelling. |
| `palette_joins_<params>.png` | `--debug` | The result with boundaries coloured by what palette separation did: red were removed (shapes joined), green were added by re-spent colours. |
| `adjusted_<params>.png` | `--save` or `--debug`, with a boost | The photo after the colour boost. |
| `fidelity_<params>.png` | always | Heatmap of colour error versus the photo (the boosted photo when a boost is set) on a fixed 0 to 20 delta E 2000 scale, so runs compare directly. |
| `labeled_<params>.png` | `--save` | Colour fill, outlines and numbers. |
| `labeled_outline_<params>.png` | `--save` | White background, outlines and numbers. The printable sheet. |
| `pbn_outline_<params>.svg`, `pbn_color_<params>.svg` | `--save` | Same two sheets as vector graphics. Print at any size. |
| `palette_<params>.png`, `palette_<params>.csv` | `--save` | Colour sheet with label, RGB, hex and coverage per paint. With `--paint_set` also the mixing recipe. |
| `recipes_<params>.json` | with `--paint_set` | Per paint: the recipe, its colour, the colour that was wanted, the distance between the two and how far the mix moves when one amount is 25% off. |

### Reading the fidelity score

Delta E 2000 is the perceptual colour difference between a pixel in the photo and the palette colour it was given. Around 1 is the smallest difference an eye can see and 2 to 3 is visible side by side; a mean of 3 to 5 is typical for a 40 to 60 colour palette. The score is computed at the working width, so it is the same metric at any input size. The heatmap shows where the error is: stripes across a sky mean banding, a bright face means the palette spent its colours elsewhere, and a uniformly dim map means the palette is doing its job. Use it with the region count: fewer regions at the same delta E is a better configuration.

### Tuning guide

- **Too many small fiddly regions**: raise `--smooth` first, then `--min_size_mm`.
- **Textured areas look like camouflage** (rocks, foliage, fabric broken into same-sized blobs): `--min_size_mm` is the main lever; 15 to 20 mm turns rock and foliage texture into shapes that read at arm's length. Then raise `--gc_lambda` for cleaner, less wiggly region shapes. Lower `--gc_lambda` (or `0`) if small real features are being swallowed.
- **Real edges are disappearing** (a jawline merges into the background): lower `--smooth`, or lower `--spatial_radius`.
- **Edges look jagged**: raise `--boundary_sigma`. Lower it if fine detail is being rounded away.
- **Numbers touch the outlines**: the region is smaller than its number even at `--small_number_mm`. The run log and `numbers_not_fitting` in the stats say how many. Raise `--min_width_mm` or `--min_size_mm` (inside a focus box, the two focus limits); a 1 mm wide region cannot hold a number at all.
- **Small numbers look rough**: print the SVG, or raise `--label_scale_factor` so the PNG sheet reaches the printer's resolution (about 24 px per mm for 600 dpi).
- **Oranges and browns come out beige or grey**: raise `--saturation`, 1.2 to 1.5. At 1.5 faint colour casts in neutral areas (a grey floor) start to show as coloured patches.
- **The result looks flat**: raise `--contrast`, 1.1 to 1.3. Expect more regions.
- **White fur in shade comes out grey**: raise `--brightness`, 1.15 to 1.3. The contrast curve hardly moves tones that close to mid grey.
- **A face is getting too few colours**: put a `--focus` box around it, or add `--skin-boost` for light skin.
- **Eyes and noses still lose their shape** with `--focus`: the detail is narrower than the limits inside the box. Lower `--focus_min_width_mm` first, then `--focus_min_size_mm`, or print larger.
- **Too many fiddly regions inside the focus box**: raise `--focus_min_size_mm` and `--focus_min_width_mm` towards the limits of the rest of the image.
- **Palette banding in gradients** (sky split into a few flat bands, bright stripes in the heatmap): this is inherent to a fixed palette; more `--colors` makes the bands finer, and `--min_palette_delta_e` stops the extra colours being wasted on near-duplicates elsewhere.
- **Palette comes out shorter than `--colors`**: the image does not contain that many distinguishable colours at the current smoothing. Lower `--min_palette_delta_e` if you want them anyway.

### Fast parameter search

```bash
# 12 configurations on the centre quarter of the image, a couple of seconds each
python -m paint_by_numbers --input photo.jpg --grid-crop 0.25 \
    --colors 30 50 --smooth 15 22 30 --min_size_mm 8 12

# Same idea but around a specific point (faces are usually in the top third)
python -m paint_by_numbers --input photo.jpg --preview --preview_crop 0.3 --preview_center 0.5,0.3
```

The grid search ends with a table of region counts per configuration, written to `<outdir>/grid_summary.csv`, and the Streamlit explorer shows the same numbers under each image. Runs that share a `--smooth` value reuse the smoothed image, and runs that also share `--colors` reuse the palette, so varying the cleanup parameters is cheap.

### `tools/explore_gridsearch.py`

```bash
streamlit run tools/explore_gridsearch.py
```

### `tools/divider.py` (standalone)

```bash
python tools/divider.py -i results/GS1/runs/<params>/labeled_outline_<params>.png -o output/pbn_print.png --overlap_mm 5 --border_px 50
```

---

## Typical Workflow

1. **Fast grid search** -- Run with `--grid-crop 0.25` and a few values per parameter.
2. **Browse results** -- Use the Streamlit explorer to compare outputs and region counts.
3. **Full run** -- Re-run the chosen parameters on the full image with `--save`.
4. **Print** -- The SVG already has the physical size you chose (`--print_width_cm` or `--paper`), so print it at 100%. For a large sheet, run `tools/divider.py` on the outline PNG to split it into A4 pages.
