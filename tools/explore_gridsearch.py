"""Streamlit app for browsing and filtering grid-search results.

Run with: streamlit run tools/explore_gridsearch.py
"""

import glob
import json
import os
import re

import pandas as pd
import streamlit as st

st.set_page_config(layout="wide", page_title="PBN Explorer")

# --- Configuration ---
st.sidebar.title("Configuration")
default_path = "results"
if not os.path.exists(default_path):
    default_path = ""

root_dir = st.sidebar.text_input("Results Directory", value=default_path)

if not os.path.exists(root_dir):
    st.error(f"Directory '{root_dir}' not found. Please check the path.")
    st.stop()

# filename prefix -> (column name, parser)
_PARAM_SPEC = {
    "clr": ("Colors", int),
    "sm": ("Smooth", lambda s: float(s.replace("p", "."))),
    "ms": ("MinSize_mm", lambda s: float(s.replace("p", "."))),
    "bs": ("BoundarySigma", lambda s: float(s.replace("p", "."))),
    "mw": ("MinWidth_mm", lambda s: float(s.replace("p", "."))),
    "pd": ("PaletteSep", lambda s: float(s.replace("p", "."))),
    "gc": ("GraphCut", lambda s: float(s.replace("p", "."))),
    "pw": ("PrintWidth_cm", lambda s: float(s.replace("p", "."))),
    "sat": ("Saturation", lambda s: float(s.replace("p", "."))),
    "con": ("Contrast", lambda s: float(s.replace("p", "."))),
    "bri": ("Brightness", lambda s: float(s.replace("p", "."))),
    "fw": ("FocusWeight", lambda s: float(s.replace("p", "."))),
    "fms": ("FocusMinSize_mm", lambda s: float(s.replace("p", "."))),
    "fmw": ("FocusMinWidth_mm", lambda s: float(s.replace("p", "."))),
}
_PART_RE = re.compile(r"^([a-z]+)(.+)$")


# --- Data loading ---
@st.cache_data
def load_data(directory):
    data = []
    files = glob.glob(os.path.join(directory, "**", "runs", "**", "quantized_*.png"), recursive=True)

    for f in files:
        basename = os.path.basename(f)
        if basename.startswith("quantized_raw_"):  # --debug intermediate, not a run
            continue
        param_str = basename[len("quantized_"):-len(".png")]
        row = {"filepath": f, "params": param_str}

        for part in param_str.split("_"):
            m = _PART_RE.match(part)
            if not m or m.group(1) not in _PARAM_SPEC:
                continue
            col, parse = _PARAM_SPEC[m.group(1)]
            try:
                row[col] = parse(m.group(2))
            except ValueError:
                continue

        stats_path = os.path.join(os.path.dirname(f), f"stats_{param_str}.json")
        if os.path.isfile(stats_path):
            try:
                with open(stats_path) as fh:
                    s = json.load(fh)
                row["Regions"] = s.get("regions")
                row["Colours"] = s.get("colors")
                row["MedianArea"] = s.get("area_median")
                row["MedianSize_mm"] = s.get("region_median_mm")
                row["DeltaE"] = s.get("delta_e_mean")
                row["DeltaE95"] = s.get("delta_e_p95")
                if "focus_delta_e_mean" in s:
                    row["DeltaEFocus"] = s["focus_delta_e_mean"]
                row["Seconds"] = s.get("seconds")
            except (OSError, ValueError):
                pass

        data.append(row)

    df = pd.DataFrame(data)
    for col in ("Saturation", "Contrast", "Brightness", "FocusWeight"):  # runs without a boost or a focus region
        if col in df.columns:
            df[col] = df[col].fillna(1.0)
    # ... and inside limits equal to the limits of the whole image
    for col, base in (("FocusMinSize_mm", "MinSize_mm"), ("FocusMinWidth_mm", "MinWidth_mm")):
        if col in df.columns and base in df.columns:
            df[col] = df[col].fillna(df[base])
    param_cols = [c for c, _ in _PARAM_SPEC.values() if c in df.columns]
    if param_cols:
        df = df.dropna(subset=param_cols, how="all")
        df = df.sort_values(param_cols, na_position="last").reset_index(drop=True)
    return df


df = load_data(root_dir)

if df.empty:
    st.warning(
        f"No grid-search images found in '{root_dir}'.\n\n"
        "Check that:\n"
        "1. You ran the pipeline.\n"
        "2. The folder structure is `runs/<params>/quantized_<params>.png`."
    )
    st.stop()

# --- Sidebar filters ---
st.sidebar.header("Filters")


def create_filter(label, column_name):
    if column_name not in df.columns:
        return "All"
    unique_vals = sorted(df[column_name].unique())
    if len(unique_vals) < 2:
        return "All"
    return st.sidebar.select_slider(label, options=["All"] + unique_vals, value="All")


filtered_df = df.copy()
for col, _ in _PARAM_SPEC.values():
    sel = create_filter(col, col)
    if sel != "All":
        filtered_df = filtered_df[filtered_df[col] == sel]

columns = st.sidebar.slider("Columns", 1, 4, 3)

# --- Display ---
st.write(f"### Showing {len(filtered_df)} result(s)")

if len(filtered_df) == 0:
    st.info("Try adjusting the filters to be less restrictive.")
else:
    cols = st.columns(columns)
    for idx, row in filtered_df.reset_index().iterrows():
        with cols[idx % columns]:
            st.image(row["filepath"], use_container_width=True)
            caption = (
                f"**Colors** {row.get('Colors')} | **Smooth** {row.get('Smooth')} | "
                f"**MinSize** {row.get('MinSize_mm')} mm | **Sigma** {row.get('BoundarySigma')}"
            )
            if "Regions" in row and pd.notna(row.get("Regions")):
                caption += f"  \n**Regions** {int(row['Regions'])}"
                if pd.notna(row.get("MedianSize_mm")):
                    caption += f" | **Median region** {row['MedianSize_mm']:.0f} mm"
                else:
                    caption += f" | **Median area** {row.get('MedianArea'):.0f} px"
                if pd.notna(row.get("DeltaE")):
                    caption += f" | **dE** {row['DeltaE']:.1f}"
                if pd.notna(row.get("DeltaEFocus")):
                    caption += f" (focus {row['DeltaEFocus']:.1f}, weight {row.get('FocusWeight', 1):g})"
                if pd.notna(row.get("Colours")) and int(row["Colours"]) != row.get("Colors"):
                    caption += f" | **palette** {int(row['Colours'])}"
            st.markdown(caption)
            st.text(row["params"])

with st.expander("See Raw Dataframe"):
    st.dataframe(filtered_df.drop(columns=["filepath"]))


# --- Run details: every output file of one run -------------------------------
st.divider()
st.write("### Run details")

if len(filtered_df) == 0:
    st.stop()

choice = st.selectbox("Run", filtered_df["params"].tolist())
row = filtered_df[filtered_df["params"] == choice].iloc[0]
run_dir = os.path.dirname(row["filepath"])


def _output(prefix, ext="png"):
    path = os.path.join(run_dir, f"{prefix}_{choice}.{ext}")
    return path if os.path.isfile(path) else None


outline_png = _output("labeled_outline")
colored_png = _output("labeled")
palette_png = _output("palette")
palette_csv = _output("palette", "csv")
fidelity_png = _output("fidelity")
joins_png = _output("palette_joins")
adjusted_png = _output("adjusted")
svg_outline = _output("pbn_outline", "svg")
svg_color = _output("pbn_color", "svg")

st.caption(run_dir)

if outline_png is None:
    st.info("Only the preview exists for this run. Re-run it with `--save` to generate "
            "the sheets, the palette and the SVGs.")
    panels = [(row["filepath"], "Preview")]
    if fidelity_png:
        panels.append((fidelity_png, "Colour error versus the photo"))
    if joins_png:
        panels.append((joins_png, "Palette separation: red = shapes joined, green = new division"))
    if adjusted_png:
        panels.append((adjusted_png, "The photo after the colour boost"))
    for col, (path, cap) in zip(st.columns(len(panels)), panels):
        col.image(path, use_container_width=True, caption=cap)
else:
    tab_names = ["Outline sheet", "Colour sheet", "Palette", "Preview", "Fidelity"]
    if joins_png:
        tab_names.append("Palette joins")
    if adjusted_png:
        tab_names.append("Boosted photo")
    tabs = st.tabs(tab_names)
    with tabs[0]:
        st.image(outline_png, use_container_width=True)
    with tabs[1]:
        st.image(colored_png, use_container_width=True)
    with tabs[2]:
        left, right = st.columns([1, 1])
        if palette_png:
            left.image(palette_png, use_container_width=True)
        if palette_csv:
            right.dataframe(pd.read_csv(palette_csv), hide_index=True, use_container_width=True)
    with tabs[3]:
        st.image(row["filepath"], use_container_width=True)
    with tabs[4]:
        if fidelity_png:
            st.image(fidelity_png, use_container_width=True,
                     caption="Colour error versus the photo. Bright = palette is far from the original.")
    if joins_png:
        with tabs[5]:
            st.image(joins_png, use_container_width=True,
                     caption="What palette separation changed: red boundaries were removed (shapes joined), "
                             "green were added by re-spent colours, grey unchanged.")
    if adjusted_png:
        with tabs[-1]:
            st.image(adjusted_png, use_container_width=True,
                     caption="The photo after the colour boost. The paints are "
                             "chosen to match this image, and the fidelity map compares against it.")

    dl_cols = st.columns(2)
    for col, path, label in zip(dl_cols, (svg_outline, svg_color),
                                ("Download outline SVG", "Download colour SVG")):
        if path:
            with open(path, "rb") as fh:
                col.download_button(label, fh.read(), file_name=os.path.basename(path),
                                    mime="image/svg+xml")
