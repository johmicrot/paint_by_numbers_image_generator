"""Streamlit app for browsing and filtering grid-search results.

Run with: streamlit run tools/explore_gridsearch.py
"""

import os
import glob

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


# --- Data loading ---
@st.cache_data
def load_data(directory):
    data = []
    files = glob.glob(os.path.join(directory, "**", "runs", "**", "kmeans_*.png"), recursive=True)

    for f in files:
        basename = os.path.basename(f)
        parts = basename.replace(".png", "").split("_")

        params = {"filepath": f, "filename": basename}

        for part in parts:
            try:
                if part.startswith("zm"):
                    params["Zoom"] = float(part[2:].replace("p", "."))
                if part.startswith("sc"):
                    params["Scale"] = float(part[2:].replace("p", "."))
                if part.startswith("msf"):
                    params["MinSize"] = float(part[3:].replace("p", "."))
                if part.startswith("sig"):
                    params["Sigma"] = float(part[3:].replace("p", "."))
                if part.startswith("thr"):
                    params["Threshold"] = float(part[3:].replace("p", "."))
                if part.startswith("clr"):
                    params["Colors"] = int(part[3:])
            except ValueError:
                continue

        data.append(params)

    df = pd.DataFrame(data)
    required_cols = ["Zoom", "Scale", "MinSize", "Sigma", "Threshold", "Colors"]
    existing_cols = [c for c in required_cols if c in df.columns]

    if len(existing_cols) > 0:
        df = df.dropna(subset=existing_cols)

    return df


df = load_data(root_dir)

if df.empty:
    st.warning(
        f"No valid grid-search images found in '{root_dir}'.\n\n"
        "Check that:\n"
        "1. You ran the pipeline.\n"
        "2. The folder structure is `runs/run_name/kmeans_*.png`.\n"
        "3. The filenames include parameters (e.g., `_sc100_`)."
    )
    st.stop()

# --- Sidebar filters ---
st.sidebar.header("Filters")


def create_filter(label, column_name):
    if column_name not in df.columns:
        return None
    unique_vals = sorted(df[column_name].unique())
    options = ["All"] + unique_vals
    return st.sidebar.select_slider(label, options=options, value="All")


sel_zoom = create_filter("Zoom", "Zoom")
sel_scale = create_filter("Scale", "Scale")
sel_msf = create_filter("Min Size", "MinSize")
sel_sigma = create_filter("Sigma", "Sigma")
sel_thresh = create_filter("Merge Threshold", "Threshold")
sel_colors = create_filter("Colors", "Colors")

# --- Filtering ---
filtered_df = df.copy()

if sel_zoom != "All":
    filtered_df = filtered_df[filtered_df["Zoom"] == sel_zoom]
if sel_scale != "All":
    filtered_df = filtered_df[filtered_df["Scale"] == sel_scale]
if sel_msf != "All":
    filtered_df = filtered_df[filtered_df["MinSize"] == sel_msf]
if sel_sigma != "All":
    filtered_df = filtered_df[filtered_df["Sigma"] == sel_sigma]
if sel_thresh != "All":
    filtered_df = filtered_df[filtered_df["Threshold"] == sel_thresh]
if sel_colors != "All":
    filtered_df = filtered_df[filtered_df["Colors"] == sel_colors]

# --- Display ---
st.write(f"### Showing {len(filtered_df)} result(s)")

if len(filtered_df) == 0:
    st.info("Try adjusting the filters to be less restrictive.")
else:
    cols = st.columns(3)
    for idx, row in filtered_df.reset_index().iterrows():
        col = cols[idx % 3]
        with col:
            st.image(row["filepath"], use_container_width=True)
            caption = (
                f"**Sc:** {row.get('Scale')} | **Sig:** {row.get('Sigma')} | "
                f"**Thr:** {row.get('Threshold')}\n"
                f"**Min:** {row.get('MinSize')} | **Zm:** {row.get('Zoom')}"
            )
            st.markdown(caption)
            st.text(row["filename"])

with st.expander("See Raw Dataframe"):
    st.dataframe(filtered_df)
