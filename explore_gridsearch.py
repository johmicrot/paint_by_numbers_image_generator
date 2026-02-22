import streamlit as st
import os
import glob
import pandas as pd

st.set_page_config(layout="wide", page_title="PBN Explorer")

# --- 1. CONFIGURATION ---
st.sidebar.title("Configuration")
# Allow changing the folder path in the UI
default_path = "results-try4"
if not os.path.exists(default_path):
    default_path = ""  # Fallback to current dir if default doesn't exist

root_dir = st.sidebar.text_input("Results Directory", value=default_path)

if not os.path.exists(root_dir):
    st.error(f"Directory '{root_dir}' not found. Please check the path.")
    st.stop()


# --- 2. DATA LOADING ---
@st.cache_data
def load_data(directory):
    data = []
    # Search recursively for kmeans images
    files = glob.glob(os.path.join(directory, "**", "runs", "**", "kmeans_*.png"), recursive=True)

    print(f"DEBUG: Found {len(files)} files in {directory}")

    for f in files:
        basename = os.path.basename(f)
        # Expected format: kmeans_image_zm2.0_sc10.0_... .png
        parts = basename.replace(".png", "").split("_")

        params = {"filepath": f, "filename": basename}

        # Safe parsing - if a file doesn't match, these keys won't be added
        for part in parts:
            try:
                if part.startswith("zm"): params["Zoom"] = float(part[2:].replace("p", "."))
                if part.startswith("sc"): params["Scale"] = float(part[2:].replace("p", "."))
                if part.startswith("msf"): params["MinSize"] = float(part[3:].replace("p", "."))
                if part.startswith("sig"): params["Sigma"] = float(part[3:].replace("p", "."))
                if part.startswith("thr"): params["Threshold"] = float(part[3:].replace("p", "."))
                if part.startswith("clr"): params["Colors"] = int(part[3:])
            except ValueError:
                continue  # Skip malformed parts

        data.append(params)

    df = pd.DataFrame(data)

    # CRITICAL FIX: Drop rows that are missing key parameters (misnamed files)
    # This prevents NaNs from breaking the sliders
    required_cols = ["Zoom", "Scale", "MinSize", "Sigma", "Threshold", "Colors"]

    # Check which required columns are actually present in the data
    existing_cols = [c for c in required_cols if c in df.columns]

    if len(existing_cols) > 0:
        # Keep only rows that have no NaNs in the parameter columns
        df = df.dropna(subset=existing_cols)

    return df


df = load_data(root_dir)

if df.empty:
    st.warning(
        f"No valid grid-search images found in '{root_dir}'. \n\nCheck that:\n1. You ran the script.\n2. The folder structure is `runs/run_name/kmeans_*.png`.\n3. The filenames include parameters (e.g., `_sc100_`).")
    st.stop()

# --- 3. SIDEBAR FILTERS ---
st.sidebar.header("Filters")


# Helper to create a slider that defaults to "All"
def create_filter(label, column_name):
    if column_name not in df.columns:
        return None

    # Get unique sorted values
    unique_vals = sorted(df[column_name].unique())

    # Add an 'All' option
    options = ["All"] + unique_vals

    # Create slider
    selection = st.sidebar.select_slider(label, options=options, value="All")
    return selection


# Create filters dynamically
sel_zoom = create_filter("Zoom", "Zoom")
sel_scale = create_filter("Scale", "Scale")
sel_msf = create_filter("Min Size", "MinSize")
sel_sigma = create_filter("Sigma", "Sigma")
sel_thresh = create_filter("Merge Threshold", "Threshold")
sel_colors = create_filter("Colors", "Colors")

# --- 4. FILTERING LOGIC ---
filtered_df = df.copy()

if sel_zoom != "All": filtered_df = filtered_df[filtered_df["Zoom"] == sel_zoom]
if sel_scale != "All": filtered_df = filtered_df[filtered_df["Scale"] == sel_scale]
if sel_msf != "All": filtered_df = filtered_df[filtered_df["MinSize"] == sel_msf]
if sel_sigma != "All": filtered_df = filtered_df[filtered_df["Sigma"] == sel_sigma]
if sel_thresh != "All": filtered_df = filtered_df[filtered_df["Threshold"] == sel_thresh]
if sel_colors != "All": filtered_df = filtered_df[filtered_df["Colors"] == sel_colors]

# --- 5. MAIN DISPLAY ---
st.write(f"### Showing {len(filtered_df)} result(s)")

if len(filtered_df) == 0:
    st.info("Try adjusting the filters to be less restrictive.")
else:
    # Display in a grid
    cols = st.columns(3)
    for idx, row in filtered_df.reset_index().iterrows():
        col = cols[idx % 3]
        with col:
            st.image(row['filepath'], use_container_width=True)
            # Create a concise caption
            caption = (
                f"**Sc:** {row.get('Scale')} | **Sig:** {row.get('Sigma')} | **Thr:** {row.get('Threshold')}\n"
                f"**Min:** {row.get('MinSize')} | **Zm:** {row.get('Zoom')}"
            )
            st.markdown(caption)
            st.text(row['filename'])  # Filename for reference

# --- 6. DEBUG EXPANDER ---
with st.expander("See Raw Dataframe"):
    st.dataframe(filtered_df)