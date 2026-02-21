import os
import glob
import argparse


def generate_html_report(results_dir="results-try4"):
    # Find all the final kmeans images in the 'runs' subfolders
    # Pattern matches the file structure in your runner.py
    search_pattern = os.path.join(results_dir, "**", "runs", "**", "kmeans_*.png")
    image_paths = glob.glob(search_pattern, recursive=True)

    html = ["""
    <html>
    <head>
        <style>
            body { font-family: sans-serif; background: #222; color: #fff; }
            .grid { display: flex; flex-wrap: wrap; gap: 10px; justify-content: center;}
            .card { background: #333; padding: 10px; border-radius: 5px; width: 300px; }
            img { width: 100%; height: auto; border: 1px solid #555; }
            .meta { font-size: 11px; color: #aaa; margin-top: 5px; word-wrap: break-word;}
            h3 { color: #ddd; font-size: 14px; margin: 0 0 5px 0; }
        </style>
    </head>
    <body>
        <h1>PBN Grid Search Results</h1>
        <div class="grid">
    """]

    # Sort to keep similar params together
    for img_path in sorted(image_paths):
        # Make path relative for the HTML file
        rel_path = os.path.relpath(img_path, start=results_dir)
        filename = os.path.basename(img_path)

        # simple parsing of the filename for display
        # assuming format: kmeans_image_zm4p0_sc100p0_msf10p0_sig2p0_thr10p0_clr50.png
        display_name = filename.replace("kmeans_image_", "").replace(".png", "")

        card = f"""
        <div class="card">
            <h3>{display_name}</h3>
            <a href="{rel_path}" target="_blank">
                <img src="{rel_path}" loading="lazy" />
            </a>
            <div class="meta">{rel_path}</div>
        </div>
        """
        html.append(card)

    html.append("</div></body></html>")

    output_file = os.path.join(results_dir, "view_results.html")
    with open(output_file, "w") as f:
        f.write("\n".join(html))

    print(f"Report generated: {output_file}")


if __name__ == "__main__":
    generate_html_report()