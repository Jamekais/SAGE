#!/usr/bin/env python3
"""Assemble README SVGs from the author's standalone vector PDF panels."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import fitz


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SVG_NS = "http://www.w3.org/2000/svg"
FIGURES = {
    "sage-overview.svg": {
        "title": "SAGE framework",
        "description": "State-assisted representation, action, and value learning; "
        "progressive behavior handover; vision-only deployment.",
        "files": ["SAGE-framework-simple.pdf"],
        "columns": 1,
    },
    "results-dmc.svg": {
        "title": "DeepMind Control Suite results",
        "description": "Learning curves for Humanoid Run, Dog Walk, Humanoid Walk, "
        "Dog Stand, Dog Trot, and Humanoid Stand. Legend: SAGE, DreamerV3, TD-MPC2, and TACO.",
        "files": ["Humanoidrun.pdf", "Dogwalk.pdf", "Humanoidwalk.pdf", "Dogstand.pdf",
                  "Dogtrot.pdf", "Humanoidstand.pdf"],
        "columns": 3,
    },
    "results-metaworld.svg": {
        "title": "Meta-World results",
        "description": "Success-rate curves for Disassemble, Basketball, Soccer, and "
        "Hand Insert. Legend: SAGE, DreamerV3, TD-MPC2, and TACO.",
        "files": ["Disassemble.pdf", "Basketball.pdf", "Soccer.pdf", "Handinsert.pdf"],
        "columns": 2,
    },
    "results-adroit.svg": {
        "title": "Adroit results",
        "description": "Success-rate curves for Pen, Door, and Hammer. "
        "Legend: SAGE, DreamerV3, TD-MPC2, and TACO.",
        "files": ["Pen.pdf", "Door.pdf", "Hammer.pdf"],
        "columns": 3,
    },
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(info, documents):
    """Place intact PDF pages on one page, then export vector glyph outlines."""
    sources = [documents[name] for name in info["files"]]
    with fitz.open() as composite:
        if len(sources) == 1:
            page = composite.new_page(width=sources[0][0].rect.width,
                                      height=sources[0][0].rect.height)
            page.show_pdf_page(page.rect, sources[0], 0)
        else:
            margin, gap = 8, 12
            cell_width = max(pdf[0].rect.width for pdf in sources)
            cell_height = max(pdf[0].rect.height for pdf in sources)
            columns = info["columns"]
            rows = math.ceil(len(sources) / columns)
            legend = documents["legend.pdf"]
            width = 2 * margin + columns * cell_width + (columns - 1) * gap
            legend_width = min(legend[0].rect.width, width - 2 * margin)
            legend_height = legend_width * legend[0].rect.height / legend[0].rect.width
            plots_height = rows * cell_height + (rows - 1) * gap
            height = 2 * margin + plots_height + 8 + legend_height
            page = composite.new_page(width=width, height=height)
            for index, pdf in enumerate(sources):
                x = margin + (index % columns) * (cell_width + gap)
                y = margin + (index // columns) * (cell_height + gap)
                page.show_pdf_page(fitz.Rect(x, y, x + cell_width, y + cell_height), pdf, 0)
            legend_x = (width - legend_width) / 2
            legend_y = margin + plots_height + 8
            page.show_pdf_page(fitz.Rect(legend_x, legend_y, legend_x + legend_width,
                                         legend_y + legend_height), legend, 0)
            text = page.get_text()
            labels = [pdf[0].get_text().strip().splitlines()[-1] for pdf in sources]
            for label in labels + ["SAGE", "DreamerV3", "TD-MPC2", "TACO"]:
                if label not in text:
                    raise ValueError(f"Missing panel title or legend label: {label}")

        svg = ET.fromstring(page.get_svg_image(text_as_path=True))
        svg.set("width", "1200")
        svg.set("height", f"{1200 * page.rect.height / page.rect.width:.3f}")
        title = ET.Element(f"{{{SVG_NS}}}title")
        title.text = info["title"]
        description = ET.Element(f"{{{SVG_NS}}}desc")
        description.text = info["description"]
        background = ET.Element(f"{{{SVG_NS}}}rect", {
            "x": "0", "y": "0", "width": "100%", "height": "100%", "fill": "#ffffff",
        })
        svg.insert(0, title)
        svg.insert(1, description)
        svg.insert(2, background)
        if svg.findall(f".//{{{SVG_NS}}}image"):
            raise ValueError("A source panel contains raster content; expected vector PDFs.")
        ET.indent(svg, space="")
        return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True,
                        help="Directory containing the 15 standalone vector PDFs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "assets/figures",
                        help="Output directory (default: repository assets/figures)")
    args = parser.parse_args()
    required = sorted({name for info in FIGURES.values() for name in info["files"]}
                      | {"legend.pdf"})
    missing = [name for name in required if not (args.source_dir / name).is_file()]
    if missing:
        parser.error("Missing source PDFs: " + ", ".join(missing))

    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    manifest = {"generator": "scripts/build_readme_figures.py",
                "pymupdf_version": fitz.VersionBind, "figures": {}}
    outputs = {}
    with ExitStack() as stack:
        documents = {name: stack.enter_context(fitz.open(args.source_dir / name))
                     for name in required}
        for name, document in documents.items():
            if len(document) != 1:
                parser.error(f"Expected a single-page source PDF: {name}")
        for name, info in FIGURES.items():
            outputs[name] = assemble(info, documents)
            sources = info["files"] + ([] if len(info["files"]) == 1 else ["legend.pdf"])
            manifest["figures"][name] = {
                "columns": info["columns"],
                "sources": [{"file": source, "sha256": sha256(args.source_dir / source)}
                            for source in sources],
                "svg_sha256": hashlib.sha256(outputs[name]).hexdigest(),
            }
    # Validate all inputs and assemble every figure before replacing any outputs.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (args.output_dir / name).write_bytes(content)
        print(f"Wrote {name} ({len(content):,} bytes)")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
