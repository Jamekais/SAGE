# Figure Assets

This directory contains the four SVG figures displayed in the [project README](../../README.md). They are assembled from the author's standalone vector PDF panels. Curve values, axes, labels, and uncertainty bands are retained from those panels; assembly only places panels on a shared canvas and adds the supplied legend. The framework SVG is a direct conversion of its standalone diagram.

## Figures and Sources

Panel order is left to right, then top to bottom.

| Public figure | Layout | Local vector PDF sources |
| --- | --- | --- |
| [sage-overview.svg](sage-overview.svg) | Single diagram | `SAGE-framework-simple.pdf` |
| [results-dmc.svg](results-dmc.svg) | 3 columns × 2 rows | `Humanoidrun.pdf`, `Dogwalk.pdf`, `Humanoidwalk.pdf`, `Dogstand.pdf`, `Dogtrot.pdf`, `Humanoidstand.pdf` |
| [results-metaworld.svg](results-metaworld.svg) | 2 columns × 2 rows | `Disassemble.pdf`, `Basketball.pdf`, `Soccer.pdf`, `Handinsert.pdf` |
| [results-adroit.svg](results-adroit.svg) | 3 columns × 1 row | `Pen.pdf`, `Door.pdf`, `Hammer.pdf` |

All three benchmark figures also use `legend.pdf`. [manifest.json](manifest.json) records the PDF source hashes, panel order, layout columns, converter version, and output hashes. Sources are listed by filename without private filesystem paths.

## Regeneration

The SVGs are included in the repository and work without the PDF sources or any conversion tools. To regenerate them, obtain the standalone source PDFs and use a separate Python 3.9+ environment. From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r scripts/requirements-figures.txt
python scripts/build_readme_figures.py --source-dir "/path/to/vector-pdfs"
```

The command replaces the four SVGs and the manifest in this directory. Use `--output-dir /path/to/preview` to review regenerated files elsewhere first.

The converter preserves vector paths and outlines fonts to avoid requiring the source fonts on readers' machines. Each SVG has a white background, a descriptive title, and a text description; README image alternatives describe the content. The script checks required files, single-page inputs, retained panel titles and legend labels, and the absence of embedded raster images.

These are conversions of supplied plots, rather than a reconstruction from the [numerical JSON data](../../data/README.md). The original plotting settings are not included in that data release. No manuscript PDF is used by this workflow.

## Archived Sources

The assembled SVGs are included and work without the original PDF panels or conversion tools.
The original fifteen PDF panels and the manuscript template have been removed from the working project after the panel hashes were checked against `manifest.json`; source copies are kept in a separate archive.
They are unnecessary for training, checkpoint evaluation, or displaying the README.
For a later figure update, supply the archived PDF directory through `--source-dir` in the command above.
