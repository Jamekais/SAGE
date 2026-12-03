# Evaluation Demo

[sage-demo.gif](sage-demo.gif) is the animated overview near the top of the [project README](../../README.md). It combines twelve previews into a two-row, six-column montage with no gaps, borders, padding, or panel titles. The top row contains six DMC slots; the bottom row contains three Meta-World tasks followed by three Adroit tasks. A single GIF keeps all panels aligned and avoids spacing from HTML tables or separate images.

## Source Clips

Positions are listed in reading order. Each panel starts at the specified time and plays six seconds, repeating the source video when needed.

| Position | Benchmark / task | Saved video | Start time |
| --- | --- | --- | ---: |
| Top 1 | DMC / Humanoid Run | [humanoid_run.mp4](../../evaluation/results/dmc/humanoid_run.mp4) | 2 s |
| Top 2 | DMC / Humanoid Walk | [humanoid_walk.mp4](../../evaluation/results/dmc/humanoid_walk.mp4) | 2 s |
| Top 3 | DMC / Humanoid Stand | [humanoid_stand.mp4](../../evaluation/results/dmc/humanoid_stand.mp4) | 2 s |
| Top 4 | DMC / Dog Walk | [dog_walk.mp4](../../evaluation/results/dmc/dog_walk.mp4) | 2 s |
| Top 5 | DMC / Dog Stand | [dog_stand.mp4](../../evaluation/results/dmc/dog_stand.mp4) | 2 s |
| Top 6 | DMC / Dog Trot | [dog_trot.mp4](../../evaluation/results/dmc/dog_trot.mp4) | 2 s |
| Bottom 1 | Meta-World / Hand Insert | [hand-insert.mp4](../../evaluation/results/metaworld/hand-insert.mp4) | 0 s |
| Bottom 2 | Meta-World / Soccer | [soccer.mp4](../../evaluation/results/metaworld/soccer.mp4) | 0 s |
| Bottom 3 | Meta-World / Disassemble | [disassemble.mp4](../../evaluation/results/metaworld/disassemble.mp4) | 0 s |
| Bottom 4 | Adroit / Pen | [pen.mp4](../../evaluation/results/adroit/pen.mp4) | 0 s |
| Bottom 5 | Adroit / Door | [door.mp4](../../evaluation/results/adroit/door.mp4) | 0 s |
| Bottom 6 | Adroit / Hammer | [hammer.mp4](../../evaluation/results/adroit/hammer.mp4) | 0 s |

The twelve panels use twelve distinct source videos. The first two panels show Humanoid Run and Humanoid Walk, respectively.

The saved videos come from individual exported checkpoints evaluated for 20 episodes with environment seed 1000. DMC videos select the highest-return episode; Meta-World and Adroit videos select the first successful episode. The GIF illustrates these selected episodes. Aggregate checkpoint scores remain in the JSON reports and [evaluation guide](../../evaluation/README.md#weights-and-saved-results).

The three Meta-World clips are rotated **180 degrees** during GIF conversion to correct their upside-down source orientation. All other clips retain their source orientation. The animation preserves source playback speed, camera views, and aspect ratios. The 300 × 300 video frames are resized to 220 × 220 pixels and sampled from 25 to 10 frames per second. A shared 128-color palette produces a 1320 × 440 GIF that loops every six seconds. Pen, Door, and Hammer have source videos shorter than six seconds, so their episodes repeat within the montage. The source MP4s remain the full-resolution record of the selected episodes.

[clips.json](clips.json) specifies sources, task identities, start times, rotation angles, layout, and encoding settings. Task identities are metadata only and are not drawn on the animation. [manifest.json](manifest.json) records source video and report hashes, selected episode numbers, environment seeds, conversion settings, and the GIF hash. These files distinguish presentation choices from the underlying evaluation protocol.

## Regeneration

Use Python 3.9+ with `ffmpeg` and `ffprobe` on the executable search path. The FFmpeg build must support `hflip`, `vflip`, `palettegen`, and `paletteuse`. No fonts or Python packages beyond the standard library are needed. From the repository root:

```bash
python3 scripts/build_readme_demo.py
```

The script replaces `assets/demos/sage-demo.gif` and `assets/demos/manifest.json`. To review an alternative build elsewhere:

```bash
python3 scripts/build_readme_demo.py --output-dir /tmp/sage-demo-preview
```

Use `--config /path/to/clips.json` to preview another selection. Set a clip's `rotation_degrees` to `180` to rotate it, or omit it to retain its source orientation. Output frame dimensions, frame count, and duration are checked before the public files are replaced.

## Updating a Preview

Complete the task's evaluation and save its matching JSON report and MP4 before updating a preview:

1. In `clips.json`, set the clip's `benchmark`, `task`, and `source` to match the saved evaluation. Choose a `start_seconds` value within that video's duration.
2. Run the generation command above. Provenance is read from the matching JSON evaluation report; the panels remain unlabeled.
3. Update the README's image alternative and caption, the source table above, and the checkpoint inventory as appropriate.
4. Regenerate [SHA256SUMS](../../SHA256SUMS) using the command in the [publication guide](../../docs/publishing.md#download-and-verify-artifacts).

The GIF and its configuration and manifest are ordinary Git files. Include all three when publishing or updating the demo.
