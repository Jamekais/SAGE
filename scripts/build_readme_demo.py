#!/usr/bin/env python3
"""Build the README's gapless, unlabeled GIF montage from saved evaluation videos."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,duration,nb_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)["streams"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "assets/demos/clips.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "assets/demos")
    args = parser.parse_args()
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        parser.error("Install ffmpeg and ffprobe before building the demo.")
    config = json.loads(args.config.read_text())
    clips = config["clips"]
    columns = config["columns"]
    size = config["tile_size"]
    palette_colors = config["palette_colors"]
    duration = float(config["duration_seconds"])
    fps = Fraction(str(config["fps"]))
    if (not clips or not isinstance(columns, int) or columns <= 0
            or len(clips) % columns or not isinstance(size, int) or size < 128
            or not isinstance(palette_colors, int) or not 2 <= palette_colors <= 256
            or not math.isfinite(duration) or duration <= 0 or fps <= 0):
        parser.error("Use complete rows, tile size >=128, 2–256 colors, and positive duration/FPS.")
    # GIF delays are measured in centiseconds. Avoid changing the playback speed.
    if (100 / fps).denominator != 1 or (Fraction(str(duration)) * fps).denominator != 1:
        parser.error("FPS must have an exact centisecond interval and duration a whole frame count.")

    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-filter_complex_threads", "1"]
    provenance = []
    for clip in clips:
        source = (PROJECT_ROOT / clip["source"]).resolve()
        if not source.is_relative_to(PROJECT_ROOT) or not source.is_file():
            parser.error(f"Missing project video: {clip['source']}")
        start = float(clip["start_seconds"])
        info = probe(source)
        if not math.isfinite(start) or not 0 <= start < float(info["duration"]):
            parser.error(f"Start time is outside the source video: {clip['source']}")
        if info["width"] != info["height"] or size > info["width"]:
            parser.error("Expected square source frames without upscaling.")
        report_path = source.with_suffix(".json")
        report = json.loads(report_path.read_text())
        if (PROJECT_ROOT / "evaluation" / report["video"]["path"]).resolve() != source:
            parser.error(f"Report/video path mismatch: {report_path}")
        normalize = lambda value: re.sub(r"[^a-z0-9]", "", value.lower())
        if (normalize(clip["task"]) != normalize(report["task"])
                or normalize(clip["benchmark"]) != normalize(report["benchmark"])):
            parser.error(f"Task/benchmark label does not match the saved report: {clip['source']}")
        rotation = clip.get("rotation_degrees", 0)
        if rotation not in (0, 180):
            parser.error(f"Rotation must be 0 or 180 degrees: {clip['source']}")
        command.extend(["-stream_loop", "-1", "-threads", "1", "-i", str(source)])
        provenance.append({
            **clip, "rotation_degrees": rotation, "source_sha256": sha256(source),
            "source_duration_seconds": float(info["duration"]),
            "source_fps": info["r_frame_rate"],
            "report": str(report_path.relative_to(PROJECT_ROOT)),
            "report_sha256": sha256(report_path),
            "environment_seed": report["env_seed"],
            "episode": report["video"]["episode"],
            "selection": report["video"]["selection"],
        })

    with tempfile.TemporaryDirectory(prefix="sage-demo-build-") as temporary:
        work = Path(temporary)
        filters = []
        for index, clip in enumerate(clips):
            rotation = "hflip,vflip," if clip.get("rotation_degrees", 0) == 180 else ""
            filters.append(
                f"[{index}:v]trim=start={float(clip['start_seconds'])}:duration={duration},"
                f"setpts=PTS-STARTPTS,fps={fps},{rotation}"
                f"scale={size}:{size}:flags=lanczos,setsar=1[tile{index}]"
            )
        rows = len(clips) // columns
        for row in range(rows):
            inputs = "".join(f"[tile{row * columns + column}]" for column in range(columns))
            stack = f"hstack=inputs={columns}" if columns > 1 else "null"
            filters.append(f"{inputs}{stack}[row{row}]")
        stack = f"vstack=inputs={rows}" if rows > 1 else "null"
        filters.append("".join(f"[row{row}]" for row in range(rows))
                       + f"{stack},split[colors][frames]")
        filters.extend([
            f"[colors]palettegen=max_colors={palette_colors}:reserve_transparent=0:stats_mode=full[palette]",
            "[frames][palette]paletteuse=dither=none:diff_mode=rectangle[out]",
        ])
        graph = work / "filters.txt"
        graph.write_text(";\n".join(filters))
        output = work / "sage-demo.gif"
        subprocess.run(command + ["-filter_complex_script", str(graph), "-map", "[out]",
                                  "-an", "-t", str(duration), "-loop", "0", str(output)], check=True)
        output_info = probe(output)
        if (int(output_info["nb_frames"]) != int(duration * fps)
                or output_info["width"] != columns * size
                or output_info["height"] != rows * size
                or abs(float(output_info["duration"]) - duration) > 0.01):
            raise RuntimeError(f"Unexpected output dimensions, duration, or frame count: {output_info}")
        manifest = {
            "generator": "scripts/build_readme_demo.py",
            "ffmpeg_version": subprocess.run(["ffmpeg", "-version"], check=True,
                                             capture_output=True, text=True).stdout.splitlines()[0],
            "config_sha256": sha256(args.config),
            "duration_seconds": duration, "fps": str(fps), "loop": "infinite",
            "palette_colors": palette_colors, "dither": "none",
            "playback": "Source playback speed retained; shorter videos repeat.",
            "width": output_info["width"], "height": output_info["height"],
            "tile_size": size, "gap_pixels": 0, "labels": False,
            "columns": columns, "rows": rows, "clips": provenance,
            "output": "sage-demo.gif", "output_sha256": sha256(output),
            "output_bytes": output.stat().st_size,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, args.output_dir / output.name)
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote {args.output_dir / output.name} "
              f"({output_info['width']} x {output_info['height']}, "
              f"{duration:g}s, {output.stat().st_size / 1024**2:.2f} MiB)")


if __name__ == "__main__":
    main()
