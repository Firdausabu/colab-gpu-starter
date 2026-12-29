"""Headless Three.js frame renderer using Playwright (Chromium) + FFmpeg.

Renders threejs/index.html deterministically frame-by-frame into PNGs,
then encodes them into a crisp H.264 MP4 video.

Example:
    python src/render_threejs.py --width 1280 --height 720 --fps 24 --duration 5 \
        --output outputs/threejs_frames --mp4 outputs/myvi_drone_threejs.mp4
"""

import argparse
import functools
import http.server
import os
import shutil
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from playwright.sync_api import sync_playwright


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_local_server(directory: str):
    handler = functools.partial(QuietHandler, directory=directory)
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Three.js scene to MP4 via Playwright + FFmpeg")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--sun-elevation", type=float, default=30.0)
    parser.add_argument("--camera-angle", type=float, default=45.0, help="Camera elevation angle from horizontal/top (degrees)")
    parser.add_argument("--output", type=str, default="outputs/threejs_frames")
    parser.add_argument("--mp4", type=str, default="outputs/myvi_drone_threejs.mp4")
    parser.add_argument("--preview-frame", type=int, default=0, help="If >0, render only this single preview frame")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    threejs_dir = repo_root / "threejs"
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not threejs_dir.joinpath("index.html").exists():
        raise FileNotFoundError(f"Missing {threejs_dir / 'index.html'}")

    httpd, port = start_local_server(str(threejs_dir))
    url = (
        f"http://127.0.0.1:{port}/index.html"
        f"?render=1&w={args.width}&h={args.height}"
        f"&sun={args.sun_elevation}&angle={args.camera_angle}"
    )
    print(f"[Three.js] Serving {threejs_dir} at {url}")

    total_frames = int(round(args.fps * args.duration))
    t0 = time.perf_counter()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                ],
            )
            page = browser.new_page(viewport={"width": args.width, "height": args.height}, device_scale_factor=1)
            page.on("console", lambda msg: print(f"[Browser {msg.type}] {msg.text}") if msg.type == "error" else None)
            page.on("pageerror", lambda err: print(f"[PageError] {err}"))

            page.goto(url, wait_until="networkidle", timeout=60000)
            page.wait_for_function("() => Boolean(window.__SCENE_API__)", timeout=30000)

            canvas = page.locator("canvas")

            if args.preview_frame > 0:
                frame_idx = max(0, min(total_frames - 1, args.preview_frame - 1))
                page.evaluate("([idx, total]) => window.__SCENE_API__.setFrame(idx, total)", [frame_idx, total_frames])
                preview_path = output_dir / f"preview_{args.preview_frame:04d}.png"
                canvas.screenshot(path=str(preview_path))
                print(f"[Three.js] Saved preview frame to {preview_path} ({time.perf_counter() - t0:.1f}s)")
                browser.close()
                return

            # Clear old frames before full render
            for old in output_dir.glob("frame_*.png"):
                old.unlink()

            for i in range(total_frames):
                page.evaluate("([idx, total]) => window.__SCENE_API__.setFrame(idx, total)", [i, total_frames])
                frame_path = output_dir / f"frame_{i + 1:04d}.png"
                canvas.screenshot(path=str(frame_path))
                if (i + 1) % 15 == 0 or (i + 1) == total_frames:
                    elapsed = time.perf_counter() - t0
                    print(f"[Three.js] Frame {i + 1}/{total_frames} ({elapsed:.1f}s elapsed)")

            browser.close()
    finally:
        httpd.shutdown()

    # Encode MP4 with FFmpeg
    mp4_path = Path(args.mp4).resolve()
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found! Install ffmpeg first.")

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-framerate", str(args.fps),
        "-i", str(output_dir / "frame_%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    print("[FFmpeg] Encoding MP4...")
    subprocess.run(ffmpeg_cmd, check=True)
    print(f"[Done] Video saved to {mp4_path} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
