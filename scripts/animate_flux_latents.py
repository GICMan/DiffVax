#!/usr/bin/env python3
"""Animate a closed walk through image latents decoded by the FLUX.2 VAE."""

import argparse
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

LOCAL_MODEL = Path(__file__).resolve().parents[1] / ".cache/models/flux2-klein-base-4b"
MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"


def latent_walk(anchors, frames_per_segment):
    """Ease between consecutive anchors, including the last-to-first segment."""
    for index, start in enumerate(anchors):
        end = anchors[(index + 1) % len(anchors)]
        for frame in range(frames_per_segment):
            # Exclude each segment's endpoint: it's the next segment's first frame.
            t = frame / frames_per_segment
            yield start.lerp(end, (1 - math.cos(math.pi * t)) / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "images", nargs="+", type=Path, help="Two or more anchors, in playback order"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/flux_latent_walk/loop.mp4")
    )
    parser.add_argument(
        "--model",
        default=str(LOCAL_MODEL) if (LOCAL_MODEL / "vae").is_dir() else MODEL_ID,
        help="FLUX.2 pipeline directory or Hub ID (only its vae subfolder is loaded)",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--size", type=int, default=384, help="Square center crop, in pixels"
    )
    parser.add_argument("--frames-per-segment", type=int, default=48)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    if len(args.images) < 2:
        parser.error("provide at least two anchor images")
    if args.size < 16 or args.size % 16:
        parser.error("--size must be a positive multiple of 16")
    if args.frames_per_segment < 2 or args.fps < 1:
        parser.error(
            "--frames-per-segment must be at least 2 and --fps must be positive"
        )
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("ffmpeg with libx264 is required on PATH")

    import torch
    from diffusers import AutoencoderKLFlux2

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    vae = (
        AutoencoderKLFlux2.from_pretrained(
            args.model, subfolder="vae", torch_dtype=torch.float32
        )
        .to(device)
        .eval()
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), TemporaryDirectory(dir=args.output.parent) as tmp:
        anchors = []
        for path in args.images:
            with Image.open(path) as image:
                crop = ImageOps.fit(
                    ImageOps.exif_transpose(image).convert("RGB"),
                    (args.size, args.size),
                    Image.Resampling.LANCZOS,
                )
            pixels = torch.frombuffer(bytearray(crop.tobytes()), dtype=torch.uint8)
            pixels = (
                pixels.reshape(args.size, args.size, 3).permute(2, 0, 1).unsqueeze(0)
            )
            pixels = pixels.to(device=device, dtype=vae.dtype) / 127.5 - 1
            anchors.append(vae.encode(pixels).latent_dist.mode())

        # FLUX.2's patchification and fixed normalization are affine, so the
        # same interpolation can be done directly in native VAE coordinates.
        video = Path(tmp) / "loop.mp4"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{args.size}x{args.size}",
            "-framerate",
            str(args.fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                with encoder.stdin as stream:
                    for latent in latent_walk(anchors, args.frames_per_segment):
                        rgb = vae.decode(latent).sample[0]
                        frame = (
                            ((rgb + 1) * 127.5).clamp(0, 255).round().to(torch.uint8)
                        )
                        stream.write(
                            frame.permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
                        )
            except BrokenPipeError as exc:
                raise SystemExit(
                    "ffmpeg stopped before the video was complete; see its error above"
                ) from exc
            if encoder.wait():
                raise SystemExit("ffmpeg encoding failed; see its error above")
        video.replace(args.output)

    count = len(anchors) * args.frames_per_segment
    print(
        f"Wrote {args.output} ({count} frames, {count / args.fps:g}s, "
        f"{args.size}x{args.size})"
    )


if __name__ == "__main__":
    main()
