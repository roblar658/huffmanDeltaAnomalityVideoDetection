#!/usr/bin/env python3
"""
Delta-Kanonisk Huffman Video Streaming (Server -> TCP -> Klient).

Kjøreflyt i Tkinter GUI:
  1. FASE 1 — BARE VIDEO:
     Viser kun videoen mens den strømmes fra Server til Klient over lokal TCP
     (ingen grafer, tabeller eller kompresjonstall underveis).
  2. FASE 2 — OPPSUMMERINGSVISUALISERING MED HIGHLIGHT-GRAFER & BILDEVISNING:
     Når videoen er ferdig, bytter vinduet automatisk til oppsummeringen.

Inkluderte AI-naturvideoer (i `videos/`):
  - natur_nordlys    : Nordlys over norsk fjord
  - natur_fossefall  : Fossefall i granskog
  - natur_solnedgang : Solnedgang & stormsky over hav

Eksempler:
  python3 main.py
  python3 main.py --preset natur_fossefall
  python3 main.py --preset natur_solnedgang
  python3 main.py --video videos/01_nordlys_fjord.mp4 --frames 0
  python3 main.py --no-gui
"""

from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from network.stream_nodes import run_video_batch
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    VideoSource,
    create_preset_source,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kjør Delta-Huffman video (kun video under kjøring) og vis oppsummering + endringsgrafer til slutt."
    )
    p.add_argument(
        "--preset",
        choices=list(SCENE_PRESETS.keys()),
        default=DEFAULT_PRESET,
        help=f"Innebygd videoklipp/scene dersom --video ikke er oppgitt (standard: {DEFAULT_PRESET}).",
    )
    p.add_argument(
        "--video",
        type=str,
        default=None,
        help="Valgfri sti til egen videofil (.mp4/.dhclip/.avi/.gif) eller bildemappe.",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=90,
        help="Antall bilder som skal kjøres (0 = alle bilder i videofil, standard: 90).",
    )
    p.add_argument("--width", type=int, default=128, help="Bildebredde (standard: 128).")
    p.add_argument("--height", type=int, default=96, help="Bildehøyde (standard: 96).")
    p.add_argument("--fps", type=float, default=15.0, help="Mål-FPS under videoavspilling (standard: 15).")
    p.add_argument("--gray", action="store_true", help="Bruk 1-kanals gråtone i stedet for RGB.")
    p.add_argument("--no-temporal", action="store_true", help="Slå av inter-frame temporal diff.")
    p.add_argument("--stability", type=float, default=0.35, help="EMA-stabilitet (0.00 - 0.90, standard: 0.35).")
    p.add_argument("--no-gui", action="store_true", help="Kjør uten GUI og skriv kun oppsummering i terminal.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    channels = 1 if args.gray else 3
    temporal = not args.no_temporal

    if args.no_gui:
        source: VideoSource
        preset_key = None
        if args.video:
            source = FileVideoSource(args.video, args.width, args.height, channels)
            source_name = f"Fil: {os.path.basename(args.video)}"
            num_frames = args.frames if args.frames > 0 else source.suggested_frame_count(90)
        else:
            preset_key = args.preset
            source = create_preset_source(preset_key, args.width, args.height, channels)
            source_name = SCENE_PRESETS[preset_key]
            num_frames = args.frames if args.frames > 0 else source.suggested_frame_count(90)

        report = run_video_batch(
            source=source,
            num_frames=num_frames,
            stability=args.stability,
            temporal_diff=temporal,
            source_name=source_name,
            preset_key=preset_key,
            video_path=args.video,
        )
        print(f"=== OPPSUMMERING ({report.frame_count} bilder, {report.source_name}) ===")
        print(f"Rådata         : {report.total_raw_bytes / 1024:.1f} KB")
        print(f"Sendt over TCP : {report.total_wire_bytes / 1024:.1f} KB ({report.compression_ratio:.2f}x)")
        print(
            f"Huffman Δ-tab  : {report.total_delta_payload_bytes} B vs {report.total_full_table_bytes} B "
            f"(spart {report.table_saved_pct:.1f}%)"
        )
        print(f"Server / Klient: snitt {report.avg_encode_ms:.1f} ms / {report.avg_decode_ms:.1f} ms")
        print(f"Endrings-spikes: {len(report.change_events)} stk (topp: {report.highlight_indices[:8]})")
        print(f"CRC32-feil     : {report.crc_failures}")
        return

    from gui.app import run_app

    run_app(
        preset=args.preset,
        video_path=args.video,
        num_frames=args.frames,
        width=args.width,
        height=args.height,
        channels=channels,
        temporal_diff=temporal,
        stability=args.stability,
        target_fps=args.fps,
    )


if __name__ == "__main__":
    main()
