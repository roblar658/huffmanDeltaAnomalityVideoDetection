#!/usr/bin/env python3
"""
Kommandolinje-benchmark for Delta-Kanonisk Huffman videostrømming over lokal TCP.
Kjør med: python3 benchmark.py
"""

from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.huffman_delta import FULL_TABLE_BYTES, MODE_NAMES
from network.stream_nodes import DeltaHuffmanStreamSession
from video.generator import ProceduralVideoSource


def run_benchmark(frames: int = 90, preset: str = "dynamisk", temporal_diff: bool = True) -> None:
    src = ProceduralVideoSource(preset=preset, width=128, height=96, channels=3)
    session = DeltaHuffmanStreamSession(stability=0.35, temporal_diff=temporal_diff)
    try:
        print(
            f"=== Delta-Huffman TCP Benchmark ({frames} bilder, preset={preset}, temporal_diff={temporal_diff}) ==="
        )
        print(
            f"{'Frm':>4} | {'Scene':<28} | {'Modus':<17} | {'Δ-Tabell':>8} | {'Endr':>4} | "
            f"{'Wire':>7} | {'Rate':>6} | {'H(X)':>5} | {'CRC':<4}"
        )
        print("-" * 104)

        tot_raw = tot_wire = tot_delta = tot_full_wire = 0
        for _ in range(frames):
            fb, label = src.next_frame()
            t = session.process_frame(fb, src.width, src.height, src.channels, label)
            tot_raw += t.raw_bytes
            tot_wire += t.total_wire_bytes
            tot_delta += t.delta_payload_bytes
            tot_full_wire += t.full_huffman_total_bytes

            if t.frame_id < 10 or t.frame_id % 10 == 0 or t.frame_id in (29, 30, 31, 59, 60, 61):
                ratio = t.raw_bytes / max(1, t.total_wire_bytes)
                print(
                    f"{t.frame_id:4d} | {t.scene_label:<28} | {MODE_NAMES[t.update_mode]:<17} | "
                    f"{t.delta_payload_bytes:6d} B | {len(t.changed_symbols):4d} | "
                    f"{t.total_wire_bytes:5d} B | {ratio:5.2f}x | {t.entropy_bps:5.2f} | "
                    f"{'OK' if t.crc_ok else 'FEIL'}"
                )

        full_tbl_tot = FULL_TABLE_BYTES * frames
        saved_tbl = full_tbl_tot - tot_delta
        print("-" * 104)
        print(f"Totalt rådata          : {tot_raw / 1024:.1f} KB")
        print(f"Totalt sendt over TCP  : {tot_wire / 1024:.1f} KB ({tot_raw / max(1, tot_wire):.2f}x kompresjon)")
        print(f"Standard full-tabell   : {full_tbl_tot} B tabell-overhead ({tot_full_wire / 1024:.1f} KB totalt)")
        print(
            f"Vår Delta-Huffman      : {tot_delta} B tabell-overhead "
            f"(sparte {saved_tbl} B = {saved_tbl / full_tbl_tot * 100:.1f}% av tabellkostnaden)"
        )
    finally:
        session.close()


if __name__ == "__main__":
    run_benchmark()
