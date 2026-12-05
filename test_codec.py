"""
Automatisk testpakke for Delta-Kanonisk Huffman videokodek og TCP-strøm.
Kjør med: python3 test_codec.py
"""

from __future__ import annotations
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.huffman_delta import (
    ALPHABET_SIZE,
    MAX_CODE_BITS,
    CanonicalCodebook,
    DeltaHuffmanDecoder,
    DeltaHuffmanEncoder,
    build_length_limited_lengths,
    decode_delta_lengths,
    encode_delta_lengths,
    kraft_sum,
)
from network.stream_nodes import DeltaHuffmanStreamSession, run_video_batch
from video.generator import ProceduralVideoSource


def test_fibonacci_length_limiting() -> None:
    """Verifiserer lengdebegrensning (<= 15 bit) og Kraft <= 1 på verste-fall Fibonacci-vekter."""
    weights = [0] * ALPHABET_SIZE
    a, b = 1, 1
    for i in range(40):
        weights[i] = a
        a, b = b, a + b
    lengths = build_length_limited_lengths(weights, MAX_CODE_BITS)
    assert max(lengths) <= MAX_CODE_BITS, f"Overskred maks lengde: {max(lengths)}"
    for i in range(40):
        assert lengths[i] >= 1, f"Aktivt symbol {i} fikk lengde 0"
    k = kraft_sum(lengths)
    assert k <= 1.0 + 1e-12, f"Kraft-ulikheten brutt: {k}"

    cb = CanonicalCodebook(lengths)
    sample = bytes([i for i in range(40) for _ in range(i + 1)])
    enc, bits = cb.encode(sample)
    dec = cb.decode(enc, bits, len(sample))
    assert dec == sample, "Tapsfri dekoding feilet på Fibonacci-fordeling"
    print("[OK] test_fibonacci_length_limiting (max_len =", max(lengths), f"kraft={k:.6f})")


def test_single_and_edge_symbols() -> None:
    """Tester ekstreme tilfeller: 1 symbol, 2 symboler, alle 256 symboler."""
    enc = DeltaHuffmanEncoder(stability=0.0)
    dec = DeltaHuffmanDecoder()

    cases = [
        b"\x42" * 500,                  # Kun 1 unikt symbol
        b"\x00\xff" * 250,              # 2 symboler på ytterkantene (gap=255)
        bytes(range(256)) * 4,          # Alle 256 symboler likt fordelt
        b"\x07" * 1000 + b"\x08" * 3,   # Svært skjev fordeling
    ]
    for idx, payload in enumerate(cases):
        er = enc.encode_frame(payload)
        dr = dec.decode_frame(
            er.update_mode, er.delta_payload, er.compressed_data, er.bit_count, len(payload)
        )
        assert dr.decoded_data == payload, f"Feil på edge-case {idx}"
        assert dr.active_lengths == er.active_lengths, f"Tabell-drift på edge-case {idx}"
        assert dr.kraft_value <= 1.0 + 1e-12
    print("[OK] test_single_and_edge_symbols")


def test_delta_packing_roundtrip() -> None:
    """Tester bit-pakket delta-koding på 200 tilfeldige tabelloverganger."""
    rng = random.Random(2026)
    prev = [0] * ALPHABET_SIZE
    for step in range(200):
        curr = list(prev)
        n_changes = rng.choice([1, 2, 5, 15, 60, 200, 256])
        for sym in rng.sample(range(ALPHABET_SIZE), n_changes):
            delta = rng.choice([-2, -1, 1, 2, 5, -4])
            nxt = max(0, min(15, curr[sym] + delta))
            if nxt == curr[sym]:
                nxt = (curr[sym] + 1) % 16
            curr[sym] = nxt
        packed, changes = encode_delta_lengths(prev, curr)
        unpacked, dec_changes = decode_delta_lengths(prev, packed)
        assert unpacked == curr, f"Delta-pakking feilet i steg {step}"
        assert dec_changes == changes
        prev = curr
    print("[OK] test_delta_packing_roundtrip (200 overganger)")


def test_full_tcp_video_stream() -> None:
    """Tester ende-til-ende TCP Server <-> Klient strømming over 120 bilder."""
    for temporal in (True, False):
        src = ProceduralVideoSource(preset="dynamisk", width=128, height=96, channels=3)
        session = DeltaHuffmanStreamSession(stability=0.35, temporal_diff=temporal)
        try:
            total_raw = 0
            total_wire = 0
            total_full = 0
            total_delta_payload = 0
            for _ in range(120):
                frame, label = src.next_frame()
                tel = session.process_frame(frame, src.width, src.height, src.channels, label)
                assert tel.crc_ok, f"CRC-feil i bilde {tel.frame_id}"
                assert tel.client_frame_bytes == frame, f"Pikselfeil i bilde {tel.frame_id}"
                assert tel.client_kraft_sum <= 1.0 + 1e-9
                total_raw += tel.raw_bytes
                total_wire += tel.total_wire_bytes
                total_full += tel.full_huffman_total_bytes
                total_delta_payload += tel.delta_payload_bytes

            ratio = total_raw / max(1, total_wire)
            saved_tbl = (128 * 120) - total_delta_payload
            print(
                f"[OK] test_full_tcp_video_stream (temporal={temporal}): "
                f"120 bilder, rå={total_raw/1024:.1f} KB -> wire={total_wire/1024:.1f} KB "
                f"({ratio:.2f}x), delta-tabell={total_delta_payload} B vs full={128*120} B "
                f"(spart {saved_tbl} B i tabell-overhead)"
            )
        finally:
            session.close()




def test_headless_batch_run() -> None:
    """Tester komplett batch-kjøring uten GUI og verifiserer BatchRunReport."""
    src = ProceduralVideoSource(preset="dynamisk", width=128, height=96, channels=3)
    report = run_video_batch(
        source=src,
        num_frames=60,
        stability=0.35,
        temporal_diff=True,
        source_name="Dynamisk test",
        preset_key="dynamisk",
    )
    assert report.frame_count == 60
    assert report.crc_failures == 0
    assert report.total_wire_bytes < report.total_raw_bytes
    assert report.total_delta_payload_bytes < report.total_full_table_bytes
    print(
        f"[OK] test_headless_batch_run: {report.frame_count} bilder på "
        f"{report.wall_time_ms/1000:.2f}s ({report.effective_fps:.1f} FPS), "
        f"rate={report.compression_ratio:.2f}x, spart tabell={report.table_saved_pct:.1f}%"
    )




def test_change_event_highlights() -> None:
    """Verifiserer automatisk deteksjon av store endringer (highlights) og piksel-diff PPM."""
    from video.generator import frames_diff_to_ppm

    src = ProceduralVideoSource(preset="dynamisk", width=128, height=96, channels=3)
    report = run_video_batch(
        source=src,
        num_frames=90,
        stability=0.35,
        temporal_diff=True,
        source_name="Dynamisk highlight-test",
        preset_key="dynamisk",
    )
    assert len(report.change_events) >= 3, f"Forventet minst 3 endrings-highlights, fikk {len(report.change_events)}"
    assert 0 in report.highlight_indices
    # Sceneskift skjer ved bilde 30 og 60 i dynamisk scene
    assert 30 in report.highlight_indices, f"Sceneskift #30 ikke fanget opp: {report.highlight_indices}"
    assert 60 in report.highlight_indices, f"Sceneskift #60 ikke fanget opp: {report.highlight_indices}"

    # Verifiser piksel-diff PPM
    ppm = frames_diff_to_ppm(
        report.frames[30].server_frame_bytes,
        report.frames[29].server_frame_bytes,
        report.width,
        report.height,
        report.channels,
    )
    assert ppm.startswith(b"P6\n128 96\n255\n")
    print(
        f"[OK] test_change_event_highlights: {len(report.change_events)} highlights "
        f"(indices={report.highlight_indices[:8]})"
    )




def test_nature_video_clips() -> None:
    """Verifiserer alle 3 AI-naturvideoene (.dhclip og .mp4) ende-til-ende over TCP."""
    from video.generator import BUILTIN_VIDEO_CLIPS, create_preset_source

    for key, (title, dh_path) in BUILTIN_VIDEO_CLIPS.items():
        mp4_path = os.path.splitext(dh_path)[0] + ".mp4"
        assert os.path.exists(dh_path), f"Mangler {dh_path}"
        assert os.path.exists(mp4_path), f"Mangler {mp4_path}"

        src = create_preset_source(key, width=128, height=96, channels=3)
        report = run_video_batch(
            source=src,
            num_frames=90,
            stability=0.35,
            temporal_diff=True,
            source_name=title,
            preset_key=key,
        )
        assert report.frame_count == 90
        assert report.crc_failures == 0, f"CRC-feil på {key}"
        assert report.total_wire_bytes < report.total_raw_bytes
        assert len(report.change_events) >= 1
        print(
            f"[OK] {key:<18s}: 90 bilder, {report.total_raw_bytes/1024:.0f} KB -> "
            f"{report.total_wire_bytes/1024:.1f} KB ({report.compression_ratio:.2f}x), "
            f"Δ-tab={report.total_delta_payload_bytes}B (spart {report.table_saved_pct:.1f}%), "
            f"spikes={len(report.change_events)}"
        )


if __name__ == "__main__":
    test_fibonacci_length_limiting()
    test_single_and_edge_symbols()
    test_delta_packing_roundtrip()
    test_full_tcp_video_stream()
    test_headless_batch_run()
    test_change_event_highlights()
    test_nature_video_clips()
    print("\nALLE TESTER BESTÅTT!")
