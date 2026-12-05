"""
Ekte lokal TCP Server <-> Klient videostrømming (127.0.0.1).

Arkitektur:
- Server-node:
    Tar imot hvert videobilde -> (valgfritt) inter-frame temporal diff ->
    DeltaHuffmanEncoder -> pakker DHVF-pakke -> sender over TCP-socket.
- Klient-node:
    Kjører i egen mottakstråd på TCP-socket -> mottar DHVF-pakke ->
    oppdaterer sin lokale Huffman-tabell med KUN delta-payloaden ->
    dekoder bildedata -> rekonstruerer originalbilde -> verifiserer CRC32.
- BatchRunReport / build_batch_report():
    Samler komplett oppsummering for både Server og Klient opp mot kompresjon,
    inkludert automatisk deteksjon av bilder med store endringer (highlights/spikes).
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from codec.huffman_delta import (
    ALPHABET_SIZE,
    DeltaHuffmanDecoder,
    DeltaHuffmanEncoder,
    DecodeResult,
    EncodeResult,
    FULL_TABLE_BYTES,
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
)
from codec.protocol import (
    FramePacket,
    HEADER_SIZE,
    compute_crc32,
    pack_frame_packet,
    recv_framed_message,
    send_framed_message,
    temporal_diff_decode,
    temporal_diff_encode,
    unpack_frame_packet,
)
from video.generator import VideoSource


@dataclass
class FrameTelemetry:
    frame_id: int
    scene_label: str
    width: int
    height: int
    channels: int
    temporal_diff: bool

    # Server-side data
    server_frame_bytes: bytes
    raw_bytes: int
    update_mode: int
    delta_payload_bytes: int
    compressed_data_bytes: int
    header_bytes: int
    total_wire_bytes: int
    full_huffman_total_bytes: int
    saved_vs_full_table_bytes: int
    entropy_bps: float
    server_avg_bps: float
    server_encode_ms: float
    changed_symbols: List[Tuple[int, int, int]] = field(default_factory=list)

    # Client-side data (mottatt og dekodet over TCP)
    client_frame_bytes: bytes = b""
    client_decode_ms: float = 0.0
    client_kraft_sum: float = 0.0
    client_active_symbols: int = 0
    client_active_lengths: List[int] = field(default_factory=list)
    client_changed_symbols: List[Tuple[int, int, int]] = field(default_factory=list)
    crc_ok: bool = False
    client_crc32: int = 0
    server_crc32: int = 0
    tcp_port: int = 0

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.total_wire_bytes)

    @property
    def saved_pct(self) -> float:
        return (1.0 - self.total_wire_bytes / max(1, self.raw_bytes)) * 100.0


@dataclass
class ChangeEvent:
    """Representerer et bilde med markert Huffman-/kompresjonsendring."""

    frame_idx: int
    frame_id: int
    reason: str
    delta_bytes: int
    changed_symbols: int
    wire_bytes: int
    compression_ratio: float
    severity: float  # Høyere verdi = større endring


@dataclass
class BatchRunReport:
    """Komplett oppsummeringsrapport fra en ferdigkjørt videooverføring (Server -> TCP -> Klient)."""

    source_name: str
    preset_key: Optional[str]
    video_path: Optional[str]
    width: int
    height: int
    channels: int
    temporal_diff: bool
    stability: float
    tcp_port: int

    frames: List[FrameTelemetry]
    wall_time_ms: float
    total_encode_ms: float
    total_decode_ms: float

    total_raw_bytes: int
    total_wire_bytes: int
    total_compressed_data_bytes: int
    total_header_bytes: int
    total_delta_payload_bytes: int
    total_full_table_bytes: int
    total_full_huffman_wire_bytes: int
    crc_failures: int
    mode_counts: Dict[int, int]
    symbol_change_counts: List[int] = field(default_factory=lambda: [0] * ALPHABET_SIZE)
    change_events: List[ChangeEvent] = field(default_factory=list)
    highlight_indices: List[int] = field(default_factory=list)
    delta_threshold_bytes: float = 0.0

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def compression_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_wire_bytes)

    @property
    def full_huffman_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_full_huffman_wire_bytes)

    @property
    def table_saved_bytes(self) -> int:
        return self.total_full_table_bytes - self.total_delta_payload_bytes

    @property
    def table_saved_pct(self) -> float:
        return (self.table_saved_bytes / max(1, self.total_full_table_bytes)) * 100.0

    @property
    def avg_entropy_bps(self) -> float:
        if not self.frames:
            return 0.0
        return sum(f.entropy_bps for f in self.frames) / len(self.frames)

    @property
    def avg_code_len_bps(self) -> float:
        if not self.frames:
            return 0.0
        return sum(f.server_avg_bps for f in self.frames) / len(self.frames)

    @property
    def avg_encode_ms(self) -> float:
        return (self.total_encode_ms / len(self.frames)) if self.frames else 0.0

    @property
    def avg_decode_ms(self) -> float:
        return (self.total_decode_ms / len(self.frames)) if self.frames else 0.0

    @property
    def avg_changed_symbols(self) -> float:
        if not self.frames:
            return 0.0
        return sum(len(f.changed_symbols) for f in self.frames) / len(self.frames)

    @property
    def avg_active_symbols(self) -> float:
        if not self.frames:
            return 0.0
        return sum(f.client_active_symbols for f in self.frames) / len(self.frames)

    @property
    def effective_fps(self) -> float:
        return (self.frame_count / (self.wall_time_ms / 1000.0)) if self.wall_time_ms > 0 else 0.0


def detect_change_events(frames: List[FrameTelemetry]) -> Tuple[List[ChangeEvent], List[int], float]:
    """
    Identifiserer bilder der det skjedde tydelige endringer i Huffman-tabellen
    eller komprimert størrelse (f.eks. startbilde, sceneskift, full tabell-reset
    eller store delta-spikes).
    """
    n = len(frames)
    if n == 0:
        return [], [], 0.0

    deltas = [f.delta_payload_bytes for f in frames]
    chgs = [len(f.changed_symbols) for f in frames]

    # Bruk bilder etter bilde 0 til baseline-statistikk hvis mulig
    tail_d = deltas[1:] if n > 2 else deltas
    tail_c = chgs[1:] if n > 2 else chgs

    mean_d = sum(tail_d) / max(1, len(tail_d))
    var_d = sum((x - mean_d) ** 2 for x in tail_d) / max(1, len(tail_d))
    std_d = math.sqrt(var_d)

    mean_c = sum(tail_c) / max(1, len(tail_c))
    var_c = sum((x - mean_c) ** 2 for x in tail_c) / max(1, len(tail_c))
    std_c = math.sqrt(var_c)

    delta_thresh = max(18.0, mean_d + 0.95 * std_d)
    chg_thresh = max(14.0, mean_c + 0.95 * std_c)

    events: List[ChangeEvent] = []
    highlights: List[int] = []

    for i, f in enumerate(frames):
        reasons: List[str] = []
        severity = 0.0

        if i == 0:
            reasons.append("Starttabell")
            severity += 1.5
        if f.update_mode == MODE_FULL_TABLE:
            reasons.append("Full tabell (128B)")
            severity += 3.0
        if f.delta_payload_bytes >= delta_thresh and f.delta_payload_bytes > 0:
            reasons.append("Stor Δ-payload")
            severity += f.delta_payload_bytes / max(1.0, mean_d)
        if len(f.changed_symbols) >= chg_thresh and len(f.changed_symbols) > 0:
            if "Stor Δ-payload" not in reasons:
                reasons.append("Mange Δ-symboler")
            severity += len(f.changed_symbols) / max(1.0, mean_c)
        if i > 0:
            prev_wire = max(1, frames[i - 1].total_wire_bytes)
            wire_jump = f.total_wire_bytes / prev_wire
            if wire_jump >= 1.65 and (f.total_wire_bytes - prev_wire) >= 1500:
                reasons.append("Sceneskift / Størrelseshopp")
                severity += wire_jump * 1.4

        if reasons:
            highlights.append(i)
            events.append(
                ChangeEvent(
                    frame_idx=i,
                    frame_id=f.frame_id,
                    reason=" + ".join(reasons[:2]),
                    delta_bytes=f.delta_payload_bytes,
                    changed_symbols=len(f.changed_symbols),
                    wire_bytes=f.total_wire_bytes,
                    compression_ratio=f.compression_ratio,
                    severity=severity,
                )
            )

    return events, highlights, delta_thresh


def build_batch_report(
    frames: List[FrameTelemetry],
    wall_time_ms: float,
    source_name: str,
    preset_key: Optional[str],
    video_path: Optional[str],
    width: int,
    height: int,
    channels: int,
    temporal_diff: bool,
    stability: float,
    tcp_port: int,
) -> BatchRunReport:
    """Aggregerer en ferdig liste med FrameTelemetry til en komplett BatchRunReport."""
    mode_counts: Dict[int, int] = {
        MODE_KEEP_PREV: 0,
        MODE_DELTA_UPDATE: 0,
        MODE_FULL_TABLE: 0,
    }
    sym_changes = [0] * ALPHABET_SIZE
    tot_raw = tot_wire = tot_comp = tot_hdr = tot_delta = tot_full_wire = 0
    tot_enc_ms = tot_dec_ms = 0.0
    crc_failures = 0

    for tel in frames:
        tot_raw += tel.raw_bytes
        tot_wire += tel.total_wire_bytes
        tot_comp += tel.compressed_data_bytes
        tot_hdr += tel.header_bytes
        tot_delta += tel.delta_payload_bytes
        tot_full_wire += tel.full_huffman_total_bytes
        tot_enc_ms += tel.server_encode_ms
        tot_dec_ms += tel.client_decode_ms
        mode_counts[tel.update_mode] = mode_counts.get(tel.update_mode, 0) + 1
        if not tel.crc_ok:
            crc_failures += 1
        for sym, _, _ in tel.client_changed_symbols:
            if 0 <= sym < ALPHABET_SIZE:
                sym_changes[sym] += 1

    events, highlights, delta_thresh = detect_change_events(frames)

    return BatchRunReport(
        source_name=source_name,
        preset_key=preset_key,
        video_path=video_path,
        width=width,
        height=height,
        channels=channels,
        temporal_diff=temporal_diff,
        stability=stability,
        tcp_port=tcp_port,
        frames=frames,
        wall_time_ms=wall_time_ms,
        total_encode_ms=tot_enc_ms,
        total_decode_ms=tot_dec_ms,
        total_raw_bytes=tot_raw,
        total_wire_bytes=tot_wire,
        total_compressed_data_bytes=tot_comp,
        total_header_bytes=tot_hdr,
        total_delta_payload_bytes=tot_delta,
        total_full_table_bytes=FULL_TABLE_BYTES * len(frames),
        total_full_huffman_wire_bytes=tot_full_wire,
        crc_failures=crc_failures,
        mode_counts=mode_counts,
        symbol_change_counts=sym_changes,
        change_events=events,
        highlight_indices=highlights,
        delta_threshold_bytes=delta_thresh,
    )


class DeltaHuffmanStreamSession:
    """
    Styrer en live TCP-forbindelse mellom Server (koder) og Klient (dekoder)
    på 127.0.0.1 med synkronisert per-bilde telemetri.
    """

    def __init__(self, stability: float = 0.35, temporal_diff: bool = True) -> None:
        self.encoder = DeltaHuffmanEncoder(stability=stability)
        self.decoder = DeltaHuffmanDecoder()
        self.temporal_diff = temporal_diff

        self._prev_server_frame: Optional[bytes] = None
        self._prev_client_frame: Optional[bytes] = None
        self._frame_id: int = 0

        self._listen_sock: Optional[socket.socket] = None
        self._server_conn: Optional[socket.socket] = None
        self._client_sock: Optional[socket.socket] = None
        self.port: int = 0

        self._lock = threading.Lock()
        self._running = False
        self._client_thread: Optional[threading.Thread] = None
        self._decoded_event = threading.Event()
        self._last_client_result: Optional[
            Tuple[bytes, DecodeResult, float, bool, int, int]
        ] = None
        self._client_error: Optional[str] = None

        self.start()

    def start(self) -> None:
        """Starter lokal TCP-server på ledig port og kobler til klienten."""
        self.close()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        self.port = srv.getsockname()[1]
        self._listen_sock = srv

        accepted: List[socket.socket] = []

        def _accept() -> None:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            accepted.append(conn)

        acc_thread = threading.Thread(target=_accept, daemon=True)
        acc_thread.start()

        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        cli.connect(("127.0.0.1", self.port))
        acc_thread.join(timeout=3.0)
        if not accepted:
            raise RuntimeError("Klarte ikke koble opp lokal TCP server<->klient")

        self._server_conn = accepted[0]
        self._client_sock = cli
        self._running = True

        self._client_thread = threading.Thread(
            target=self._client_recv_loop, name="HuffmanTCPClient", daemon=True
        )
        self._client_thread.start()

    def _client_recv_loop(self) -> None:
        assert self._client_sock is not None
        sock = self._client_sock
        while self._running:
            try:
                raw_msg = recv_framed_message(sock)
                if raw_msg is None:
                    break
                t0 = time.perf_counter()
                pkt = unpack_frame_packet(raw_msg)
                expected_syms = pkt.width * pkt.height * pkt.channels
                dec_res = self.decoder.decode_frame(
                    update_mode=pkt.update_mode,
                    delta_payload=pkt.delta_payload,
                    compressed_data=pkt.compressed_data,
                    bit_count=pkt.bit_count,
                    expected_symbols=expected_syms,
                )
                if pkt.temporal_diff:
                    recon = temporal_diff_decode(
                        dec_res.decoded_data, self._prev_client_frame
                    )
                else:
                    recon = dec_res.decoded_data

                self._prev_client_frame = recon
                decode_ms = (time.perf_counter() - t0) * 1000.0
                cli_crc = compute_crc32(recon)
                crc_ok = cli_crc == pkt.orig_crc32

                self._last_client_result = (
                    recon,
                    dec_res,
                    decode_ms,
                    crc_ok,
                    cli_crc,
                    pkt.orig_crc32,
                )
                self._client_error = None
                self._decoded_event.set()
            except Exception as exc:
                if self._running:
                    self._client_error = str(exc)
                    self._decoded_event.set()
                break

    def set_stability(self, stability: float) -> None:
        with self._lock:
            self.encoder.set_stability(stability)

    def set_temporal_diff(self, enabled: bool) -> None:
        with self._lock:
            if self.temporal_diff != enabled:
                self.temporal_diff = enabled
                self._prev_server_frame = None
                self._prev_client_frame = None

    def reset_codecs(self) -> None:
        with self._lock:
            self.encoder.reset()
            self.decoder.reset()
            self._prev_server_frame = None
            self._prev_client_frame = None
            self._frame_id = 0

    def process_frame(
        self,
        frame_bytes: bytes,
        width: int,
        height: int,
        channels: int,
        scene_label: str,
    ) -> FrameTelemetry:
        """
        Koder bildet på Serveren, sender over TCP til Klienten, og returnerer
        komplett telemetri fra både Server og Klient.
        """
        with self._lock:
            assert self._server_conn is not None
            fid = self._frame_id
            self._frame_id += 1

            t0 = time.perf_counter()
            orig_crc = compute_crc32(frame_bytes)
            use_tdiff = self.temporal_diff and (
                self._prev_server_frame is not None
                and len(self._prev_server_frame) == len(frame_bytes)
            )
            if use_tdiff:
                symbols_to_encode = temporal_diff_encode(
                    frame_bytes, self._prev_server_frame
                )
            else:
                symbols_to_encode = frame_bytes

            self._prev_server_frame = frame_bytes

            enc: EncodeResult = self.encoder.encode_frame(symbols_to_encode)
            encode_ms = (time.perf_counter() - t0) * 1000.0

            pkt = FramePacket(
                frame_id=fid,
                width=width,
                height=height,
                channels=channels,
                update_mode=enc.update_mode,
                temporal_diff=use_tdiff,
                orig_crc32=orig_crc,
                bit_count=enc.bit_count,
                delta_payload=enc.delta_payload,
                compressed_data=enc.compressed_data,
            )
            wire_bytes = pack_frame_packet(pkt)

            # Send over ekte TCP-socket og vent på klientens dekoding
            self._decoded_event.clear()
            send_framed_message(self._server_conn, wire_bytes)

            if not self._decoded_event.wait(timeout=5.0):
                raise TimeoutError("Tidsavbrudd ved venting på TCP-klientens dekoding")
            if self._client_error:
                raise RuntimeError(f"Klientfeil: {self._client_error}")
            assert self._last_client_result is not None

            recon, dec_res, decode_ms, crc_ok, cli_crc, srv_crc = (
                self._last_client_result
            )

            return FrameTelemetry(
                frame_id=fid,
                scene_label=scene_label,
                width=width,
                height=height,
                channels=channels,
                temporal_diff=use_tdiff,
                server_frame_bytes=frame_bytes,
                raw_bytes=enc.raw_bytes,
                update_mode=enc.update_mode,
                delta_payload_bytes=len(enc.delta_payload),
                compressed_data_bytes=len(enc.compressed_data),
                header_bytes=HEADER_SIZE,
                total_wire_bytes=len(wire_bytes),
                full_huffman_total_bytes=enc.full_huffman_total_bytes + HEADER_SIZE,
                saved_vs_full_table_bytes=enc.saved_vs_full_table_bytes,
                entropy_bps=enc.entropy_bps,
                server_avg_bps=enc.avg_code_len_bps,
                server_encode_ms=encode_ms,
                changed_symbols=enc.changed_symbols,
                client_frame_bytes=recon,
                client_decode_ms=decode_ms,
                client_kraft_sum=dec_res.kraft_value,
                client_active_symbols=dec_res.active_symbol_count,
                client_active_lengths=dec_res.active_lengths,
                client_changed_symbols=dec_res.changed_symbols,
                crc_ok=crc_ok,
                client_crc32=cli_crc,
                server_crc32=srv_crc,
                tcp_port=self.port,
            )

    def close(self) -> None:
        self._running = False
        for s in (self._server_conn, self._client_sock, self._listen_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._server_conn = None
        self._client_sock = None
        self._listen_sock = None


def run_video_batch(
    source: VideoSource,
    num_frames: int,
    stability: float = 0.35,
    temporal_diff: bool = True,
    source_name: str = "Video",
    preset_key: Optional[str] = None,
    video_path: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> BatchRunReport:
    """
    Kjører hele videostrømmen fra Server til Klient over lokal TCP og
    returnerer komplett BatchRunReport med detekterte endrings-highlights.
    """
    if num_frames <= 0:
        num_frames = source.suggested_frame_count(90)

    source.reset()
    session = DeltaHuffmanStreamSession(stability=stability, temporal_diff=temporal_diff)
    frames: List[FrameTelemetry] = []
    port = session.port

    t_start = time.perf_counter()
    try:
        for i in range(num_frames):
            frame_bytes, label = source.next_frame()
            tel = session.process_frame(
                frame_bytes, source.width, source.height, source.channels, label
            )
            frames.append(tel)
            if progress_cb is not None:
                progress_cb(i + 1, num_frames)
    finally:
        session.close()

    wall_ms = (time.perf_counter() - t_start) * 1000.0
    return build_batch_report(
        frames=frames,
        wall_time_ms=wall_ms,
        source_name=source_name,
        preset_key=preset_key,
        video_path=video_path,
        width=source.width,
        height=source.height,
        channels=source.channels,
        temporal_diff=temporal_diff,
        stability=stability,
        tcp_port=port,
    )
