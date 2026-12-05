"""
Binær nettverksprotokoll (DHVF) for videostrømming med per-bilde
Delta-Huffman-oppdatering som payload.

Pakkestruktur (Big-Endian):
  Offset  Størrelse  Felt
  0       4 B        Magic: b"DHVF" (Delta Huffman Video Frame)
  4       4 B        frame_id (uint32)
  8       2 B        width (uint16)
  10      2 B        height (uint16)
  12      1 B        channels (uint8: 1=Gråtone, 3=RGB)
  13      1 B        flags (uint8: bits 0..1=update_mode, bit 2=temporal_diff)
  14      4 B        orig_crc32 (uint32: CRC32 av ukomprimerte originalbytes)
  18      2 B        delta_payload_len (uint16)
  20      4 B        bit_count (uint32: eksakt antall kodede databit)
  24      4 B        compressed_len (uint32)
  ---------------------------------------------------------
  Header total: 28 bytes
  28      delta_payload_len   Huffman delta-oppdatering (eller full tabell)
  ...     compressed_len      Huffman-komprimert bildedata
"""

from __future__ import annotations
from dataclasses import dataclass
import socket
import struct
import zlib
from typing import Optional

MAGIC = b"DHVF"
HEADER_FMT = ">4sIHHBBIHII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 28 bytes

FLAG_MODE_MASK = 0x03
FLAG_TEMPORAL_DIFF = 0x04


@dataclass
class FramePacket:
    frame_id: int
    width: int
    height: int
    channels: int
    update_mode: int
    temporal_diff: bool
    orig_crc32: int
    bit_count: int
    delta_payload: bytes
    compressed_data: bytes

    @property
    def header_bytes(self) -> int:
        return HEADER_SIZE

    @property
    def total_wire_bytes(self) -> int:
        return HEADER_SIZE + len(self.delta_payload) + len(self.compressed_data)


def pack_frame_packet(pkt: FramePacket) -> bytes:
    flags = (pkt.update_mode & FLAG_MODE_MASK) | (
        FLAG_TEMPORAL_DIFF if pkt.temporal_diff else 0
    )
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        pkt.frame_id,
        pkt.width,
        pkt.height,
        pkt.channels,
        flags,
        pkt.orig_crc32 & 0xFFFFFFFF,
        len(pkt.delta_payload),
        pkt.bit_count,
        len(pkt.compressed_data),
    )
    return header + pkt.delta_payload + pkt.compressed_data


def unpack_frame_packet(raw: bytes) -> FramePacket:
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Pakke for kort: {len(raw)} < {HEADER_SIZE}")
    (
        magic,
        frame_id,
        width,
        height,
        channels,
        flags,
        orig_crc32,
        delta_len,
        bit_count,
        comp_len,
    ) = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])

    if magic != MAGIC:
        raise ValueError(f"Ugyldig pakke-magic: {magic!r}")

    expected_total = HEADER_SIZE + delta_len + comp_len
    if len(raw) != expected_total:
        raise ValueError(f"Pakkelengde stemmer ikke: {len(raw)} != {expected_total}")

    d_start = HEADER_SIZE
    d_end = d_start + delta_len
    delta_payload = raw[d_start:d_end]
    compressed_data = raw[d_end : d_end + comp_len]

    return FramePacket(
        frame_id=frame_id,
        width=width,
        height=height,
        channels=channels,
        update_mode=flags & FLAG_MODE_MASK,
        temporal_diff=bool(flags & FLAG_TEMPORAL_DIFF),
        orig_crc32=orig_crc32,
        bit_count=bit_count,
        delta_payload=delta_payload,
        compressed_data=compressed_data,
    )


def compute_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def temporal_diff_encode(curr: bytes, prev: Optional[bytes]) -> bytes:
    """
    Beregner tapsfri inter-frame residual: (curr[i] - prev[i]) mod 256.
    Reduserer entropi drastisk i rolige videosekvenser.
    """
    if prev is None or len(prev) != len(curr):
        return curr
    return bytes((a - b) & 0xFF for a, b in zip(curr, prev))


def temporal_diff_decode(residual: bytes, prev: Optional[bytes]) -> bytes:
    """Rekonstruerer tapsfritt bilde fra inter-frame residual: (prev[i] + residual[i]) mod 256."""
    if prev is None or len(prev) != len(residual):
        return residual
    return bytes((a + b) & 0xFF for a, b in zip(prev, residual))


def send_framed_message(sock: socket.socket, payload: bytes) -> None:
    """Sender lengdeprefikset TCP-melding (4-byte lengde + payload)."""
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_framed_message(sock: socket.socket) -> Optional[bytes]:
    """Leser én komplett lengdeprefikset TCP-melding. Returnerer None ved lukket tilkobling."""
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    if length == 0:
        return b""
    return _recv_exact(sock, length)
