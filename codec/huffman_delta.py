"""
Tilpasset Delta-Kanonisk Huffman-kode (DCH) med dynamisk per-bilde oppdatering.

Egenskaper:
- Egenimplementert binær min-heap og merge-sort (ingen heapq/.sort()).
- Lengdebegrenset kanonisk Huffman (maks 15 bit per symbol) med Kraft-garanti.
- Komprimerer og sender KUN endringene (delta) i kodelengde-tabellen per bilde
  ved hjelp av bit-pakket gap- og delta-koding.
- Kostnadsstyrt modusvalg per bilde:
    * MODE_KEEP_PREV (0): 0 byte tabell-payload dersom eksisterende tabell dekker
      alle aktive symboler og gir mindre totalstørrelse enn å sende delta.
    * MODE_DELTA_UPDATE (1): Sender kun endrede symboler som kompakt bitstrøm.
    * MODE_FULL_TABLE (2): Fallback til 128-byte pakket 4-bits tabell dersom
      delta-payloaden ville blitt større (f.eks. bilde 0 eller ekstremt sceneskift).
- Rask 10-bits oppslagstabell (LUT) for dekoding i ren Python 3.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

ALPHABET_SIZE = 256
MAX_CODE_BITS = 15
LUT_BITS = 10
LUT_SIZE = 1 << LUT_BITS
LUT_MASK = LUT_SIZE - 1
FULL_TABLE_BYTES = ALPHABET_SIZE // 2  # 256 * 4 bits = 128 bytes

MODE_KEEP_PREV = 0
MODE_DELTA_UPDATE = 1
MODE_FULL_TABLE = 2

MODE_NAMES = {
    MODE_KEEP_PREV: "BEHOLDT (0 B)",
    MODE_DELTA_UPDATE: "DELTA-OPPDATERING",
    MODE_FULL_TABLE: "FULL TABELL (KEY)",
}


class CustomMinHeap:
    """Egenimplementert binær min-heap for Huffman-trebygging."""

    __slots__ = ("_data",)

    def __init__(self) -> None:
        self._data: List[Tuple[int, int, int]] = []

    def __len__(self) -> int:
        return len(self._data)

    def push(self, item: Tuple[int, int, int]) -> None:
        data = self._data
        data.append(item)
        i = len(data) - 1
        while i > 0:
            parent = (i - 1) >> 1
            if data[i] < data[parent]:
                data[i], data[parent] = data[parent], data[i]
                i = parent
            else:
                break

    def pop(self) -> Tuple[int, int, int]:
        data = self._data
        top = data[0]
        last = data.pop()
        n = len(data)
        if n > 0:
            data[0] = last
            i = 0
            while True:
                left = (i << 1) + 1
                if left >= n:
                    break
                right = left + 1
                smallest = left
                if right < n and data[right] < data[left]:
                    smallest = right
                if data[smallest] < data[i]:
                    data[i], data[smallest] = data[smallest], data[i]
                    i = smallest
                else:
                    break
        return top


def custom_merge_sort(items: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Egenimplementert stabil merge-sort for (nøkkel, verdi)-tupler."""
    n = len(items)
    if n <= 1:
        return items[:]
    mid = n >> 1
    left = custom_merge_sort(items[:mid])
    right = custom_merge_sort(items[mid:])
    res: List[Tuple[int, int]] = []
    i = 0
    j = 0
    nl = len(left)
    nr = len(right)
    while i < nl and j < nr:
        if left[i] <= right[j]:
            res.append(left[i])
            i += 1
        else:
            res.append(right[j])
            j += 1
    if i < nl:
        res.extend(left[i:])
    if j < nr:
        res.extend(right[j:])
    return res


def compute_histogram(data: bytes) -> List[int]:
    """Beregner eksakt 256-symbolers histogram."""
    hist = [0] * ALPHABET_SIZE
    for b in data:
        hist[b] += 1
    return hist


def compute_entropy(hist: List[int]) -> float:
    """Beregner Shannon-entropi H(X) i bit per symbol."""
    total = sum(hist)
    if total == 0:
        return 0.0
    inv_total = 1.0 / total
    h = 0.0
    for c in hist:
        if c > 0:
            p = c * inv_total
            h -= p * math.log2(p)
    return h


def kraft_sum(lengths: List[int]) -> float:
    """Beregner Kraft-McMillan-summen sum(2^-L_i) for alle aktive symboler."""
    total = 0.0
    for l in lengths:
        if l > 0:
            total += 2.0 ** (-l)
    return total


def build_length_limited_lengths(
    weights: List[int], max_bits: int = MAX_CODE_BITS
) -> List[int]:
    """
    Bygger lengdebegrensede Huffman-kodelengder (1..max_bits) for alle symboler
    med vekt > 0, og 0 for inaktive symboler.

    Garanterer Kraft-summen <= 1.0 og gyldig prefiksfri kanonisk kode.
    """
    active = [s for s in range(ALPHABET_SIZE) if weights[s] > 0]
    lengths = [0] * ALPHABET_SIZE
    k = len(active)
    if k == 0:
        return lengths
    if k == 1:
        lengths[active[0]] = 1
        return lengths

    # Bygg Huffman-tre med egen CustomMinHeap
    # Node-IDer: 0..255 = bladnoder (symboler), >=256 = interne noder
    heap = CustomMinHeap()
    left_child: Dict[int, int] = {}
    right_child: Dict[int, int] = {}

    for sym in active:
        heap.push((weights[sym], 0, sym))

    next_node = ALPHABET_SIZE
    while len(heap) > 1:
        w1, h1, n1 = heap.pop()
        w2, h2, n2 = heap.pop()
        left_child[next_node] = n1
        right_child[next_node] = n2
        h = (h1 if h1 > h2 else h2) + 1
        heap.push((w1 + w2, h, next_node))
        next_node += 1

    _, _, root = heap.pop()

    # Iterativ dybde-traversering (unngår rekursjonsgrense)
    stack = [(root, 0)]
    max_depth = 0
    while stack:
        node, depth = stack.pop()
        if node < ALPHABET_SIZE:
            lengths[node] = depth
            if depth > max_depth:
                max_depth = depth
        else:
            stack.append((left_child[node], depth + 1))
            stack.append((right_child[node], depth + 1))

    if max_depth <= max_bits:
        return lengths

    # Lengdebegrensning med eksakt heltalls-Kraft-budsjett: W = 2^max_bits
    budget = 1 << max_bits
    for sym in active:
        if lengths[sym] > max_bits:
            lengths[sym] = max_bits

    # Sorter aktive symboler etter stigende vekt (lavest frekvens først)
    ordered_asc = custom_merge_sort([(weights[s], s) for s in active])
    active_asc = [s for _, s in ordered_asc]

    kraft_int = 0
    for sym in active:
        kraft_int += 1 << (max_bits - lengths[sym])

    # Steg 1: Reduser Kraft-overløp ved å forlenge koder med minst frekvens
    while kraft_int > budget:
        changed = False
        for sym in active_asc:
            l = lengths[sym]
            if l < max_bits:
                lengths[sym] = l + 1
                kraft_int -= 1 << (max_bits - (l + 1))
                changed = True
                if kraft_int <= budget:
                    break
        if not changed:
            break

    # Steg 2: Fyll opp ledig Kraft-kapasitet ved å forkorte høyfrekvente symboler
    active_desc = active_asc[::-1]
    while kraft_int < budget:
        improved = False
        for sym in active_desc:
            l = lengths[sym]
            if l > 1:
                add_cost = 1 << (max_bits - l)
                if kraft_int + add_cost <= budget:
                    lengths[sym] = l - 1
                    kraft_int += add_cost
                    improved = True
                    if kraft_int == budget:
                        break
        if not improved:
            break

    return lengths


class CanonicalCodebook:
    """
    Kanonisk Huffman-kodetabell med rask LUT-dekoder.
    Konstrueres deterministisk utelukkende fra kodelengde-vektoren L[0..255].
    """

    __slots__ = (
        "lengths",
        "codes",
        "max_len",
        "active_count",
        "lut_sym",
        "lut_len",
        "first_code",
        "first_index",
        "ordered_syms",
    )

    def __init__(self, lengths: List[int]) -> None:
        self.lengths: List[int] = list(lengths)
        self.codes: List[int] = [0] * ALPHABET_SIZE
        self.max_len: int = 0
        self.active_count: int = 0
        self.lut_sym: List[int] = [-1] * LUT_SIZE
        self.lut_len: List[int] = [0] * LUT_SIZE
        self.first_code: List[int] = [0] * (MAX_CODE_BITS + 2)
        self.first_index: List[int] = [0] * (MAX_CODE_BITS + 2)
        self.ordered_syms: List[int] = []
        self._build()

    def _build(self) -> None:
        lengths = self.lengths
        bl_count = [0] * (MAX_CODE_BITS + 1)
        max_len = 0
        active = 0
        for s in range(ALPHABET_SIZE):
            l = lengths[s]
            if l > 0:
                bl_count[l] += 1
                active += 1
                if l > max_len:
                    max_len = l
        self.max_len = max_len
        self.active_count = active
        if active == 0:
            return

        # Kanonisk startkode per lengde
        next_code = [0] * (MAX_CODE_BITS + 2)
        code = 0
        for bits in range(1, MAX_CODE_BITS + 1):
            code = (code + bl_count[bits - 1]) << 1
            next_code[bits] = code
            self.first_code[bits] = code

        # Bygg ordnet symboltabell per lengde (for fallback-dekoding > LUT_BITS)
        offsets = [0] * (MAX_CODE_BITS + 2)
        idx = 0
        for bits in range(1, MAX_CODE_BITS + 1):
            self.first_index[bits] = idx
            offsets[bits] = idx
            idx += bl_count[bits]
        self.first_index[MAX_CODE_BITS + 1] = idx
        ordered = [0] * active

        codes = self.codes
        lut_sym = self.lut_sym
        lut_len = self.lut_len

        for sym in range(ALPHABET_SIZE):
            l = lengths[sym]
            if l > 0:
                c = next_code[l]
                next_code[l] = c + 1
                codes[sym] = c
                ordered[offsets[l]] = sym
                offsets[l] += 1

                # Fyll 10-bits direkte oppslagstabell for koder <= LUT_BITS
                if l <= LUT_BITS:
                    shift = LUT_BITS - l
                    start = c << shift
                    end = start + (1 << shift)
                    for k in range(start, end):
                        lut_sym[k] = sym
                        lut_len[k] = l

        self.ordered_syms = ordered

    def can_encode_histogram(self, hist: List[int]) -> bool:
        lengths = self.lengths
        for s in range(ALPHABET_SIZE):
            if hist[s] > 0 and lengths[s] == 0:
                return False
        return True

    def bit_cost_for_histogram(self, hist: List[int]) -> int:
        lengths = self.lengths
        total = 0
        for s in range(ALPHABET_SIZE):
            c = hist[s]
            if c > 0:
                l = lengths[s]
                if l == 0:
                    return -1
                total += c * l
        return total

    def encode(self, data: bytes) -> Tuple[bytes, int]:
        """Koder rå bytes til kompakt bitstrøm. Returnerer (packed_bytes, bit_count)."""
        codes = self.codes
        lengths = self.lengths
        out = bytearray()
        buf = 0
        nbits = 0
        total_bits = 0

        # Batch-tømming hver gang buf >= 32 bit holder heltallsoperasjoner O(1)
        for b in data:
            l = lengths[b]
            buf = (buf << l) | codes[b]
            nbits += l
            total_bits += l
            if nbits >= 32:
                nbits -= 32
                val = (buf >> nbits) & 0xFFFFFFFF
                out.append((val >> 24) & 0xFF)
                out.append((val >> 16) & 0xFF)
                out.append((val >> 8) & 0xFF)
                out.append(val & 0xFF)
                buf &= (1 << nbits) - 1

        while nbits >= 8:
            nbits -= 8
            out.append((buf >> nbits) & 0xFF)
            buf &= (1 << nbits) - 1

        if nbits > 0:
            out.append((buf << (8 - nbits)) & 0xFF)

        return bytes(out), total_bits

    def decode(self, payload: bytes, bit_count: int, expected_symbols: int) -> bytes:
        """Dekoder bitstrøm tapsfritt tilbake til original lengde med 10-bit LUT."""
        if expected_symbols == 0:
            return b""

        out = bytearray(expected_symbols)
        lut_sym = self.lut_sym
        lut_len = self.lut_len
        first_code = self.first_code
        first_index = self.first_index
        ordered_syms = self.ordered_syms

        data_len = len(payload)
        byte_pos = 0
        buf = 0
        nbits = 0
        out_pos = 0

        while out_pos < expected_symbols:
            # Fyll bit-buffer opp til minst 16 bit
            while nbits < 16 and byte_pos < data_len:
                buf = (buf << 8) | payload[byte_pos]
                byte_pos += 1
                nbits += 8

            if nbits >= LUT_BITS:
                peek = (buf >> (nbits - LUT_BITS)) & LUT_MASK
            else:
                peek = (buf << (LUT_BITS - nbits)) & LUT_MASK

            l = lut_len[peek]
            if l > 0:
                out[out_pos] = lut_sym[peek]
                out_pos += 1
                nbits -= l
                buf &= (1 << nbits) - 1
            else:
                # Fallback for koder lengre enn LUT_BITS (11..15 bit)
                code = 0
                cur_len = 0
                decoded = -1
                while cur_len < MAX_CODE_BITS:
                    if nbits == 0:
                        if byte_pos < data_len:
                            buf = payload[byte_pos]
                            byte_pos += 1
                            nbits = 8
                        else:
                            raise ValueError("Uventet slutt på Huffman-bitstrøm")
                    nbits -= 1
                    bit = (buf >> nbits) & 1
                    buf &= (1 << nbits) - 1
                    code = (code << 1) | bit
                    cur_len += 1
                    count_at_len = first_index[cur_len + 1] - first_index[cur_len]
                    if count_at_len > 0:
                        offset = code - first_code[cur_len]
                        if 0 <= offset < count_at_len:
                            decoded = ordered_syms[first_index[cur_len] + offset]
                            break
                if decoded < 0:
                    raise ValueError("Ugyldig kanonisk Huffman-kode i bitstrøm")
                out[out_pos] = decoded
                out_pos += 1

        return bytes(out)


# =====================================================================
# Bit-pakket Delta-kodet tabelloppdatering (kjernen i den tilpassede koden)
# =====================================================================

class _BitWriter:
    __slots__ = ("_out", "_buf", "_nbits")

    def __init__(self) -> None:
        self._out = bytearray()
        self._buf = 0
        self._nbits = 0

    def write(self, value: int, bits: int) -> None:
        self._buf = (self._buf << bits) | (value & ((1 << bits) - 1))
        self._nbits += bits
        while self._nbits >= 8:
            self._nbits -= 8
            self._out.append((self._buf >> self._nbits) & 0xFF)
            self._buf &= (1 << self._nbits) - 1

    def finish(self) -> bytes:
        if self._nbits > 0:
            self._out.append((self._buf << (8 - self._nbits)) & 0xFF)
            self._buf = 0
            self._nbits = 0
        return bytes(self._out)


class _BitReader:
    __slots__ = ("_data", "_pos", "_buf", "_nbits")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self._buf = 0
        self._nbits = 0

    def read(self, bits: int) -> int:
        while self._nbits < bits:
            if self._pos >= len(self._data):
                raise ValueError("Uventet slutt på delta-payload")
            self._buf = (self._buf << 8) | self._data[self._pos]
            self._pos += 1
            self._nbits += 8
        self._nbits -= bits
        val = (self._buf >> self._nbits) & ((1 << bits) - 1)
        self._buf &= (1 << self._nbits) - 1
        return val


def pack_full_lengths(lengths: List[int]) -> bytes:
    """Pakker 256 stk 4-bits kodelengder (0..15) til eksakt 128 bytes."""
    out = bytearray(FULL_TABLE_BYTES)
    for i in range(0, ALPHABET_SIZE, 2):
        out[i >> 1] = ((lengths[i] & 0x0F) << 4) | (lengths[i + 1] & 0x0F)
    return bytes(out)


def unpack_full_lengths(payload: bytes) -> List[int]:
    """Pakker ut 128 bytes til 256 kodelengder."""
    if len(payload) != FULL_TABLE_BYTES:
        raise ValueError(f"Forventet {FULL_TABLE_BYTES} bytes for full tabell, fikk {len(payload)}")
    lengths = [0] * ALPHABET_SIZE
    for i in range(FULL_TABLE_BYTES):
        b = payload[i]
        lengths[i << 1] = (b >> 4) & 0x0F
        lengths[(i << 1) + 1] = b & 0x0F
    return lengths


def encode_delta_lengths(
    prev_lengths: List[int], new_lengths: List[int]
) -> Tuple[bytes, List[Tuple[int, int, int]]]:
    """
    Koder KUN endringene mellom prev_lengths og new_lengths som kompakt bitstrøm.

    Format:
    - 8-bit (count - 1) -> støtter 1..256 endringer.
    - For hver endring (sym, old_l, new_l):
        * Symbol-gap g = (sym - prev_sym - 1):
            - g < 4  : '0'  + 2-bit g           (3 bit)
            - g < 20 : '10' + 4-bit (g - 4)     (6 bit)
            - ellers : '11' + 8-bit g           (10 bit)
        * Lengde-delta d = new_l - old_l:
            - d == +1: '00'                     (2 bit)
            - d == -1: '01'                     (2 bit)
            - d == +2: '100'                    (3 bit)
            - d == -2: '101'                    (3 bit)
            - ellers : '11' + 4-bit new_l       (6 bit)

    Returnerer (delta_bytes, changes_list) der changes_list er [(sym, old_l, new_l), ...].
    """
    changes: List[Tuple[int, int, int]] = []
    for sym in range(ALPHABET_SIZE):
        old_l = prev_lengths[sym]
        new_l = new_lengths[sym]
        if old_l != new_l:
            changes.append((sym, old_l, new_l))

    if not changes:
        return b"", changes

    bw = _BitWriter()
    bw.write(len(changes) - 1, 8)
    prev_sym = -1
    for sym, old_l, new_l in changes:
        gap = sym - prev_sym - 1
        prev_sym = sym
        if gap < 4:
            bw.write(0, 1)
            bw.write(gap, 2)
        elif gap < 20:
            bw.write(0b10, 2)
            bw.write(gap - 4, 4)
        else:
            bw.write(0b11, 2)
            bw.write(gap, 8)

        diff = new_l - old_l
        if diff == 1:
            bw.write(0b00, 2)
        elif diff == -1:
            bw.write(0b01, 2)
        elif diff == 2:
            bw.write(0b100, 3)
        elif diff == -2:
            bw.write(0b101, 3)
        else:
            bw.write(0b11, 2)
            bw.write(new_l, 4)

    return bw.finish(), changes


def decode_delta_lengths(
    prev_lengths: List[int], delta_payload: bytes
) -> Tuple[List[int], List[Tuple[int, int, int]]]:
    """
    Appliserer binær delta-payload på prev_lengths og returnerer
    (updated_lengths, changes_list).
    """
    updated = list(prev_lengths)
    changes: List[Tuple[int, int, int]] = []
    if not delta_payload:
        return updated, changes

    br = _BitReader(delta_payload)
    count = br.read(8) + 1
    prev_sym = -1
    for _ in range(count):
        tag0 = br.read(1)
        if tag0 == 0:
            gap = br.read(2)
        else:
            tag1 = br.read(1)
            if tag1 == 0:
                gap = br.read(4) + 4
            else:
                gap = br.read(8)
        sym = prev_sym + 1 + gap
        prev_sym = sym

        old_l = updated[sym]
        dtag = br.read(2)
        if dtag == 0b00:
            new_l = old_l + 1
        elif dtag == 0b01:
            new_l = old_l - 1
        elif dtag == 0b10:
            sub = br.read(1)
            new_l = old_l + (2 if sub == 0 else -2)
        else:
            new_l = br.read(4)

        updated[sym] = new_l
        changes.append((sym, old_l, new_l))

    return updated, changes


@dataclass
class EncodeResult:
    update_mode: int
    delta_payload: bytes
    compressed_data: bytes
    bit_count: int
    raw_bytes: int
    full_huffman_total_bytes: int
    delta_huffman_total_bytes: int
    entropy_bps: float
    avg_code_len_bps: float
    kraft_value: float
    changed_symbols: List[Tuple[int, int, int]] = field(default_factory=list)
    active_lengths: List[int] = field(default_factory=list)
    active_symbol_count: int = 0
    saved_vs_full_table_bytes: int = 0


@dataclass
class DecodeResult:
    decoded_data: bytes
    update_mode: int
    changed_symbols: List[Tuple[int, int, int]]
    active_lengths: List[int]
    active_symbol_count: int
    kraft_value: float
    avg_code_len_bps: float


class DeltaHuffmanEncoder:
    """
    Dynamisk per-bilde Delta-Kanonisk Huffman-koder (Server-side).
    """

    def __init__(self, stability: float = 0.35, force_delta: bool = False) -> None:
        self.stability: float = max(0.0, min(0.95, stability))
        self.force_delta: bool = force_delta
        self.reset()

    def reset(self) -> None:
        self.prev_lengths: List[int] = [0] * ALPHABET_SIZE
        self.prev_codebook: Optional[CanonicalCodebook] = None
        self.ema_hist: List[float] = [0.0] * ALPHABET_SIZE
        self.frame_count: int = 0

    def set_stability(self, stability: float) -> None:
        self.stability = max(0.0, min(0.95, stability))

    def encode_frame(self, data: bytes) -> EncodeResult:
        raw_len = len(data)
        hist = compute_histogram(data)
        entropy = compute_entropy(hist)

        # Oppdater glattet histogram (EMA) slik at stabile frekvenser unngår
        # unødvendig flimring i Huffman-treet mellom påfølgende bilder.
        alpha = self.stability
        if self.frame_count == 0 or alpha <= 0.0:
            blended_weights = list(hist)
            self.ema_hist = [float(c) for c in hist]
        else:
            blended_weights = [0] * ALPHABET_SIZE
            one_minus = 1.0 - alpha
            for s in range(ALPHABET_SIZE):
                ema_val = alpha * self.ema_hist[s] + one_minus * hist[s]
                self.ema_hist[s] = ema_val
                if hist[s] > 0:
                    # Garanterer at alle aktive symboler i bildet får positiv vekt
                    w = int(round(ema_val))
                    blended_weights[s] = w if w > 0 else 1
                else:
                    # Beholder svakt minne for nylig brukte symboler så de slipper
                    # å slettes og legges til annethvert bilde
                    w = int(round(ema_val * 0.25))
                    blended_weights[s] = w if w >= 2 else 0

        # Beregn ren optimal enkeltbilde-Huffman for sammenligning (baseline)
        pure_lengths = build_length_limited_lengths(hist, MAX_CODE_BITS)
        pure_cb = CanonicalCodebook(pure_lengths)
        pure_bits = pure_cb.bit_cost_for_histogram(hist)
        full_huffman_total = FULL_TABLE_BYTES + ((pure_bits + 7) >> 3)

        # Beregn kandidat-lengder for vårt dynamiske Delta-Huffman-tre
        cand_lengths = build_length_limited_lengths(blended_weights, MAX_CODE_BITS)
        cand_cb = CanonicalCodebook(cand_lengths)
        cand_bits = cand_cb.bit_cost_for_histogram(hist)
        cand_data_bytes = (cand_bits + 7) >> 3

        delta_bytes, changes = encode_delta_lengths(self.prev_lengths, cand_lengths)
        full_bytes = pack_full_lengths(cand_lengths)

        # Kostnadsstyrt valg av oppdateringsmodus per bilde
        chosen_mode: int
        chosen_payload: bytes
        chosen_cb: CanonicalCodebook
        chosen_changes: List[Tuple[int, int, int]]

        can_keep_prev = (
            self.prev_codebook is not None
            and self.prev_codebook.can_encode_histogram(hist)
        )

        # Beregn total bytekostnad for hvert gyldig alternativ
        cost_delta = len(delta_bytes) + cand_data_bytes
        cost_full = len(full_bytes) + cand_data_bytes

        if self.frame_count == 0:
            # Første bilde: velg det som faktisk er minst av delta og full tabell
            if len(delta_bytes) < len(full_bytes):
                chosen_mode = MODE_DELTA_UPDATE
                chosen_payload = delta_bytes
                chosen_cb = cand_cb
                chosen_changes = changes
            else:
                chosen_mode = MODE_FULL_TABLE
                chosen_payload = full_bytes
                chosen_cb = cand_cb
                chosen_changes = changes
        else:
            cost_keep = -1
            if can_keep_prev and self.prev_codebook is not None:
                prev_bits = self.prev_codebook.bit_cost_for_histogram(hist)
                cost_keep = (prev_bits + 7) >> 3

            if not changes and can_keep_prev:
                chosen_mode = MODE_KEEP_PREV
                chosen_payload = b""
                chosen_cb = self.prev_codebook  # type: ignore[assignment]
                chosen_changes = []
            elif (
                not self.force_delta
                and can_keep_prev
                and cost_keep <= cost_delta
                and cost_keep <= cost_full
            ):
                # Å beholde eksisterende tabell sparer totalt sett bytes!
                chosen_mode = MODE_KEEP_PREV
                chosen_payload = b""
                chosen_cb = self.prev_codebook  # type: ignore[assignment]
                chosen_changes = []
            elif len(delta_bytes) <= len(full_bytes) or self.force_delta:
                chosen_mode = MODE_DELTA_UPDATE
                chosen_payload = delta_bytes
                chosen_cb = cand_cb
                chosen_changes = changes
            else:
                chosen_mode = MODE_FULL_TABLE
                chosen_payload = full_bytes
                chosen_cb = cand_cb
                chosen_changes = changes

        compressed, bit_count = chosen_cb.encode(data)

        # Oppdater tilstand til neste bilde
        self.prev_lengths = list(chosen_cb.lengths)
        self.prev_codebook = chosen_cb
        self.frame_count += 1

        total_delta_huffman = len(chosen_payload) + len(compressed)
        avg_bps = (bit_count / raw_len) if raw_len > 0 else 0.0

        return EncodeResult(
            update_mode=chosen_mode,
            delta_payload=chosen_payload,
            compressed_data=compressed,
            bit_count=bit_count,
            raw_bytes=raw_len,
            full_huffman_total_bytes=full_huffman_total,
            delta_huffman_total_bytes=total_delta_huffman,
            entropy_bps=entropy,
            avg_code_len_bps=avg_bps,
            kraft_value=kraft_sum(chosen_cb.lengths),
            changed_symbols=chosen_changes,
            active_lengths=list(chosen_cb.lengths),
            active_symbol_count=chosen_cb.active_count,
            saved_vs_full_table_bytes=full_huffman_total - total_delta_huffman,
        )


class DeltaHuffmanDecoder:
    """
    Dynamisk per-bilde Delta-Kanonisk Huffman-dekoder (Klient-side).
    Mottar kun endringene i Huffman-tabellen og holder seg bit-eksakt synkronisert.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.current_lengths: List[int] = [0] * ALPHABET_SIZE
        self.codebook: Optional[CanonicalCodebook] = None
        self.frame_count: int = 0

    def decode_frame(
        self,
        update_mode: int,
        delta_payload: bytes,
        compressed_data: bytes,
        bit_count: int,
        expected_symbols: int,
    ) -> DecodeResult:
        changes: List[Tuple[int, int, int]] = []

        if update_mode == MODE_KEEP_PREV:
            if self.codebook is None:
                raise RuntimeError("Mottok MODE_KEEP_PREV uten eksisterende Huffman-tabell")
            cb = self.codebook
        elif update_mode == MODE_DELTA_UPDATE:
            new_lengths, changes = decode_delta_lengths(self.current_lengths, delta_payload)
            cb = CanonicalCodebook(new_lengths)
            self.current_lengths = new_lengths
            self.codebook = cb
        elif update_mode == MODE_FULL_TABLE:
            new_lengths = unpack_full_lengths(delta_payload)
            for s in range(ALPHABET_SIZE):
                if new_lengths[s] != self.current_lengths[s]:
                    changes.append((s, self.current_lengths[s], new_lengths[s]))
            cb = CanonicalCodebook(new_lengths)
            self.current_lengths = new_lengths
            self.codebook = cb
        else:
            raise ValueError(f"Ukjent oppdateringsmodus: {update_mode}")

        k_val = kraft_sum(self.current_lengths)
        if k_val > 1.0 + 1e-9:
            raise ValueError(f"Kraft-ulikheten brutt etter oppdatering: {k_val:.6f} > 1.0")

        decoded = cb.decode(compressed_data, bit_count, expected_symbols)
        self.frame_count += 1
        avg_bps = (bit_count / expected_symbols) if expected_symbols > 0 else 0.0

        return DecodeResult(
            decoded_data=decoded,
            update_mode=update_mode,
            changed_symbols=changes,
            active_lengths=list(self.current_lengths),
            active_symbol_count=cb.active_count,
            kraft_value=k_val,
            avg_code_len_bps=avg_bps,
        )
