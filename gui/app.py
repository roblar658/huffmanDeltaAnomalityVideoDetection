"""
Tkinter GUI for Delta-Kanonisk Huffman videostrømming (Server -> TCP -> Klient).

To-fase design:
  FASE 1 — BARE VIDEO:
      Viser KUN videoen mens den kjører (Server original og Klient dekodet over
      lokal TCP) helt uten grafer, tabeller eller kompresjonstall underveis.
  FASE 2 — SLUTT-OPPSUMMERING MED HIGHLIGHT-GRAFER & BILDEVISNING:
      Når hele videoen er ferdig kjørt, bytter vinduet automatisk til en samlet
      oppsummering for Server, Klient og kompresjon, med:
        * 3 klikkbare grafer som highlighter NÅR endringer skjer og HVOR MYE
          (kompresjonsstørrelse, Huffman Δ-payload + antall endrede symboler,
          og kompresjonsrate vs. entropi).
        * Bildevisning for akkurat det bildet der komprimeringen/endringen skjedde
          (Server original vs. Klient dekodet, + valgfri piksel-diff-visning)
          med "Topp:" som rullegardin nedover helt til høyre og klikk rett i grafene.
"""

from __future__ import annotations
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Set, Tuple

from codec.huffman_delta import (
    FULL_TABLE_BYTES,
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    MODE_NAMES,
)
from network.stream_nodes import (
    BatchRunReport,
    ChangeEvent,
    DeltaHuffmanStreamSession,
    FrameTelemetry,
    build_batch_report,
)
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    VideoSource,
    create_preset_source,
    frames_diff_to_ppm,
    frames_to_ppm,
)

# Mørkt, tydelig fargetema
BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BG_INPUT = "#243252"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"
ACCENT_SERVER = "#38bdf8"   # Himmelblå
ACCENT_DELTA = "#f59e0b"    # Rav / Oransje
ACCENT_CLIENT = "#10b981"   # Smaragdgrønn
ACCENT_FULL = "#a78bfa"     # Lilla (baseline full tabell)
ACCENT_SPIKE = "#f43f5e"    # Rødrosa (highlight for stor endring)
ACCENT_CYAN = "#22d3ee"
ACCENT_CURSOR = "#facc15"   # Gul markør for valgt bilde i grafene
BG_SPIKE_BAND = "#331424"   # Dempet rødrosa bakgrunnsbånd for highlights i grafer


def _fmt_bytes(n: float) -> str:
    if abs(n) >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    if abs(n) >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{int(round(n))} B"


class VideoThenSummaryApp:
    """
    Fase 1: Kjører videoen rent (kun video synlig).
    Fase 2: Viser slutt-oppsummering med highlight-grafer over endringer og
            bildevisning for punktet der komprimeringen/endringen skjedde.
    """

    PLAY_ZOOM = 3     # 384 x 288 under ren videoavspilling
    INSPECT_ZOOM = 2  # 256 x 192 i slutt-oppsummeringen

    def __init__(
        self,
        root: tk.Tk,
        preset: str = DEFAULT_PRESET,
        video_path: Optional[str] = None,
        num_frames: int = 90,
        width: int = 128,
        height: int = 96,
        channels: int = 3,
        temporal_diff: bool = True,
        stability: float = 0.35,
        target_fps: float = 15.0,
    ) -> None:
        self.root = root
        self.preset = preset if preset in SCENE_PRESETS else DEFAULT_PRESET
        self.video_path = video_path
        self.num_frames = num_frames
        self.width = width
        self.height = height
        self.channels = channels
        self.temporal_diff = temporal_diff
        self.stability = stability
        self.target_fps = max(1.0, target_fps)

        self.closing = False
        self._cancel_run = False
        self._running = False
        self._report: Optional[BatchRunReport] = None
        self._selected_idx: int = 0
        self._highlight_set: Set[int] = set()
        self._event_map: Dict[int, ChangeEvent] = {}

        # Oppslag for Topp-rullegardin (helt til høyre)
        self._top_event_lookup: Dict[str, int] = {}
        self._idx_to_top_label: Dict[int, str] = {}

        # X-områder for klikk i de 3 bunngrafene
        self._chart_bounds: Dict[str, Tuple[float, float]] = {
            "bytes": (50.0, 260.0),
            "delta": (42.0, 260.0),
            "ratio": (44.0, 260.0),
        }

        # Kun bildedata til Fase 1 (ingen statistikk/grafer sendes underveis)
        self._video_queue: queue.Queue[Tuple[int, int, bytes, bytes, int, int, int]] = (
            queue.Queue(maxsize=2)
        )
        self._done_report: Optional[BatchRunReport] = None
        self._run_error: Optional[str] = None

        self._srv_photo: Optional[tk.PhotoImage] = None
        self._cli_photo: Optional[tk.PhotoImage] = None
        self._sum_srv_photo: Optional[tk.PhotoImage] = None
        self._sum_cli_photo: Optional[tk.PhotoImage] = None

        self.root.title("Delta-Huffman Video — Kjører video...")
        self.root.configure(bg=BG_ROOT)
        self.root.geometry("1420x910")
        self.root.minsize(1180, 760)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_styles()

        self.frame_video_phase = tk.Frame(self.root, bg=BG_ROOT)
        self.frame_summary_phase = tk.Frame(self.root, bg=BG_ROOT)

        self._build_video_phase_ui()
        self._build_summary_phase_ui()

        # Start rett i Fase 1 (kun video)
        self._start_video_run()
        self.root.after(20, self._poll_playback)

    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_PANEL,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_TEXT)],
            selectbackground=[("readonly", BG_INPUT)],
            selectforeground=[("readonly", FG_TEXT)],
        )
        style.configure(
            "Video.Horizontal.TProgressbar",
            troughcolor=BG_PANEL,
            background=ACCENT_SERVER,
            bordercolor=BG_ROOT,
            lightcolor=ACCENT_SERVER,
            darkcolor=ACCENT_SERVER,
            thickness=8,
        )
        # Mørk farge også på nedtrekkslisten i Combobox
        self.root.option_add("*TCombobox*Listbox.background", BG_PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG_TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#0284c7")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    # =====================================================================
    # FASE 1: BARE VIDEO SOM KJØRER (ingen tall, grafer eller tabeller)
    # =====================================================================
    def _build_video_phase_ui(self) -> None:
        wrap = tk.Frame(self.frame_video_phase, bg=BG_ROOT)
        wrap.place(relx=0.5, rely=0.5, anchor="center")

        self.lbl_play_header = tk.Label(
            wrap,
            text="Kjører video...",
            bg=BG_ROOT,
            fg=FG_TEXT,
            font=("Segoe UI", 13, "bold"),
        )
        self.lbl_play_header.pack(pady=(0, 14))

        videos_row = tk.Frame(wrap, bg=BG_ROOT)
        videos_row.pack()

        # Server video
        srv_col = tk.Frame(videos_row, bg=BG_ROOT)
        srv_col.pack(side=tk.LEFT, padx=(0, 20))
        tk.Label(
            srv_col,
            text="SERVER (Original video)",
            bg=BG_ROOT,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(0, 6))
        srv_border = tk.Frame(
            srv_col, bg="#020617", highlightbackground=ACCENT_SERVER, highlightthickness=2
        )
        srv_border.pack()
        self.lbl_play_srv_video = tk.Label(
            srv_border,
            bg="#020617",
            width=self.width * self.PLAY_ZOOM,
            height=self.height * self.PLAY_ZOOM,
        )
        self.lbl_play_srv_video.pack()

        # Klient video
        cli_col = tk.Frame(videos_row, bg=BG_ROOT)
        cli_col.pack(side=tk.LEFT, padx=(20, 0))
        tk.Label(
            cli_col,
            text="KLIENT (Dekodet over TCP)",
            bg=BG_ROOT,
            fg=ACCENT_CLIENT,
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(0, 6))
        cli_border = tk.Frame(
            cli_col, bg="#020617", highlightbackground=ACCENT_CLIENT, highlightthickness=2
        )
        cli_border.pack()
        self.lbl_play_cli_video = tk.Label(
            cli_border,
            bg="#020617",
            width=self.width * self.PLAY_ZOOM,
            height=self.height * self.PLAY_ZOOM,
        )
        self.lbl_play_cli_video.pack()

        prog_row = tk.Frame(wrap, bg=BG_ROOT)
        prog_row.pack(fill=tk.X, pady=(18, 0))

        self.pb_video = ttk.Progressbar(
            prog_row,
            orient=tk.HORIZONTAL,
            mode="determinate",
            style="Video.Horizontal.TProgressbar",
        )
        self.pb_video.pack(fill=tk.X, pady=(0, 8))

        bot_line = tk.Frame(prog_row, bg=BG_ROOT)
        bot_line.pack(fill=tk.X)
        self.lbl_play_progress = tk.Label(
            bot_line,
            text="Starter...",
            bg=BG_ROOT,
            fg=FG_MUTED,
            font=("Consolas", 10),
        )
        self.lbl_play_progress.pack(side=tk.LEFT)

        tk.Label(
            bot_line,
            text="Oppsummering og endringsgrafer vises når videoen er ferdig",
            bg=BG_ROOT,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "italic"),
        ).pack(side=tk.RIGHT)

    # =====================================================================
    # FASE 2: SLUTT-OPPSUMMERING + HIGHLIGHT-GRAFER + BILDE DER ENDRING SKJEDDE
    # =====================================================================
    def _build_kv_row(self, parent: tk.Frame, label_text: str, value_color: str) -> tk.Label:
        r = tk.Frame(parent, bg=BG_CARD)
        r.pack(fill=tk.X, padx=10, pady=2)
        r.columnconfigure(0, weight=1)
        r.columnconfigure(1, weight=0)
        tk.Label(
            r, text=label_text, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8), anchor="w"
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))
        val = tk.Label(
            r, text="-", bg=BG_CARD, fg=value_color, font=("Consolas", 9, "bold"), anchor="e"
        )
        val.grid(row=0, column=1, sticky="e")
        return val

    def _build_summary_phase_ui(self) -> None:
        # 1. Toppbar + kontroller for ny kjøring
        top = tk.Frame(
            self.frame_summary_phase, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1
        )
        top.pack(fill=tk.X, padx=10, pady=(8, 6))

        t_row = tk.Frame(top, bg=BG_CARD)
        t_row.pack(fill=tk.X, padx=10, pady=(6, 4))
        tk.Label(
            t_row,
            text="SLUTT-OPPSUMMERING — DELTA-KANONISK HUFFMAN VIDEO",
            bg=BG_CARD,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT)
        self.lbl_sum_badge = tk.Label(
            t_row,
            text="FERDIG",
            bg="#064e3b",
            fg="#6ee7b7",
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=2,
        )
        self.lbl_sum_badge.pack(side=tk.RIGHT)

        ctrl = tk.Frame(top, bg=BG_CARD)
        ctrl.pack(fill=tk.X, padx=10, pady=(2, 7))

        tk.Label(ctrl, text="Videokilde:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.preset_var = tk.StringVar(value=SCENE_PRESETS[self.preset])
        self._preset_reverse = {v: k for k, v in SCENE_PRESETS.items()}
        self.cmb_scene = ttk.Combobox(
            ctrl,
            textvariable=self.preset_var,
            values=list(SCENE_PRESETS.values()),
            state="readonly",
            width=37,
            style="Dark.TCombobox",
        )
        self.cmb_scene.pack(side=tk.LEFT, padx=(0, 6))
        self.cmb_scene.bind("<<ComboboxSelected>>", self._on_preset_selected)

        tk.Button(
            ctrl,
            text="📂 Velg video/GIF",
            command=self._choose_video_file,
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BG_INPUT,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(ctrl, text="Bilder:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side=tk.LEFT, padx=(0, 3)
        )
        self.var_num_frames = tk.IntVar(value=self.num_frames)
        tk.Spinbox(
            ctrl,
            from_=10,
            to=600,
            increment=10,
            textvariable=self.var_num_frames,
            width=5,
            bg=BG_INPUT,
            fg=FG_TEXT,
            buttonbackground=BG_PANEL,
            insertbackground=FG_TEXT,
            relief=tk.FLAT,
            font=("Consolas", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 10))

        self.var_tdiff = tk.BooleanVar(value=self.temporal_diff)
        tk.Checkbutton(
            ctrl,
            text="Temporal Δ-bilde",
            variable=self.var_tdiff,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.var_gray = tk.BooleanVar(value=(self.channels == 1))
        tk.Checkbutton(
            ctrl,
            text="Gråtone (1ch)",
            variable=self.var_gray,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(ctrl, text="Stabilitet:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side=tk.LEFT
        )
        self.var_stab = tk.DoubleVar(value=self.stability)
        self.lbl_stab_val = tk.Label(
            ctrl,
            text=f"{self.stability:.2f}",
            bg=BG_CARD,
            fg=ACCENT_DELTA,
            font=("Consolas", 9, "bold"),
            width=4,
        )
        tk.Scale(
            ctrl,
            from_=0.0,
            to=0.90,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.var_stab,
            command=lambda v: self.lbl_stab_val.configure(text=f"{float(v):.2f}"),
            showvalue=False,
            length=75,
            bg=BG_CARD,
            fg=FG_TEXT,
            troughcolor=BG_INPUT,
            highlightthickness=0,
        ).pack(side=tk.LEFT, padx=(2, 2))
        self.lbl_stab_val.pack(side=tk.LEFT, padx=(0, 10))

        tk.Button(
            ctrl,
            text="▶ Kjør video på nytt",
            command=self._rerun_from_summary,
            bg="#0284c7",
            fg="#ffffff",
            activebackground="#0369a1",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=4,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # 2. Rad med 6 totale nøkkeltall-kort
        kpi_strip = tk.Frame(self.frame_summary_phase, bg=BG_ROOT)
        kpi_strip.pack(fill=tk.X, padx=10, pady=(0, 6))
        self.kpi_cards = {}
        card_defs = [
            ("ratio", "TOTAL KOMPRESJON", ACCENT_CLIENT),
            ("wire", "RÅ → TCP SENDT", ACCENT_SERVER),
            ("delta", "TOTAL HUFFMAN Δ", ACCENT_DELTA),
            ("saved", "SPART TABELL-OVERHEAD", ACCENT_CYAN),
            ("spikes", "OPPDAGEDE ENDRINGER", ACCENT_SPIKE),
            ("crc", "TAPSFRIHET (CRC32)", ACCENT_CLIENT),
        ]
        for i, (key, title, accent) in enumerate(card_defs):
            kpi_strip.columnconfigure(i, weight=1, uniform="kpi")
            c = tk.Frame(kpi_strip, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 5, 0))
            tk.Label(c, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(
                anchor="w", padx=9, pady=(6, 1)
            )
            big = tk.Label(c, text="-", bg=BG_CARD, fg=accent, font=("Consolas", 13, "bold"))
            big.pack(anchor="w", padx=9)
            sub = tk.Label(c, text="-", bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 8))
            sub.pack(anchor="w", padx=9, pady=(1, 6))
            self.kpi_cards[key] = (big, sub)

        # 3. Midtraden: Venstre = Samlet oppsummering (Server/Kompresjon/Klient),
        #               Høyre   = Bilde der komprimeringen / endringen skjedde
        mid = tk.Frame(self.frame_summary_phase, bg=BG_ROOT)
        mid.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))
        mid.columnconfigure(0, weight=5, uniform="midc")
        mid.columnconfigure(1, weight=7, uniform="midc")
        mid.rowconfigure(0, weight=1)

        # --- Venstre: SAMLET OPPSUMMERING ---
        sum_card = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        sum_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            sum_card,
            text="SAMLET OPPSUMMERING (SERVER ↔ KOMPRESJON ↔ KLIENT)",
            bg=BG_PANEL,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=10,
            pady=6,
        ).pack(fill=tk.X)

        self.sum_labels = {
            "srv_time": self._build_kv_row(sum_card, "Server koding (snitt / total):", ACCENT_SERVER),
            "cli_time": self._build_kv_row(sum_card, "Klient dekoding (snitt / total):", ACCENT_CLIENT),
            "raw_wire": self._build_kv_row(sum_card, "Rådata → Sendt over TCP:", FG_TEXT),
            "tbl_cmp": self._build_kv_row(sum_card, "Huffman Δ vs. 128 B full tabell:", ACCENT_DELTA),
            "ent_bps": self._build_kv_row(sum_card, "Snitt kodelengde vs. H(X):", ACCENT_CYAN),
            "kraft": self._build_kv_row(sum_card, "Kraft-sum (min / maks):", FG_MUTED),
            "modes": self._build_kv_row(sum_card, "Behold 0B / Δ / Full 128B:", ACCENT_CLIENT),
        }

        self.canvas_cmp_bars = tk.Canvas(sum_card, bg=BG_ROOT, height=130, highlightthickness=0)
        self.canvas_cmp_bars.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 8))
        self.canvas_cmp_bars.bind("<Configure>", lambda _e: self._draw_summary_canvases())

        # --- Høyre: BILDE DER KOMPRIMERINGEN / ENDRINGEN SKJEDDE ---
        img_card = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        img_card.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        img_hdr = tk.Frame(img_card, bg=BG_PANEL)
        img_hdr.pack(fill=tk.X)
        tk.Label(
            img_hdr,
            text="BILDE DER KOMPRIMERINGEN / ENDRINGEN SKJEDDE",
            bg=BG_PANEL,
            fg=ACCENT_CURSOR,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=6,
        ).pack(side=tk.LEFT)

        self.var_show_diff = tk.BooleanVar(value=False)
        tk.Checkbutton(
            img_hdr,
            text="Vis piksel-endring (Δ mot forrige)",
            variable=self.var_show_diff,
            command=self._refresh_selected_frame,
            bg=BG_PANEL,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT, padx=10)

        # Navigasjonsrad: forrige/neste til venstre, og "Topp:" som rullegardin nedover helt til høyre
        nav_row = tk.Frame(img_card, bg=BG_CARD)
        nav_row.pack(fill=tk.X, padx=10, pady=(6, 4))

        tk.Button(
            nav_row,
            text="◀ Forrige endring",
            command=lambda: self._jump_highlight(-1),
            bg="#4c1d34",
            fg="#fda4af",
            activebackground="#6b2144",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            nav_row,
            text="Neste endring ▶",
            command=lambda: self._jump_highlight(1),
            bg="#4c1d34",
            fg="#fda4af",
            activebackground="#6b2144",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            nav_row,
            text="◀ -1",
            command=lambda: self._select_frame(self._selected_idx - 1),
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BG_INPUT,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 8),
            padx=6,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 3))

        tk.Button(
            nav_row,
            text="+1 ▶",
            command=lambda: self._select_frame(self._selected_idx + 1),
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BG_INPUT,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 8),
            padx=6,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        # Topp-endringer som rullegardin nedover helt til høyre
        top_dd_wrap = tk.Frame(nav_row, bg=BG_CARD)
        top_dd_wrap.pack(side=tk.RIGHT)

        self.top_event_var = tk.StringVar(value="Ingen endringer")
        self.cmb_top_events = ttk.Combobox(
            top_dd_wrap,
            textvariable=self.top_event_var,
            values=[],
            state="readonly",
            width=32,
            style="Dark.TCombobox",
        )
        self.cmb_top_events.pack(side=tk.RIGHT)
        self.cmb_top_events.bind("<<ComboboxSelected>>", self._on_top_event_selected)

        tk.Label(
            top_dd_wrap,
            text="Topp:",
            bg=BG_CARD,
            fg=ACCENT_DELTA,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.RIGHT, padx=(0, 5))

        # Bildevisning: Server original vs Klient dekodet (eller piksel-endring)
        pics_row = tk.Frame(img_card, bg=BG_CARD)
        pics_row.pack(expand=True, pady=(4, 4))

        srv_pic_col = tk.Frame(pics_row, bg=BG_CARD)
        srv_pic_col.pack(side=tk.LEFT, padx=(8, 12))
        self.lbl_sum_srv_title = tk.Label(
            srv_pic_col,
            text="SERVER (Original)",
            bg=BG_CARD,
            fg=ACCENT_SERVER,
            font=("Segoe UI", 8, "bold"),
        )
        self.lbl_sum_srv_title.pack(pady=(0, 3))
        srv_box = tk.Frame(
            srv_pic_col, bg="#020617", highlightbackground=ACCENT_SERVER, highlightthickness=1
        )
        srv_box.pack()
        self.lbl_sum_srv_img = tk.Label(
            srv_box,
            bg="#020617",
            width=self.width * self.INSPECT_ZOOM,
            height=self.height * self.INSPECT_ZOOM,
        )
        self.lbl_sum_srv_img.pack()

        cli_pic_col = tk.Frame(pics_row, bg=BG_CARD)
        cli_pic_col.pack(side=tk.LEFT, padx=(12, 8))
        self.lbl_sum_cli_title = tk.Label(
            cli_pic_col,
            text="KLIENT (Dekodet over TCP)",
            bg=BG_CARD,
            fg=ACCENT_CLIENT,
            font=("Segoe UI", 8, "bold"),
        )
        self.lbl_sum_cli_title.pack(pady=(0, 3))
        cli_box = tk.Frame(
            cli_pic_col, bg="#020617", highlightbackground=ACCENT_CLIENT, highlightthickness=1
        )
        cli_box.pack()
        self.lbl_sum_cli_img = tk.Label(
            cli_box,
            bg="#020617",
            width=self.width * self.INSPECT_ZOOM,
            height=self.height * self.INSPECT_ZOOM,
        )
        self.lbl_sum_cli_img.pack()

        # Kompakt faktastripe nederst i bildekortet
        info_strip = tk.Frame(
            img_card, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        info_strip.pack(fill=tk.X, padx=10, pady=(4, 8))

        self.lbl_sel_badge = tk.Label(
            info_strip,
            text="BILDE #0",
            bg="#4c1d34",
            fg="#fda4af",
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=4,
        )
        self.lbl_sel_badge.pack(side=tk.LEFT)

        self.lbl_sel_facts = tk.Label(
            info_strip,
            text="Klikk i grafene under eller velg i Topp-rullegardinen for å se bildet",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Consolas", 8),
            padx=8,
            pady=4,
            anchor="w",
        )
        self.lbl_sel_facts.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 4. Bunnrad: 3 klikkbare grafer som highlighter NÅR endringer skjer og HVOR MYE
        bot = tk.Frame(
            self.frame_summary_phase,
            bg=BG_CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            height=265,
        )
        bot.pack(fill=tk.X, padx=10, pady=(0, 10))
        bot.pack_propagate(False)

        bot_hdr = tk.Frame(bot, bg=BG_CARD)
        bot_hdr.pack(fill=tk.X, padx=10, pady=(5, 2))
        tk.Label(
            bot_hdr,
            text="KOMPRESJONS- & ENDRINGSGRAFER FOR HELE VIDEOEN (RØDT BÅND = STOR ENDRING · KLIKK FOR Å SE BILDET)",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        self.lbl_graph_hint = tk.Label(
            bot_hdr,
            text="Gul linje = bildet som vises over  |  Bruk piltaster ← / → eller klikk direkte i en graf",
            bg=BG_CARD,
            fg=ACCENT_CURSOR,
            font=("Consolas", 8),
        )
        self.lbl_graph_hint.pack(side=tk.RIGHT)

        charts = tk.Frame(bot, bg=BG_CARD)
        charts.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))
        charts.columnconfigure(0, weight=1, uniform="ch")
        charts.columnconfigure(1, weight=1, uniform="ch")
        charts.columnconfigure(2, weight=1, uniform="ch")
        charts.rowconfigure(0, weight=1)

        self.canvas_chart_bytes = tk.Canvas(
            charts, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2"
        )
        self.canvas_chart_bytes.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

        self.canvas_chart_delta = tk.Canvas(
            charts, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2"
        )
        self.canvas_chart_delta.grid(row=0, column=1, sticky="nsew", padx=4)

        self.canvas_chart_ratio = tk.Canvas(
            charts, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2"
        )
        self.canvas_chart_ratio.grid(row=0, column=2, sticky="nsew", padx=(4, 0))

        self.canvas_chart_bytes.bind("<Configure>", lambda _e: self._draw_summary_canvases())
        self.canvas_chart_delta.bind("<Configure>", lambda _e: self._draw_summary_canvases())
        self.canvas_chart_ratio.bind("<Configure>", lambda _e: self._draw_summary_canvases())

        self.canvas_chart_bytes.bind("<Button-1>", lambda e: self._on_chart_click(e.x, "bytes"))
        self.canvas_chart_delta.bind("<Button-1>", lambda e: self._on_chart_click(e.x, "delta"))
        self.canvas_chart_ratio.bind("<Button-1>", lambda e: self._on_chart_click(e.x, "ratio"))

        self.root.bind("<Left>", self._on_key_left)
        self.root.bind("<Right>", self._on_key_right)

    # =====================================================================
    # Fase-bytte & videokjøring
    # =====================================================================
    def _show_video_phase(self) -> None:
        self.frame_summary_phase.pack_forget()
        self.frame_video_phase.pack(fill=tk.BOTH, expand=True)
        self.root.title("Delta-Huffman Video — Kjører video...")

    def _show_summary_phase(self, report: BatchRunReport) -> None:
        self._report = report
        self._highlight_set = set(report.highlight_indices)
        self._event_map = {ev.frame_idx: ev for ev in report.change_events}

        self.frame_video_phase.pack_forget()
        self.frame_summary_phase.pack(fill=tk.BOTH, expand=True)
        self.root.title(
            "Delta-Huffman Video — Slutt-oppsummering, Endringsgrafer & Bildeinspeksjon"
        )
        self._populate_summary(report)

        start_idx = 0
        non_zero = [ev for ev in report.change_events if ev.frame_idx > 0]
        if non_zero:
            best = max(non_zero, key=lambda ev: (ev.delta_bytes, ev.severity))
            start_idx = best.frame_idx
        elif report.change_events:
            start_idx = report.change_events[0].frame_idx

        self._select_frame(start_idx)
        self.root.after(40, self._draw_summary_canvases)

    def _on_preset_selected(self, _event: object = None) -> None:
        self.video_path = None

    def _choose_video_file(self) -> None:
        init_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "videos"
        )
        path = filedialog.askopenfilename(
            title="Velg videofil (.mp4 / .dhclip / .gif)",
            initialdir=init_dir if os.path.isdir(init_dir) else None,
            filetypes=[
                ("Video / Naturklipp", "*.mp4 *.dhclip *.avi *.mkv *.mov *.gif *.webm"),
                ("Alle filer", "*.*"),
            ],
        )
        if not path:
            return
        self.video_path = path
        self.preset_var.set(f"Fil: {os.path.basename(path)}")

    def _rerun_from_summary(self) -> None:
        if self._running:
            return
        try:
            self.num_frames = max(1, int(self.var_num_frames.get()))
        except ValueError:
            messagebox.showerror("Ugyldig antall bilder", "Skriv inn et gyldig heltall.")
            return
        self.channels = 1 if self.var_gray.get() else 3
        self.temporal_diff = self.var_tdiff.get()
        self.stability = float(self.var_stab.get())
        if not self.video_path:
            self.preset = self._preset_reverse.get(self.preset_var.get(), DEFAULT_PRESET)
        self._start_video_run()

    def _start_video_run(self) -> None:
        try:
            source: VideoSource
            preset_key: Optional[str] = None
            if self.video_path:
                source = FileVideoSource(
                    path=self.video_path,
                    width=self.width,
                    height=self.height,
                    channels=self.channels,
                )
                source_name = f"Fil: {os.path.basename(self.video_path)}"
                total_frames = (
                    self.num_frames if self.num_frames > 0 else source.suggested_frame_count(90)
                )
            else:
                preset_key = self.preset
                source = create_preset_source(
                    preset=preset_key,
                    width=self.width,
                    height=self.height,
                    channels=self.channels,
                )
                source_name = SCENE_PRESETS[preset_key]
                total_frames = (
                    self.num_frames if self.num_frames > 0 else source.suggested_frame_count(90)
                )
        except Exception as exc:
            messagebox.showerror("Kunne ikke åpne videokilde", str(exc))
            return

        while not self._video_queue.empty():
            try:
                self._video_queue.get_nowait()
            except queue.Empty:
                break

        self._done_report = None
        self._run_error = None
        self._cancel_run = False
        self._running = True

        self.lbl_play_header.configure(text=f"{source_name}")
        self.pb_video.configure(maximum=total_frames, value=0)
        self.lbl_play_progress.configure(text=f"Bilde 0 / {total_frames}")
        self._show_video_phase()

        def _worker() -> None:
            session = DeltaHuffmanStreamSession(
                stability=self.stability, temporal_diff=self.temporal_diff
            )
            frames: List[FrameTelemetry] = []
            port = session.port
            t_wall0 = time.perf_counter()
            frame_budget = 1.0 / self.target_fps
            try:
                source.reset()
                for idx in range(total_frames):
                    if self.closing or self._cancel_run:
                        break
                    t_f0 = time.perf_counter()
                    fb, label = source.next_frame()
                    tel = session.process_frame(
                        fb, source.width, source.height, source.channels, label
                    )
                    frames.append(tel)

                    item = (
                        idx + 1,
                        total_frames,
                        tel.server_frame_bytes,
                        tel.client_frame_bytes,
                        tel.width,
                        tel.height,
                        tel.channels,
                    )
                    while True:
                        try:
                            self._video_queue.put_nowait(item)
                            break
                        except queue.Full:
                            try:
                                self._video_queue.get_nowait()
                            except queue.Empty:
                                break

                    elapsed = time.perf_counter() - t_f0
                    if elapsed < frame_budget:
                        time.sleep(frame_budget - elapsed)

                wall_ms = (time.perf_counter() - t_wall0) * 1000.0
                if not self.closing and frames:
                    self._done_report = build_batch_report(
                        frames=frames,
                        wall_time_ms=wall_ms,
                        source_name=source_name,
                        preset_key=preset_key,
                        video_path=self.video_path,
                        width=source.width,
                        height=source.height,
                        channels=source.channels,
                        temporal_diff=self.temporal_diff,
                        stability=self.stability,
                        tcp_port=port,
                    )
            except Exception as exc:
                self._run_error = str(exc)
            finally:
                session.close()
                self._running = False

        threading.Thread(target=_worker, name="DeltaHuffmanVideoRunner", daemon=True).start()

    def _poll_playback(self) -> None:
        if self.closing:
            return

        if self._run_error:
            err = self._run_error
            self._run_error = None
            messagebox.showerror("Feil under videokjøring", err)

        latest = None
        while True:
            try:
                latest = self._video_queue.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            done_i, total_i, srv_bytes, cli_bytes, w, h, ch = latest
            srv_ppm = frames_to_ppm(srv_bytes, w, h, ch)
            cli_ppm = frames_to_ppm(cli_bytes, w, h, ch)
            self._srv_photo = tk.PhotoImage(data=srv_ppm).zoom(self.PLAY_ZOOM, self.PLAY_ZOOM)
            self._cli_photo = tk.PhotoImage(data=cli_ppm).zoom(self.PLAY_ZOOM, self.PLAY_ZOOM)
            self.lbl_play_srv_video.configure(image=self._srv_photo)
            self.lbl_play_cli_video.configure(image=self._cli_photo)
            self.pb_video.configure(value=done_i)
            self.lbl_play_progress.configure(text=f"Bilde {done_i} / {total_i}")

        if self._done_report is not None:
            rep = self._done_report
            self._done_report = None
            self._show_summary_phase(rep)

        self.root.after(20, self._poll_playback)

    # =====================================================================
    # Fase 2: Oppsummering + Topp-rullegardin + Valg av bilde
    # =====================================================================
    def _populate_summary(self, rep: BatchRunReport) -> None:
        crc_ok_all = rep.crc_failures == 0
        self.lbl_sum_badge.configure(
            text=(
                f"{rep.frame_count} bilder · {rep.wall_time_ms / 1000.0:.1f}s · TCP :{rep.tcp_port} · "
                f"{'100% TAPSFRI' if crc_ok_all else f'{rep.crc_failures} CRC-FEIL'}"
            ),
            bg="#064e3b" if crc_ok_all else "#7f1d1d",
            fg="#6ee7b7" if crc_ok_all else "#fca5a5",
        )

        saved_wire_pct = (1.0 - rep.total_wire_bytes / max(1, rep.total_raw_bytes)) * 100.0
        self.kpi_cards["ratio"][0].configure(text=f"{rep.compression_ratio:.2f}x")
        self.kpi_cards["ratio"][1].configure(text=f"{saved_wire_pct:+.1f}% redusert størrelse")

        self.kpi_cards["wire"][0].configure(text=_fmt_bytes(rep.total_wire_bytes))
        self.kpi_cards["wire"][1].configure(text=f"fra {_fmt_bytes(rep.total_raw_bytes)} rådata")

        avg_d = rep.total_delta_payload_bytes / max(1, rep.frame_count)
        self.kpi_cards["delta"][0].configure(text=_fmt_bytes(rep.total_delta_payload_bytes))
        self.kpi_cards["delta"][1].configure(text=f"snitt {avg_d:.1f} B/bilde (vs 128 B)")

        self.kpi_cards["saved"][0].configure(text=f"{rep.table_saved_pct:.1f}%")
        self.kpi_cards["saved"][1].configure(
            text=f"{_fmt_bytes(rep.table_saved_bytes)} spart tabell-overhead"
        )

        max_ev = max(rep.change_events, key=lambda e: e.delta_bytes) if rep.change_events else None
        self.kpi_cards["spikes"][0].configure(text=f"{len(rep.change_events)} spikes")
        self.kpi_cards["spikes"][1].configure(
            text=(
                f"maks Δ: {max_ev.delta_bytes} B (#{max_ev.frame_id})"
                if max_ev
                else "ingen store spikes"
            )
        )

        self.kpi_cards["crc"][0].configure(
            text="100% OK" if crc_ok_all else f"{rep.crc_failures} FEIL",
            fg=ACCENT_CLIENT if crc_ok_all else ACCENT_SPIKE,
        )
        self.kpi_cards["crc"][1].configure(
            text=f"{rep.frame_count - rep.crc_failures}/{rep.frame_count} identiske bilder"
        )

        # Samlet oppsummeringstabell (Server / Kompresjon / Klient)
        krafts = [f.client_kraft_sum for f in rep.frames]
        self.sum_labels["srv_time"].configure(
            text=f"{rep.avg_encode_ms:.1f} ms / {rep.total_encode_ms / 1000.0:.2f} s"
        )
        self.sum_labels["cli_time"].configure(
            text=f"{rep.avg_decode_ms:.1f} ms / {rep.total_decode_ms / 1000.0:.2f} s"
        )
        self.sum_labels["raw_wire"].configure(
            text=f"{_fmt_bytes(rep.total_raw_bytes)} → {_fmt_bytes(rep.total_wire_bytes)}"
        )
        self.sum_labels["tbl_cmp"].configure(
            text=f"{_fmt_bytes(rep.total_delta_payload_bytes)} vs {_fmt_bytes(rep.total_full_table_bytes)}"
        )
        self.sum_labels["ent_bps"].configure(
            text=f"{rep.avg_code_len_bps:.3f} vs {rep.avg_entropy_bps:.3f} b/sym"
        )
        self.sum_labels["kraft"].configure(text=f"{min(krafts):.4f} / {max(krafts):.4f}")
        self.sum_labels["modes"].configure(
            text=(
                f"{rep.mode_counts.get(MODE_KEEP_PREV, 0)} / "
                f"{rep.mode_counts.get(MODE_DELTA_UPDATE, 0)} / "
                f"{rep.mode_counts.get(MODE_FULL_TABLE, 0)}"
            )
        )

        # Fyll Topp-rullegardinen nedover (sortert med største endringer øverst)
        self._top_event_lookup.clear()
        self._idx_to_top_label.clear()
        ranked_events = sorted(
            rep.change_events,
            key=lambda e: (e.delta_bytes, e.severity, e.changed_symbols),
            reverse=True,
        )
        labels: List[str] = []
        for ev in ranked_events:
            lbl = f"#{ev.frame_id:02d} · Δ {ev.delta_bytes} B ({ev.changed_symbols}s) · {ev.reason}"
            labels.append(lbl)
            self._top_event_lookup[lbl] = ev.frame_idx
            self._idx_to_top_label[ev.frame_idx] = lbl

        self.cmb_top_events.configure(values=labels)
        if not labels:
            self.top_event_var.set("Ingen store endringer")

    def _on_top_event_selected(self, _event: object = None) -> None:
        chosen = self.top_event_var.get()
        idx = self._top_event_lookup.get(chosen)
        if idx is not None:
            self._select_frame(idx)

    def _on_key_left(self, _event: object = None) -> None:
        if self._report is not None and not self._running:
            self._select_frame(self._selected_idx - 1)

    def _on_key_right(self, _event: object = None) -> None:
        if self._report is not None and not self._running:
            self._select_frame(self._selected_idx + 1)

    def _jump_highlight(self, direction: int) -> None:
        if self._report is None or not self._report.highlight_indices:
            return
        hls = self._report.highlight_indices
        cur = self._selected_idx
        if direction > 0:
            nxt = [i for i in hls if i > cur]
            self._select_frame(nxt[0] if nxt else hls[0])
        else:
            prv = [i for i in hls if i < cur]
            self._select_frame(prv[-1] if prv else hls[-1])

    def _select_frame(self, idx: int) -> None:
        if self._report is None or not self._report.frames:
            return
        idx = max(0, min(self._report.frame_count - 1, idx))
        self._selected_idx = idx
        self._refresh_selected_frame()
        self._draw_summary_canvases()

    def _refresh_selected_frame(self) -> None:
        if self._report is None or not self._report.frames:
            return
        idx = self._selected_idx
        tel = self._report.frames[idx]
        prev_bytes = self._report.frames[idx - 1].server_frame_bytes if idx > 0 else None

        # Synkroniser Topp-rullegardinen med valgt bilde
        if idx in self._idx_to_top_label:
            self.top_event_var.set(self._idx_to_top_label[idx])
        elif self._top_event_lookup:
            self.top_event_var.set(f"Velg topp-endring ({len(self._top_event_lookup)} stk)")

        # Venstre bilde: Server original
        srv_ppm = frames_to_ppm(tel.server_frame_bytes, tel.width, tel.height, tel.channels)
        self._sum_srv_photo = tk.PhotoImage(data=srv_ppm).zoom(
            self.INSPECT_ZOOM, self.INSPECT_ZOOM
        )
        self.lbl_sum_srv_img.configure(
            image=self._sum_srv_photo,
            width=tel.width * self.INSPECT_ZOOM,
            height=tel.height * self.INSPECT_ZOOM,
        )

        # Høyre bilde: Klient dekodet ELLER piksel-diff mot forrige bilde
        if self.var_show_diff.get():
            cli_ppm = frames_diff_to_ppm(
                tel.server_frame_bytes, prev_bytes, tel.width, tel.height, tel.channels
            )
            self.lbl_sum_cli_title.configure(
                text=f"PIKSEL-ENDRING (Δ fra bilde #{max(0, idx - 1)} → #{idx})",
                fg=ACCENT_SPIKE,
            )
        else:
            cli_ppm = frames_to_ppm(tel.client_frame_bytes, tel.width, tel.height, tel.channels)
            self.lbl_sum_cli_title.configure(
                text="KLIENT (Dekodet over TCP · CRC32 OK)"
                if tel.crc_ok
                else "KLIENT (CRC32 FEIL!)",
                fg=ACCENT_CLIENT if tel.crc_ok else ACCENT_SPIKE,
            )

        self._sum_cli_photo = tk.PhotoImage(data=cli_ppm).zoom(
            self.INSPECT_ZOOM, self.INSPECT_ZOOM
        )
        self.lbl_sum_cli_img.configure(
            image=self._sum_cli_photo,
            width=tel.width * self.INSPECT_ZOOM,
            height=tel.height * self.INSPECT_ZOOM,
        )

        # Kompakt faktastripe for valgt bilde
        ev = self._event_map.get(idx)
        if ev is not None:
            self.lbl_sel_badge.configure(
                text=f"★ BILDE #{tel.frame_id} · {ev.reason.upper()}",
                bg="#7f1d3a",
                fg="#fecdd3",
            )
        elif tel.update_mode == MODE_KEEP_PREV:
            self.lbl_sel_badge.configure(
                text=f"BILDE #{tel.frame_id} · BEHOLDT (0 B)",
                bg="#064e3b",
                fg="#6ee7b7",
            )
        else:
            self.lbl_sel_badge.configure(
                text=f"BILDE #{tel.frame_id} · {MODE_NAMES.get(tel.update_mode, 'DELTA')}",
                bg=BG_INPUT,
                fg=ACCENT_DELTA,
            )

        self.lbl_sel_facts.configure(
            text=(
                f"{tel.scene_label}  |  Δ-payload: {tel.delta_payload_bytes} B ({len(tel.changed_symbols)} sym)  |  "
                f"Wire: {_fmt_bytes(tel.total_wire_bytes)} ({tel.compression_ratio:.2f}x, {tel.saved_pct:+.1f}%)  |  "
                f"H={tel.entropy_bps:.2f}b"
            )
        )

    def _on_chart_click(self, x: float, chart_key: str) -> None:
        if self._report is None or self._report.frame_count <= 1:
            return
        x0, x1 = self._chart_bounds.get(chart_key, (40.0, 260.0))
        if x1 <= x0:
            return
        frac = max(0.0, min(1.0, (x - x0) / (x1 - x0)))
        idx = int(round(frac * (self._report.frame_count - 1)))
        self._select_frame(idx)

    # =====================================================================
    # Tegning av oppsummeringssøyler & 3 highlight-grafer
    # =====================================================================
    def _draw_summary_canvases(self) -> None:
        if self._report is None or not self._report.frames:
            return
        self._draw_cmp_bars(self._report)
        self._draw_bytes_chart(self._report)
        self._draw_delta_chart(self._report)
        self._draw_ratio_chart(self._report)

    def _draw_cmp_bars(self, rep: BatchRunReport) -> None:
        c = self.canvas_cmp_bars
        c.delete("all")
        w = max(220, c.winfo_width())
        h = max(110, c.winfo_height())

        pad_l, pad_r = 10, 10
        bw = max(60, w - pad_l - pad_r)

        max_tot = max(1, rep.total_raw_bytes)
        max_tbl = max(1, rep.total_full_table_bytes)

        rows = [
            ("Rå ukomprimert", rep.total_raw_bytes, max_tot, "#64748b"),
            ("Standard full Huffman", rep.total_full_huffman_wire_bytes, max_tot, ACCENT_FULL),
            ("Vår Delta-Huffman (TCP)", rep.total_wire_bytes, max_tot, ACCENT_SERVER),
            ("Tabell: 128 B/bilde vs Δ", rep.total_delta_payload_bytes, max_tbl, ACCENT_DELTA),
        ]

        step_y = max(26, (h - 12) // len(rows))
        y = 8
        for lbl, val, denom, col in rows:
            pct = val / max(1, denom) * 100.0
            c.create_text(pad_l, y + 5, text=lbl, fill=FG_TEXT, font=("Segoe UI", 8), anchor="w")
            c.create_text(
                w - pad_r,
                y + 5,
                text=f"{_fmt_bytes(val)} ({pct:.1f}%)",
                fill=col,
                font=("Consolas", 8, "bold"),
                anchor="e",
            )
            c.create_rectangle(pad_l, y + 14, pad_l + bw, y + 23, fill=BG_PANEL, outline=BORDER)
            fw = max(2, int(bw * min(1.0, val / max(1, denom)))) if val > 0 else 0
            if fw > 0:
                c.create_rectangle(pad_l, y + 14, pad_l + fw, y + 23, fill=col, outline="")
            y += step_y

    def _draw_highlight_bands(
        self,
        c: tk.Canvas,
        n: int,
        pad_l: float,
        pw: float,
        pad_t: float,
        ph: float,
        bar_mode: bool = False,
    ) -> None:
        if not self._highlight_set or n <= 0:
            return
        band_half = max(2.5, (pw / max(1, n)) * 0.55)
        for idx in sorted(self._highlight_set):
            if bar_mode:
                cx = pad_l + ((idx + 0.5) / max(1, n)) * pw
            else:
                cx = pad_l + (idx / max(1, n - 1)) * pw
            x0 = max(pad_l, cx - band_half)
            x1 = min(pad_l + pw, cx + band_half)
            c.create_rectangle(x0, pad_t, x1, pad_t + ph, fill=BG_SPIKE_BAND, outline="")
            c.create_rectangle(x0, pad_t, x1, pad_t + 3, fill=ACCENT_SPIKE, outline="")

    def _draw_bytes_chart(self, rep: BatchRunReport) -> None:
        c = self.canvas_chart_bytes
        c.delete("all")
        w = max(240, c.winfo_width())
        h = max(140, c.winfo_height())

        pad_l, pad_r, pad_t, pad_b = 50, 12, 24, 22
        pw = max(60, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)
        self._chart_bounds["bytes"] = (float(pad_l), float(pad_l + pw))

        frames = rep.frames
        n = len(frames)

        self._draw_highlight_bands(c, n, pad_l, pw, pad_t, ph, bar_mode=False)

        c.create_text(
            pad_l,
            11,
            text="1. Kompresjonsstørrelse (Bytes) + Endrings-highlights",
            fill=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )

        max_val = max(
            max(t.raw_bytes, t.full_huffman_total_bytes, t.total_wire_bytes) for t in frames
        )
        max_val = max(1024, int(max_val * 1.10))

        for frac in (0.0, 0.5, 1.0):
            y = pad_t + ph - int(frac * ph)
            c.create_line(pad_l, y, w - pad_r, y, fill="#1e293b")
            c.create_text(
                pad_l - 5, y, text=_fmt_bytes(max_val * frac), fill=FG_MUTED, font=("Consolas", 7), anchor="e"
            )

        denom = max(1, n - 1)
        pts_raw, pts_full, pts_wire = [], [], []
        for i, t in enumerate(frames):
            x = pad_l + (i / denom) * pw
            pts_raw.extend((x, pad_t + ph - (t.raw_bytes / max_val) * ph))
            pts_full.extend((x, pad_t + ph - (t.full_huffman_total_bytes / max_val) * ph))
            pts_wire.extend((x, pad_t + ph - (t.total_wire_bytes / max_val) * ph))

        if n >= 2:
            c.create_line(*pts_raw, fill="#64748b", width=1.2, dash=(4, 3))
            c.create_line(*pts_full, fill=ACCENT_FULL, width=1.3)
            poly = [pad_l, pad_t + ph] + pts_wire + [pts_wire[-2], pad_t + ph]
            c.create_polygon(*poly, fill="#0c4a6e", outline="")
            c.create_line(*pts_wire, fill=ACCENT_SERVER, width=2.0)

        for idx in rep.highlight_indices:
            t = frames[idx]
            hx = pad_l + (idx / denom) * pw
            hy = pad_t + ph - (t.total_wire_bytes / max_val) * ph
            c.create_oval(hx - 3, hy - 3, hx + 3, hy + 3, fill=ACCENT_SPIKE, outline=BG_ROOT)

        sel = frames[self._selected_idx]
        sx = pad_l + (self._selected_idx / denom) * pw
        sy = pad_t + ph - (sel.total_wire_bytes / max_val) * ph
        c.create_line(sx, pad_t, sx, pad_t + ph, fill=ACCENT_CURSOR, width=1.6, dash=(3, 2))
        c.create_oval(sx - 4.5, sy - 4.5, sx + 4.5, sy + 4.5, fill=ACCENT_CURSOR, outline=BG_ROOT)

        c.create_text(
            pad_l, h - 8, text="--- Rå   ─ Full   ─ Delta-Huff", fill=ACCENT_SERVER, font=("Consolas", 7), anchor="w"
        )
        c.create_text(
            w - pad_r, h - 8, text=f"#{sel.frame_id}: {_fmt_bytes(sel.total_wire_bytes)}", fill=ACCENT_CURSOR, font=("Consolas", 7, "bold"), anchor="e"
        )

    def _draw_delta_chart(self, rep: BatchRunReport) -> None:
        c = self.canvas_chart_delta
        c.delete("all")
        w = max(240, c.winfo_width())
        h = max(140, c.winfo_height())

        pad_l, pad_r, pad_t, pad_b = 42, 32, 24, 22
        pw = max(60, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)
        self._chart_bounds["delta"] = (float(pad_l), float(pad_l + pw))

        frames = rep.frames
        n = len(frames)

        self._draw_highlight_bands(c, n, pad_l, pw, pad_t, ph, bar_mode=True)

        c.create_text(
            pad_l,
            11,
            text="2. Endringer (NÅR & HVOR MYE): Δ-Bytes & Endrede symboler",
            fill=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )

        max_y = max(FULL_TABLE_BYTES + 16, max(t.delta_payload_bytes for t in frames) + 18)
        max_sym = max(10, max(len(t.changed_symbols) for t in frames) + 4)

        for val in (0, 64, 128):
            y = pad_t + ph - int((val / max_y) * ph)
            col = ACCENT_FULL if val == 128 else "#1e293b"
            c.create_line(pad_l, y, pad_l + pw, y, fill=col, dash=(4, 3) if val == 128 else ())
            c.create_text(
                pad_l - 4, y, text=f"{val}B", fill=col if val == 128 else FG_MUTED, font=("Consolas", 7), anchor="e"
            )

        c.create_text(pad_l + pw + 4, pad_t + 4, text=f"{max_sym}s", fill=ACCENT_CYAN, font=("Consolas", 7), anchor="w")
        c.create_text(pad_l + pw + 4, pad_t + ph, text="0s", fill=ACCENT_CYAN, font=("Consolas", 7), anchor="w")

        if rep.delta_threshold_bytes > 0 and rep.delta_threshold_bytes < max_y:
            ty = pad_t + ph - (rep.delta_threshold_bytes / max_y) * ph
            c.create_line(pad_l, ty, pad_l + pw, ty, fill="#881337", dash=(2, 3))

        step = pw / float(max(1, n))
        bw = max(1.6, step - 0.8)
        pts_sym = []

        top_labeled = {
            ev.frame_idx
            for ev in sorted(rep.change_events, key=lambda e: e.delta_bytes, reverse=True)[:5]
        }

        for i, t in enumerate(frames):
            x0 = pad_l + i * step
            x1 = x0 + bw
            bh = (t.delta_payload_bytes / max_y) * ph
            y0 = pad_t + ph - bh

            if t.update_mode == MODE_KEEP_PREV:
                c.create_rectangle(x0, pad_t + ph - 3, x1, pad_t + ph, fill=ACCENT_CLIENT, outline="")
            elif t.update_mode == MODE_FULL_TABLE:
                c.create_rectangle(x0, y0, x1, pad_t + ph, fill=ACCENT_FULL, outline="")
            elif i in self._highlight_set:
                c.create_rectangle(x0, y0, x1, pad_t + ph, fill=ACCENT_SPIKE, outline="")
            else:
                c.create_rectangle(x0, y0, x1, pad_t + ph, fill=ACCENT_DELTA, outline="")

            if i in top_labeled and t.delta_payload_bytes > 0:
                c.create_text(
                    x0 + bw * 0.5,
                    max(pad_t + 8, y0 - 7),
                    text=f"{t.delta_payload_bytes}B",
                    fill="#fda4af",
                    font=("Consolas", 7, "bold"),
                    anchor="center",
                )

            sy = pad_t + ph - (len(t.changed_symbols) / max_sym) * ph
            pts_sym.extend((x0 + bw * 0.5, sy))

        if n >= 2:
            c.create_line(*pts_sym, fill=ACCENT_CYAN, width=1.6)

        sel = frames[self._selected_idx]
        sel_x = pad_l + (self._selected_idx + 0.5) * step
        c.create_line(sel_x, pad_t, sel_x, pad_t + ph, fill=ACCENT_CURSOR, width=1.6, dash=(3, 2))

        c.create_text(
            pad_l, h - 8, text="■ Spike  ■ Δ-B  ■ 0B  ─ Symboler", fill=ACCENT_SPIKE, font=("Consolas", 7), anchor="w"
        )
        c.create_text(
            w - 8,
            h - 8,
            text=f"#{sel.frame_id}: {sel.delta_payload_bytes}B / {len(sel.changed_symbols)}s",
            fill=ACCENT_CURSOR,
            font=("Consolas", 7, "bold"),
            anchor="e",
        )

    def _draw_ratio_chart(self, rep: BatchRunReport) -> None:
        c = self.canvas_chart_ratio
        c.delete("all")
        w = max(240, c.winfo_width())
        h = max(140, c.winfo_height())

        pad_l, pad_r, pad_t, pad_b = 44, 30, 24, 22
        pw = max(60, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)
        self._chart_bounds["ratio"] = (float(pad_l), float(pad_l + pw))

        frames = rep.frames
        n = len(frames)

        self._draw_highlight_bands(c, n, pad_l, pw, pad_t, ph, bar_mode=False)

        c.create_text(
            pad_l,
            11,
            text="3. Kompresjonsrate (x) & Entropi H(X) ved endringer",
            fill=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )

        ratios = [t.compression_ratio for t in frames]
        max_r = max(2.0, max(ratios) * 1.15)

        for frac in (0.0, 0.5, 1.0):
            y = pad_t + ph - int(frac * ph)
            c.create_line(pad_l, y, pad_l + pw, y, fill="#1e293b")
            c.create_text(
                pad_l - 4, y, text=f"{max_r * frac:.1f}x", fill=ACCENT_CLIENT, font=("Consolas", 7), anchor="e"
            )

        c.create_text(pad_l + pw + 4, pad_t + 4, text="8b", fill=ACCENT_FULL, font=("Consolas", 7), anchor="w")
        c.create_text(pad_l + pw + 4, pad_t + ph, text="0b", fill=ACCENT_FULL, font=("Consolas", 7), anchor="w")

        denom = max(1, n - 1)
        pts_rat, pts_ent = [], []
        for i, t in enumerate(frames):
            x = pad_l + (i / denom) * pw
            pts_rat.extend((x, pad_t + ph - (t.compression_ratio / max_r) * ph))
            pts_ent.extend((x, pad_t + ph - (min(8.0, t.entropy_bps) / 8.0) * ph))

        if n >= 2:
            poly = [pad_l, pad_t + ph] + pts_rat + [pts_rat[-2], pad_t + ph]
            c.create_polygon(*poly, fill="#064e3b", outline="")
            c.create_line(*pts_rat, fill=ACCENT_CLIENT, width=2.0)
            c.create_line(*pts_ent, fill=ACCENT_FULL, width=1.4, dash=(3, 2))

        for idx in rep.highlight_indices:
            hx = pad_l + (idx / denom) * pw
            hy = pad_t + ph - (frames[idx].compression_ratio / max_r) * ph
            c.create_oval(hx - 3, hy - 3, hx + 3, hy + 3, fill=ACCENT_SPIKE, outline=BG_ROOT)

        sel = frames[self._selected_idx]
        sx = pad_l + (self._selected_idx / denom) * pw
        sy = pad_t + ph - (sel.compression_ratio / max_r) * ph
        c.create_line(sx, pad_t, sx, pad_t + ph, fill=ACCENT_CURSOR, width=1.6, dash=(3, 2))
        c.create_oval(sx - 4.5, sy - 4.5, sx + 4.5, sy + 4.5, fill=ACCENT_CURSOR, outline=BG_ROOT)

        c.create_text(
            pad_l, h - 8, text="─ Rate (x)   --- Entropi H(X)", fill=ACCENT_CLIENT, font=("Consolas", 7), anchor="w"
        )
        c.create_text(
            w - 8,
            h - 8,
            text=f"#{sel.frame_id}: {sel.compression_ratio:.2f}x | H={sel.entropy_bps:.2f}b",
            fill=ACCENT_CURSOR,
            font=("Consolas", 7, "bold"),
            anchor="e",
        )

    def _on_close(self) -> None:
        self.closing = True
        self._cancel_run = True
        self.root.destroy()


def run_app(
    preset: str = DEFAULT_PRESET,
    video_path: Optional[str] = None,
    num_frames: int = 90,
    width: int = 128,
    height: int = 96,
    channels: int = 3,
    temporal_diff: bool = True,
    stability: float = 0.35,
    target_fps: float = 15.0,
) -> None:
    root = tk.Tk()
    VideoThenSummaryApp(
        root=root,
        preset=preset,
        video_path=video_path,
        num_frames=num_frames,
        width=width,
        height=height,
        channels=channels,
        temporal_diff=temporal_diff,
        stability=stability,
        target_fps=target_fps,
    )
    root.mainloop()
