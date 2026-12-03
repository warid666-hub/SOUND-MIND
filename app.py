"""SoundMind desktop demo (vibrant edition): live mic, file upload, mystery game, training lab."""
import json, threading, time
from collections import deque

import numpy as np
import pandas as pd
import sounddevice as sd
import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import config as C
from features import fix_length, normalise, log_mel, load_audio

try:
    from features import read_audio, resample
except ImportError:   # older features.py without these helpers
    from math import gcd
    import soundfile as sf
    from scipy import signal

    def resample(y, sr):
        sr = int(sr)
        if sr == C.SR:
            return np.asarray(y, dtype=np.float32)
        g = gcd(sr, C.SR)
        return signal.resample_poly(np.asarray(y, dtype=np.float32), C.SR // g, sr // g).astype(np.float32)

    def read_audio(path, max_seconds=None):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = data.mean(axis=1)
        if max_seconds:
            y = y[: int(max_seconds * sr)]
        return resample(y, sr)

from predict import Predictor

# ----------------------------------------------------------------------------- look & feel
P = dict(bg="#F6F2EA", panel="#FFFFFF", soft="#FAF7F1", line="#E4DCCD", chip="#EEE7D9", chip_hover="#E4DBC9",
         ink="#1D2433", muted="#6F7686", indigo="#1F6F8B", violet="#17556B", pink="#E76F51", cyan="#2A9D8F",
         emerald="#3C9D5D", amber="#F4A261", rose="#D64545", navy="#1B2A41", navy_hover="#2A3C5A", slate="#6B7280")
HEAD = "Georgia"          # serif for headlines inside the app
BODY = "Segoe UI"         # clean sans for everything else
VIVID = LinearSegmentedColormap.from_list("vivid", ["#0B1426", "#16405B", "#1F6F8B", "#2A9D8F", "#F4A261", "#FFF4DF"])
HEAT = LinearSegmentedColormap.from_list("heat", ["#FAF7F1", "#CFE3E8", "#1F6F8B", "#E76F51"])
PICK_HINT = "Or pick from all sounds"
HISTORY = 60
N_BARS = 5                                    # bars in the logo mark
HERO_H = 64
LOGO_X = 26
MODEL_DESC = {"mlp": "Classic network on MFCC summaries", "cnn": "1D convolutions over time",
              "cnn2d": "2D convolutions on the spectrogram"}


def body(size, bold=False):
    return ctk.CTkFont(family=BODY, size=size, weight="bold" if bold else "normal")


def head(size):
    return ctk.CTkFont(family=HEAD, size=size, weight="bold")


def blend(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def gradient(stops, t):
    """Colour at position t (0..1) along a list of hex stops."""
    t = min(max(t, 0.0), 0.9999)
    k = t * (len(stops) - 1)
    i = int(k)
    return blend(stops[i], stops[i + 1], k - i)


def pretty(name):
    return name.replace("_", " ").capitalize()


def sureness(conf):
    if conf is None:
        return "It's quiet"
    if conf >= 0.85:
        return "Very sure"
    if conf >= 0.60:
        return "Fairly sure"
    if conf >= 0.35:
        return "Best guess"
    return "Not sure"


def card(parent, **kw):
    return ctk.CTkFrame(parent, fg_color=kw.pop("fg", P["soft"]), corner_radius=16, border_width=1, border_color=P["line"], **kw)


def paint(widgets, color):
    for w in widgets:
        w.configure(fg_color=color)


def rounded(x1, y1, x2, y2, r):
    return [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2,
            x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]


def style_axes(*axes):
    for ax in axes:
        ax.set_facecolor(P["soft"])
        ax.tick_params(colors=P["muted"], labelsize=8, length=3)
        for s in ax.spines.values():
            s.set_color(P["line"])
        ax.xaxis.label.set_color(P["muted"]); ax.yaxis.label.set_color(P["muted"])


def set_title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, fontweight="bold", color=P["ink"])


def envelope(y, bins=500):
    n = len(y) // bins * bins
    if n == 0:
        return np.asarray(y, dtype=np.float32)
    seg = np.asarray(y[:n], dtype=np.float32).reshape(bins, -1)
    out = np.empty(bins * 2, dtype=np.float32)
    out[0::2], out[1::2] = seg.min(1), seg.max(1)
    return out


def autofit(canvas, fig):
    """Keep the matplotlib figure exactly the size of its Tk widget (avoids clipped edges with display scaling)."""
    widget = canvas.get_tk_widget()

    def fit():
        w, h, dpi = widget.winfo_width(), widget.winfo_height(), fig.dpi
        if w > 20 and h > 20:
            fig.set_size_inches(w / dpi, h / dpi, forward=False)
            canvas.draw_idle()

    widget.bind("<Configure>", lambda e: widget.after_idle(fit), add="+")


def section(parent, text, color=None):
    ctk.CTkLabel(parent, text=text, font=body(13, True), text_color=P["ink"], anchor="w").pack(fill="x", padx=20, pady=(18, 6))


def primary_btn(parent, text, cmd, color=None, **kw):
    color = color or P["indigo"]
    return ctk.CTkButton(parent, text=text, command=cmd, corner_radius=12, font=body(14, True), fg_color=color,
                         hover_color=blend(color, "#000000", 0.15), text_color="#FFFFFF", **kw)


def outline_btn(parent, text, cmd, color=None, **kw):
    color = color or P["indigo"]
    return ctk.CTkButton(parent, text=text, command=cmd, corner_radius=12, font=body(13, True), fg_color="transparent",
                         border_width=2, border_color=color, text_color=color, hover_color=P["chip"], **kw)


def option_menu(parent, var, values, width):
    return ctk.CTkOptionMenu(parent, variable=var, values=values, width=width, fg_color=P["chip"], button_color=P["violet"],
                             button_hover_color=P["indigo"], text_color=P["ink"], dropdown_fg_color="#FFFFFF",
                             dropdown_hover_color=P["chip"], dropdown_text_color=P["ink"], font=body(12))


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("light")
        self.configure(fg_color=P["bg"])
        self.title("SoundMind")
        self.geometry("1380x880")
        self.minsize(1180, 760)

        self.predictors = {k: Predictor(C.MODELS_DIR / f"{k}.pt")
                           for k in ("mlp", "cnn", "cnn2d") if (C.MODELS_DIR / f"{k}.pt").exists()}
        if not self.predictors:
            messagebox.showerror("SoundMind", "No trained model found. Run train.py first.")
            raise SystemExit
        self.results = {}
        rp = C.MODELS_DIR / "results.json"
        if rp.exists():
            self.results = json.loads(rp.read_text())
        self.kind = ctk.StringVar(value=self._pick_default())
        self.classes = C.CLASSES

        self.stream, self.live, self.mic_sr = None, False, C.SR
        self.ring = np.zeros(C.SR * C.DURATION, dtype=np.float32)
        self.lock = threading.Lock()
        self.hist = deque(maxlen=HISTORY)
        self.last_pred = 0.0
        self.g_target, self.g_cur = 0.0, 0.0
        self.res_color = None
        self.eq_cur = np.zeros(N_BARS)
        self.m_truth, self.m_revealed = None, False
        self.score = {"you": 0, "ann": 0, "rounds": 0}

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._anim()

    def _pick_default(self):
        best = self.results.get("best")
        if best in self.predictors:
            return best
        scored = {k: self.results[k].get("demo_fold_acc", 0) for k in self.predictors if isinstance(self.results.get(k), dict)}
        return max(scored, key=scored.get) if scored else next(iter(self.predictors))

    @property
    def predictor(self):
        return self.predictors[self.kind.get()]

    # ------------------------------------------------------------------ layout
    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # slim header bar: flat navy, small logo mark, name, plain status text
        self.hdr = tk.Canvas(self, height=HERO_H, highlightthickness=0, bg=P["navy"])
        self.hdr.grid(row=0, column=0, columnspan=2, sticky="ew")
        logo_cols = [P["amber"], P["pink"], P["cyan"], P["pink"], P["amber"]]
        self.eq_bars = [self.hdr.create_rectangle(LOGO_X + i * 9, HERO_H / 2 - 2, LOGO_X + i * 9 + 5, HERO_H / 2 + 2,
                                                  fill=logo_cols[i], outline="") for i in range(N_BARS)]
        tx = LOGO_X + N_BARS * 9 + 16
        self.hdr.create_text(tx, HERO_H / 2 - 9, text="SoundMind", anchor="w", fill="#FFFFFF", font=(BODY, 19, "bold"))
        self.hdr.create_text(tx, HERO_H / 2 + 14, anchor="w", fill="#9FB0C8", font=(BODY, 9),
                             text=f"Environmental sound recognition  ·  ESC-50  ·  {len(C.CLASSES)} classes")
        self.strip = self.hdr.create_rectangle(0, HERO_H - 3, 10, HERO_H, fill=P["amber"], outline="")
        self.pill = self.hdr.create_oval(0, 0, 10, 10, fill=P["cyan"], outline="")        # status dot
        self.pill_txt = self.hdr.create_text(0, 0, text="Ready", anchor="e", fill="#E8EEF7", font=(BODY, 12, "bold"))
        self.hdr.bind("<Configure>", self._draw_header)

        sidebar = ctk.CTkFrame(self, fg_color=P["panel"], corner_radius=18, width=290, border_width=1, border_color=P["line"])
        sidebar.grid(row=1, column=0, sticky="ns", padx=(22, 10), pady=18)
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        self.tabs = ctk.CTkTabview(
            self, fg_color=P["panel"], corner_radius=18, border_width=1, border_color=P["line"], text_color="#FFFFFF",
            segmented_button_fg_color=P["navy"], segmented_button_selected_color=P["cyan"],
            segmented_button_selected_hover_color=P["cyan"], segmented_button_unselected_color=P["navy"],
            segmented_button_unselected_hover_color=P["navy_hover"])
        self.tabs.grid(row=1, column=1, sticky="nsew", padx=(0, 22), pady=18)
        self._build_live(self.tabs.add("Listen"))
        self._build_mystery(self.tabs.add("Mystery game"))
        self._build_lab(self.tabs.add("Training lab"))

    def _draw_header(self, event=None):
        w = self.hdr.winfo_width()
        if w < 50:
            return
        self.hdr.coords(self.strip, 0, HERO_H - 3, w, HERO_H)
        self._place_status()

    def _place_status(self):
        w = self.hdr.winfo_width()
        if w < 50:
            return
        self.hdr.coords(self.pill_txt, w - 28, HERO_H / 2 - 1)
        x1 = self.hdr.bbox(self.pill_txt)[0]
        self.hdr.coords(self.pill, x1 - 20, HERO_H / 2 - 6, x1 - 8, HERO_H / 2 + 6)

    def _build_sidebar(self, sb):
        section(sb, "Which model?")
        ctk.CTkSegmentedButton(
            sb, values=list(self.predictors), variable=self.kind, command=lambda v: self._on_model_change(),
            selected_color=P["cyan"], selected_hover_color=P["cyan"], unselected_color=P["navy"],
            unselected_hover_color=P["navy_hover"], fg_color=P["navy"], text_color="#FFFFFF", font=body(12, True),
        ).pack(fill="x", padx=20)
        self.model_desc = ctk.CTkLabel(sb, text=MODEL_DESC.get(self.kind.get(), ""), font=body(11), text_color=P["muted"], anchor="w")
        self.model_desc.pack(fill="x", padx=22, pady=(6, 0))

        section(sb, "Give it something to hear", P["pink"])
        self.live_btn = primary_btn(sb, "Start listening", self.toggle_live, height=46)
        self.live_btn.pack(fill="x", padx=20)
        outline_btn(sb, "Upload a sound file", self.upload, height=40).pack(fill="x", padx=20, pady=(10, 0))

        section(sb, "Fine-tune", P["cyan"])
        self.gate_lbl = ctk.CTkLabel(sb, text="Ignore very quiet sound   0.0030", font=body(12), text_color=P["muted"], anchor="w")
        self.gate_lbl.pack(fill="x", padx=22)
        self.gate = self._slider(sb, 0.0005, 0.03, 0.003, lambda v: self.gate_lbl.configure(text=f"Ignore very quiet sound   {v:.4f}"))
        self.thr_lbl = ctk.CTkLabel(sb, text="Alert when sure above   60%", font=body(12), text_color=P["muted"], anchor="w")
        self.thr_lbl.pack(fill="x", padx=22, pady=(10, 0))
        self.thr = self._slider(sb, 0.4, 0.95, 0.6, lambda v: self.thr_lbl.configure(text=f"Alert when sure above   {v * 100:.0f}%"))

        section(sb, "Warn me about", P["rose"])
        self.alerts = set(c for c in C.ALERT_DEFAULT if c in self.classes)
        self.alert_pick = ctk.StringVar(value=self.classes[0])
        row = ctk.CTkFrame(sb, fg_color="transparent")
        row.pack(fill="x", padx=20)
        option_menu(row, self.alert_pick, self.classes, 120).pack(side="left")
        ctk.CTkButton(row, text="Add", width=50, corner_radius=8, fg_color=P["indigo"], hover_color=blend(P["indigo"], "#000000", 0.15),
                      text_color="#FFFFFF", font=body(12, True), command=self._add_alert).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Clear", width=52, corner_radius=8, fg_color=P["chip"], hover_color=P["chip_hover"],
                      text_color=P["ink"], font=body(12), command=self._clear_alerts).pack(side="left")
        self.alert_lbl = ctk.CTkLabel(sb, text="", font=body(11), text_color=P["rose"], anchor="w", justify="left", wraplength=250)
        self.alert_lbl.pack(fill="x", padx=22, pady=(8, 0))
        self._refresh_alert_label()

        ctk.CTkButton(sb, text="Clear the graph", height=34, corner_radius=8, fg_color=P["chip"], hover_color=P["chip_hover"],
                      text_color=P["ink"], font=body(12), command=self.clear_history).pack(side="bottom", fill="x", padx=20, pady=18)

    def _slider(self, parent, lo, hi, val, cmd):
        s = ctk.CTkSlider(parent, from_=lo, to=hi, command=cmd, fg_color=P["line"], progress_color=P["violet"],
                          button_color=P["violet"], button_hover_color=P["indigo"])
        s.set(val)
        s.pack(fill="x", padx=20, pady=(2, 0))
        return s

    def _build_live(self, tab):
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(0, weight=1)
        left = ctk.CTkFrame(tab, fg_color="transparent", width=330)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))

        # the big colourful result card: indigo normally, rose on alert, slate when quiet
        self.res = ctk.CTkFrame(left, fg_color=P["indigo"], corner_radius=18)
        self.res.pack(fill="x")
        self.res_cap = ctk.CTkLabel(self.res, text="Right now I hear", font=body(12), text_color="#DCE9EE", anchor="w", fg_color=P["indigo"])
        self.res_cap.pack(fill="x", padx=22, pady=(20, 0))
        self.g_name = ctk.CTkLabel(self.res, text="Nothing yet", font=head(32), text_color="#FFFFFF", anchor="w", justify="left",
                                   wraplength=280, fg_color=P["indigo"])
        self.g_name.pack(fill="x", padx=22, pady=(2, 0))
        self.res_row = ctk.CTkFrame(self.res, fg_color=P["indigo"])
        self.res_row.pack(fill="x", padx=22, pady=(6, 0))
        self.g_pct = ctk.CTkLabel(self.res_row, text="–", font=head(48), text_color="#FFFFFF", fg_color=P["indigo"])
        self.g_pct.pack(side="left")
        self.g_word = ctk.CTkLabel(self.res_row, text="Press “Start listening”\nor upload a file", font=body(12), text_color="#DCE9EE",
                                   justify="left", fg_color=P["indigo"])
        self.g_word.pack(side="left", padx=14, pady=(16, 0))
        self.g_bar = ctk.CTkProgressBar(self.res, height=12, corner_radius=6, fg_color=blend(P["indigo"], "#FFFFFF", 0.3), progress_color="#FFFFFF")
        self.g_bar.set(0)
        self.g_bar.pack(fill="x", padx=22, pady=(10, 22))
        self.res_widgets = [self.res_cap, self.g_name, self.res_row, self.g_pct, self.g_word]

        tcard = card(left, fg=P["panel"])
        tcard.pack(fill="x", pady=12)
        ctk.CTkLabel(tcard, text="Top three guesses", font=body(13, True), text_color=P["ink"], anchor="w").pack(fill="x", padx=20, pady=(16, 8))
        self.t3_name, self.t3_pct, self.t3_bar = [], [], []
        for col in (P["indigo"], P["pink"], P["cyan"]):
            line = ctk.CTkFrame(tcard, fg_color="transparent")
            line.pack(fill="x", padx=20)
            n = ctk.CTkLabel(line, text="–", font=body(13), text_color=P["ink"], anchor="w")
            n.pack(side="left")
            p = ctk.CTkLabel(line, text="", font=body(13, True), text_color=col, anchor="e")
            p.pack(side="right")
            b = ctk.CTkProgressBar(tcard, height=8, corner_radius=4, fg_color=P["line"], progress_color=col)
            b.set(0)
            b.pack(fill="x", padx=20, pady=(3, 12))
            self.t3_name.append(n); self.t3_pct.append(p); self.t3_bar.append(b)

        plots = card(tab, fg=P["panel"])
        plots.grid(row=0, column=1, sticky="nsew")
        self.fig = Figure(figsize=(5.2, 5.0), facecolor=P["panel"], layout="constrained")
        self.ax_wave = self.fig.add_subplot(221); self.ax_spec = self.fig.add_subplot(222)
        self.ax_bar = self.fig.add_subplot(223); self.ax_hist = self.fig.add_subplot(224)
        style_axes(self.ax_wave, self.ax_spec, self.ax_bar, self.ax_hist)

        set_title(self.ax_wave, "Sound wave"); self.ax_wave.set_xlabel("seconds")
        x0 = np.linspace(-C.DURATION, 0, 1000)
        self.wave_lines = [self.ax_wave.plot(x0, np.zeros(1000), color=c, lw=w, alpha=a)[0]
                           for c, w, a in ((P["cyan"], 4, 0.15), (P["violet"], 2, 0.3), (P["indigo"], 0.9, 1.0))]
        self.ax_wave.set_xlim(-C.DURATION, 0); self.ax_wave.set_ylim(-0.1, 0.1)

        set_title(self.ax_spec, "What the model sees")
        self.spec_img = self.ax_spec.imshow(np.full((C.N_MELS, 216), -80.0), origin="lower", aspect="auto", vmin=-80, vmax=0,
                                            cmap=VIVID, extent=[-C.DURATION, 0, 0, C.N_MELS])
        self.ax_spec.set_xlabel("seconds"); self.ax_spec.set_ylabel("pitch (low to high)")

        set_title(self.ax_bar, "How sure it is  (top 10 of %d)" % len(self.classes))
        self.bar_cols = [P["indigo"]] + [blend(P["violet"], "#CFE3E8", i / 8) for i in range(9)]
        self.bars = self.ax_bar.barh(range(10), np.zeros(10), color=self.bar_cols, height=0.7)
        self.ax_bar.set_yticks(range(10)); self.ax_bar.set_yticklabels([""] * 10)
        self.ax_bar.set_xlim(0, 1); self.ax_bar.invert_yaxis()
        self.ax_bar.grid(axis="x", color=P["line"], lw=0.8)

        set_title(self.ax_hist, "How guesses change over time"); self.ax_hist.set_xlabel("guesses ago")
        self.hist_lines = []
        self.ax_hist.set_ylim(0, 1.02); self.ax_hist.set_xlim(-HISTORY + 1, 0)
        self.ax_hist.grid(color=P["line"], lw=0.8)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plots)
        self.canvas.get_tk_widget().configure(bg=P["panel"])
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        autofit(self.canvas, self.fig)

    def _build_mystery(self, tab):
        outer = ctk.CTkFrame(tab, fg_color="transparent")
        outer.pack(expand=True)
        box = ctk.CTkFrame(outer, fg_color="transparent")
        box.pack(side="left", padx=(0, 26))
        ctk.CTkLabel(box, text="Can you beat the network?", font=head(30), text_color=P["ink"]).pack()
        ctk.CTkLabel(box, text=f"These sounds come from clips (ESC-50 fold {C.DEMO_FOLD}) the models never saw while learning.\n"
                               "Listen, make your guess, then reveal the answer.", font=body(13), text_color=P["muted"]).pack(pady=(4, 14))
        self.stage = ctk.CTkFrame(box, fg_color=P["navy"], corner_radius=22, width=560, height=170)
        self.stage.pack(pady=4)
        self.stage.pack_propagate(False)
        self.m_big = ctk.CTkLabel(self.stage, text="?", font=head(72), text_color="#FFFFFF", fg_color=P["navy"])
        self.m_big.pack(expand=True)
        self.m_hint = ctk.CTkLabel(self.stage, text="Press play to hear a mystery sound", font=body(12), text_color="#DCE3EE", fg_color=P["navy"])
        self.m_hint.pack(pady=(0, 14))
        self.stage_widgets = [self.m_big, self.m_hint]

        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(pady=14)
        primary_btn(row, "Play a mystery sound", self.new_mystery, height=46, width=220).pack(side="left", padx=6)
        outline_btn(row, "Play again", self.replay_mystery, height=46, width=120).pack(side="left", padx=6)

        grow = ctk.CTkFrame(box, fg_color="transparent")
        grow.pack(pady=4)
        ctk.CTkLabel(grow, text="My guess", font=body(13, True), text_color=P["ink"]).pack(side="left", padx=(0, 8))
        self.guess = ctk.StringVar(value="")          # the sound you picked (class name)
        self.search_entry = ctk.CTkEntry(grow, width=200, height=36, corner_radius=10, placeholder_text="Search %d sounds…" % len(self.classes),
                                         fg_color=P["soft"], border_color=P["line"], text_color=P["ink"],
                                         placeholder_text_color=P["muted"], font=body(13))
        self.search_entry.pack(side="left", padx=4)
        self.search_entry.bind("<KeyRelease>", self._on_key)
        self.search_entry.bind("<Return>", self._pick_first)
        self.name_to_cls = {pretty(c): c for c in self.classes}
        self.pick = ctk.StringVar(value=PICK_HINT)
        self.pick_menu = option_menu(grow, self.pick, sorted(self.name_to_cls), 190)
        self.pick_menu.configure(height=36, command=self._on_pick)
        self.pick_menu.pack(side="left", padx=4)
        primary_btn(grow, "Reveal answer", self.reveal, color=P["pink"], height=36, width=120).pack(side="left", padx=4)
        self.chip_box = ctk.CTkFrame(box, fg_color="transparent", height=84)
        self.chip_box.pack(pady=(6, 0))
        self._refresh_chips()

        self.m_you = ctk.CTkLabel(box, text="", font=body(15, True), text_color=P["ink"])
        self.m_you.pack(pady=(12, 0))
        self.m_ann = ctk.CTkLabel(box, text="", font=body(15, True), text_color=P["ink"])
        self.m_ann.pack()
        self.m_top3 = ctk.CTkLabel(box, text="", font=body(12), text_color=P["muted"])
        self.m_top3.pack(pady=(2, 0))

        self._build_scoreboard(outer)

    def _build_scoreboard(self, parent):
        sb = card(parent, fg=P["panel"])
        sb.pack(side="left", fill="y")
        ctk.CTkLabel(sb, text="Scoreboard", font=head(22), text_color=P["ink"]).pack(padx=24, pady=(20, 2))
        self.lead_lbl = ctk.CTkLabel(sb, text="Play a round to start", font=body(12, True), text_color=P["muted"])
        self.lead_lbl.pack(pady=(0, 10))
        self.sb_rows = {}
        for key, name, col in (("you", "You", P["indigo"]), ("ann", "ANN", P["pink"])):
            blk = ctk.CTkFrame(sb, fg_color=P["soft"], corner_radius=14, border_width=1, border_color=P["line"])
            blk.pack(fill="x", padx=16, pady=6)
            top = ctk.CTkFrame(blk, fg_color="transparent")
            top.pack(fill="x", padx=14, pady=(10, 0))
            ctk.CTkLabel(top, text=name, font=body(15, True), text_color=col).pack(side="left")
            score = ctk.CTkLabel(top, text="0", font=head(38), text_color=col)
            score.pack(side="right")
            sub = ctk.CTkLabel(blk, text="no rounds yet", font=body(11), text_color=P["muted"], anchor="w")
            sub.pack(fill="x", padx=14)
            bar = ctk.CTkProgressBar(blk, height=8, width=190, corner_radius=4, fg_color=P["line"], progress_color=col)
            bar.set(0)
            bar.pack(padx=14, pady=(4, 12))
            self.sb_rows[key] = (score, sub, bar)
        self.rounds_lbl = ctk.CTkLabel(sb, text="Rounds played: 0", font=body(12), text_color=P["muted"])
        self.rounds_lbl.pack(pady=(10, 2))
        ctk.CTkButton(sb, text="Reset score", height=32, corner_radius=8, fg_color=P["chip"], hover_color=P["chip_hover"],
                      text_color=P["ink"], font=body(12), command=self._reset_score).pack(pady=(4, 20))

    def _update_scores(self):
        n = self.score["rounds"]
        for key in ("you", "ann"):
            s = self.score[key]
            score, sub, bar = self.sb_rows[key]
            score.configure(text=str(s))
            sub.configure(text=f"{s} of {n} right  ·  {s * 100 / n:.0f}%" if n else "no rounds yet")
            bar.set(s / n if n else 0)
        self.rounds_lbl.configure(text=f"Rounds played: {n}")
        y, an = self.score["you"], self.score["ann"]
        if n == 0:
            self.lead_lbl.configure(text="Play a round to start", text_color=P["muted"])
        elif y > an:
            self.lead_lbl.configure(text="You're ahead!", text_color=P["emerald"])
        elif an > y:
            self.lead_lbl.configure(text="ANN is ahead", text_color=P["rose"])
        else:
            self.lead_lbl.configure(text="All tied", text_color=P["amber"])

    def _reset_score(self):
        self.score = {"you": 0, "ann": 0, "rounds": 0}
        self._update_scores()

    def _build_lab(self, tab):
        top = ctk.CTkFrame(tab, fg_color="transparent")
        top.pack(fill="x")
        self.lab_vals = []
        for title, col in (("Accuracy on unseen sounds", P["indigo"]), ("5-fold cross-validation", P["pink"]),
                           ("Right answer in its top 5", P["cyan"])):
            c = ctk.CTkFrame(top, fg_color=col, corner_radius=16, height=88)
            c.pack(side="left", fill="x", expand=True, padx=(0, 10))
            c.pack_propagate(False)
            ctk.CTkLabel(c, text=title, font=body(12), text_color="#EEF6F7", fg_color=col).pack(pady=(12, 0))
            v = ctk.CTkLabel(c, text="–", font=head(30), text_color="#FFFFFF", fg_color=col)
            v.pack()
            self.lab_vals.append(v)
        ctk.CTkButton(top, text="Refresh", width=90, height=34, corner_radius=8, fg_color=P["chip"], hover_color=P["chip_hover"],
                      text_color=P["ink"], font=body(12), command=self.draw_lab).pack(side="left")
        wrap = card(tab, fg=P["panel"])
        wrap.pack(fill="both", expand=True, pady=(12, 0))
        self.lab_fig = Figure(figsize=(7.5, 4.6), facecolor=P["panel"], layout="constrained")
        self.lab_canvas = FigureCanvasTkAgg(self.lab_fig, master=wrap)
        self.lab_canvas.get_tk_widget().configure(bg=P["panel"])
        self.lab_canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        autofit(self.lab_canvas, self.lab_fig)
        self.draw_lab()

    # --------------------------------------------------------------- animation
    def _anim(self):
        self.g_cur += (self.g_target - self.g_cur) * 0.2
        if abs(self.g_target - self.g_cur) > 0.002:
            self.g_bar.set(self.g_cur)
        if self.live:
            with self.lock:
                seg = self.ring[-2048:].copy()
            if len(seg) == 2048:
                spec = np.abs(np.fft.rfft(seg * np.hanning(2048)))
                edges = np.unique(np.geomspace(2, 1000, N_BARS + 1).astype(int))
                vals = np.array([spec[a:max(b, a + 1)].mean() for a, b in zip(edges[:-1], edges[1:])])
                vals = np.pad(vals, (0, N_BARS - len(vals)), mode="edge")
                tgt = np.clip((20 * np.log10(vals + 1e-7) + 50) / 80, 0.08, 1.0)
            else:
                tgt = np.full(N_BARS, 0.1)
        else:
            tgt = 0.3 + 0.12 * np.sin(time.time() * 2.0 + np.arange(N_BARS) * 0.9)
        self.eq_cur = self.eq_cur * 0.65 + tgt * 0.35
        for i, bar in enumerate(self.eq_bars):
            h = 4 + self.eq_cur[i] * 32
            self.hdr.coords(bar, LOGO_X + i * 9, HERO_H / 2 - h / 2, LOGO_X + i * 9 + 5, HERO_H / 2 + h / 2)
        self.after(40, self._anim)

    # ----------------------------------------------------------------- helpers
    def _on_model_change(self):
        self.model_desc.configure(text=MODEL_DESC.get(self.kind.get(), ""))
        self.draw_lab()

    def _add_alert(self):
        self.alerts.add(self.alert_pick.get()); self._refresh_alert_label()

    def _clear_alerts(self):
        self.alerts.clear(); self._refresh_alert_label()

    def _refresh_alert_label(self):
        self.alert_lbl.configure(text=("Warning for: " + ", ".join(pretty(a) for a in sorted(self.alerts))) if self.alerts
                                 else "No warning sounds chosen")

    def set_banner(self, text, ok=True):
        self.hdr.itemconfigure(self.pill_txt, text=text, fill="#E8EEF7" if ok else "#FFC9C9")
        self.hdr.itemconfigure(self.pill, fill=P["cyan"] if ok else "#FF5C5C")
        self._place_status()

    def clear_history(self):
        self.hist.clear()
        self._draw_history()
        self.canvas.draw_idle()

    def _prep(self, y, sr):
        return fix_length(resample(y, sr))

    def _set_wave(self, x, y):
        for ln in self.wave_lines:
            ln.set_data(x, y)

    def _set_gauge(self, name, conf, color):
        self.g_name.configure(text=name)
        self.g_pct.configure(text="–" if conf is None else f"{conf * 100:.0f}%")
        self.g_word.configure(text=sureness(conf))
        self.g_target = 0.0 if conf is None else float(conf)
        if color != self.res_color:
            self.res_color = color
            self.res.configure(fg_color=color)
            paint(self.res_widgets, color)
            self.g_bar.configure(fg_color=blend(color, "#FFFFFF", 0.3))

    def _show_prediction(self, probs, silent=False):
        order = np.argsort(probs)[::-1]
        self.ax_bar.set_yticklabels([pretty(self.classes[i]) if not silent else "" for i in order[:10]])
        for r, b in enumerate(self.bars):
            b.set_width(probs[order[r]]); b.set_color(P["line"] if silent else self.bar_cols[r])
        if silent:
            self._set_gauge("Silence", None, P["slate"])
            for k in range(3):
                self.t3_name[k].configure(text="–"); self.t3_pct[k].configure(text=""); self.t3_bar[k].set(0)
            self.set_banner("It's quiet", True)
            return
        for k in range(3):
            self.t3_name[k].configure(text=pretty(self.classes[order[k]]))
            self.t3_pct[k].configure(text=f"{probs[order[k]] * 100:.0f}%")
            self.t3_bar[k].set(float(probs[order[k]]))
        top, conf = self.classes[order[0]], float(probs[order[0]])
        alert = top in self.alerts and conf >= self.thr.get()
        self._set_gauge(pretty(top), conf, P["rose"] if alert else P["indigo"])
        if alert:
            self.set_banner(f"Heads up: {pretty(top)}  ·  {conf * 100:.0f}%", False); self.bell()
        else:
            self.set_banner(f"Hearing {pretty(top).lower()}  ·  {conf * 100:.0f}%", True)

    def _draw_history(self):
        for ln in self.hist_lines:
            ln.remove()
        self.hist_lines = []
        leg = self.ax_hist.get_legend()
        if leg:
            leg.remove()
        n = len(self.hist)
        if not n:
            return
        x = np.arange(-n + 1, 1)
        arr = np.array(self.hist)
        colors = [P["indigo"], P["pink"], P["cyan"], P["amber"], P["emerald"]]
        for k, i in enumerate(np.argsort(arr.max(0))[::-1][:5]):
            if arr[:, i].max() < 0.05:
                break
            self.hist_lines.append(self.ax_hist.plot(x, arr[:, i], color=colors[k], lw=2.2, label=pretty(self.classes[i]))[0])
        if self.hist_lines:
            self.ax_hist.legend(fontsize=7, loc="upper left", facecolor="#FFFFFF", edgecolor=P["line"], labelcolor=P["ink"], framealpha=0.9)

    # ------------------------------------------------------------------ live
    def _cb(self, indata, frames, t, status):
        x = indata[:, 0]
        with self.lock:
            self.ring = np.roll(self.ring, -len(x))
            self.ring[-len(x):] = x

    def toggle_live(self):
        if self.live:
            self.live = False
            if self.stream:
                self.stream.stop(); self.stream.close(); self.stream = None
            self.live_btn.configure(text="Start listening", fg_color=P["indigo"], hover_color=blend(P["indigo"], "#000000", 0.15))
            self.set_banner("Stopped listening", True)
            return
        try:
            try:
                self.mic_sr = C.SR
                self.stream = sd.InputStream(samplerate=C.SR, channels=1, dtype="float32", callback=self._cb)
            except Exception:
                self.mic_sr = int(sd.query_devices(kind="input")["default_samplerate"])
                self.stream = sd.InputStream(samplerate=self.mic_sr, channels=1, dtype="float32", callback=self._cb)
            self.ring = np.zeros(self.mic_sr * C.DURATION, dtype=np.float32)
            self.stream.start()
        except Exception as e:
            messagebox.showerror("Microphone", f"Could not open the microphone:\n{e}")
            return
        self.hist.clear(); self.last_pred = 0.0; self.live = True
        set_title(self.ax_wave, "Sound wave"); self.ax_hist.set_xlabel("guesses ago")
        self.spec_img.set_extent([-C.DURATION, 0, 0, C.N_MELS]); self.ax_spec.set_xlim(-C.DURATION, 0)
        self.ax_wave.set_xlim(-C.DURATION, 0)
        self.live_btn.configure(text="Stop listening", fg_color=P["rose"], hover_color=blend(P["rose"], "#000000", 0.15))
        self._tick()

    def _tick(self):
        if not self.live:
            return
        with self.lock:
            w = self.ring.copy()
        env = envelope(w, 500)
        self._set_wave(np.linspace(-C.DURATION, 0, len(env)), env)
        m = max(0.05, float(np.abs(env).max()) * 1.2)
        self.ax_wave.set_ylim(-m, m)

        now = time.time()
        if now - self.last_pred >= 1.0:
            self.last_pred = now
            y = self._prep(w, self.mic_sr)
            mel = log_mel(normalise(y))
            self.spec_img.set_data(mel)
            rms = float(np.sqrt(np.mean(y[-2 * C.SR:] ** 2)))
            if rms < self.gate.get():
                probs = np.zeros(len(self.classes)); self._show_prediction(probs, silent=True)
            else:
                probs = self.predictor.predict_mel(mel); self._show_prediction(probs)
            self.hist.append(probs); self._draw_history()
        self.canvas.draw_idle()
        self.after(200, self._tick)

    # ---------------------------------------------------------------- upload
    def upload(self):
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg")])
        if not path:
            return
        if self.live:
            self.toggle_live()
        try:
            y = read_audio(path, max_seconds=300)
        except Exception as e:
            messagebox.showerror("Audio", f"Could not read file:\n{e}")
            return
        self.hist.clear()
        probs_all = []
        starts = range(0, max(1, len(y) - C.N_SAMPLES + 1), C.SR)
        for s in starts:
            win = fix_length(y[s:s + C.N_SAMPLES])
            probs_all.append(self.predictor.predict_mel(log_mel(normalise(win))))
            self.hist.append(probs_all[-1])
        mean = np.mean(probs_all, axis=0)
        dur = len(y) / C.SR
        peak = float(np.abs(y).max()) + 1e-6
        env = envelope(y, 1500)
        self._set_wave(np.linspace(0, dur, len(env)), env)
        name = path.replace("\\", "/").split("/")[-1]
        set_title(self.ax_wave, f"Sound wave  ·  {name}")
        self.ax_wave.set_xlim(0, dur); self.ax_wave.set_ylim(-1.05 * peak, 1.05 * peak)
        self.spec_img.set_data(log_mel(y)); self.spec_img.set_extent([0, dur, 0, C.N_MELS])
        self.ax_spec.set_xlim(0, dur)
        self._show_prediction(mean)
        self._draw_history(); self.ax_hist.set_xlabel("5-second windows ago")
        self.canvas.draw_idle()
        sd.play(y, C.SR)

    # -------------------------------------------------------------- mystery
    def _matches(self, q):
        q = q.strip().lower().replace("_", " ")
        names = [(c, pretty(c).lower()) for c in self.classes]
        starts = [c for c, n in names if q and n.startswith(q)]
        inside = [c for c, n in names if q and q in n and not n.startswith(q)]
        return (starts + inside)[:8]

    def _on_key(self, event=None):
        text = self.search_entry.get().strip().lower()
        if self.guess.get() and text != pretty(self.guess.get()).lower():
            self.guess.set("")                       # typed something new: the old pick no longer applies
            self.pick.set(PICK_HINT)
        self._refresh_chips()

    def _pick_first(self, event=None):
        hits = self._matches(self.search_entry.get())
        if hits:
            self._choose(hits[0])

    def _on_pick(self, value):
        cls = self.name_to_cls.get(value)
        if cls:
            self._choose(cls)

    def _choose(self, cls):
        self.guess.set(cls)
        self.pick.set(pretty(cls))
        self.search_entry.delete(0, "end")
        self.search_entry.insert(0, pretty(cls))
        self._refresh_chips()

    def _clear_search(self):
        self.guess.set("")
        self.pick.set(PICK_HINT)
        self.search_entry.delete(0, "end")
        self._refresh_chips()

    def _refresh_chips(self):
        for w in self.chip_box.winfo_children():
            w.destroy()
        q = self.search_entry.get().strip()
        if not q:
            ctk.CTkLabel(self.chip_box, text="Start typing a sound name, for example “dog” or “rain”",
                         font=body(12), text_color=P["muted"]).pack(pady=10)
            return
        hits = self._matches(q)
        if not hits:
            ctk.CTkLabel(self.chip_box, text=f"No sound matches “{q}”", font=body(12), text_color=P["rose"]).pack(pady=10)
            return
        for start in range(0, len(hits), 4):
            row = ctk.CTkFrame(self.chip_box, fg_color="transparent")
            row.pack(pady=3)
            for c in hits[start:start + 4]:
                sel = self.guess.get() == c
                ctk.CTkButton(row, text=pretty(c), width=112, height=30, corner_radius=15, font=body(12, True),
                              fg_color=P["indigo"] if sel else P["chip"], text_color="#FFFFFF" if sel else P["ink"],
                              hover_color=P["violet"] if sel else P["chip_hover"],
                              command=lambda c=c: self._choose(c)).pack(side="left", padx=4)

    def _paint_stage(self, color):
        self.stage.configure(fg_color=color)
        paint(self.stage_widgets, color)

    def new_mystery(self):
        if not C.META.exists():
            messagebox.showerror("ESC-50", "Dataset not found. Put ESC-50 in the data folder (see README).")
            return
        meta = pd.read_csv(C.META)
        meta = meta[(meta.fold == C.DEMO_FOLD) & meta.category.isin(C.CLASSES)]
        row = meta.sample(1).iloc[0]
        self.m_y = load_audio(C.AUDIO_DIR / row.filename)
        self.m_truth = row.category
        self.m_probs = self.predictor.predict_mel(log_mel(normalise(self.m_y)))
        self.m_revealed = False
        self._clear_search()
        self._paint_stage(P["navy"])
        self.m_big.configure(text="?", font=head(76))
        self.m_hint.configure(text="Listening…  what is it?")
        for lbl in (self.m_you, self.m_ann, self.m_top3):
            lbl.configure(text="")
        sd.play(self.m_y, C.SR)

    def replay_mystery(self):
        if self.m_truth:
            sd.play(self.m_y, C.SR)

    def reveal(self):
        if not self.m_truth or self.m_revealed:
            return
        if not self.guess.get():
            self.m_hint.configure(text="Pick your guess first: search, or use the list")
            return
        self.m_revealed = True
        order = np.argsort(self.m_probs)[::-1]
        ann = self.classes[order[0]]
        you_ok, ann_ok = self.guess.get() == self.m_truth, ann == self.m_truth
        self.score["rounds"] += 1; self.score["you"] += you_ok; self.score["ann"] += ann_ok
        self._paint_stage(P["emerald"] if you_ok else P["rose"])
        self.m_big.configure(text=pretty(self.m_truth), font=head(46))
        self.m_hint.configure(text="You got it!" if you_ok else "Not this time. The answer was…")
        self.m_you.configure(text=f"You said {pretty(self.guess.get()).lower()}  –  {'got it!' if you_ok else 'not quite'}",
                             text_color=P["emerald"] if you_ok else P["rose"])
        self.m_ann.configure(text=f"The network said {pretty(ann).lower()} ({self.m_probs[order[0]] * 100:.0f}%)  –  {'got it!' if ann_ok else 'not quite'}",
                             text_color=P["emerald"] if ann_ok else P["rose"])
        self.m_top3.configure(text="Network's top 3:  " + "   ·   ".join(f"{pretty(self.classes[i])} {self.m_probs[i] * 100:.0f}%" for i in order[:3]))
        self._update_scores()

    # ------------------------------------------------------------ training lab
    def draw_lab(self):
        self.lab_fig.clear()
        kind = self.kind.get()
        r = self.results.get(kind) if isinstance(self.results.get(kind), dict) else {}
        pct = lambda v: "–" if v is None else f"{v * 100:.1f}%"
        self.lab_vals[0].configure(text=pct(r.get("demo_fold_acc")))
        self.lab_vals[1].configure(text=pct(r.get("cv_acc_mean")))
        self.lab_vals[2].configure(text=pct(r.get("cv_top5_mean")))

        gs = self.lab_fig.add_gridspec(3, 2, width_ratios=[1, 1.1])
        a_cmp, a_acc, a_loss = (self.lab_fig.add_subplot(gs[i, 0]) for i in range(3))
        a_cm = self.lab_fig.add_subplot(gs[:, 1])
        style_axes(a_cmp, a_acc, a_loss, a_cm)

        kinds = [k for k in ("mlp", "cnn", "cnn2d") if isinstance(self.results.get(k), dict)]
        xs = np.arange(len(kinds))
        demo = [self.results[k].get("demo_fold_acc", 0) * 100 for k in kinds]
        cv = [self.results[k].get("cv_acc_mean", 0) * 100 for k in kinds]
        a_cmp.bar(xs - 0.18, demo, 0.36, color=P["indigo"], label="unseen fold")
        a_cmp.bar(xs + 0.18, cv, 0.36, color=P["pink"], label="5-fold CV")
        for x, v in zip(xs - 0.18, demo):
            a_cmp.text(x, v + 1, f"{v:.0f}", ha="center", color=P["ink"], fontsize=7)
        for x, v in zip(xs + 0.18, cv):
            if v:
                a_cmp.text(x, v + 1, f"{v:.0f}", ha="center", color=P["ink"], fontsize=7)
        a_cmp.set_xticks(xs); a_cmp.set_xticklabels([k.upper() for k in kinds]); a_cmp.set_ylim(0, 100)
        set_title(a_cmp, "Model comparison (accuracy %)")
        if kinds:
            a_cmp.legend(fontsize=7, facecolor="#FFFFFF", edgecolor=P["line"], labelcolor=P["ink"], loc="upper left")

        h = r.get("history")
        if h:
            a_acc.plot(h["train_acc"], color=P["indigo"], lw=2, label="training")
            a_acc.plot(h["val_acc"], color=P["pink"], lw=2, label="validation")
            set_title(a_acc, f"{kind.upper()} accuracy while learning"); a_acc.legend(fontsize=7, facecolor="#FFFFFF", edgecolor=P["line"], labelcolor=P["ink"])
            a_loss.plot(h["train_loss"], color=P["indigo"], lw=2); a_loss.plot(h["val_loss"], color=P["pink"], lw=2)
            set_title(a_loss, "Loss"); a_loss.set_xlabel("epoch")
            cm = np.array(r["confusion"])
            a_cm.imshow(cm, cmap=HEAT); set_title(a_cm, "Which sounds get confused (5-fold CV)")
            big = len(self.classes) > 20
            idx = range(len(self.classes))
            a_cm.set_xticks(idx); a_cm.set_yticks(idx)
            a_cm.set_xticklabels(self.classes, rotation=90, fontsize=5 if big else 8)
            a_cm.set_yticklabels(self.classes, fontsize=5 if big else 8)
            if not big:
                for i in idx:
                    for j in idx:
                        a_cm.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color=P["ink"])
            a_cm.set_xlabel("predicted"); a_cm.set_ylabel("true")
        else:
            for ax, t in ((a_acc, "Learning curves"), (a_cm, "Which sounds get confused")):
                ax.set_xticks([]); ax.set_yticks([]); set_title(ax, t)
                ax.text(0.5, 0.5, "Run  python train.py  without --skip-cv\nto fill this in",
                        ha="center", va="center", color=P["muted"], transform=ax.transAxes)
            a_loss.set_xticks([]); a_loss.set_yticks([]); set_title(a_loss, "Loss")
        self.lab_canvas.draw_idle()

    def _close(self):
        self.live = False
        if self.stream:
            self.stream.stop(); self.stream.close()
        sd.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()