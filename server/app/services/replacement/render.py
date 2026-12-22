"""Neutral spectrogram rendering for V1 vs candidate comparison (Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

NEUTRAL_LEGEND = (
    "синий: V2 тише V1; красный/жёлтый: V2 громче V1; "
    "V1 — известный проблемный/отцензуренный оригинал из библиотеки"
)

DIFF_CMAP = LinearSegmentedColormap.from_list(
    "diff_neutral",
    [
        (0.00, (0.10, 0.30, 0.95)),
        (0.30, (0.03, 0.10, 0.40)),
        (0.50, (0.04, 0.04, 0.04)),
        (0.70, (0.98, 0.88, 0.20)),
        (1.00, (1.00, 0.15, 0.05)),
    ],
    N=256,
)


def render_overview(
    arrays: dict[str, Any],
    profile: dict[str, Any],
    out_path: str | Path,
    title: str,
    hint_position_s: float | None = None,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    times = arrays["times"]
    freqs = arrays["freqs"] / 1000.0
    v1_db, v2_db, diff_db = arrays["v1_db"], arrays["v2_db"], arrays["diff_db"]
    t0, t1 = float(times[0]), float(times[-1])
    f0, f1 = float(freqs[0]), float(freqs[-1])
    extent = [t0, t1, f0, f1]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9.5), dpi=100, sharex=True)
    try:
        panels = [
            (v1_db, "V1 (библиотека) dB", "magma", -80, 0),
            (v2_db, "V2 (кандидат) dB", "magma", -80, 0),
            (diff_db, "разница: V2 − V1, dB", DIFF_CMAP, -30, 30),
        ]
        for ax, (data, label, cmap, vmin, vmax) in zip(axes, panels, strict=True):
            im = ax.imshow(
                data.T,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            ax.set_ylabel("кГц")
            ax.set_title(label, fontsize=10, loc="left")
            ax.grid(True, color="white", alpha=0.15, lw=0.4)
            fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)
            if hint_position_s is not None and t0 <= hint_position_s <= t1:
                ax.axvline(hint_position_s, color="cyan", lw=1.0, ls="--", alpha=0.8)

        for w in (profile.get("windows") or [])[:15]:
            axes[2].axvspan(w["start_s"], w["end_s"], color="white", alpha=0.08)
            axes[2].axvline(w["start_s"], color="white", lw=0.4, alpha=0.5)
            axes[2].axvline(w["end_s"], color="white", lw=0.4, alpha=0.5)

        axes[2].set_xlabel("секунды")
        fig.suptitle(title, fontsize=12)
        fig.text(0.5, 0.015, NEUTRAL_LEGEND, ha="center", fontsize=8.5, color="#333333")
        fig.subplots_adjust(hspace=0.35, top=0.93, bottom=0.11, left=0.07, right=0.96)
        fig.savefig(out, dpi=100)
        return out
    finally:
        plt.close(fig)


def render_zoom_top(
    arrays: dict[str, Any],
    profile: dict[str, Any],
    out_path: str | Path,
    title: str,
    half_window_s: float = 1.5,
    n_top: int = 6,
) -> Path | None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    times = arrays["times"]
    freqs = arrays["freqs"] / 1000.0
    diff_db = arrays["diff_db"]
    windows = (profile.get("windows") or [])[:n_top]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), dpi=100)
    try:
        axes_flat = axes.ravel()
        if not windows:
            for ax in axes_flat:
                ax.axis("off")
            axes_flat[0].text(0.5, 0.5, "окна отличий не найдены", ha="center", va="center", fontsize=11)
            fig.suptitle(title, fontsize=12)
            fig.text(0.5, 0.012, NEUTRAL_LEGEND, ha="center", fontsize=8.5, color="#333333")
            fig.savefig(out, dpi=100)
            return out

        t0, t1 = float(times[0]), float(times[-1])
        f0, f1 = float(freqs[0]), float(freqs[-1])
        last_im = None
        for idx, ax in enumerate(axes_flat):
            if idx >= len(windows):
                ax.axis("off")
                continue
            w = windows[idx]
            a = max(t0, w["start_s"] - half_window_s)
            b = min(t1, w["end_s"] + half_window_s)
            i0 = max(0, int(np.searchsorted(times, a)) - 1)
            i1 = min(len(times), int(np.searchsorted(times, b)) + 1)
            if i1 <= i0:
                ax.axis("off")
                continue
            crop = diff_db[i0:i1]
            last_im = ax.imshow(
                crop.T,
                origin="lower",
                aspect="auto",
                extent=[float(times[i0]), float(times[i1 - 1]), f0, f1],
                cmap=DIFF_CMAP,
                vmin=-30,
                vmax=30,
                interpolation="nearest",
            )
            ax.axvline(w["start_s"], color="white", lw=0.7, ls="--")
            ax.axvline(w["end_s"], color="white", lw=0.7, ls="--")
            ax.set_title(
                f"{w['start_s']:.2f}–{w['end_s']:.2f} s  (Δ {w['strength_db']:.1f} dB)",
                fontsize=9.5,
            )
            ax.set_xlabel("с", fontsize=8)
            ax.set_ylabel("кГц", fontsize=8)
            ax.grid(True, color="white", alpha=0.15, lw=0.4)

        if last_im is not None:
            fig.colorbar(last_im, ax=axes_flat.tolist(), shrink=0.7, pad=0.01)
        fig.suptitle(title + " — увеличенные топ-окна", fontsize=12)
        fig.text(0.5, 0.012, NEUTRAL_LEGEND, ha="center", fontsize=8.5, color="#333333")
        fig.subplots_adjust(hspace=0.42, wspace=0.28, top=0.90, bottom=0.10, left=0.06, right=0.90)
        fig.savefig(out, dpi=100)
        return out
    finally:
        plt.close(fig)
