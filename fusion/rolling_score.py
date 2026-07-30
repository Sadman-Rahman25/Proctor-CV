"""Phase 7A: fixed-window weighted rolling suspicion score.

Reads FrameFeatures from the pipeline, produces a smooth 0-1 window_score
per frame. Phase 7B adds adaptive windows. Phase 7C adds event extraction
and duration bonuses.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from fusion.frame_features import FrameFeatures


@dataclass
class SignalWeights:
    """Per-signal weights that sum the frame_score.

    The sum of weights doesn't need to equal 1.0; scores get clipped to [0, 1]
    downstream. But keeping them normalized makes the flag_threshold easy to reason
    about.
    """
    attention: float = 0.15
    phone: float = 0.35
    book: float = 0.20
    multi_face: float = 0.20
    no_face: float = 0.10

    def total(self) -> float:
        return self.attention + self.phone + self.book + self.multi_face + self.no_face


@dataclass
class WindowScore:
    """One frame's rolling-window score + component breakdown for debug/UI."""
    window_score: float           # weighted mean over the window, in [0, 1]
    frame_score: float            # this frame's raw weighted sum
    window_flagged: bool          # window_score > flag_threshold
    n_frames_in_window: int       # how many frames the window currently spans
    # Per-signal contribution to THIS frame's frame_score
    contrib_attention: float = 0.0
    contrib_phone: float = 0.0
    contrib_book: float = 0.0
    contrib_multi_face: float = 0.0
    contrib_no_face: float = 0.0


class RollingScorer:
    """Phase 7A: fixed-window weighted scoring.

    Feed each frame's FrameFeatures. Returns a WindowScore per frame.
    """

    def __init__(
        self,
        weights: Optional[SignalWeights] = None,
        window_seconds: float = 8.0,
        assumed_fps: float = 15.0,
        flag_threshold: float = 0.50,
    ):
        self.weights = weights or SignalWeights()
        self.window_seconds = window_seconds
        self.flag_threshold = flag_threshold
        # Frame buffer sized to the window at assumed FPS.
        maxlen = max(int(window_seconds * assumed_fps), 5)
        self._frame_score_buf: deque[float] = deque(maxlen=maxlen)

    def _compute_frame_score(self, f: FrameFeatures) -> tuple[float, dict]:
        """Weighted sum of the per-frame signals. Returns (score, contributions)."""
        w = self.weights
        c_attn = w.attention * (1.0 if f.attention_flagged else 0.0)
        c_phone = w.phone * (1.0 if f.phone_detected else 0.0)
        c_book = w.book * (1.0 if f.book_detected else 0.0)
        c_multi = w.multi_face * (1.0 if f.multiple_faces else 0.0)
        c_noface = w.no_face * (1.0 if f.no_face else 0.0)
        raw = c_attn + c_phone + c_book + c_multi + c_noface
        # Clip to [0, 1] (in case someone sets weights that sum to > 1)
        raw = max(0.0, min(1.0, raw))
        return raw, {
            "attention": c_attn,
            "phone": c_phone,
            "book": c_book,
            "multi_face": c_multi,
            "no_face": c_noface,
        }

    def update(self, features: FrameFeatures) -> WindowScore:
        frame_score, contrib = self._compute_frame_score(features)
        self._frame_score_buf.append(frame_score)
        window_score = (
            sum(self._frame_score_buf) / len(self._frame_score_buf)
            if self._frame_score_buf else 0.0
        )
        return WindowScore(
            window_score=window_score,
            frame_score=frame_score,
            window_flagged=window_score > self.flag_threshold,
            n_frames_in_window=len(self._frame_score_buf),
            contrib_attention=contrib["attention"],
            contrib_phone=contrib["phone"],
            contrib_book=contrib["book"],
            contrib_multi_face=contrib["multi_face"],
            contrib_no_face=contrib["no_face"],
        )

    def reset(self) -> None:
        """Clear the window buffer. Call between clips in batch eval."""
        self._frame_score_buf.clear()
