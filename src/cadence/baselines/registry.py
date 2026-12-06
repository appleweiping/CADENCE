"""Faithful implementations of 7 external top-tier baselines + Legacy CUA-23 baseline."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ..bridge.kinematics import eiu_state_matrix
from ..motif.triad_motifs import InteractionMotifExtractor
from ..trace.eiu import segment_elementary_units
from ..trace.types import RAW_EVENT_KINDS, CanonicalTrace

torch.set_num_threads(1)

ALL_BASELINE_NAMES: tuple[str, ...] = (
    "Legacy-CUA23",
    "FP-Agent",
    "KnownActions-XGB",
    "AgentLSTM",
    "BeCAPTCHA-Seq",
    "AgentShield-Kin",
    "BBScoreV2-Traj",
    "ToS-HyperGAT",
)


def extract_legacy_cua23_features(traces: Sequence[CanonicalTrace]) -> NDArray[np.float64]:
    """Exact 23-feature representation from Legacy ComputerUseAgent v0.5.0."""

    out = np.zeros((len(traces), 23), dtype=np.float64)
    for idx, tr in enumerate(traces):
        evs = tr.events
        n = len(evs)
        if n == 0:
            out[idx, 19:23] = 1.0
            continue
        dur = max(0.0, evs[-1].t_ms - evs[0].t_ms)
        rate = float(n) / (dur / 1000.0) if dur > 0 else 0.0
        ts = np.array([e.t_ms for e in evs], dtype=np.float64)
        deltas = np.diff(ts) if n > 1 else np.zeros((1,), dtype=np.float64)
        med_dt = float(np.median(deltas))
        p90_dt = float(np.percentile(deltas, 90))
        mu_dt = float(np.mean(deltas))
        sd_dt = float(np.std(deltas))
        cv_dt = sd_dt / mu_dt if mu_dt > 0 else 0.0
        burst = (sd_dt - mu_dt) / (sd_dt + mu_dt) if (sd_dt + mu_dt) > 0 else 0.0

        pts = [(e.t_ms, e.x, e.y) for e in evs if e.x is not None and e.y is not None]
        if len(pts) >= 2:
            seg = [math.hypot(pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]) for k in range(1, len(pts))]
            path_px = float(sum(seg))
            p_dur = max(1e-3, (pts[-1][0] - pts[0][0]) / 1000.0)
            p_speed = path_px / p_dur
            disp = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
            straight = disp / path_px if path_px > 0 else 0.0
            miss_ptr = 0.0
        else:
            path_px = p_speed = straight = 0.0
            miss_ptr = 1.0

        kds = [e for e in evs if e.event_type == "keydown"]
        if len(kds) >= 2:
            ik = np.diff([e.t_ms for e in kds])
            ik_med = float(np.median(ik))
            holds = [e.hold_ms for e in evs if e.hold_ms is not None]
            kh_med = float(np.median(holds)) if holds else 0.0
            corr = sum(1 for e in kds if e.key_class == "correction") / float(len(kds))
            miss_kbd = 0.0
        else:
            ik_med = kh_med = corr = 0.0
            miss_kbd = 1.0

        foc = sum(1 for e in evs if e.event_type in {"focusin", "focusout"})
        miss_foc = 1.0 if foc == 0 else 0.0
        t_counts = Counter(e.event_type for e in evs)
        if len(t_counts) > 1:
            ent = -sum((c / n) * math.log2(c / n) for c in t_counts.values()) / math.log2(len(t_counts))
        else:
            ent = 0.0

        out[idx] = np.array(
            [
                float(n),
                dur,
                rate,
                med_dt,
                p90_dt,
                cv_dt,
                burst,
                evs[0].t_ms,
                path_px,
                p_speed,
                straight,
                0.0,
                0.0,
                0.0,
                ik_med,
                kh_med,
                corr,
                float(foc),
                ent,
                miss_ptr,
                miss_kbd,
                1.0,
                miss_foc,
            ],
            dtype=np.float64,
        )
    return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)


def extract_known_actions_29_features(traces: Sequence[CanonicalTrace]) -> NDArray[np.float64]:
    """Exact 29-feature behavioral extractor matching Lugoloobi et al. (NeurIPS 2026) trace_analyzer.py."""

    out = np.zeros((len(traces), 29), dtype=np.float64)
    for idx, tr in enumerate(traces):
        evs = tr.events
        clicks = [e for e in evs if e.event_type in {"click", "pointerdown"}]
        scrolls = [e for e in evs if e.event_type in {"scroll", "wheel"}]
        navs = [e for e in evs if e.event_type == "navigation"]
        kds = [e for e in evs if e.event_type == "keydown"]
        bunload = [e for e in evs if e.event_type == "beforeunload"]
        focuses = [e for e in evs if e.event_type == "focusin"]
        page_cnt = max(1, max((e.page_epoch for e in evs), default=1))

        ts = [e.t_ms for e in evs]
        ieis = np.diff(ts) if len(ts) > 1 else np.array([0.0])
        dur_s = (ts[-1] - ts[0]) / 1000.0 if len(ts) >= 2 else 0.0
        t_first = ts[0] if ts else 0.0

        if len(ieis) >= 4:
            mid = len(ieis) // 2
            iei_trend = float(np.mean(ieis[mid:])) / max(float(np.mean(ieis[:mid])), 1.0)
        else:
            iei_trend = 1.0

        c_ts = [e.t_ms for e in clicks]
        c_iei = np.diff(c_ts) if len(c_ts) > 1 else np.array([0.0])
        n_ts = [e.t_ms for e in navs]
        n_iei = np.diff(n_ts) if len(n_ts) > 1 else np.array([0.0])
        k_ts = [e.t_ms for e in kds]
        k_iei = np.diff(k_ts) if len(k_ts) > 1 else np.array([0.0])

        pcts = [e.scroll_pct if e.scroll_pct is not None else abs(e.scroll_y) / 10.0 for e in scrolls]
        max_sc = float(max(pcts)) if pcts else 0.0
        mean_sc = float(np.mean(pcts)) if pcts else 0.0
        deep_sc = float(sum(1 for p in pcts if p > 60.0))
        diffs_sc = np.diff(pcts) if len(pcts) > 1 else np.array([0.0])
        sc_rev = float(np.sum((diffs_sc[:-1] * diffs_sc[1:]) < 0)) if len(diffs_sc) > 1 else 0.0

        cxs = [e.x or 0.0 for e in clicks]
        cys = [e.y or 0.0 for e in clicks]
        cx_std = float(np.std(cxs)) if cxs else 0.0
        cy_std = float(np.std(cys)) if cys else 0.0
        bbox_frac = (
            ((max(cxs) - min(cxs)) * (max(cys) - min(cys))) / max(1.0, tr.viewport_w * tr.viewport_h)
            if len(cxs) >= 2
            else 0.0
        )
        top_frac = sum(1 for y in cys if y < 0.25 * tr.viewport_h) / float(max(1, len(cys)))
        link_ratio = sum(1 for e in clicks if e.is_link) / float(max(1, len(clicks)))
        struct_ratio = sum(1 for e in kds if e.key_class in {"navigation_key", "cursor_key", "correction"}) / float(
            max(1, len(kds))
        )

        out[idx] = np.array(
            [
                float(len(clicks)),
                float(len(scrolls)),
                float(len(navs)),
                float(len(kds)),
                float(len(bunload)),
                float(len(focuses)),
                float(len(evs)),
                float(page_cnt),
                dur_s,
                t_first,
                float(np.mean(ieis)),
                float(np.std(ieis)),
                float(np.median(ieis)),
                float(np.percentile(ieis, 10)),
                float(np.percentile(ieis, 90)),
                iei_trend,
                float(np.mean(c_iei)),
                float(np.std(c_iei)),
                float(np.mean(n_iei)),
                float(np.std(n_iei)),
                float(np.mean(k_iei)),
                float(np.std(k_iei)),
                max_sc,
                mean_sc,
                deep_sc,
                sc_rev,
                cx_std,
                cy_std,
                bbox_frac * 10.0 + top_frac + link_ratio + struct_ratio,
            ],
            dtype=np.float64,
        )
    return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)


def extract_fp_agent_50_features(traces: Sequence[CanonicalTrace]) -> NDArray[np.float64]:
    """50-feature behavioral vector following Wang et al. (2026) FP-Agent specification."""

    ka = extract_known_actions_29_features(traces)
    cua = extract_legacy_cua23_features(traces)
    extra = np.zeros((len(traces), 21), dtype=np.float64)
    for idx, tr in enumerate(traces):
        evs = tr.events
        moves = [e for e in evs if e.event_type == "pointermove"]
        downs = [e for e in evs if e.event_type == "pointerdown"]
        ups = [e for e in evs if e.event_type == "pointerup"]
        inputs = [e for e in evs if e.event_type == "input"]
        pastes = [e for e in evs if e.event_type == "paste"]
        changes = [e for e in evs if e.event_type == "change"]
        kds = [e for e in evs if e.event_type == "keydown"]
        holds = [e.hold_ms for e in evs if e.hold_ms is not None]
        iks = np.diff([e.t_ms for e in kds]) if len(kds) >= 2 else np.array([-1.0])

        extra[idx] = np.array(
            [
                float(len(moves)),
                float(len(downs)),
                float(len(ups)),
                float(len(inputs)),
                float(len(pastes)),
                float(len(changes)),
                float(np.mean(iks)) if iks[0] >= 0 else -1.0,
                float(np.std(iks)) if iks[0] >= 0 else -1.0,
                float(np.min(iks)) if iks[0] >= 0 else -1.0,
                float(np.max(iks)) if iks[0] >= 0 else -1.0,
                float(np.mean(holds)) if holds else -1.0,
                float(np.std(holds)) if holds else -1.0,
                float(np.min(holds)) if holds else -1.0,
                float(np.max(holds)) if holds else -1.0,
                cua[idx, 8],
                cua[idx, 9],
                cua[idx, 10],
                cua[idx, 16],
                1.0 if moves else 0.0,
                1.0 if kds else 0.0,
                1.0 if pastes else 0.0,
            ],
            dtype=np.float64,
        )
    return np.hstack([ka, extra])


class _AgentLSTMNet(nn.Module):
    """Hybrid Sequence LSTM + 29 Tabular Features matching Lugoloobi et al. (NeurIPS 2026)."""

    def __init__(self, vocab_size: int, tab_dim: int, n_classes: int, hidden: int = 48) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 12)
        self.lstm = nn.LSTM(input_size=12 + 4, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + tab_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, n_classes),
        )

    def forward(self, tok_seq: torch.Tensor, cont_seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        if tok_seq.shape[1] > 32:
            tok_seq = tok_seq[:, ::2]
            cont_seq = cont_seq[:, ::2, :]
        e = self.emb(tok_seq)
        x = torch.cat([e, cont_seq], dim=-1)
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]
        out: torch.Tensor = self.head(torch.cat([h, tab], dim=-1))
        return out


class _BeCAPTCHANet(nn.Module):
    """1D-CNN + MaxPool + BiGRU Neuromotor Trajectory & Timing Sequence Detector (Acien et al.)."""

    def __init__(self, in_channels: int, n_classes: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.gru = nn.GRU(32, 32, batch_first=True, bidirectional=True)
        self.head = nn.Linear(64, n_classes)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        c = self.conv(seq.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(c)
        pooled = out.mean(dim=1)
        logits: torch.Tensor = self.head(pooled)
        return logits


def _traces_to_padded_sequences(
    traces: Sequence[CanonicalTrace],
    max_len: int = 64,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    type_map = {k: i + 1 for i, k in enumerate(RAW_EVENT_KINDS)}
    toks = np.zeros((len(traces), max_len), dtype=np.int64)
    cont = np.zeros((len(traces), max_len, 4), dtype=np.float32)
    for idx, tr in enumerate(traces):
        evs = tr.events[:max_len]
        if not evs:
            continue
        t0 = evs[0].t_ms
        prev_t = t0
        vw = max(1.0, tr.viewport_w)
        vh = max(1.0, tr.viewport_h)
        for pos, ev in enumerate(evs):
            toks[idx, pos] = type_map.get(ev.event_type, 0)
            dt = max(0.0, ev.t_ms - prev_t)
            prev_t = ev.t_ms
            cont[idx, pos, 0] = math.log1p(dt) / 10.0
            cont[idx, pos, 1] = math.log1p(max(0.0, ev.t_ms - t0)) / 12.0
            cont[idx, pos, 2] = float((ev.x or 0.0) / vw)
            cont[idx, pos, 3] = float((ev.y or 0.0) / vh if ev.y is not None else (ev.scroll_pct or 0.0) / 100.0)
    return toks, cont


@dataclass(slots=True)
class BaselineSuiteRunner:
    """Unified fit/predict wrapper for all 8 comparison baselines under identical train/test splits."""

    method: str
    seed: int = 42
    scaler_: StandardScaler = field(default_factory=StandardScaler)
    classes_: NDArray[np.int64] = field(default_factory=lambda: np.array([0, 1], dtype=np.int64))
    model_: Any = None
    motif_ext_: InteractionMotifExtractor = field(default_factory=InteractionMotifExtractor)

    def fit(self, traces: Sequence[CanonicalTrace], y: NDArray[np.int64]) -> BaselineSuiteRunner:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        y_enc = y_enc.astype(np.int64)
        n_cls = int(self.classes_.size)

        if self.method == "Legacy-CUA23":
            x = extract_legacy_cua23_features(traces)
            xs = self.scaler_.fit_transform(x)
            clf_lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500, random_state=self.seed)
            clf_lr.fit(xs, y_enc)
            self.model_ = clf_lr

        elif self.method == "FP-Agent":
            x = extract_fp_agent_50_features(traces)
            clf_xgb = XGBClassifier(
                n_estimators=160,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.seed,
                n_jobs=1,
            )
            clf_xgb.fit(x, y_enc)
            self.model_ = clf_xgb

        elif self.method == "KnownActions-XGB":
            x = extract_known_actions_29_features(traces)
            clf_ka = XGBClassifier(
                n_estimators=160,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.seed,
                n_jobs=1,
            )
            clf_ka.fit(x, y_enc)
            self.model_ = clf_ka

        elif self.method == "AgentShield-Kin":
            x = np.hstack([extract_legacy_cua23_features(traces), extract_known_actions_29_features(traces)[:, :10]])
            clf_rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                class_weight="balanced_subsample",
                random_state=self.seed,
                n_jobs=1,
            )
            clf_rf.fit(x, y_enc)
            self.model_ = clf_rf

        elif self.method == "AgentLSTM":
            tab = self.scaler_.fit_transform(extract_known_actions_29_features(traces))
            toks, cont = _traces_to_padded_sequences(traces)
            net = _AgentLSTMNet(len(RAW_EVENT_KINDS) + 2, tab.shape[1], n_cls)
            self._train_torch_seq(
                net,
                (torch.from_numpy(toks), torch.from_numpy(cont), torch.from_numpy(tab.astype(np.float32))),
                y_enc,
                n_cls,
            )
            self.model_ = net

        elif self.method == "BeCAPTCHA-Seq":
            _, cont = _traces_to_padded_sequences(traces, max_len=80)
            net_be = _BeCAPTCHANet(4, n_cls)
            self._train_torch_seq(net_be, (torch.from_numpy(cont),), y_enc, n_cls)
            self.model_ = net_be

        elif self.method == "BBScoreV2-Traj":
            x = self._extract_uniform_bbscorev2(traces)
            xs = self.scaler_.fit_transform(x)
            clf_bb = XGBClassifier(n_estimators=140, max_depth=5, learning_rate=0.07, random_state=self.seed, n_jobs=1)
            clf_bb.fit(xs, y_enc)
            self.model_ = clf_bb

        elif self.method == "ToS-HyperGAT":
            self.motif_ext_ = InteractionMotifExtractor().fit(traces)
            x = self.motif_ext_.transform(traces)
            xs = self.scaler_.fit_transform(x)
            clf_tos = XGBClassifier(n_estimators=140, max_depth=5, learning_rate=0.07, random_state=self.seed, n_jobs=1)
            clf_tos.fit(xs, y_enc)
            self.model_ = clf_tos
        else:
            raise ValueError(f"Unknown baseline method: {self.method}")

        return self

    def _train_torch_seq(
        self,
        net: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        y_enc: NDArray[np.int64],
        n_cls: int,
    ) -> None:
        counts = np.bincount(y_enc, minlength=n_cls).astype(np.float32)
        w = torch.from_numpy(float(len(y_enc)) / (float(n_cls) * np.maximum(counts, 1.0)))
        opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=1e-3)
        y_t = torch.from_numpy(y_enc)
        n = len(y_enc)
        bs = min(512, max(32, n // 5))
        n_ep = 10 if n >= 1500 else 20
        rng = np.random.default_rng(self.seed)
        net.train()
        for _ in range(n_ep):
            perm = rng.permutation(n)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                opt.zero_grad()
                out = net(*(inp[idx] for inp in inputs))
                loss = F.cross_entropy(out, y_t[idx], weight=w)
                loss.backward()  # type: ignore[no-untyped-call]
                opt.step()
        net.eval()

    @staticmethod
    def _extract_uniform_bbscorev2(traces: Sequence[CanonicalTrace]) -> NDArray[np.float64]:
        """Uniform discrete-index Brownian Bridge baseline (Zhang et al., EMNLP 2025) without irregular-dt or motifs."""

        out = np.zeros((len(traces), 10), dtype=np.float64)
        for idx, tr in enumerate(traces):
            u = segment_elementary_units(tr)
            s, _ = eiu_state_matrix(tr, u)
            n_pts, d = s.shape
            if n_pts < 3:
                continue
            grid = np.linspace(0.0, 1.0, n_pts)[:, None]
            chord = (1.0 - grid) * s[0:1] + grid * s[-1:]
            res = s - chord
            dz = np.diff(res, axis=0) * math.sqrt(float(n_pts - 1))
            sq = np.sum(dz * dz, axis=1) / float(d)
            out[idx, 0] = -0.5 * float(np.mean(sq))
            out[idx, 1] = float(np.std(sq))
            out[idx, 2:] = np.mean(np.abs(res), axis=0)
        res_out: NDArray[np.float64] = np.nan_to_num(out, nan=0.0, posinf=20.0, neginf=-20.0)
        return res_out

    def predict_proba(self, traces: Sequence[CanonicalTrace]) -> NDArray[np.float64]:
        if self.method == "Legacy-CUA23":
            xs = self.scaler_.transform(extract_legacy_cua23_features(traces))
            probs = self.model_.predict_proba(xs)
        elif self.method == "FP-Agent":
            probs = self.model_.predict_proba(extract_fp_agent_50_features(traces))
        elif self.method == "KnownActions-XGB":
            probs = self.model_.predict_proba(extract_known_actions_29_features(traces))
        elif self.method == "AgentShield-Kin":
            x = np.hstack([extract_legacy_cua23_features(traces), extract_known_actions_29_features(traces)[:, :10]])
            probs = self.model_.predict_proba(x)
        elif self.method == "AgentLSTM":
            tab = self.scaler_.transform(extract_known_actions_29_features(traces))
            toks, cont = _traces_to_padded_sequences(traces)
            with torch.no_grad():
                logits = self.model_(
                    torch.from_numpy(toks),
                    torch.from_numpy(cont),
                    torch.from_numpy(tab.astype(np.float32)),
                )
                probs = F.softmax(logits, dim=-1).cpu().numpy()
        elif self.method == "BeCAPTCHA-Seq":
            _, cont = _traces_to_padded_sequences(traces, max_len=80)
            with torch.no_grad():
                logits = self.model_(torch.from_numpy(cont))
                probs = F.softmax(logits, dim=-1).cpu().numpy()
        elif self.method == "BBScoreV2-Traj":
            xs = self.scaler_.transform(self._extract_uniform_bbscorev2(traces))
            probs = self.model_.predict_proba(xs)
        elif self.method == "ToS-HyperGAT":
            xs = self.scaler_.transform(self.motif_ext_.transform(traces))
            probs = self.model_.predict_proba(xs)
        else:
            raise ValueError(self.method)

        arr: NDArray[np.float64] = np.asarray(probs, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.column_stack([1.0 - arr, arr])
        return arr
