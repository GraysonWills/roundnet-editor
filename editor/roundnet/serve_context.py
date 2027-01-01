"""Complementary sound and motion model trained for partial court visibility."""

from __future__ import annotations

import json

import numpy as np
import torch
from torch import nn

from . import serve_detector as net, serve_evidence as ev, serve_phases as phase


def visibility(pose):
    """Estimate obstruction by a nearby body. Coordinate space is always 576 by 320.

    A tall athlete with visible legs should have little effect. Partially
    visible people at the edge of the frame can still obscure a player, but
    a body over the central court carries greater risk.
    """
    if (
        pose.ndim != 3
        or pose.shape[1:] != (16, 57)
        or not len(pose)
        or not np.isfinite(pose).all()
    ):
        raise ValueError("Expected the cached body boxes and joint confidences")
    lft, top, right, bottom, conf = pose[:, :, :5].astype("f4").transpose(2, 0, 1)
    ankle = pose[:, :, -4::3].max(2).astype("f4")
    knee = pose[:, :, -10:-4:3].max(2).astype("f4")
    width = right - lft
    height = bottom - top
    cutoff = np.clip((bottom - 304) / 14, 0, 1) * np.clip(conf / 0.48, 0, 1)
    hidden = (
        0.12
        + 0.52 * np.clip(1 - ankle / 0.70, 0, 1)
        + 0.36 * np.clip(1 - knee / 0.60, 0, 1)
    )
    core = np.clip((np.minimum(right, 382) - np.maximum(lft, 194)) / 188, 0, 1)
    large = np.clip((width - 87) / 99, 0, 1) * np.clip((height - 86) / 85, 0, 1)
    partial = np.clip((width - 145) / 58, 0, 1) * np.clip((height - 62) / 60, 0, 1)
    foreground = cutoff * hidden * np.maximum(large, partial)
    density = (foreground * (0.15 + 0.85 * core)).max(1)
    rolling = np.lib.stride_tricks.sliding_window_view(
        np.pad(density, 4, mode="edge"), 9
    )
    return np.median(rolling, 1), foreground


def load(path, row):
    with np.load(path, allow_pickle=False) as f:
        m = json.loads(str(f["metadata"]))
        if (
            m["source_sha256"],
            m["source_id"],
            m["version"],
            m["fps"],
            m.get("scale"),
        ) != (row["source_sha256"], row["source_id"], ev.FORMAT, ev.HZ, 2) or m[
            "audio_samples"
        ] <= 0:
            raise ValueError("Expected matching detailed court evidence and sound")
        pose = f["pose"]
        blocked, foreground = visibility(pose)
        # Exclude unusually wide and clipped foreground bystanders from
        # this additional head only. The other models see the unfiltered scene.
        pose[foreground > 0.40] = 0
        data = dict(
            sound=ev.sound_features(f["audio"]),
            motion=ev.motion_features(f["motion"]),
            pose=ev.player_features(pose),
            blocked=blocked[:, None],
        )
    edges = np.minimum(m["duration"], np.arange(m["frames"] + 1) / ev.HZ)
    if (
        any(len(v) != m["frames"] or not np.isfinite(v).all() for v in data.values())
        or not np.all(np.diff(edges) > 0)
        or edges[-1] != m["duration"]
    ):
        raise ValueError("Inconsistent context clock")
    return data, edges


def features(data):
    return np.column_stack(
        [data[k] for k in ("sound", "motion", "pose", "blocked")]
    ).astype("f4")


class Context(nn.Module):
    """Encode the two senses separately before allowing them to interact."""

    def __init__(self, dims):
        super().__init__()
        self.sizes = [dims[k] for k in ("sound", "motion", "pose", "blocked")]
        self.person = nn.Sequential(
            nn.Linear(net.PLAYER_WIDTH, 48), nn.SiLU(), nn.Linear(48, 33)
        )
        self.input = nn.ModuleList()
        for dim in (
            dims["sound"],
            dims["motion"],
            dims["pose"] - ev.PEOPLE * net.PLAYER_WIDTH + 64,
        ):
            self.input.append(
                nn.Sequential(
                    nn.Dropout(0.13), nn.Linear(dim, 48), nn.LayerNorm(48), nn.SiLU()
                )
            )
        self.audio = nn.Sequential(net.Residual(48, 1), net.Residual(48, 2))
        self.visual = nn.Sequential(
            nn.Linear(96, 64), net.Residual(64, 1), net.Residual(64, 2)
        )
        self.mix = nn.Linear(48 + 64 + 1, 80)
        self.context = nn.Sequential(
            *(net.Residual(80, d) for d in (1, 2, 4, 8, 16, 32))
        )
        self.head = nn.Sequential(nn.LayerNorm(80), nn.Linear(80, len(phase.OUTPUTS)))

    @staticmethod
    def mask(x, probability):
        # Temporarily obscure approximately 0.6 to 6 seconds of one modality.
        b, n = x.shape[:2]
        u = torch.rand((b, 1, 3), device=x.device)
        tick = torch.arange(n, device=x.device)[None, :]
        start = u[:, :, 0] * n
        hidden = (tick >= start) & (tick < start + 6 + 54 * u[:, :, 1])
        return (hidden & (u[:, :, 2] < probability))[:, :, None]

    def forward(self, x):
        sound, motion, pose, blocked = x.split(self.sizes, dim=-1)
        players = ev.PEOPLE * net.PLAYER_WIDTH
        crowd, body = pose.split([pose.shape[-1] - players, players], dim=-1)
        body = body.reshape(*x.shape[:2], ev.PEOPLE, net.PLAYER_WIDTH)
        h = self.person(body)
        valid = body[:, :, :, :1] > 0
        # A learned attention weight makes a short wrist motion from one
        # athlete visible even if four other bodies are relatively stationary.
        logit = h[:, :, :, -1:].float().masked_fill(~valid, -1000)
        weights = torch.softmax(logit, dim=2).to(h.dtype)
        people = h[:, :, :, :-1] * valid
        structure = torch.cat(
            [crowd, people.amax(2), (weights * people).sum(2)], dim=-1
        )
        a, m, p = (
            layer(z)
            for layer, z in zip(self.input, (sound, motion, structure), strict=True)
        )
        if self.training:
            # Select whole blocks for one stream only. Intermittent dropouts
            # are also simulated, with at least one modality left present.
            r = torch.rand((len(x), 1, 1), device=x.device)
            mute = (r < 0.07) | (self.mask(a, 0.62) & (r < 0.90))
            obscure = ((r > 0.90) | self.mask(m, 0.86)) & ~mute
            a = a * (~mute)
            m = m * (~obscure)
            p = p * (~obscure)
            blocked = torch.maximum(blocked, obscure.to(blocked.dtype))
        vision = self.visual(torch.cat([m, p], dim=-1))
        mix = self.mix(torch.cat([self.audio(a), vision, blocked], dim=-1))
        return self.head(self.context(mix))
