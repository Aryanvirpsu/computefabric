"""A real pretrained transformer on real-model tasks, using only what is already on this machine.

Model: wav2vec 2.0 base, fine-tuned for English speech recognition (12 layers, width 768).
Audio: sentences spoken by the Windows speech synthesiser, so transcripts are known exactly.
"""
from __future__ import annotations

import inspect
import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.harness import ROOT

CKPT = Path.home() / ".cache/torch/hub/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960.pth"
WAVS = ROOT / "tmp" / "speech"
LABELS = "-___|ETAONIHSRDLUMWCFGYPBVK'XJQZ"  # "-" is the CTC blank, "_" unused control tokens, "|" a word break
LAYERS, WIDTH, HEADS = 12, 768, 12


def sentences(n: int) -> list[str]:
    """First sentences of standard-library docstrings, letters only."""
    import argparse, asyncio, collections, csv, email, functools, http.client, inspect as i, itertools, json as j, logging  # noqa: E401
    import os, pathlib, random, shutil, socket, statistics, string, subprocess as sp, tarfile, textwrap, threading, zipfile  # noqa: E401
    mods = [argparse, asyncio, collections, csv, email, functools, http.client, i, itertools, j, logging, os, pathlib, random, shutil,
            socket, statistics, string, sp, tarfile, textwrap, threading, zipfile]
    out = []
    for m in mods:
        for name in sorted(dir(m)):
            doc = inspect.getdoc(getattr(m, name)) or ""
            s = " ".join(doc.split("\n\n")[0].split())
            if re.fullmatch(r"[A-Z][a-z' ]+\.", s) and 6 <= len(s.split()) <= 20 and s not in out:
                out.append(s)
    return out[:n]


def make_audio(n: int = 160) -> list[tuple[Path, str]]:
    WAVS.mkdir(parents=True, exist_ok=True)
    index = WAVS / "index.json"
    if not index.exists():
        texts = sentences(n)
        (WAVS / "texts.txt").write_text("\n".join(texts), encoding="utf-8")
        script = f"""Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
$v = $s.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo.Name }}
$i = 0
Get-Content '{WAVS / "texts.txt"}' | ForEach-Object {{
  $s.SelectVoice(@($v)[$i % @($v).Count]); $s.SetOutputToWaveFile(('{WAVS}\\{{0:d4}}.wav' -f $i), $f); $s.Speak($_); $i++ }}
$s.Dispose()"""
        r = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True)
        if r.returncode or r.stderr:
            raise RuntimeError(f"speech synthesis failed: {r.stderr[:500]}")
        index.write_text(json.dumps(texts))
    return [(WAVS / f"{i:04d}.wav", t) for i, t in enumerate(json.loads(index.read_text()))]


def load_audio(seconds: float = 6.0) -> tuple[torch.Tensor, list[str]]:
    """Clips padded or cut to one length, so batching does not change results."""
    clips, texts = [], []
    for path, text in make_audio():
        with wave.open(str(path)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if len(x) > seconds * 16000:
            continue
        clips.append(np.pad(x, (0, int(seconds * 16000) - len(x))))
        texts.append(re.sub(r"[^A-Z' ]", "", text.upper()))
    return torch.tensor(np.stack(clips)), texts


class Wav2Vec2:
    """Inference in plain PyTorch, split so any layer can be entered from stored activations."""

    def __init__(self, device: str):
        if not CKPT.exists():
            raise SystemExit(f"SKIPPED: no wav2vec 2.0 checkpoint at {CKPT}")
        self.p = {k: v.to(device) for k, v in torch.load(CKPT, weights_only=True, map_location="cpu").items()}
        g, v = (next(t for k, t in self.p.items() if "pos_conv" in k and k.endswith(e)) for e in ("weight_g", "weight_v"))
        self.pos = v * (g / v.norm(dim=(0, 1), keepdim=True))

    def linear(self, name: str, x):
        return F.linear(x, self.p[name + ".weight"], self.p[name + ".bias"])

    def norm(self, name: str, x):
        return F.layer_norm(x, (WIDTH,), self.p[name + ".weight"], self.p[name + ".bias"])

    def embed(self, audio):
        p, x = self.p, audio[:, None]
        for i, (k, s) in enumerate([(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]):
            c = f"feature_extractor.conv_layers.{i}"
            x = F.conv1d(x, p[c + ".conv.weight"], p.get(c + ".conv.bias"), stride=s)
            if i == 0:
                x = F.group_norm(x, x.shape[1], p[c + ".layer_norm.weight"], p[c + ".layer_norm.bias"])
            x = F.gelu(x)
        x = x.transpose(1, 2)
        x = F.layer_norm(x, (512,), p["encoder.feature_projection.layer_norm.weight"], p["encoder.feature_projection.layer_norm.bias"])
        x = self.linear("encoder.feature_projection.projection", x)
        b = next(t for k, t in p.items() if "pos_conv" in k and k.endswith("bias"))
        y = F.conv1d(x.transpose(1, 2), self.pos, b, padding=64, groups=16)[..., :-1]
        return self.norm("encoder.transformer.layer_norm", x + F.gelu(y).transpose(1, 2))

    def attend(self, i: int, x, q, k, v):
        n = f"encoder.transformer.layers.{i}"
        split = lambda t: t.view(*t.shape[:2], HEADS, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(split(q), split(k), split(v)).transpose(1, 2).reshape(x.shape)
        return self.norm(n + ".layer_norm", x + self.linear(n + ".attention.out_proj", a))

    def qkv(self, i: int, x):
        return [self.linear(f"encoder.transformer.layers.{i}.attention.{c}_proj", x) for c in "qkv"]

    def feed_forward(self, i: int, x, hidden=None):
        n = f"encoder.transformer.layers.{i}"
        h = self.linear(n + ".feed_forward.intermediate_dense", x) if hidden is None else hidden
        return self.norm(n + ".final_layer_norm", x + self.linear(n + ".feed_forward.output_dense", F.gelu(h)))

    def layer(self, i: int, x):
        return self.feed_forward(i, self.attend(i, x, *self.qkv(i, x)))

    def layers(self, x, start: int = 0, stop: int = LAYERS):
        for i in range(start, stop):
            x = self.layer(i, x)
        return x

    def head(self, x):
        return self.linear("aux", x)

    @staticmethod
    def decode(logits) -> list[str]:
        out = []
        for ids in logits.argmax(-1).cpu():
            ids = torch.unique_consecutive(ids)
            out.append("".join(LABELS[i] for i in ids.tolist() if i > 3).replace("|", " ").strip())
        return out


def word_error_rate(hyp: list[str], ref: list[str]) -> float:
    errs = words = 0
    for h, r in zip(hyp, ref, strict=True):
        h, r = h.split(), r.split()
        d = list(range(len(h) + 1))
        for i, w in enumerate(r, 1):
            prev, d[0] = d[0], i
            for j, z in enumerate(h, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (w != z))
        errs, words = errs + d[-1], words + len(r)
    return errs / words


if __name__ == "__main__":
    audio, texts = load_audio()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Wav2Vec2(dev)
    with torch.no_grad():
        hyp = [h for b in audio.split(16) for h in m.decode(m.head(m.layers(m.embed(b.to(dev)))))]
    print(audio.shape, "WER", word_error_rate(hyp, texts))
    for h, t in list(zip(hyp, texts, strict=True))[:4]:
        print(" ref:", t, "\n hyp:", h)
