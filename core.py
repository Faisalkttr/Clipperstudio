"""Clipper Studio engine: probing, download, transcription, clip scoring,
captions (ASS) and FFmpeg rendering. Everything runs locally and is free."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import numpy as np

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

ASPECTS = {
    "9:16 (TikTok / Reels / Shorts)": (1080, 1920),
    "4:5 (Instagram feed)": (1080, 1350),
    "1:1 (Square)": (1080, 1080),
    "16:9 (Landscape)": (1920, 1080),
}
REFRAMES = {
    "Smart follow (keeps people in frame)": "follow",
    "Split-screen (2 people, top and bottom)": "split",
    "Center crop (fill screen)": "crop",
    "Blurred background (fit whole video)": "blur",
    "Keep original framing": "original",
}
FALLBACKS = {
    "Blurred background (whole picture)": "blur",
    "Split-screen (stack two people)": "split",
}
QUALITY = {"Fast": ("ultrafast", 24), "Balanced": ("veryfast", 21), "High": ("medium", 18)}

# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_ts(text: str) -> float:
    """'83', '1:23', '1:02:03' or '1:23.5' -> seconds."""
    parts = [p for p in str(text).strip().split(":") if p != ""]
    if not parts:
        raise ValueError("empty time")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


def slug(text: str, maxlen: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return (s[:maxlen] or "clip").strip("_")


def unique_path(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    # Uploaded names must never escape the destination folder.
    safe = Path(name).name or "upload"
    p = folder / safe
    i = 1
    while p.exists():
        p = folder / f"{Path(safe).stem}_{i}{Path(safe).suffix}"
        i += 1
    return p


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def ffmpeg_has_ass() -> bool:
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        return bool(re.search(r"\bass\b", out))
    except Exception:
        return False


def probe(path: str | Path) -> dict:
    cmd = [FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    data = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    vid = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    w, h = (int(vid["width"]), int(vid["height"])) if vid else (0, 0)
    if vid:
        rot = 0
        for sd in vid.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
        rot = rot or int((vid.get("tags") or {}).get("rotate", 0) or 0)
        if abs(rot) % 180 == 90:
            w, h = h, w
    return {
        "duration": float(data["format"].get("duration", 0) or 0),
        "width": w,
        "height": h,
        "has_video": vid is not None,
        "has_audio": has_audio,
        "size_mb": float(data["format"].get("size", 0) or 0) / 1e6,
    }


# --------------------------------------------------------------------------- #
# download (yt-dlp)
# --------------------------------------------------------------------------- #

def download_video(url: str, out_dir: Path, progress: Optional[Callable[[float], None]] = None,
                   cookies_browser: Optional[str] = None, cookies_file: Optional[str] = None) -> Path:
    """cookies_browser: 'chrome', 'firefox', 'edge', ... (reads your logged-in session).
    cookies_file: path to an exported Netscape cookies.txt. Either one fixes YouTube's 'confirm you're not a bot'."""
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)

    def hook(d):
        if progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(min(1.0, d.get("downloaded_bytes", 0) / total))

    opts = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b/best",
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / "%(title).80s [%(id)s].%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "restrictfilenames": False,
        "windowsfilenames": True,
    }
    if cookies_file:
        opts["cookiefile"] = str(cookies_file)
    elif cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        dl = (info.get("requested_downloads") or [{}])[0].get("filepath")
        path = Path(dl) if dl else Path(ydl.prepare_filename(info))
    if not path.exists():
        cands = sorted(out_dir.glob(f"*{info.get('id', '')}*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            raise FileNotFoundError("Download finished but the file was not found.")
        path = cands[0]
    return path


# --------------------------------------------------------------------------- #
# transcription (faster-whisper) + subtitle import
# --------------------------------------------------------------------------- #

_WHISPER_MODELS: dict = {}


def _whisper_model(model_size: str, device: str):
    """Cache loaded Whisper models so repeat transcriptions skip the reload."""
    key = (model_size, device)
    if key not in _WHISPER_MODELS:
        from faster_whisper import WhisperModel

        compute = "float16" if device == "cuda" else "int8"
        _WHISPER_MODELS[key] = WhisperModel(model_size, device=device, compute_type=compute)
    return _WHISPER_MODELS[key]


def transcribe(path: str | Path, model_size: str = "base", language: Optional[str] = None,
               device: str = "cpu", progress: Optional[Callable[[float], None]] = None) -> dict:
    model = _whisper_model(model_size, device)
    seg_iter, info = model.transcribe(
        str(path), language=(language or None), word_timestamps=True,
        vad_filter=True, beam_size=1,
    )
    total = max(float(info.duration), 1e-6)
    segments = []
    for s in seg_iter:
        words = [{"start": float(w.start), "end": float(w.end), "word": w.word.strip()}
                 for w in (s.words or []) if w.word.strip()]
        segments.append({"start": float(s.start), "end": float(s.end), "text": s.text.strip(), "words": words})
        if progress:
            progress(min(1.0, s.end / total))
    return {"language": info.language, "duration": float(info.duration), "segments": ensure_words(segments)}


def ensure_words(segments: list[dict]) -> list[dict]:
    """Make sure every segment has per-word timings (spread evenly if missing)."""
    for s in segments:
        if s.get("words"):
            continue
        toks = s["text"].split()
        if not toks:
            s["words"] = []
            continue
        weights = [max(1, len(t)) for t in toks]
        total = sum(weights)
        t0, span, acc, words = s["start"], max(0.01, s["end"] - s["start"]), 0, []
        for tok, wgt in zip(toks, weights):
            a = t0 + span * acc / total
            acc += wgt
            b = t0 + span * acc / total
            words.append({"start": a, "end": b, "word": tok})
        s["words"] = words
    return segments


_SRT_TIME = r"(\d+):(\d+):(\d+)[,.](\d+)"


def parse_srt(text: str) -> list[dict]:
    segs = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        lines = [l for l in block.split("\n") if l.strip()]
        for k, line in enumerate(lines):
            m = re.match(_SRT_TIME + r"\s*-->\s*" + _SRT_TIME, line.strip())
            if m:
                g = [int(x) for x in m.groups()]
                a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 10 ** len(m.group(4))
                b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 10 ** len(m.group(8))
                body = re.sub(r"<[^>]+>", "", " ".join(lines[k + 1:])).strip()
                if body:
                    segs.append({"start": a, "end": b, "text": body, "words": []})
                break
    return ensure_words(segs)


def words_in_range(segments: list[dict], start: float, end: float) -> list[dict]:
    out = []
    for s in segments:
        if s["end"] < start - 0.5 or s["start"] > end + 0.5:
            continue
        for w in s.get("words", []):
            if w["start"] >= start - 0.05 and w["end"] <= end + 0.05:
                out.append(w)
    return out


# --------------------------------------------------------------------------- #
# audio energy + clip scoring
# --------------------------------------------------------------------------- #

def audio_energy(path: str | Path, hop: float = 0.5, sr: int = 4000) -> np.ndarray:
    """RMS loudness per `hop` seconds (cheap proxy for vocal energy / laughter / emphasis)."""
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    a = np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    n = int(sr * hop)
    m = a.size // n if n else 0
    if m == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt((a[: m * n].reshape(m, n) ** 2).mean(axis=1))


HOOK_PHRASES = [
    "secret", "never", "always", "mistake", "truth", "nobody", "no one", "everyone", "biggest", "worst",
    "best", "insane", "crazy", "wow", "actually", "here's", "here is", "the thing is", "what if", "imagine",
    "you need", "stop", "don't", "why", "how to", "million", "billion", "free", "money", "hack", "lesson",
    "story", "happened", "shocking", "wrong", "listen", "believe", "tip", "rule", "changed my", "didn't know",
    "most people", "the reason", "number one", "first", "only", "unbelievable", "problem", "fail", "win",
]
HOOK_RE = re.compile(r"\b(" + "|".join(re.escape(p) for p in HOOK_PHRASES) + r")\b")
STOP = set("""a about above after again all also am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its just like me more most my no nor not now of off on once only or other our out over
own same she should so some such than that the their them then there these they this those through to too under until
up very was we were what when where which while who whom why will with would you your yours yeah okay really gonna got
get going know think right one thing things""".split())


def _opens_strong(text: str) -> bool:
    head = " ".join(text.split()[:14])
    return bool(HOOK_RE.search(head.lower())) or "?" in head or bool(re.search(r"\d", head))


def keywords(text: str, k: int = 5) -> list[str]:
    toks = [t for t in re.findall(r"[A-Za-z']+", text.lower()) if len(t) > 3 and t not in STOP]
    return [w for w, _ in Counter(toks).most_common(k)]


def make_hashtags(text: str, k: int = 5) -> list[str]:
    tags = ["#" + w.replace("'", "") for w in keywords(text, k)]
    return tags + ["#shorts", "#fyp"]


def make_title(texts: list[str], maxlen: int = 70) -> str:
    def val(it):
        i, t = it
        return len(HOOK_RE.findall(t.lower())) * 2 + t.count("?") + t.count("!") + (1 if re.search(r"\d", t) else 0) - i * 0.01
    best = max(enumerate(texts), key=val)[1].strip() if texts else "Clip"
    best = re.sub(r"\s+", " ", best).rstrip(" .,;:")
    if len(best) > maxlen:
        best = best[:maxlen].rsplit(" ", 1)[0]
    return best[:1].upper() + best[1:]


def _nms(cands: list[dict], top_n: int, max_overlap: float = 0.2) -> list[dict]:
    chosen: list[dict] = []
    for c in sorted(cands, key=lambda x: x["score"], reverse=True):
        ok = True
        for o in chosen:
            inter = max(0.0, min(c["end"], o["end"]) - max(c["start"], o["start"]))
            if inter / max(1e-6, min(c["end"] - c["start"], o["end"] - o["start"])) > max_overlap:
                ok = False
                break
        if ok:
            chosen.append(c)
        if len(chosen) >= top_n:
            break
    return chosen


def _wmean(e: np.ndarray, hop: float, a: float, b: float) -> tuple[float, float]:
    seg = e[int(a / hop): int(b / hop) + 1]
    if seg.size == 0:
        return 0.0, 0.0
    return float(seg.mean()), float(seg.std())


def _new_clip(start, end, score, texts, reasons, full_text) -> dict:
    return {
        "id": uuid.uuid4().hex[:8], "start": round(float(start), 2), "end": round(float(end), 2),
        "score": round(float(score), 1), "title": make_title(texts) if texts else "Clip",
        "hashtags": make_hashtags(full_text) if full_text else ["#shorts", "#fyp"],
        "reasons": reasons, "text": full_text, "sel": False,
    }


def find_clips(segments: list[dict], duration: float, energy: Optional[np.ndarray] = None, hop: float = 0.5,
               min_len: float = 20.0, max_len: float = 60.0, top_n: int = 10) -> list[dict]:
    """Rank candidate clips. Score (0-100) blends: opening hook, hook-word density, emotional punctuation,
    vocal energy and dynamics, speaking pace, length fit and clean sentence boundaries."""
    has_energy = energy is not None and len(energy) > 4
    if not segments:
        return _energy_only(energy, hop, duration, min_len, max_len, top_n) if has_energy else []

    ref = float(np.percentile(energy, 90)) if has_energy else 0.0
    target = (min_len + max_len) / 2
    feats = []
    for s in segments:
        t = s["text"].strip()
        feats.append({
            "wc": max(1, len(t.split())), "hook": len(HOOK_RE.findall(t.lower())),
            "emo": t.count("?") + t.count("!"), "open": _opens_strong(t),
        })

    def score(i: int, j: int, d: float) -> tuple[float, list[str]]:
        part = feats[i: j + 1]
        words = sum(f["wc"] for f in part)
        hooks = sum(f["hook"] for f in part)
        emo = sum(f["emo"] for f in part)
        s_open = 25.0 if feats[i]["open"] else 0.0
        s_dens = 15.0 * min(1.0, hooks / words * 15)
        s_emo = 10.0 * min(1.0, emo / max(1.0, words / 40))
        if has_energy and ref > 0:
            mean, std = _wmean(energy, hop, segments[i]["start"], segments[j]["end"])
            s_en = 20.0 * min(1.0, mean / (ref * 1.1))
            s_dyn = 5.0 * min(1.0, (std / (mean + 1e-9)) / 0.8)
        else:
            s_en, s_dyn = 12.0, 3.0
        wps = words / max(d, 1e-6)
        s_rate = 10.0 * max(0.0, 1 - abs(wps - 2.8) / 2.2)
        s_len = 10.0 * max(0.0, 1 - abs(d - target) / max(1.0, max_len - min_len))
        first, last = segments[i]["text"].strip(), segments[j]["text"].strip()
        s_bound = (3.0 if last.endswith((".", "?", "!", '"')) else 0.0) + (2.0 if first[:1].isupper() else 0.0)
        total = s_open + s_dens + s_emo + s_en + s_dyn + s_rate + s_len + s_bound
        why = []
        if s_open:
            why.append("strong opening hook")
        if s_dens >= 6 or s_emo >= 5:
            why.append("punchy / emotional language")
        if s_en >= 14:
            why.append("high vocal energy")
        if s_rate >= 7:
            why.append("good speaking pace")
        if s_bound >= 5:
            why.append("clean start and end")
        return total, why

    cands = []
    for i in range(len(segments)):
        start, best = segments[i]["start"], None
        for j in range(i, len(segments)):
            d = segments[j]["end"] - start
            if d > max_len:
                break
            if d < min_len:
                continue
            sc, why = score(i, j, d)
            if best is None or sc > best[0]:
                best = (sc, j, why)
        if best:
            sc, j, why = best
            first_words, last_words = segments[i].get("words") or [], segments[j].get("words") or []
            a = (first_words[0]["start"] if first_words else segments[i]["start"]) - 0.1
            b = (last_words[-1]["end"] if last_words else segments[j]["end"]) + 0.25
            texts = [s["text"] for s in segments[i: j + 1]]
            cands.append({"score": sc, "start": max(0.0, a), "end": min(duration or b, b), "texts": texts, "why": why})

    out = _nms(cands, top_n)
    return [_new_clip(c["start"], c["end"], c["score"], c["texts"], c["why"], " ".join(c["texts"])) for c in out]


def _energy_only(energy, hop, duration, min_len, max_len, top_n) -> list[dict]:
    ref = float(np.percentile(energy, 90)) or 1.0
    length, step, cands, t = (min_len + max_len) / 2, 5.0, [], 0.0
    while t + length <= duration + 1e-6:
        mean, std = _wmean(energy, hop, t, t + length)
        sc = 100.0 * (0.8 * min(1.0, mean / (ref * 1.1)) + 0.2 * min(1.0, (std / (mean + 1e-9)) / 0.8))
        cands.append({"score": sc, "start": t, "end": t + length})
        t += step
    return [_new_clip(c["start"], c["end"], c["score"], [], ["high vocal energy (no transcript yet)"], "")
            for c in _nms(cands, top_n)]


# --------------------------------------------------------------------------- #
# optional local AI refinement (Ollama)
# --------------------------------------------------------------------------- #

OLLAMA_HOST = "http://localhost:11434"


def ollama_models(host: str = OLLAMA_HOST) -> list[str]:
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=1.5) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return []


def ollama_refine(clips: list[dict], model: str, host: str = OLLAMA_HOST,
                  progress: Optional[Callable[[float], None]] = None) -> list[dict]:
    """Ask a local LLM to rate each clip, write a punchy title and hashtags. Blends with the heuristic score."""
    for n, c in enumerate(clips):
        prompt = (
            "You are a short-form video editor. Rate this transcript excerpt as a standalone TikTok/Reel/Short: "
            "does it hook in the first 3 seconds, make sense alone, and pay off? Reply with JSON only: "
            '{"score": 1-10, "title": "punchy title under 60 chars", "hashtags": ["5 relevant hashtags"], '
            '"reason": "under 20 words"}.\n\nTranscript:\n' + c["text"][:3500]
        )
        body = json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json",
                           "options": {"temperature": 0.3}}).encode()
        try:
            req = urllib.request.Request(host + "/api/generate", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(json.load(r).get("response", "{}"))
            ai = float(data.get("score", 0))
            if 0 < ai <= 10:
                c["ai_score"] = ai
                c["score"] = round(0.5 * c["score"] + 0.5 * ai * 10, 1)
            if data.get("title"):
                c["title"] = str(data["title"])[:80]
            tags = [("#" + str(h).lstrip("#").replace(" ", "")) for h in data.get("hashtags", []) if str(h).strip()]
            if tags:
                c["hashtags"] = tags[:6]
            if data.get("reason"):
                c["reasons"] = list(c.get("reasons", [])) + ["AI: " + str(data["reason"])[:100]]
        except (urllib.error.URLError, ValueError, TimeoutError, KeyError, TypeError):
            pass
        if progress:
            progress((n + 1) / len(clips))
    return sorted(clips, key=lambda x: x["score"], reverse=True)


# --------------------------------------------------------------------------- #
# captions (ASS) + rendering
# --------------------------------------------------------------------------- #

def _ass_color(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"{b}{g}{r}".upper()  # ASS uses BGR


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def _chunk(words: list[dict], n: int) -> list[list[dict]]:
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= n or w["start"] - cur[-1]["end"] > 0.7 or cur[-1]["word"].endswith((".", "?", "!"))):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


DEFAULT_CAPTION = {
    "mode": "highlight",       # highlight | plain | none
    "font": "Arial", "size": None, "bold": True, "uppercase": True,
    "words_per_line": 3, "position": "lower",   # lower | middle | top
    "primary": "#FFFFFF", "highlight": "#FFE600", "outline": "#000000",
}


def build_ass(words: list[dict], clip_start: float, clip_end: float, W: int, H: int,
              cap: Optional[dict] = None, hook_title: str = "", hook_secs: float = 3.0) -> str:
    cap = {**DEFAULT_CAPTION, **(cap or {})}
    size = int(cap["size"] or W * 0.078)
    align, margin_v = {"lower": (2, int(H * 0.2)), "middle": (5, 0), "top": (8, int(H * 0.12))}[cap["position"]]
    side = int(W * 0.06)
    bold = -1 if cap["bold"] else 0
    style_fmt = ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
                 "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                 "Alignment, MarginL, MarginR, MarginV, Encoding")
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]", style_fmt,
        f"Style: Cap,{cap['font']},{size},&H00{_ass_color(cap['primary'])},&H00{_ass_color(cap['primary'])},"
        f"&H00{_ass_color(cap['outline'])},&H64000000,{bold},0,0,0,100,100,0,0,1,{max(3, size // 12)},2,"
        f"{align},{side},{side},{margin_v},1",
        f"Style: Hook,{cap['font']},{int(size * 0.82)},&H00FFFFFF,&H00FFFFFF,&H00{_ass_color(cap['outline'])},"
        f"&H96000000,-1,0,0,0,100,100,0,0,3,10,0,8,{side},{side},{int(H * 0.08)},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    dur = clip_end - clip_start
    if hook_title.strip():
        lines.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(min(hook_secs, dur))},Hook,,0,0,0,,{_esc(hook_title.strip())}")

    if cap["mode"] != "none":
        fix = (lambda s: s.upper()) if cap["uppercase"] else (lambda s: s)
        rel = [{"start": w["start"] - clip_start, "end": w["end"] - clip_start, "word": fix(_esc(w["word"]))}
               for w in words if w["word"].strip()]
        chunks = _chunk(rel, int(cap["words_per_line"]))
        hi, pr = _ass_color(cap["highlight"]), _ass_color(cap["primary"])
        for ci, ch in enumerate(chunks):
            nxt_start = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else dur
            if cap["mode"] == "plain":
                end = min(ch[-1]["end"] + 0.25, nxt_start) if ci + 1 < len(chunks) else min(ch[-1]["end"] + 0.25, dur)
                text = " ".join(w["word"] for w in ch)
                lines.append(f"Dialogue: 0,{_ass_time(ch[0]['start'])},{_ass_time(end)},Cap,,0,0,0,,{text}")
                continue
            for k, w in enumerate(ch):
                end = ch[k + 1]["start"] if k + 1 < len(ch) else min(w["end"] + 0.25, nxt_start)
                if end <= w["start"]:
                    end = w["start"] + 0.08
                text = " ".join(
                    (f"{{\\c&H{hi}&\\fscx112\\fscy112}}{x['word']}{{\\c&H{pr}&\\fscx100\\fscy100}}" if m == k else x["word"])
                    for m, x in enumerate(ch)
                )
                lines.append(f"Dialogue: 0,{_ass_time(w['start'])},{_ass_time(end)},Cap,,0,0,0,,{text}")
    return "\n".join(lines) + "\n"




# --------------------------------------------------------------------------- #
# face-aware framing (OpenCV, free, local)
# --------------------------------------------------------------------------- #

MODEL_DIR = Path(__file__).resolve().parent / "models"
YUNET_FILE = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URLS = [
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
# SHA-256 of face_detection_yunet_2023mar.onnx from opencv_zoo. A downloaded
# model is only written/loaded if it matches, so a compromised or truncated
# download never reaches OpenCV.
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
FACE_PAD = 0.8        # extra width kept around each face, in face-widths (shoulders)
CUT_JUMP = 0.20       # jump in subject position (fraction of frame width) treated as a camera cut
_DETECTOR = None


def have_opencv() -> bool:
    import importlib.util
    return importlib.util.find_spec("cv2") is not None


def get_detector():
    """YuNet (accurate, ships in models/) with a Haar-cascade fallback. Returns (kind, detector)."""
    global _DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("OpenCV is not installed. Run setup.bat again, or: pip install opencv-python-headless") from e
    def _yunet_verified() -> bool:
        return (YUNET_FILE.exists()
                and hashlib.sha256(YUNET_FILE.read_bytes()).hexdigest() == YUNET_SHA256)

    if not _yunet_verified():
        for url in YUNET_URLS:
            try:
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(url, timeout=30) as r:
                    data = r.read()
                if hashlib.sha256(data).hexdigest() == YUNET_SHA256:
                    YUNET_FILE.write_bytes(data)
                    break
            except Exception:
                pass
    if _yunet_verified() and hasattr(cv2, "FaceDetectorYN"):
        try:
            det = cv2.FaceDetectorYN.create(str(YUNET_FILE), "", (320, 320), 0.6, 0.3, 50)
            _DETECTOR = ("yunet", det)
            return _DETECTOR
        except Exception:
            try:  # non-ASCII Windows paths: load from bytes instead
                buf = np.frombuffer(YUNET_FILE.read_bytes(), np.uint8)
                det = cv2.FaceDetectorYN.create("onnx", buf, np.empty(0, np.uint8), (320, 320), 0.6, 0.3, 50)
                _DETECTOR = ("yunet", det)
                return _DETECTOR
            except Exception:
                pass
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    _DETECTOR = ("haar", cascade)
    return _DETECTOR


def detect_faces(detector, frame) -> list[tuple]:
    """-> [(x, y, w, h, score)] as fractions of the frame. Tiny background faces are ignored."""
    import cv2
    kind, det = detector
    h, w = frame.shape[:2]
    out = []
    if kind == "yunet":
        det.setInputSize((w, h))
        _, faces = det.detect(frame)
        if faces is not None:
            for f in faces:
                out.append((float(f[0]) / w, float(f[1]) / h, float(f[2]) / w, float(f[3]) / h, float(f[-1])))
    else:
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        for (x, y, fw, fh) in det.detectMultiScale(gray, 1.1, 5, minSize=(int(w * 0.04), int(w * 0.04))):
            out.append((x / w, y / h, fw / w, fh / h, 0.8))
    if out:
        biggest = max(o[2] for o in out)
        out = [o for o in out if o[2] >= 0.4 * biggest and o[2] >= 0.025]
    return out


def window_frac(sw: int, sh: int, tw: int, th: int) -> tuple[float, float]:
    """Size of the crop window (as fractions of source width/height) for a tw:th output."""
    ow, oh = min(sw, sh * tw / th), min(sh, sw * th / tw)
    return ow / sw, oh / sh


def sample_frames(src, start: float, end: float, src_w: int, src_h: int, fps: int = 4, width: int = 640):
    h = max(2, int(round(width * src_h / max(1, src_w))) // 2 * 2)
    cmd = [FFMPEG, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}", "-i", str(src),
           "-an", "-vf", f"fps={fps},scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, i = width * h * 3, 0
    try:
        while True:
            buf = proc.stdout.read(size)  # type: ignore[union-attr]
            if len(buf) < size:
                break
            yield i / fps, np.frombuffer(buf, np.uint8).reshape(h, width, 3)
            i += 1
    finally:
        proc.kill()
        proc.wait()


def _rdp(pts: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """Drop keyframes that lie within `tol` of the straight line between their neighbours."""
    if len(pts) < 3:
        return pts
    (t0, x0), (t1, x1) = pts[0], pts[-1]
    worst, wi = -1.0, 0
    for i in range(1, len(pts) - 1):
        t, x = pts[i]
        lin = x0 + (x1 - x0) * (t - t0) / max(1e-9, t1 - t0)
        if abs(x - lin) > worst:
            worst, wi = abs(x - lin), i
    if worst <= tol:
        return [pts[0], pts[-1]]
    return _rdp(pts[: wi + 1], tol)[:-1] + _rdp(pts[wi:], tol)


def _build_keys(T, C, ww: float, dur: float) -> list[tuple[float, float]]:
    """Per-sample subject centres -> a short list of smooth (time, centre) keyframes.
    Gaps are filled, outliers removed, genuine camera cuts stay instant, small drift is frozen."""
    C = np.asarray(C, dtype=float)
    ok = ~np.isnan(C)
    if not ok.any():
        return [(0.0, 0.5), (dur, 0.5)]
    idx = np.arange(len(C))
    C = np.interp(idx, idx[ok], C[ok])
    padded = np.pad(C, 2, mode="edge")
    med = np.array([np.median(padded[i: i + 5]) for i in range(len(C))])  # median keeps cut edges sharp
    cuts = [i for i in range(1, len(med)) if abs(med[i] - med[i - 1]) > CUT_JUMP]
    bounds = [0] + cuts + [len(med)]
    lo, hi = ww / 2, 1 - ww / 2
    keys: list[tuple[float, float]] = []
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    kernel /= kernel.sum()
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = med[a:b]
        if len(seg) >= 3:
            seg = np.convolve(np.pad(seg, 6, mode="edge"), kernel, mode="valid")[: len(seg)]
        if seg.max() - seg.min() < 0.04:
            seg = np.full_like(seg, np.median(seg))
        seg = np.clip(seg, lo, hi) if lo <= hi else np.full_like(seg, 0.5)
        pts = _rdp([(float(T[a + j]), float(seg[j])) for j in range(len(seg))], 0.006)
        if keys and abs(pts[0][1] - keys[-1][1]) > 0.01:  # hold, then jump quickly at the cut
            keys.append((max(keys[-1][0] + 0.001, pts[0][0] - 0.05), keys[-1][1]))
        keys.extend(pts)
    keys[0] = (0.0, keys[0][1])
    if keys[-1][0] < dur:
        keys.append((dur, keys[-1][1]))
    clean = [keys[0]]
    for t, x in keys[1:]:
        if t > clean[-1][0] + 1e-3:
            clean.append((t, x))
    return clean[:60]


def _split_tracks(samples, ww_s: float, T, dur: float):
    """Find two people (left / right) and build a path for each. None if there aren't two."""
    xs = np.array([f[0] + f[2] / 2 for _, faces in samples for f in faces])
    if len(xs) < 6:
        return None
    c1, c2 = float(xs.min()), float(xs.max())
    for _ in range(12):
        left, right = xs[np.abs(xs - c1) <= np.abs(xs - c2)], xs[np.abs(xs - c1) > np.abs(xs - c2)]
        if len(left) == 0 or len(right) == 0:
            return None
        c1, c2 = float(left.mean()), float(right.mean())
    if c2 - c1 < 0.22:
        return None
    A, B = [], []
    for _, faces in samples:
        la = [f for f in faces if abs(f[0] + f[2] / 2 - c1) <= abs(f[0] + f[2] / 2 - c2)]
        lb = [f for f in faces if abs(f[0] + f[2] / 2 - c1) > abs(f[0] + f[2] / 2 - c2)]
        A.append(max(la, key=lambda f: f[2]) if la else None)
        B.append(max(lb, key=lambda f: f[2]) if lb else None)
    n = len(samples)
    if sum(a is not None for a in A) < 0.25 * n or sum(b is not None for b in B) < 0.25 * n:
        return None
    ca = [a[0] + a[2] / 2 if a else np.nan for a in A]
    cb = [b[0] + b[2] / 2 if b else np.nan for b in B]
    return _build_keys(T, ca, ww_s, dur), _build_keys(T, cb, ww_s, dur)


def analyze_framing(src, start: float, end: float, src_size: tuple[int, int], aspect: str,
                    mode: str = "follow", fallback: str = "blur",
                    progress: Optional[Callable[[float], None]] = None, fps: int = 4) -> dict:
    """Look for people in the clip and decide how to frame it.
    mode: 'follow' (smart crop) or 'split'. fallback: what 'follow' does when people can't fit: 'blur' or 'split'.
    Returns a plan dict: mode in {'follow','split','blur'}, keyframes, a plain-English reason, sampled faces."""
    sw, sh = src_size
    tw, th = ASPECTS[aspect]
    dur = max(0.1, end - start)
    ww, _ = window_frac(sw, sh, tw, th)
    plan = {"mode": "blur", "keys": [], "keys_a": [], "keys_b": [], "reason": "", "ww": ww, "dur": dur, "samples": []}
    if ww >= 0.97 and mode == "follow":
        plan.update(mode="follow", keys=[(0.0, 0.5), (dur, 0.5)], reason="This video already fits the chosen format, so nothing is cropped.")
        return plan

    detector = get_detector()
    plan["detector"] = detector[0]
    nexp = max(1, int(dur * fps))
    samples = []
    for i, (t, frame) in enumerate(sample_frames(src, start, end, sw, sh, fps)):
        samples.append((t, detect_faces(detector, frame)))
        if progress:
            progress(min(1.0, (i + 1) / nexp))
    plan["samples"] = [(t, [f[:4] for f in faces]) for t, faces in samples]
    n = len(samples)
    nf = sum(1 for _, f in samples if f)
    if n == 0 or nf < max(3, 0.15 * n):
        plan["reason"] = (f"Found people in only {nf} of {n} checks, so this clip uses the blurred background "
                          "to avoid cutting anyone. Switch Framing to Center crop to override.")
        return plan

    T = np.array([t for t, _ in samples])
    centers = np.full(n, np.nan)
    fits = []
    for k, (_, faces) in enumerate(samples):
        if faces:
            l = min(f[0] - FACE_PAD * f[2] for f in faces)
            r = max(f[0] + f[2] + FACE_PAD * f[2] for f in faces)
            centers[k] = (l + r) / 2
            fits.append((r - l) <= ww)
    fit_rate = float(np.mean(fits)) if fits else 0.0

    tracks = None
    if mode == "split" or fallback == "split":
        ha = (th // 4) * 2
        ww_s, _ = window_frac(sw, sh, tw, ha)
        tracks = _split_tracks(samples, ww_s, T, dur)

    if mode == "split" and tracks:
        plan.update(mode="split", keys_a=tracks[0], keys_b=tracks[1],
                    reason="Two people found: left person on top, right person on the bottom.")
    elif fit_rate >= 0.8:
        note = " Only one group of people found, so no split was needed." if mode == "split" else ""
        plan.update(mode="follow", keys=_build_keys(T, centers, ww, dur),
                    reason="Everyone fits in the vertical frame; the crop follows them smoothly." + note)
    elif fallback == "split" and tracks:
        plan.update(mode="split", keys_a=tracks[0], keys_b=tracks[1],
                    reason="People are too far apart to fit in one vertical frame, so they are stacked top and bottom.")
    else:
        plan["reason"] = ("People are too far apart to fit in one vertical frame, so this clip uses the blurred "
                          "background so nobody is cut in half.")
    return plan


def static_plan(crop_x: float, src_size: tuple[int, int], aspect: str, dur: float = 1.0) -> dict:
    """A plan for the plain 'Center crop' mode, so the same preview works for it."""
    ww, _ = window_frac(src_size[0], src_size[1], *ASPECTS[aspect])
    cx = crop_x * (1 - ww) + ww / 2
    return {"mode": "follow", "keys": [(0.0, cx), (dur, cx)], "keys_a": [], "keys_b": [], "ww": ww,
            "dur": dur, "samples": [], "reason": ""}


def keys_at(keys, t: float) -> float:
    return float(np.interp(t, [k[0] for k in keys], [k[1] for k in keys]))


def keys_expr(keys, ww: float) -> str:
    """ffmpeg expression (in t) giving crop travel 0..1 for the keyframes."""
    def frac(cx):
        x0 = min(max(cx - ww / 2, 0.0), 1.0 - ww)
        return x0 / (1.0 - ww) if ww < 0.999 else 0.0
    pts = [(t, frac(cx)) for t, cx in keys]
    if len(pts) == 1:
        return f"{pts[0][1]:.4f}"
    expr = f"{pts[-1][1]:.4f}"
    for i in range(len(pts) - 2, -1, -1):
        (t0, x0), (t1, x1) = pts[i], pts[i + 1]
        seg = f"{x0:.4f}" if abs(x1 - x0) < 1e-5 else f"{x0:.4f}+({x1 - x0:.4f})*(t-{t0:.3f})/{max(t1 - t0, 1e-3):.3f}"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return expr


def preview_frame(src, start: float, t_rel: float, src_size: tuple[int, int], plan: dict, aspect: str) -> bytes:
    """PNG showing one frame with the part that will be kept highlighted (rest dimmed)."""
    import cv2
    sw, sh = src_size
    tw, th = ASPECTS[aspect]
    cmd = [FFMPEG, "-v", "error", "-ss", f"{start + t_rel:.3f}", "-i", str(src), "-frames:v", "1",
           "-vf", "scale=960:-2", "-f", "image2pipe", "-vcodec", "png", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Could not read a frame at that time.")
    h, w = img.shape[:2]
    out = img.copy()

    def window(cx, ww, wh, color, label):
        nonlocal out
        x0 = int(min(max(cx - ww / 2, 0), 1 - ww) * w)
        x1 = int(x0 + ww * w)
        y0 = int((1 - wh) / 2 * h)
        y1 = int(y0 + wh * h)
        return (x0, y0, x1, y1, color, label)

    boxes = []
    if plan["mode"] == "blur":
        cv2.putText(out, "Blurred background: whole picture is kept", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    elif plan["mode"] == "split":
        ha = (th // 4) * 2
        for keys, hh, color, label in ((plan["keys_a"], ha, (0, 165, 255), "TOP"), (plan["keys_b"], th - ha, (255, 200, 0), "BOTTOM")):
            ww, wh = window_frac(sw, sh, tw, hh)
            boxes.append(window(keys_at(keys, t_rel), ww, wh, color, label))
    else:
        ww, wh = window_frac(sw, sh, tw, th)
        boxes.append(window(keys_at(plan["keys"], t_rel), ww, wh, (0, 255, 255), "KEPT"))
    if boxes:
        dim = (img * 0.35).astype(np.uint8)
        mask = np.zeros((h, w), bool)
        for x0, y0, x1, y1, *_ in boxes:
            mask[y0:y1, x0:x1] = True
        out = np.where(mask[..., None], img, dim)
        for x0, y0, x1, y1, color, label in boxes:
            cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, 3)
            cv2.putText(out, label, (x0 + 8, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    samples = plan.get("samples") or []
    if samples:
        near = min(samples, key=lambda s: abs(s[0] - t_rel))
        for fx, fy, fw, fh in near[1]:
            cv2.rectangle(out, (int(fx * w), int(fy * h)), (int((fx + fw) * w), int((fy + fh) * h)), (0, 220, 0), 2)
    ok, png = cv2.imencode(".png", out)
    return png.tobytes()


# --------------------------------------------------------------------------- #
# music / audio mix
# --------------------------------------------------------------------------- #

def _audio_graph(music: dict, dur: float, has_audio: bool, normalize: bool, preview: bool) -> str:
    """Voice (input 0) + music (input 1). Music dips under speech (sidechain ducking), fades, limiter on top."""
    vol = max(0.0, min(2.0, float(music.get("volume", 0.25))))
    voice_vol = max(0.0, min(2.0, float(music.get("voice_volume", 1.0))))
    fade_in = float(music.get("fade_in", 1.0))
    fade_out = 0.0 if preview else float(music.get("fade_out", 1.5))
    offset = max(0.0, float(music.get("offset", 0.0)))
    mus = (f"[1:a]atrim=start={offset:.2f},asetpts=PTS-STARTPTS,aresample=44100,"
           f"aformat=channel_layouts=stereo,volume={vol:.3f}")
    if fade_in > 0:
        mus += f",afade=t=in:st=0:d={fade_in:.2f}"
    if fade_out > 0:
        mus += f",afade=t=out:st={max(0.0, dur - fade_out):.2f}:d={fade_out:.2f}"
    if not has_audio:
        return mus + ",alimiter=limit=0.95[a]"
    voice = f"[0:a]volume={voice_vol:.3f}" + (",loudnorm=I=-16:TP=-1.5:LRA=11" if normalize else "")
    voice += ",aresample=44100,aformat=channel_layouts=stereo"
    if music.get("duck", True):
        return (mus + "[mus];" + voice + ",asplit=2[v1][v2];"
                "[mus][v2]sidechaincompress=threshold=0.04:ratio=6:attack=20:release=600[duck];"
                "[v1][duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[a]")
    return (mus + "[mus];" + voice + "[voi];"
            "[voi][mus]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[a]")


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #

def _filter_graph(eff: str, W: int, H: int, crop_x: float, has_ass: bool,
                  plan: Optional[dict] = None, src_size: tuple[int, int] = (1920, 1080)) -> str:
    sw, sh = src_size
    if eff == "crop":
        g = (f"[0:v]crop=w='min(iw,ih*{W}/{H})':h='min(ih,iw*{H}/{W})':x='(iw-ow)*{crop_x:.3f}':y='(ih-oh)*0.5',"
             f"scale={W}:{H}:flags=lanczos,setsar=1")
    elif eff == "follow":
        e = keys_expr(plan["keys"], window_frac(sw, sh, W, H)[0])
        g = (f"[0:v]crop=w='min(iw,ih*{W}/{H})':h='min(ih,iw*{H}/{W})':x='(iw-ow)*({e})':y='(ih-oh)*0.5',"
             f"scale={W}:{H}:flags=lanczos,setsar=1")
    elif eff == "split":
        ha = (H // 4) * 2
        hb = H - ha

        def panel(src_label, out_label, h, keys):
            e = keys_expr(keys, window_frac(sw, sh, W, h)[0])
            return (f"[{src_label}]crop=w='min(iw,ih*{W}/{h})':h='min(ih,iw*{h}/{W})':x='(iw-ow)*({e})':"
                    f"y='(ih-oh)*0.5',scale={W}:{h}:flags=lanczos,setsar=1[{out_label}]")
        g = ("[0:v]split=2[sa][sb];" + panel("sa", "ta", ha, plan["keys_a"]) + ";" + panel("sb", "tb", hb, plan["keys_b"])
             + f";[ta][tb]vstack=inputs=2,drawbox=x=0:y={ha - 2}:w={W}:h=4:color=black:t=fill,setsar=1")
    elif eff == "blur":
        # blur a small copy of the background, then scale it up: same look, ~5x faster than blurring full-res
        bw, bh = max(2, (W // 6) // 2 * 2), max(2, (H // 6) // 2 * 2)
        g = (f"[0:v]split=2[a][b];[a]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
             f"boxblur=8:3,eq=brightness=-0.08,scale={W}:{H}:flags=bilinear[bg];"
             f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
             f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1")
    else:
        # Keep original framing, but scale to the (even) output size so
        # odd-dimension sources still encode as yuv420p and previews shrink.
        g = f"[0:v]scale={W}:{H}:flags=lanczos,setsar=1"
    return g + (",ass=cap.ass[v]" if has_ass else "[v]")


def render_clip(src: str | Path, start: float, end: float, out_path: str | Path, *,
                src_size: tuple[int, int], words: Optional[list[dict]] = None,
                aspect: str = "9:16 (TikTok / Reels / Shorts)", reframe: str = "crop", crop_x: float = 0.5,
                caption: Optional[dict] = None, hook_title: str = "", hook_secs: float = 3.0,
                normalize: bool = True, quality: str = "Balanced",
                progress: Optional[Callable[[float], None]] = None,
                plan: Optional[dict] = None, fallback: str = "blur", music: Optional[dict] = None,
                has_audio: bool = True, scale: float = 1.0, preview: bool = False) -> Path:
    """reframe: follow | split | crop | blur | original. For follow/split a plan is made automatically if not given.
    music: {'path','volume','voice_volume','duck','loop','fade_in','fade_out','offset'}. preview=True makes a
    quick half-size 15 s test render."""
    src, out_path = Path(src).resolve(), Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if preview:
        end, quality, scale = min(end, start + 15.0), "Fast", 0.5
    W, H = src_size if reframe == "original" else ASPECTS[aspect]
    W, H = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    dur = max(0.1, end - start)
    preset, crf = QUALITY[quality]

    eff = reframe
    if reframe in ("follow", "split"):
        if plan is None:
            plan = analyze_framing(src, start, end, src_size, aspect, mode=reframe, fallback=fallback)
        eff = plan["mode"]
    use_music = bool(music and music.get("path") and Path(music["path"]).exists())

    tmp = Path(tempfile.mkdtemp(prefix="clipper_"))
    try:
        cap_on = (caption or {}).get("mode", "highlight") != "none" and bool(words)
        has_ass = cap_on or bool(hook_title.strip())
        if has_ass:
            cap = dict(caption or {})
            if not words:
                cap["mode"] = "none"
            (tmp / "cap.ass").write_text(build_ass(words or [], start, end, W, H, cap, hook_title, hook_secs), encoding="utf-8")
        graph = _filter_graph(eff, W, H, crop_x, has_ass, plan, src_size)
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-progress", "pipe:1", "-nostats",
               "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src)]
        if use_music:
            if music.get("loop", True):
                cmd += ["-stream_loop", "-1"]
            cmd += ["-i", str(Path(music["path"]).resolve())]
            graph += ";" + _audio_graph(music, dur, has_audio, normalize, preview)
            cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}"]
        else:
            cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "0:a:0?"]
            if normalize:
                cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out_path)]
        # cwd=tmp lets the ass filter use a bare relative filename (avoids Windows path-escaping bugs)
        proc = subprocess.Popen(cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail: list[str] = []
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.strip()
            m = re.match(r"out_time_(?:us|ms)=(\d+)", line)
            if m and progress:
                progress(min(1.0, int(m.group(1)) / 1e6 / dur))
            elif "=" not in line:
                tail.append(line)
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg failed:\n" + "\n".join(tail[-12:]))
        if progress:
            progress(1.0)
        return out_path
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
