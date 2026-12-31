"""Clipper Studio - local, free video clipper. Run with:  streamlit run app.py"""
import csv
import importlib.util
import io
import json
import os
from pathlib import Path

import streamlit as st

import core

st.set_page_config(page_title="Clipper Studio", page_icon="✂️", layout="wide")

HOME = Path(os.environ.get("CLIPPER_HOME", Path.home() / "ClipperStudio"))
SOURCES, TRANSCRIPTS, EXPORTS, MUSIC = HOME / "sources", HOME / "transcripts", HOME / "exports", HOME / "music"
for d in (SOURCES, TRANSCRIPTS, EXPORTS, MUSIC):
    d.mkdir(parents=True, exist_ok=True)

VIDEO_EXT = ["mp4", "mov", "mkv", "webm", "avi", "m4v", "mp3", "wav", "m4a"]
ss = st.session_state
for k, v in {"src": None, "info": None, "segments": None, "energy": None, "clips": [], "renders": {}, "plans": {}, "previews": {}}.items():
    ss.setdefault(k, v)


# --------------------------------------------------------------------------- helpers
def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def transcript_file(path: Path) -> Path:
    return TRANSCRIPTS / f"{path.stem}.json"


def load_source(path: Path):
    try:
        info = core.probe(path)
    except Exception as e:
        st.error(f"Could not read that file: {e}")
        return
    ss.src, ss.info, ss.energy, ss.clips, ss.renders = str(path), info, None, [], {}
    ss.plans, ss.previews = {}, {}
    ss.segments = None
    tf = transcript_file(path)
    if tf.exists():
        try:
            ss.segments = core.ensure_words(json.loads(tf.read_text(encoding="utf-8"))["segments"])
        except Exception:
            ss.segments = None
    st.rerun()


def save_transcript(path: Path, data: dict):
    transcript_file(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def clip_label(i, c):
    return f"{i + 1:02d}  {core.fmt_ts(c['start'])}-{core.fmt_ts(c['end'])}  {c['title'][:40]}"


def selected_clips():
    return [c for c in ss.clips if c.get("sel")]


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Clipper Studio")
    st.caption("Local and free. Nothing leaves your PC except downloads you request.")

    ok_ff = core.ffmpeg_available()
    st.write(("✅" if ok_ff else "❌") + " FFmpeg" + ("" if ok_ff else " (required, see README)"))
    if ok_ff and not core.ffmpeg_has_ass():
        st.warning("Your FFmpeg lacks the `ass` filter, so captions will not render. Install the 'full' build.")
    st.write(("✅" if has_module("faster_whisper") else "⚠️") + " faster-whisper (transcription)")
    st.write(("✅" if has_module("yt_dlp") else "⚠️") + " yt-dlp (link downloads)")
    import shutil as _sh
    st.write(("✅" if (_sh.which("deno") or _sh.which("node")) else "⚠️") + " Deno/Node (needed for YouTube links)")
    st.write(("✅" if core.have_opencv() else "⚠️") + " OpenCV (face-aware framing)")
    ollama = core.ollama_models()
    st.write(("✅" if ollama else "➖") + " Ollama (optional AI)" + ("" if ollama else " not running"))

    st.divider()
    st.subheader("Transcription")
    whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small", "medium", "large-v3"], index=1,
                                 help="Bigger = more accurate but slower. 'base' or 'small' is a good start.")
    device = st.selectbox("Device", ["cpu", "cuda"], help="Use cuda only with an NVIDIA GPU and CUDA installed.")
    language = st.text_input("Language code (blank = auto)", "", placeholder="en, ar, es, ...")
    ai_model = st.selectbox("AI refine model (Ollama)", ["None"] + ollama) if ollama else "None"
    st.caption(f"Files are stored in: {HOME}")

tabs = st.tabs(["1 · Source", "2 · Transcript", "3 · Find clips", "4 · Studio", "5 · Exports"])

# --------------------------------------------------------------------------- 1. source
with tabs[0]:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("From your computer")
        up = st.file_uploader("Upload a video or audio file", type=VIDEO_EXT)
        if up is not None and st.button("Use uploaded file", key="use_upload"):
            dest = core.unique_path(SOURCES, up.name)
            dest.write_bytes(up.getbuffer())
            load_source(dest)
        local = st.text_input("...or paste the full path to a file (best for very large videos)",
                              placeholder=r"C:\Videos\podcast.mp4")
        if st.button("Open path", key="open_path") and local.strip():
            p = Path(local.strip().strip('"'))
            load_source(p) if p.is_file() else st.error("File not found.")
        library = sorted([p for p in SOURCES.iterdir() if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
        if library:
            pick = st.selectbox("...or reopen a previous source", [str(p) for p in library],
                                format_func=lambda p: Path(p).name)
            if st.button("Open", key="open_prev"):
                load_source(Path(pick))
    with right:
        st.subheader("From a link")
        url = st.text_input("YouTube / other video link")
        st.caption("Only download and clip content you own or have permission to use.")
        with st.expander("Getting 'Sign in to confirm you're not a bot'?"):
            st.write("Let the app use your own logged-in browser session. Close nothing, but make sure you are "
                     "signed in to YouTube in that browser. If Chrome/Edge fails, try Firefox, or use a cookies.txt file.")
            cookie_browser = st.selectbox("Use cookies from browser", ["None", "firefox", "chrome", "edge", "brave", "opera"],
                                          key="cookie_browser")
            cookie_up = st.file_uploader("...or upload an exported cookies.txt", type=["txt"], key="cookie_file")
        if st.button("Download", key="download", disabled=not has_module("yt_dlp")):
            if not url.strip():
                st.error("Paste a link first.")
            else:
                cfile = None
                if cookie_up is not None:
                    cfile = HOME / "cookies.txt"
                    cfile.write_bytes(cookie_up.getvalue())
                bar = st.progress(0.0, text="Downloading...")
                try:
                    path = core.download_video(url.strip(), SOURCES, lambda p: bar.progress(p, text=f"Downloading... {int(p * 100)}%"),
                                               cookies_browser=None if cookie_browser == "None" else cookie_browser,
                                               cookies_file=str(cfile) if cfile else None)
                    bar.empty()
                    load_source(path)
                except Exception as e:
                    bar.empty()
                    msg = str(e)
                    st.error(f"Download failed: {msg}")
                    if "format is not available" in msg:
                        st.info("YouTube needs the free Deno helper. Open Command Prompt and run: "
                                "winget install DenoLand.Deno   then close everything, reopen run.bat and try again. "
                                "Also run: venv\\Scripts\\activate  then  pip install -U \"yt-dlp[default]\"")
                    if "not a bot" in msg or "Sign in" in msg:
                        st.info("Open the expander above and pick your browser (Firefox is most reliable), "
                                "or download the video yourself and use the upload box on the left.")

    if ss.src:
        st.divider()
        i = ss.info
        st.success(f"Loaded: {Path(ss.src).name}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Duration", core.fmt_ts(i["duration"]))
        m2.metric("Resolution", f"{i['width']}x{i['height']}" if i["has_video"] else "audio only")
        m3.metric("Size", f"{i['size_mb']:.0f} MB")
        st.video(ss.src)

# --------------------------------------------------------------------------- 2. transcript
with tabs[1]:
    if not ss.src:
        st.info("Load a video in the Source tab first.")
    else:
        c1, c2 = st.columns([2, 1], gap="large")
        with c1:
            st.write("Transcription gives you word-level captions and much better clip suggestions.")
            if st.button("Transcribe with Whisper", type="primary", key="transcribe",
                         disabled=not has_module("faster_whisper")):
                bar = st.progress(0.0, text="Loading Whisper model (first run downloads it)...")
                try:
                    res = core.transcribe(ss.src, whisper_model, language.strip() or None, device,
                                          lambda p: bar.progress(p, text=f"Transcribing... {int(p * 100)}%"))
                    ss.segments = res["segments"]
                    save_transcript(Path(ss.src), res)
                    bar.empty()
                    st.success(f"Done: {len(ss.segments)} segments, language: {res['language']}")
                except Exception as e:
                    bar.empty()
                    st.error(f"Transcription failed: {e}")
            if not has_module("faster_whisper"):
                st.warning("faster-whisper is not installed. Run setup.bat again or `pip install faster-whisper`.")
        with c2:
            srt = st.file_uploader("...or import existing subtitles (.srt)", type=["srt"])
            if srt is not None and st.button("Import SRT", key="import_srt"):
                segs = core.parse_srt(srt.getvalue().decode("utf-8", errors="replace"))
                if segs:
                    ss.segments = segs
                    save_transcript(Path(ss.src), {"language": "?", "duration": ss.info["duration"], "segments": segs})
                    st.success(f"Imported {len(segs)} lines (word timing is estimated).")
                else:
                    st.error("No subtitle lines found in that file.")

        if ss.segments:
            q = st.text_input("Search transcript", "")
            rows = [{"start": core.fmt_ts(s["start"]), "end": core.fmt_ts(s["end"]), "text": s["text"]}
                    for s in ss.segments if q.lower() in s["text"].lower()]
            st.dataframe(rows, width="stretch", height=420, hide_index=True)

# --------------------------------------------------------------------------- 3. find clips
with tabs[2]:
    if not ss.src:
        st.info("Load a video in the Source tab first.")
    else:
        if not ss.segments:
            st.warning("No transcript yet. Clips will be suggested from audio energy only. Transcribe first for better results.")
        a, b, c = st.columns(3)
        min_len = a.slider("Shortest clip (s)", 8, 60, 20)
        max_len = b.slider("Longest clip (s)", 15, 180, 60)
        top_n = c.slider("How many suggestions", 3, 30, 10)
        use_ai = st.checkbox("Refine with local AI (Ollama)", value=False, disabled=ai_model == "None",
                             help="Slower, but rates hooks and writes better titles.")
        if st.button("Find best moments", type="primary", key="find"):
            if max_len <= min_len:
                st.error("Longest clip must be longer than shortest clip.")
            else:
                with st.spinner("Analysing audio and transcript..."):
                    if ss.energy is None:
                        ss.energy = core.audio_energy(ss.src)
                    found = core.find_clips(ss.segments or [], ss.info["duration"], ss.energy,
                                            min_len=min_len, max_len=max_len, top_n=top_n)
                if use_ai and found and ai_model != "None":
                    bar = st.progress(0.0, text="Asking local AI...")
                    found = core.ollama_refine(found, ai_model, progress=lambda p: bar.progress(p, text=f"AI refine {int(p * 100)}%"))
                    bar.empty()
                manual = [x for x in ss.clips if x.get("manual")]
                ss.clips = found + manual
                for x in ss.clips:
                    for k in ("sel_", "t_", "s_", "e_", "h_"):
                        ss.pop(f"{k}{x['id']}", None)
                if not found:
                    st.info("No clips found. Try a wider length range.")

        with st.expander("Add a clip manually"):
            m1, m2, m3 = st.columns([1, 1, 1])
            ms = m1.text_input("Start (mm:ss)", "0:00")
            me = m2.text_input("End (mm:ss)", "0:30")
            if m3.button("Add clip", key="add_manual"):
                try:
                    s0, e0 = core.parse_ts(ms), core.parse_ts(me)
                    if e0 <= s0 or e0 > ss.info["duration"] + 0.5:
                        st.error("End must be after start and inside the video.")
                    else:
                        txt = " ".join(w["word"] for w in core.words_in_range(ss.segments or [], s0, e0))
                        nc = core._new_clip(s0, e0, 0, [txt] if txt else [], ["added manually"], txt)
                        nc.update(manual=True, sel=True, score=0.0)
                        ss.clips.append(nc)
                        st.rerun()
                except ValueError:
                    st.error("Use times like 1:23 or 83.")

        if ss.clips:
            st.caption("Tick the clips you want, then fine-tune and export them in the Studio tab.")
        for n, cl in enumerate(ss.clips):
            kc = f"sel_{cl['id']}"
            ss.setdefault(kc, bool(cl.get("sel")))
            with st.container(border=True):
                h1, h2, h3 = st.columns([1, 5, 1])
                cl["sel"] = h1.checkbox("Select", key=kc)
                h2.markdown(f"**{cl['title']}**  \n{core.fmt_ts(cl['start'])} → {core.fmt_ts(cl['end'])}  ·  "
                            f"{cl['end'] - cl['start']:.0f}s" + (f"  ·  score **{cl['score']:.0f}**" if cl["score"] else ""))
                if h3.button("Remove", key=f"rm_{cl['id']}"):
                    ss.clips = [x for x in ss.clips if x["id"] != cl["id"]]
                    st.rerun()
                if cl.get("reasons"):
                    st.caption("Why: " + ", ".join(cl["reasons"]))
                if cl.get("text"):
                    st.write(cl["text"][:260] + ("..." if len(cl["text"]) > 260 else ""))
                if st.toggle("Preview", key=f"pv_{cl['id']}"):
                    st.video(ss.src, start_time=int(cl["start"]), end_time=int(cl["end"]) + 1)

# --------------------------------------------------------------------------- 4. studio
def music_panel():
    """Sidebar-style music controls. Returns a music dict for core.render_clip, or None."""
    if not st.checkbox("Add background music", value=False, key="music_on"):
        return None
    up = st.file_uploader("Upload music (mp3, wav, m4a, ogg, flac)", type=["mp3", "wav", "m4a", "aac", "ogg", "flac"], key="music_up")
    if up is not None and ss.get("music_sig") != (up.name, up.size):
        dest = MUSIC / Path(up.name).name
        dest.write_bytes(up.getvalue())
        ss["music_sig"], ss["music_pick"] = (up.name, up.size), str(dest)
    lib = sorted([p for p in MUSIC.iterdir() if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not lib:
        st.info("Upload a track to continue. Use music you have the rights to (for example YouTube Audio Library or Pixabay Music, and check each license).")
        return None
    names = [str(p) for p in lib]
    if ss.get("music_pick") not in names:
        ss["music_pick"] = names[0]
    pick = st.selectbox("Track", names, format_func=lambda p: Path(p).name, key="music_pick")
    st.audio(pick)
    try:
        mdur = core.probe(pick)["duration"]
    except Exception:
        mdur = 0.0
    vol = st.slider("Music volume", 0, 100, 25, key="music_vol", help="Around 15-30 works well under speech.")
    voice = st.slider("Original voice volume", 0, 150, 100, key="voice_vol")
    duck = st.checkbox("Lower the music while people speak", value=True, key="music_duck")
    loop = st.checkbox("Repeat the track if it is shorter than the clip", value=True, key="music_loop")
    f1, f2 = st.columns(2)
    fade_in = f1.slider("Fade in (s)", 0.0, 5.0, 1.0, 0.5, key="music_fi")
    fade_out = f2.slider("Fade out (s)", 0.0, 5.0, 1.5, 0.5, key="music_fo")
    offset = st.slider("Start the track at (s)", 0.0, float(max(1.0, mdur - 1)), 0.0, 0.5, key="music_off") if mdur > 2 else 0.0
    return {"path": pick, "volume": vol / 100, "voice_volume": voice / 100, "duck": duck, "loop": loop,
            "fade_in": fade_in, "fade_out": fade_out, "offset": offset}


with tabs[3]:
    chosen = selected_clips()
    if not ss.src:
        st.info("Load a video in the Source tab first.")
    elif not chosen:
        st.info("Select at least one clip in the 'Find clips' tab.")
    else:
        edit_col, style_col = st.columns([3, 2], gap="large")
        src_size = (ss.info["width"], ss.info["height"])
        with style_col:
            st.subheader("Look and feel")
            aspect = st.selectbox("Format", list(core.ASPECTS), key="aspect")
            reframe_name = st.selectbox("Framing", list(core.REFRAMES), key="reframe",
                                        help="Smart follow finds people and keeps them in frame. Split-screen stacks two people.")
            reframe = core.REFRAMES[reframe_name]
            fallback = "blur"
            if reframe == "follow":
                fb_name = st.selectbox("If people are too far apart to fit", list(core.FALLBACKS), key="fallback")
                fallback = core.FALLBACKS[fb_name]
            if reframe in ("follow", "split") and not core.have_opencv():
                st.error("Face detection needs OpenCV. Run setup.bat again or: pip install opencv-python-headless")
            crop_x = st.slider("Crop position (left ↔ right)", 0.0, 1.0, 0.5, 0.05, key="crop_x",
                               disabled=reframe != "crop")
            st.markdown("**Captions**")
            cap_mode = st.radio("Style", ["Word highlight", "Plain lines", "Off"], horizontal=True, key="cap_mode")
            cc1, cc2 = st.columns(2)
            font = cc1.selectbox("Font", ["Arial", "Impact", "Arial Black", "Segoe UI", "Verdana", "Comic Sans MS"], key="font")
            wpl = cc2.slider("Words per line", 1, 6, 3, key="wpl")
            pos = cc1.selectbox("Position", ["lower", "middle", "top"], key="pos")
            upper = cc2.checkbox("UPPERCASE", value=True, key="upper")
            p1, p2, p3 = st.columns(3)
            col_main = p1.color_picker("Text", "#FFFFFF", key="col_main")
            col_hi = p2.color_picker("Highlight", "#FFE600", key="col_hi")
            col_out = p3.color_picker("Outline", "#000000", key="col_out")
            st.markdown("**Music and sound**")
            music = music_panel()
            st.markdown("**Extras**")
            hook_on = st.checkbox("Hook title banner at the start", value=False, key="hook_on")
            hook_secs = st.slider("Banner seconds", 1.0, 6.0, 3.0, 0.5, key="hook_secs", disabled=not hook_on)
            normalize = st.checkbox("Normalize loudness", value=True, key="norm")
            quality = st.select_slider("Quality", list(core.QUALITY), value="Balanced", key="quality")

        caption = {"mode": {"Word highlight": "highlight", "Plain lines": "plain", "Off": "none"}[cap_mode],
                   "font": font, "words_per_line": wpl, "position": pos, "uppercase": upper,
                   "primary": col_main, "highlight": col_hi, "outline": col_out}

        def plan_key(cl):
            return (round(cl["start"], 2), round(cl["end"], 2), aspect, reframe, fallback)

        def clip_plan(cl, force=False, bar=None):
            """Framing plan for follow/split, cached until the clip times or framing options change."""
            cached = ss.plans.get(cl["id"])
            if cached and cached[0] == plan_key(cl) and not force:
                return cached[1]
            plan = core.analyze_framing(
                ss.src, cl["start"], cl["end"], src_size, aspect, mode=reframe, fallback=fallback,
                progress=(lambda p: bar.progress(p, text=f"Looking for people... {int(p * 100)}%")) if bar else None)
            ss.plans[cl["id"]] = (plan_key(cl), plan)
            return plan

        def render_one(cl, idx, bar=None, preview=False):
            words = core.words_in_range(ss.segments or [], cl["start"], cl["end"])
            plan = clip_plan(cl) if reframe in ("follow", "split") else None
            if preview:
                out = EXPORTS / "_previews" / f"{cl['id']}.mp4"
            else:
                out = EXPORTS / Path(ss.src).stem / f"{idx + 1:02d}_{core.slug(cl['title'])}.mp4"
            core.render_clip(
                ss.src, cl["start"], cl["end"], out, src_size=src_size, words=words,
                aspect=aspect, reframe=reframe, crop_x=crop_x, caption=caption, plan=plan, fallback=fallback,
                music=music, has_audio=ss.info["has_audio"], preview=preview,
                hook_title=cl["title"] if hook_on else "", hook_secs=hook_secs, normalize=normalize and ss.info["has_audio"],
                quality=quality, progress=(lambda p: bar.progress(p, text=f"Rendering... {int(p * 100)}%")) if bar else None)
            if preview:
                ss.previews[cl["id"]] = str(out)
            else:
                ss.renders[cl["id"]] = str(out)
                cl["file"] = str(out)

        with edit_col:
            st.subheader("Edit clip")
            ids = [c["id"] for c in chosen]
            labels = {c["id"]: clip_label(n, c) for n, c in enumerate(chosen)}
            if ss.get("studio_pick") not in ids:   # stale or wrong-typed value: reset instead of crashing
                ss["studio_pick"] = ids[0]
            pick_id = st.selectbox("Clip", ids, format_func=lambda i: labels.get(i, str(i)), key="studio_pick")
            cl = next(c for c in chosen if c["id"] == pick_id)
            ks, ke, kt, kh = f"s_{cl['id']}", f"e_{cl['id']}", f"t_{cl['id']}", f"h_{cl['id']}"
            ss.setdefault(ks, float(cl["start"]))
            ss.setdefault(ke, float(cl["end"]))
            ss.setdefault(kt, cl["title"])
            ss.setdefault(kh, " ".join(cl["hashtags"]))

            def nudge(key, delta):
                ss[key] = round(max(0.0, min(ss.info["duration"], ss[key] + delta)), 2)

            r1, r2 = st.columns(2)
            r1.number_input("Start (seconds)", min_value=0.0, max_value=float(ss.info["duration"]), step=0.1, key=ks)
            r2.number_input("End (seconds)", min_value=0.0, max_value=float(ss.info["duration"]), step=0.1, key=ke)
            n1, n2, n3, n4 = st.columns(4)
            n1.button("Start −1s", on_click=nudge, args=(ks, -1.0), key=f"n1_{cl['id']}")
            n2.button("Start +1s", on_click=nudge, args=(ks, 1.0), key=f"n2_{cl['id']}")
            n3.button("End −1s", on_click=nudge, args=(ke, -1.0), key=f"n3_{cl['id']}")
            n4.button("End +1s", on_click=nudge, args=(ke, 1.0), key=f"n4_{cl['id']}")
            cl["start"], cl["end"] = ss[ks], ss[ke]
            cl["title"] = st.text_input("Title (also used for the hook banner)", key=kt)
            cl["hashtags"] = st.text_input("Hashtags", key=kh).split()
            if cl["end"] <= cl["start"]:
                st.error("End must be after start.")
            else:
                clip_len = cl["end"] - cl["start"]
                st.caption(f"Length: {clip_len:.1f}s. Preview of the original footage (styling shows after rendering):")
                st.video(ss.src, start_time=int(cl["start"]), end_time=int(cl["end"]) + 1)

                # ---- framing check: shows exactly what will be kept / cut
                if reframe in ("follow", "split", "crop") and core.have_opencv():
                    with st.expander("Framing check: see what gets kept", expanded=reframe != "crop"):
                        plan = None
                        if reframe == "crop":
                            plan = core.static_plan(crop_x, src_size, aspect, clip_len)
                        else:
                            if st.button("Find people and check framing", key=f"analyze_{cl['id']}"):
                                bar = st.progress(0.0, text="Looking for people...")
                                try:
                                    clip_plan(cl, True, bar)
                                except Exception as e:
                                    st.error(str(e))
                                bar.empty()
                            cached = ss.plans.get(cl["id"])
                            if cached and cached[0] == plan_key(cl):
                                plan = cached[1]
                                st.info(plan["reason"])
                            else:
                                st.caption("Click the button to see where people are. It also runs automatically when you render.")
                        if plan:
                            t_chk = st.slider("Check the frame at (seconds into the clip)", 0.0, float(clip_len), 0.0, 0.5,
                                              key=f"chk_{cl['id']}")
                            try:
                                st.image(core.preview_frame(ss.src, cl["start"], t_chk, src_size, plan, aspect),
                                         caption="Bright area = what stays in the clip. Green boxes = detected faces.")
                            except Exception as e:
                                st.warning(f"Could not draw the preview: {e}")

                b1, b2, b3 = st.columns(3)
                if b1.button("Render this clip", type="primary", key="render_one"):
                    bar = st.progress(0.0, text="Rendering...")
                    try:
                        render_one(cl, ss.clips.index(cl), bar)
                    except Exception as e:
                        st.error(str(e))
                    bar.empty()
                if b2.button(f"Render all selected ({len(chosen)})", key="render_all"):
                    overall = st.progress(0.0, text="Starting...")
                    try:
                        for n, x in enumerate(chosen):
                            if x["end"] > x["start"]:
                                overall.progress(n / len(chosen), text=f"Clip {n + 1} of {len(chosen)}...")
                                render_one(x, ss.clips.index(x))
                            overall.progress((n + 1) / len(chosen), text=f"Rendered {n + 1} of {len(chosen)}")
                        st.success("All clips rendered. See the Exports tab.")
                    except Exception as e:
                        st.error(str(e))
                if b3.button("Quick preview (15s)", key="render_preview",
                             help="Fast, half-size test of the first 15 seconds. Good for checking music and framing."):
                    bar = st.progress(0.0, text="Rendering preview...")
                    try:
                        render_one(cl, ss.clips.index(cl), bar, preview=True)
                    except Exception as e:
                        st.error(str(e))
                    bar.empty()
                pv = ss.previews.get(cl["id"])
                if pv and Path(pv).exists():
                    st.caption("Quick preview (low quality, first 15 seconds)")
                    st.video(pv)
                done = ss.renders.get(cl["id"])
                if done and Path(done).exists():
                    st.success("Latest render")
                    st.video(done)
                    st.download_button("Download MP4", Path(done).read_bytes(), file_name=Path(done).name,
                                       mime="video/mp4", key=f"dl_{cl['id']}")

# --------------------------------------------------------------------------- 5. exports
with tabs[4]:
    folder = EXPORTS / Path(ss.src).stem if ss.src else EXPORTS
    files = sorted(folder.glob("*.mp4")) if folder.exists() else []
    if not files:
        st.info("Rendered clips will appear here.")
    else:
        st.write(f"Saved in: `{folder}`")
        rows = [{"file": Path(c["file"]).name, "title": c["title"], "hashtags": " ".join(c["hashtags"]),
                 "start": core.fmt_ts(c["start"]), "end": core.fmt_ts(c["end"]), "score": c["score"]}
                for c in ss.clips if c.get("file") and Path(c["file"]).exists()]
        if rows:
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            st.download_button("Download titles + hashtags (CSV)", buf.getvalue().encode("utf-8-sig"),
                               file_name="clips.csv", mime="text/csv")
        for f in files:
            with st.container(border=True):
                v1, v2 = st.columns([1, 2])
                v1.video(str(f))
                v2.write(f.name)
                meta = next((r for r in rows if r["file"] == f.name), None)
                if meta:
                    v2.caption(f"{meta['title']}  \n{meta['hashtags']}")
                v2.download_button("Download", f.read_bytes(), file_name=f.name, mime="video/mp4", key=f"exp_{f.name}")
