# Clipper Studio

A free, local Streamlit app that turns long videos (podcasts, streams, interviews) into short vertical clips
with burned-in captions. Everything runs on your PC. No accounts, no API keys, no subscriptions.

## Setup (Windows, once)

1. Install **Python 3.10 - 3.12** from python.org. Tick **"Add python.exe to PATH"**.
2. Double-click **`setup.bat`**. It creates a private environment, installs the packages, and installs
   FFmpeg through winget if you don't have it. If it installs FFmpeg, close the window afterwards.
3. Double-click **`run.bat`**. Your browser opens at http://localhost:8501. The app binds to
   localhost only, so it is not reachable from other devices on your network.

Later, just use `run.bat`.

## How to use it

1. **Source:** upload a file, paste a file path (best for huge files), or paste a link.
2. **Transcript:** click *Transcribe*. The first run downloads the Whisper model (one time, free).
   You can also import an `.srt` instead.
3. **Find clips:** set min/max length, click *Find best moments*, tick the ones you like, or add your own by time.
4. **Studio:** fine-tune start/end, pick format (9:16, 4:5, 1:1, 16:9), framing, caption style and colours,
   optional hook banner and background music, check the framing, then render one or all.
5. **Exports:** preview, download, and grab a CSV of titles and hashtags for posting.

Clips are saved in `C:\Users\<you>\ClipperStudio\exports\`.

## What the clip finder looks at

Each candidate is scored 0-100 on: a strong opening line (hook word, question or number), hook-word density,
punchy punctuation, vocal energy and dynamics, speaking pace, length fit, and clean sentence start/end.
Overlapping picks are removed. With no transcript, it falls back to audio energy only.

## Framing: keeping people from being cut in half

Pick **Framing** in the Studio tab:

- **Smart follow (default):** finds faces with OpenCV and moves the 9:16 window to keep people inside it, gliding
  smoothly. Camera cuts stay instant. If people are too far apart to fit, it uses your fallback choice:
  *Blurred background* (whole picture kept) or *Split-screen* (two people stacked top and bottom).
- **Split-screen:** left person on top, right person on the bottom. Needs two people; with only one it follows them.
- **Center crop / Blurred background / Keep original:** the manual options.

Open **Framing check** under the clip to see a frame with the kept area highlighted and detected faces boxed.
It runs automatically at render time too. Face detection can miss people in profile, very far away, or in poor light.
If a clip shows no people (slides, gameplay), Smart follow uses the blurred background so nothing is lost.

## Music and sound

Tick **Add background music** in the Studio tab, upload a track, and set:

- music volume and original-voice volume
- **Lower the music while people speak** (automatic ducking)
- repeat if the track is short, fade in/out, and where in the track to start

Use **Quick preview (15s)** to hear the mix and see the framing before the full render.
Only use music you have the rights to (YouTube Audio Library and Pixabay Music are free, but check each license).
Copyrighted songs can get your video muted or claimed; for trending songs, add them inside TikTok or Instagram instead.

## Optional: local AI refinement (still free)

Install [Ollama](https://ollama.com), then run `ollama pull llama3.2` once. Clipper Studio detects it
automatically. Tick *Refine with local AI* to get hook ratings and better titles and hashtags.

## Tips

- Whisper model: `base` is fast, `small` is noticeably more accurate. `large-v3` needs a good GPU.
- NVIDIA GPU? Choose `cuda` in the sidebar for much faster transcription.
- Blurred-background framing keeps the whole picture, while Center crop fills the screen. Use the
  crop-position slider if the speaker is off-centre.
- If captions do not appear, your FFmpeg build lacks `libass`. Reinstall with
  `winget install Gyan.FFmpeg` (the full build).
- Fonts are your Windows fonts. Impact and Arial Black give the classic short-form look.

## Limits

- Face tracking follows groups of faces; it cannot tell who is speaking.
- Caption accuracy depends on the Whisper model and audio quality.
- Only clip content you own or have permission to use, and follow each platform's rules.

## YouTube says "Sign in to confirm you're not a bot"

1. Sign in to YouTube in your browser (Firefox is the most reliable).
2. In the Source tab open *Getting 'Sign in to confirm...'* and choose that browser.
3. If Chrome or Edge fails (they lock their cookie files), use Firefox, or export a `cookies.txt`
   with a browser extension and upload it there.
4. Still blocked? Update yt-dlp (`venv\Scripts\activate` then `pip install -U yt-dlp`) or download the
   video yourself and upload it. Use your own account only, and only clip content you have permission for.

## YouTube says "Requested format is not available"

YouTube now needs a small JavaScript helper. In Command Prompt run `winget install DenoLand.Deno`,
then `venv\Scripts\activate` and `pip install -U "yt-dlp[default]"`. Close all windows, reopen `run.bat`, retry.
