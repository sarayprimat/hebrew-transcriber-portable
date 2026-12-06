# Hebrew Transcriber (portable, offline)

תמלול עברית + אנגלית עם הפרדת דוברים, על CPU, **ללא אינטרנט וללא התקנה**.

Offline Hebrew/English speech-to-text with automatic speaker separation for Windows. Runs on CPU from a plain folder
or USB drive: no Python install, no internet.

## הורדה ושימוש / Download and use

1. Download the ready package `hebrew-transcriber-portable.zip` from **Releases**, and unzip it.
2. Drag an audio file (wav / mp3 / m4a / flac ...) onto `transcribe.bat`.
3. The transcript is saved next to the audio as `<name>.transcript.txt`:

```
מספר דוברים: 2

[00:00 - 00:05] דובר 1: שלום, הגעתם לתמיכה הטכנית. איך אפשר לעזור?
[00:05 - 00:09] דובר 2: היי, אני לא מצליח להתחבר ל-VPN מהבית מאז הבוקר.
```

Command line:

```
transcribe.bat recording.wav                  speakers found automatically
transcribe.bat --speakers 3 recording.wav     number of speakers known
transcribe.bat --no-speakers recording.wav    transcription only
```

Requirements: Windows 10/11 x64, 8 GB RAM.

## Models

| Task | Model | License |
|---|---|---|
| Transcription | [ivrit-ai/whisper-large-v3-turbo-ct2](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2) via faster-whisper, int8 | Apache-2.0 |
| Speaker voice prints | [3D-Speaker CAM++ zh-en advanced](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) via sherpa-onnx | Apache-2.0 |
| Speech detection | Silero VAD (bundled with faster-whisper) | MIT |

## Accuracy and speed (i7-13620H laptop, CPU only)

- **Transcription:** 2.4 % word errors on a 5-minute Hebrew recording; 297 s of audio in about 100 s.
- **Speaker separation:** tested on 43 recordings with known speakers (1-4 speakers; Hebrew and English; phone-like
  2-speaker calls built from real Hebrew voices in Google FLEURS; 3- and 4-speaker conversations):
  - speaker count right in 43/43;
  - 0.6 % of speech time given to the wrong speaker;
  - a few seconds per 1.5-minute call.
- Limits: overlapping speech is given to one speaker per moment. Four-speaker calls were only tested twice, and
  more than four not at all.

## How speaker separation works

`app/voice_clustering.py`, `app/speakers.py`:

1. Silero VAD finds the speech.
2. A 1.5 s window slides every 0.5 s and a CAM++ voice print is taken for each window, so a change of voice is found
   even without a pause.
3. Spectral clustering. The count comes from the eigengap; one extra group is tried, and groups whose voices are
   more than 0.75 alike are merged.
4. Each word from Whisper gets the speaker of the time it was said, and consecutive words of one speaker form a line.

## Build the package yourself

Needs internet once, plus Python 3.12 with pip on the build machine:

```
powershell -ExecutionPolicy Bypass -File build_bundle.ps1
```

This downloads portable Python, the pinned libraries (`requirements.txt`) and the models (checked by SHA-256)
into this folder. The folder then runs offline.

## Third-party software

The Releases package contains Python (PSF License), faster-whisper (MIT), CTranslate2 (MIT),
ONNX Runtime (MIT), PyAV (BSD, with FFmpeg under LGPL), sherpa-onnx (Apache-2.0), NumPy (BSD), tokenizers
(Apache-2.0), the Microsoft Visual C++ runtime (redistributable) and the models above. Each keeps its own license.
