"""Offline Hebrew+English transcription with speaker separation (ivrit.ai Whisper + CAM++, CPU, no internet).

Usage:
    transcribe.bat <audio file> [more files...]      speakers found automatically
    transcribe.bat --speakers 2 <audio file>         number of speakers known
    transcribe.bat --no-speakers <audio file>        transcription only
    transcribe.bat --accurate <audio file>           needs models\\whisper-large-v3-he-ivrit
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# Never touch the network.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

import speakers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
TURBO = os.path.join(MODELS, "whisper-large-v3-turbo-he-ivrit")
ACCURATE = os.path.join(MODELS, "whisper-large-v3-he-ivrit")
SPEAKER_DIR = os.path.join(MODELS, "speaker")


def parse_args(argv):
    opts = {"accurate": False, "speakers": True, "num": None, "files": []}
    it = iter(argv)
    for a in it:
        if a == "--accurate":
            opts["accurate"] = True
        elif a == "--no-speakers":
            opts["speakers"] = False
        elif a == "--speakers":
            try:
                opts["num"] = int(next(it))
            except (StopIteration, ValueError):
                sys.exit("--speakers needs a number, e.g. --speakers 2")
        elif a.startswith("--"):
            sys.exit(f"Unknown option {a}\n{__doc__}")
        else:
            opts["files"].append(a)
    return opts


def fmt(t):
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def main():
    opts = parse_args(sys.argv[1:])
    if not opts["files"]:
        sys.exit(__doc__)
    model_dir = ACCURATE if opts["accurate"] else TURBO
    if not os.path.isdir(model_dir):
        sys.exit(f"Model folder not found: {model_dir}")
    spk_model = None
    if opts["speakers"]:
        spk_model = next((os.path.join(SPEAKER_DIR, f) for f in sorted(os.listdir(SPEAKER_DIR))
                          if f.endswith(".onnx")), None) if os.path.isdir(SPEAKER_DIR) else None
        if not spk_model:
            sys.exit(f"Speaker model not found in {SPEAKER_DIR} (use --no-speakers to skip)")

    print(f"Loading model: {os.path.basename(model_dir)} ...", flush=True)
    # Leave some cores for speaker separation, which runs at the same time.
    asr_threads = max(2, (os.cpu_count() or 4) - (4 if spk_model else 0))
    model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=asr_threads)

    for path in opts["files"]:
        if not os.path.isfile(path):
            print(f"File not found: {path}")
            continue
        print(f"\n=== {path}", flush=True)
        t0 = time.time()
        audio = decode_audio(path, sampling_rate=16000)

        with ThreadPoolExecutor(1) as pool:
            diar = pool.submit(speakers.diarize, audio, spk_model, opts["num"]) if spk_model else None
            segments, info = model.transcribe(
                audio,
                language="he",          # Hebrew; English terms inside are kept as spoken
                beam_size=1,            # beam 1 was faster and more accurate in local tests
                vad_filter=True,        # skip silence
                condition_on_previous_text=False,
                word_timestamps=bool(spk_model),
            )
            if spk_model:
                words = []
                for s in segments:
                    print(f"  [{fmt(s.start)}] {s.text.strip()}", flush=True)
                    words += [{"start": w.start, "end": w.end, "word": w.word} for w in (s.words or [])] or \
                             [{"start": s.start, "end": s.end, "word": " " + s.text}]
                print("  ... separating speakers", flush=True)
                segs = diar.result()
                lines = speakers.attach(words, segs)
                n = len({l["speaker"] for l in lines if l["speaker"] is not None})
                out = [f"[{fmt(l['start'])} - {fmt(l['end'])}] "
                       f"{'דובר ' + str(l['speaker']) if l['speaker'] else 'דובר ?'}: {l['text']}" for l in lines]
                header = f"מספר דוברים: {n}"
            else:
                out = []
                for s in segments:
                    line = f"[{fmt(s.start)} - {fmt(s.end)}] {s.text.strip()}"
                    print(line, flush=True)
                    out.append(line)
                header = None

        out_path = os.path.splitext(path)[0] + ".transcript.txt"
        with open(out_path, "w", encoding="utf-8-sig") as f:
            if header:
                f.write(header + "\n\n")
            f.write("\n".join(out) + "\n")
        if header:
            print("\n" + header)
            print("\n".join(out))
        print(f"\nDone in {time.time() - t0:.0f}s ({info.duration:.0f}s of audio). Saved: {out_path}")


if __name__ == "__main__":
    main()
