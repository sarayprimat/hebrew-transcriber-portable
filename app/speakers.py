"""Speaker separation for the portable transcriber (CPU, offline).

Method and settings are those of hebrew-stt (voice_windows + 3D-Speaker CAM++), evaluated in
hebrew-stt/docs/EVALUATION.md section 6: 0.4 % DER on real Hebrew phone-like calls, speaker count found
automatically in 30/30 calls.
"""
import os
from types import SimpleNamespace

import numpy as np

# Load the full onnxruntime (used by the VAD) BEFORE sherpa_onnx: sherpa ships an older onnxruntime.dll (1.17),
# and whichever DLL loads first is used by both. The new one also serves sherpa's older API; the reverse fails.
import onnxruntime  # noqa: F401

import voice_clustering as vc

SR = 16000

# Same values as hebrew-stt VoiceWindowsParams.
PARAMS = SimpleNamespace(
    win_sec=1.5, hop_sec=0.5, min_win_sec=0.5,
    min_run_sec=1.0, smooth_max_gap_sec=0.5,
    max_speakers=6, merge_threshold=0.75, one_speaker_eigenvalue=0.6,
    neighbour_share=0.2, max_cluster_windows=1200,
    vad_min_silence_ms=300, vad_speech_pad_ms=100,
)

MAX_WORD_GAP_SEC = 1.5     # a longer pause starts a new line
FILL_GAP_SEC = 1.0         # a word with no speaker takes its neighbour's speaker within this gap
FRAGMENT_MAX_WORDS = 2     # a run this short ...
FRAGMENT_MAX_SEC = 1.0     # ... and this brief ...
FRAGMENT_MAX_GAP_SEC = 0.3  # ... glued to the same other speaker on both sides is a boundary error


def _auto_cluster(X: np.ndarray) -> np.ndarray:
    """Automatic speaker count. The eigengap can stop one speaker short when four or more people talk (a 4-speaker
    test came out as 3). So also cluster into one group more, then merge every pair of groups whose voices are more
    alike than merge_threshold: a real extra speaker survives the merge, a split of one person does not.
    This is tried only when the eigengap count survived the merge intact; if the merge already removed a group, the
    eigengap over-counted and there is no missing speaker to look for (a 2-speaker call came out as 3 otherwise)."""
    n, limit = len(X), PARAMS.max_cluster_windows
    S = X if n <= limit else X[np.unique(np.linspace(0, n - 1, limit).round().astype(int))]
    base = vc._spectral(S, None, PARAMS)
    k = len(set(base.tolist()))
    found = vc.merge_similar(S, base, PARAMS.merge_threshold)
    if 2 <= k < PARAMS.max_speakers and len(set(found.tolist())) == k and len(S) > k + 1:
        more = vc.merge_similar(S, vc._spectral(S, k + 1, PARAMS), PARAMS.merge_threshold)
        if len(set(more.tolist())) > len(set(found.tolist())):
            found = more
    if S is X:
        return found
    ks = sorted(set(found.tolist()))
    C = np.stack([S[found == j].mean(axis=0) for j in ks])
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    return np.array(ks)[np.argmax(X @ C.T, axis=1)]


def diarize(audio: np.ndarray, model_path: str, num_speakers=None) -> list[dict]:
    """Speaker segments [{start, end, speaker}] with speaker 1 = whoever speaks first."""
    import sherpa_onnx as so

    extractor = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=1))
    regions = vc.speech_regions(audio, SR, PARAMS)
    wins = vc.windows(regions, PARAMS)
    if not wins:
        return []
    X = vc.embed(extractor, audio, SR, wins, workers=min(4, os.cpu_count() or 1))
    labels = vc.cluster(X, num_speakers, PARAMS) if num_speakers else _auto_cluster(X)
    labels = vc.smooth(labels, wins, PARAMS)
    order: dict = {}
    out = []
    for s in sorted(vc.to_segments(regions, wins, labels), key=lambda s: s["start"]):
        spk = order.setdefault(s["_lab"], len(order) + 1)
        out.append({"start": s["start"], "end": s["end"], "speaker": spk})
    return out


def _speaker_for(start, end, segs):
    best, best_ov = None, 0.0
    for s in segs:
        ov = min(end, s["end"]) - max(start, s["start"])
        if ov > best_ov:
            best, best_ov = s["speaker"], ov
    if best is not None:
        return best
    mid = (start + end) / 2
    near = min(segs, key=lambda s: min(abs(mid - s["start"]), abs(mid - s["end"])), default=None)
    if near and min(abs(mid - near["start"]), abs(mid - near["end"])) <= 0.5:
        return near["speaker"]
    return None


def _fill_unassigned(words):
    for i, w in enumerate(words):
        if w["speaker"] is not None:
            continue
        cands = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(words) and words[j]["speaker"] is not None:
                gap = w["start"] - words[j]["end"] if j < i else words[j]["start"] - w["end"]
                if gap <= FILL_GAP_SEC:
                    cands.append((gap, words[j]["speaker"]))
        if cands:
            w["speaker"] = min(cands)[1]


def _absorb_fragments(words):
    runs, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1]["speaker"] == words[i]["speaker"]:
            j += 1
        runs.append((i, j))
        i = j + 1
    for k in range(1, len(runs) - 1):
        (a, b), (_, pb), (na, _) = runs[k], runs[k - 1], runs[k + 1]
        spk, before, after = words[a]["speaker"], words[pb]["speaker"], words[na]["speaker"]
        if before is None or before != after or spk == before:
            continue
        short = (b - a + 1) <= FRAGMENT_MAX_WORDS and words[b]["end"] - words[a]["start"] <= FRAGMENT_MAX_SEC
        glued = words[a]["start"] - words[pb]["end"] <= FRAGMENT_MAX_GAP_SEC and \
            words[na]["start"] - words[b]["end"] <= FRAGMENT_MAX_GAP_SEC
        if short and glued:
            for w in words[a: b + 1]:
                w["speaker"] = before


def attach(words: list[dict], segs: list[dict]) -> list[dict]:
    """words: [{start, end, word}] -> lines [{start, end, speaker, text}], split on speaker change or long pause."""
    for w in words:
        w["speaker"] = _speaker_for(w["start"], w["end"], segs) if segs else None
    if segs:
        _fill_unassigned(words)
        _absorb_fragments(words)
    lines: list[dict] = []
    for w in words:
        cur = lines[-1] if lines else None
        if cur and cur["speaker"] == w["speaker"] and w["start"] - cur["end"] <= MAX_WORD_GAP_SEC:
            cur["words"].append(w["word"])
            cur["end"] = max(cur["end"], w["end"])
        else:
            lines.append({"speaker": w["speaker"], "start": w["start"], "end": w["end"], "words": [w["word"]]})
    return [{"start": l["start"], "end": l["end"], "speaker": l["speaker"],
             "text": " ".join("".join(l["words"]).split())} for l in lines]
