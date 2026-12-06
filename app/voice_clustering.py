"""Speaker separation by voice change: sliding-window voice prints + clustering (CPU, numpy only).

1. Silero VAD (bundled with faster-whisper) finds speech.
2. Inside speech, a WIN_SEC window slides every HOP_SEC and a speaker embedding (voice print) is taken for each window
   (sherpa-onnx SpeakerEmbeddingExtractor, e.g. 3D-Speaker CAM++). A change of voice is found even when the two
   speakers leave no pause between turns.
3. The windows are clustered:
   - Spectral clustering on the cosine-similarity graph, with the number of speakers known or found from the
     eigengap.
   - Then k-means refinement in embedding space.
   - In automatic mode (no speaker count given), clusters whose mean voice prints are more alike than
     merge_threshold are merged. This is what lets a one-person recording (voicemail) come out as one speaker.
4. Labels are smoothed (a short run between two equal labels is absorbed) and turned into segments. Each frame takes
   the label of the window whose centre is closest.
"""
from __future__ import annotations

import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

log = logging.getLogger("pipeline")


def speech_regions(audio: np.ndarray, sr: int, params) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=params.vad_min_silence_ms,
                                                 speech_pad_ms=params.vad_speech_pad_ms), sampling_rate=sr)
    return [(t["start"] / sr, t["end"] / sr) for t in ts]


def windows(regions: list[tuple[float, float]], params) -> list[tuple[float, float]]:
    win, hop = params.win_sec, params.hop_sec
    out = []
    for s, e in regions:
        if e - s < params.min_win_sec:
            continue
        if e - s <= win:
            out.append((s, e))
            continue
        t = s
        while t + win <= e:
            out.append((t, t + win))
            t += hop
        if out[-1][1] < e - hop / 2:
            out.append((e - win, e))
    return out


def embed(extractor, audio: np.ndarray, sr: int, wins: list[tuple[float, float]], workers: int = 1) -> np.ndarray:
    def one(win):
        s, e = win
        st = extractor.create_stream()
        st.accept_waveform(sr, audio[int(s * sr): int(e * sr)])
        st.input_finished()
        v = np.asarray(extractor.compute(st), dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    if workers > 1:
        with ThreadPoolExecutor(min(workers, os.cpu_count() or 1)) as pool:
            vecs = list(pool.map(one, wins))
    else:
        vecs = [one(w) for w in wins]
    return np.stack(vecs) if vecs else np.zeros((0, 1), dtype=np.float32)


def _kmeans_cos(X: np.ndarray, labels: np.ndarray, k: int, iters: int = 20) -> np.ndarray:
    for _ in range(iters):
        C = np.stack([X[labels == j].mean(axis=0) if np.any(labels == j) else X[np.random.default_rng(j).integers(len(X))]
                      for j in range(k)])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        new = np.argmax(X @ C.T, axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


def cluster(X: np.ndarray, num_speakers: int | None, params) -> np.ndarray:
    """Speaker label per window. Spectral clustering costs O(n^3) time and O(n^2) memory, so a long recording is
    clustered from an even sample of its windows; every window then joins its nearest speaker centroid."""
    n, limit = len(X), params.max_cluster_windows
    if n <= limit:
        labels = _spectral(X, num_speakers, params)
    else:
        sample = X[np.unique(np.linspace(0, n - 1, limit).round().astype(int))]
        found = _spectral(sample, num_speakers, params)
        ks = sorted(set(found.tolist()))
        C = np.stack([sample[found == k].mean(axis=0) for k in ks])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        labels = np.array(ks)[np.argmax(X @ C.T, axis=1)]
    return labels if num_speakers else merge_similar(X, labels, params.merge_threshold)


def _spectral(X: np.ndarray, num_speakers: int | None, params) -> np.ndarray:
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=int)
    if num_speakers == 1 or n < 4:
        return np.zeros(n, dtype=int)
    S = np.clip(X @ X.T, -1, 1)
    # keep each row's strongest neighbours (p-pruning), symmetrise
    keep = min(n, max(5, int(params.neighbour_share * n)))
    A = np.zeros_like(S)
    idx = np.argsort(-S, axis=1)[:, :keep]
    rows = np.repeat(np.arange(n), keep)
    A[rows, idx.ravel()] = np.maximum(S[rows, idx.ravel()], 0)
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    d = A.sum(axis=1)
    d[d == 0] = 1e-9
    Dm = 1 / np.sqrt(d)
    L = np.eye(n) - (Dm[:, None] * A * Dm[None, :])
    vals, vecs = np.linalg.eigh(L)
    if num_speakers:
        k = min(num_speakers, n)
    else:
        gaps = np.diff(vals[: params.max_speakers + 1])
        k = int(np.argmax(gaps[1:]) + 2) if len(gaps) > 1 else 1  # at least 2 when the gap says so
        # one speaker when even the best 2-way split is weak
        if vals[1] > params.one_speaker_eigenvalue:
            k = 1
    if k <= 1:
        return np.zeros(n, dtype=int)
    U = vecs[:, :k]
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    # k-means++-style deterministic init on the spectral embedding
    centers = [int(np.argmax(np.linalg.norm(U - U.mean(axis=0), axis=1)))]
    for _ in range(1, k):
        dist = np.min(np.stack([np.linalg.norm(U - U[c], axis=1) for c in centers]), axis=0)
        centers.append(int(np.argmax(dist)))
    labels = np.argmin(np.stack([np.linalg.norm(U - U[c], axis=1) for c in centers]), axis=0)
    for _ in range(30):
        C = np.stack([U[labels == j].mean(axis=0) if np.any(labels == j) else U[centers[j]] for j in range(k)])
        new = np.argmin(((U[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
    # refine in the original embedding space
    return _kmeans_cos(X, labels, k)


def merge_similar(X: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    """Repeatedly merge the two most similar clusters while their centroid cosine similarity exceeds threshold."""
    labels = labels.copy()
    while True:
        ks = sorted(set(labels.tolist()))
        if len(ks) < 2:
            return labels
        C = np.stack([X[labels == k].mean(axis=0) for k in ks])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        S = C @ C.T
        np.fill_diagonal(S, -1)
        i, j = np.unravel_index(np.argmax(S), S.shape)
        if S[i, j] <= threshold:
            return labels
        labels[labels == ks[j]] = ks[i]


def smooth(labels: np.ndarray, wins: list[tuple[float, float]], params) -> np.ndarray:
    gap = params.smooth_max_gap_sec
    labels = labels.copy()
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(labels):
            j = i
            while j + 1 < len(labels) and labels[j + 1] == labels[i] and wins[j + 1][0] - wins[j][1] < gap:
                j += 1
            dur = wins[j][1] - wins[i][0]
            if 0 < i and j + 1 < len(labels) and labels[i - 1] == labels[j + 1] != labels[i] and dur < params.min_run_sec \
                    and wins[i][0] - wins[i - 1][1] < gap and wins[j + 1][0] - wins[j][1] < gap:
                labels[i: j + 1] = labels[i - 1]
                changed = True
            i = j + 1
    return labels


def to_segments(regions, wins, labels, step: float = 0.05) -> list[dict]:
    """Each speech frame gets the label of the window whose centre is closest (within the same speech region)."""
    if not len(wins):
        return []
    centres = np.array([(s + e) / 2 for s, e in wins])
    segs: list[dict] = []
    for rs, re_ in regions:
        inside = np.where((centres >= rs - 1e-6) & (centres <= re_ + 1e-6))[0]
        if not len(inside):
            # region too short for its own window: nearest window overall
            inside = np.array([int(np.argmin(np.abs(centres - (rs + re_) / 2)))])
        t = rs
        while t < re_:
            te = min(t + step, re_)
            mid = (t + te) / 2
            lab = int(labels[inside[np.argmin(np.abs(centres[inside] - mid))]])
            if segs and segs[-1]["_lab"] == lab and abs(segs[-1]["end"] - t) < 1e-6:
                segs[-1]["end"] = te
            else:
                segs.append({"start": t, "end": te, "_lab": lab})
            t = te
    return segs


def _voice_print_key(audio: np.ndarray, sr: int, params) -> str:
    """Everything the voice prints depend on. Clustering parameters are deliberately not part of it."""
    h = hashlib.sha256(np.ascontiguousarray(audio).tobytes())
    h.update(repr((sr, params.embedding_model, params.win_sec, params.hop_sec, params.min_win_sec,
                   params.vad_min_silence_ms, params.vad_speech_pad_ms)).encode())
    return h.hexdigest()


def voice_prints(audio: np.ndarray, sr: int, params, ctx):
    """(speech regions, windows, voice prints). Cached per recording when ctx.cache_dir is set: separating again
    with another number of speakers then repeats only the clustering."""
    from app.processing.builtin import auto_workers
    from app.services.diarization import load_extractor

    path = ctx.cache_dir / "voice_prints.npz" if ctx.cache_dir else None
    key = _voice_print_key(audio, sr, params) if path else ""
    if path and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as z:
                if str(z["key"]) == key:
                    return [tuple(r) for r in z["regions"].tolist()], [tuple(w) for w in z["wins"].tolist()], z["X"]
        except Exception:  # damaged cache file: compute again
            log.warning("unreadable voice-print cache %s", path, exc_info=True)
    extractor = load_extractor(params.embedding_model, ctx)
    regions = speech_regions(audio, sr, params)
    wins = windows(regions, params)
    ctx.report(0.05, "separating_speakers")
    X = embed(extractor, audio, sr, wins, auto_workers(params.workers, ctx))
    if path:
        tmp = path.with_name(f"voice_prints.{os.getpid()}.tmp.npz")
        try:
            np.savez(tmp, key=key, regions=np.array(regions, dtype=np.float64).reshape(-1, 2),
                     wins=np.array(wins, dtype=np.float64).reshape(-1, 2), X=X)
            os.replace(tmp, path)
        except OSError:
            log.warning("could not store the voice-print cache %s", path, exc_info=True)
    return regions, wins, X


def diarize(audio: np.ndarray, sr: int, params, ctx) -> list[dict]:
    regions, wins, X = voice_prints(audio, sr, params, ctx)
    ctx.report(0.9, "separating_speakers")
    labels = smooth(cluster(X, ctx.num_speakers, params), wins, params) if len(wins) else np.zeros(0, dtype=int)
    segs = to_segments(regions, wins, labels)
    return [{"start": round(s["start"], 3), "end": round(s["end"], 3), "speaker": s["_lab"]} for s in segs]
