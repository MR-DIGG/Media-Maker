"""Resumable downloads for model files (Hugging Face resolve URLs, plain HTTP)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import requests

from .registry import ModelFile

ProgressCb = Callable[[int, int, float], None]   # done_bytes, total_bytes, bytes_per_sec
CHUNK = 8 * 1024 * 1024


class DownloadError(RuntimeError):
    pass


def download(url: str, dest: Path, token: str = "", on_progress: ProgressCb | None = None, retries: int = 5) -> Path:
    """Download `url` to `dest` with resume (.part file + Range header). Returns dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "MediaMaker/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    attempt = 0
    while True:
        attempt += 1
        have = part.stat().st_size if part.exists() else 0
        h = dict(headers)
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=h, stream=True, timeout=(30, 120), allow_redirects=True) as r:
                if r.status_code in (401, 403):
                    raise DownloadError(
                        f"HTTP {r.status_code} for {url}\n"
                        "This repo is gated or private: accept the license on huggingface.co, create a read token at "
                        "https://huggingface.co/settings/tokens and put it in settings.yaml as hf_token (or set HF_TOKEN).")
                if r.status_code == 416:          # range not satisfiable -> already complete
                    break
                if r.status_code == 200 and have:  # server ignored Range -> restart
                    have = 0
                    part.unlink(missing_ok=True)
                elif r.status_code not in (200, 206):
                    raise DownloadError(f"HTTP {r.status_code} for {url}")
                total = int(r.headers.get("Content-Length", 0)) + have
                mode = "ab" if have else "wb"
                t0, done, last = time.time(), have, time.time()
                with open(part, mode) as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if on_progress and now - last > 0.5:
                            rate = (done - have) / max(now - t0, 1e-6)
                            on_progress(done, total, rate)
                            last = now
                if on_progress:
                    on_progress(done, total, 0.0)
            break
        except (requests.RequestException, ConnectionError) as e:
            if attempt >= retries:
                raise DownloadError(f"Download failed after {retries} attempts: {e}") from e
            time.sleep(min(2 ** attempt, 30))
    part.replace(dest)
    return dest


def fetch_model_file(mf: ModelFile, token: str = "", on_progress: ProgressCb | None = None) -> Path:
    if mf.exists():
        return mf.path
    if not mf.url:
        raise DownloadError(f"{mf.name} has no download URL — place it manually in models/{mf.dir}/")
    return download(mf.url, mf.path, token=token, on_progress=on_progress)
