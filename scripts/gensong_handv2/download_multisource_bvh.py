#!/usr/bin/env python3
"""Resilient multi-source public human motion BVH downloader.

Uses persistent HTTP keep-alive sessions (avoiding proxy TLS handshake storms)
to download curated, balanced subsets into ``data/multisource_raw/``:
  1. SnapMoGen (Ericguo5513/SnapMoGen): 180 stratified non-mirrored clips across
     all 8 motion categories via single-CDN HTTP Range requests.
  2. InterAct (leohocs/interact): 75 diverse two-person interactive daily clips
     with full 5-finger hands & wrists (60 joints, 30 Hz).
  3. BEAT (haiyangliu0/BEAT): 60 co-speech gesture clips across 10 speakers &
     diverse emotions with full 5-finger hands & wrists (75 joints, 120 Hz).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import struct
import time
import zlib

import numpy as np
import requests
from requests.adapters import HTTPAdapter

OUT_ROOT = Path("data/multisource_raw")


def _make_session(pool_size: int = 4) -> requests.Session:
  sess = requests.Session()
  adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
  sess.mount("https://", adapter)
  sess.mount("http://", adapter)
  sess.headers.update({"User-Agent": "Mozilla/5.0 (compatible; gensong-mjlab-downloader)"})
  return sess


def _get_bytes(
  sess: requests.Session,
  url: str,
  byte_range: str | None = None,
  timeout: int = 45,
  retries: int = 5,
) -> bytes:
  headers = {"Range": f"bytes={byte_range}"} if byte_range else {}
  last_err: Exception | None = None
  for attempt in range(retries):
    try:
      r = sess.get(url, headers=headers, timeout=timeout, allow_redirects=True)
      if r.status_code in (200, 206):
        return r.content
      last_err = RuntimeError(f"HTTP {r.status_code}")
    except Exception as e:
      last_err = e
    time.sleep(0.5 * (attempt + 1))
  raise RuntimeError(f"Failed GET {url}: {last_err}")


def _download_file(
  sess: requests.Session,
  url: str,
  dst: Path,
  min_bytes: int = 20_000,
  timeout: int = 120,
) -> bool:
  if dst.is_file() and dst.stat().st_size >= min_bytes:
    return True
  dst.parent.mkdir(parents=True, exist_ok=True)
  tmp = dst.with_suffix(dst.suffix + ".part")
  for attempt in range(4):
    try:
      with sess.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
          for chunk in r.iter_content(chunk_size=262_144):
            if chunk:
              f.write(chunk)
      if tmp.is_file() and tmp.stat().st_size >= min_bytes:
        tmp.replace(dst)
        return True
    except Exception:
      time.sleep(0.7 * (attempt + 1))
  if tmp.is_file():
    tmp.unlink(missing_ok=True)
  return False


def download_snapmogen(max_clips: int = 180, workers: int = 4) -> int:
  out_dir = OUT_ROOT / "snapmogen"
  out_dir.mkdir(parents=True, exist_ok=True)
  sess = _make_session(pool_size=workers + 2)
  src_url = "https://huggingface.co/datasets/Ericguo5513/SnapMoGen/resolve/main/renamed_bvhs.zip"

  r_head = sess.head(src_url, allow_redirects=True, timeout=30)
  r_head.raise_for_status()
  cdn_url = r_head.url
  cl = int(r_head.headers.get("Content-Length", "0"))
  if cl <= 0:
    print("[SnapMoGen] Could not resolve Content-Length", flush=True)
    return 0
  print(f"[SnapMoGen] Resolved CDN URL (size={cl / 1e9:.2f} GB)", flush=True)

  tail = _get_bytes(sess, cdn_url, byte_range=f"{cl - 65536}-{cl - 1}")
  pos = tail.rfind(b"PK\x05\x06")
  if pos < 0:
    print("[SnapMoGen] EOCD not found", flush=True)
    return 0
  _, _, _, _, _, cd_size, cd_offset = struct.unpack("<IHHHHII", tail[pos : pos + 20])
  cd = _get_bytes(sess, cdn_url, byte_range=f"{cd_offset}-{cd_offset + cd_size - 1}")

  by_pref: dict[str, list[tuple[str, int, int, int, int]]] = defaultdict(list)
  i = 0
  while i + 46 <= len(cd):
    if cd[i : i + 4] != b"PK\x01\x02":
      break
    method, _, _, _, csz, usz, fn_len, ex_len, cm_len, _, _, _, lfh_off = struct.unpack(
      "<HHHIIIHHHHHII", cd[i + 10 : i + 46]
    )
    fn = cd[i + 46 : i + 46 + fn_len].decode("utf-8", errors="ignore")
    stem = Path(fn).name
    if fn.endswith(".bvh") and usz >= 80_000 and not stem.startswith("m_"):
      pref = stem.split("_")[0]
      by_pref[pref].append((fn, method, csz, usz, lfh_off))
    i += 46 + fn_len + ex_len + cm_len

  selected: list[tuple[str, int, int, int, int]] = []
  n_prefs = max(len(by_pref), 1)
  per_pref = max(1, int(round(max_clips / n_prefs)))
  for pref, items in sorted(by_pref.items()):
    items.sort(key=lambda x: x[0])
    take = min(per_pref, len(items))
    idxs = np.linspace(0, len(items) - 1, take, dtype=int)
    for idx in sorted(set(int(x) for x in idxs)):
      selected.append(items[idx])

  print(
    f"[SnapMoGen] Extracting {len(selected)} stratified clips across "
    f"{ {k: len(v) for k, v in sorted(by_pref.items())} }...",
    flush=True,
  )

  def _fetch_one(entry: tuple[str, int, int, int, int]) -> bool:
    fn, cm, csz, _, off = entry
    dst = out_dir / Path(fn).name
    if dst.is_file() and dst.stat().st_size >= 40_000:
      return True
    try:
      raw = _get_bytes(sess, cdn_url, byte_range=f"{off}-{off + 30 + len(fn) + 512 + csz}")
      if raw[:4] != b"PK\x03\x04":
        return False
      lf_fn_len, lf_ex_len = struct.unpack("<HH", raw[26:30])
      start = 30 + lf_fn_len + lf_ex_len
      payload = raw[start : start + csz]
      bvh_bytes = zlib.decompress(payload, -15) if cm == 8 else payload
      dst.write_bytes(bvh_bytes)
      return len(bvh_bytes) >= 40_000
    except Exception:
      return False

  ok = 0
  with ThreadPoolExecutor(max_workers=workers) as pool:
    futs = [pool.submit(_fetch_one, e) for e in selected]
    for k, fut in enumerate(as_completed(futs), 1):
      if fut.result():
        ok += 1
      if k % 30 == 0 or k == len(futs):
        print(f"  [SnapMoGen] {k}/{len(futs)} done (ok={ok})", flush=True)
  return ok


def download_interact(max_clips: int = 75, workers: int = 4) -> int:
  out_dir = OUT_ROOT / "interact"
  out_dir.mkdir(parents=True, exist_ok=True)
  sess = _make_session(pool_size=workers + 2)
  items = sess.get("https://huggingface.co/api/datasets/leohocs/interact/tree/main/bvhs", timeout=30).json()
  bvhs = sorted(
    [it["path"] for it in items if it.get("path", "").endswith(".bvh") and it.get("size", 0) >= 200_000]
  )
  idxs = np.linspace(0, len(bvhs) - 1, min(max_clips, len(bvhs)), dtype=int)
  tasks = [
    (
      f"https://huggingface.co/datasets/leohocs/interact/resolve/main/{bvhs[int(i)]}",
      out_dir / Path(bvhs[int(i)]).name,
    )
    for i in sorted(set(int(x) for x in idxs))
  ]
  print(f"[InterAct] Downloading {len(tasks)}/{len(bvhs)} BVH clips ({workers} threads)...", flush=True)
  ok = 0
  with ThreadPoolExecutor(max_workers=workers) as pool:
    futs = [pool.submit(_download_file, sess, u, d) for u, d in tasks]
    for k, fut in enumerate(as_completed(futs), 1):
      if fut.result():
        ok += 1
      if k % 15 == 0 or k == len(futs):
        print(f"  [InterAct] {k}/{len(futs)} done (ok={ok})", flush=True)
  return ok


def download_beat(
  speakers: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 15, 18, 22, 26),
  per_speaker: int = 6,
  workers: int = 4,
) -> int:
  out_dir = OUT_ROOT / "beat"
  out_dir.mkdir(parents=True, exist_ok=True)
  sess = _make_session(pool_size=workers + 2)
  tasks: list[tuple[str, Path]] = []

  print(f"[BEAT] Querying {len(speakers)} speakers on haiyangliu0/BEAT...", flush=True)
  for spk in speakers:
    url = f"https://huggingface.co/api/datasets/haiyangliu0/BEAT/tree/main/beat_english_v0.2.1/beat_english_v0.2.1/{spk}"
    try:
      items = sess.get(url, timeout=30).json()
    except Exception as e:
      print(f"  [BEAT] skip speaker {spk}: {e}", flush=True)
      continue
    bvhs = sorted(
      [
        it["path"]
        for it in items
        if it.get("path", "").endswith(".bvh") and 3_000_000 <= it.get("size", 0) <= 28_000_000
      ]
    )
    if not bvhs:
      continue
    idxs = np.linspace(0, len(bvhs) - 1, min(per_speaker, len(bvhs)), dtype=int)
    for idx in sorted(set(int(i) for i in idxs)):
      rel = bvhs[idx]
      dl_url = f"https://huggingface.co/datasets/haiyangliu0/BEAT/resolve/main/{rel}"
      dst = out_dir / Path(rel).name
      tasks.append((dl_url, dst))

  print(f"[BEAT] Downloading {len(tasks)} BVH clips ({workers} threads)...", flush=True)
  ok = 0
  with ThreadPoolExecutor(max_workers=workers) as pool:
    futs = [pool.submit(_download_file, sess, u, d) for u, d in tasks]
    for k, fut in enumerate(as_completed(futs), 1):
      if fut.result():
        ok += 1
      if k % 10 == 0 or k == len(futs):
        print(f"  [BEAT] {k}/{len(futs)} done (ok={ok})", flush=True)
  return ok


def main() -> None:
  t0 = time.perf_counter()
  n_snap = download_snapmogen(max_clips=180, workers=4)
  n_int = download_interact(max_clips=75, workers=4)
  n_beat = download_beat(per_speaker=6, workers=4)
  dt = time.perf_counter() - t0
  print(
    f"\nALL DOWNLOADS COMPLETE in {dt:.1f}s:\n"
    f"  SnapMoGen: {n_snap} BVHs\n"
    f"  InterAct:  {n_int} BVHs\n"
    f"  BEAT:      {n_beat} BVHs\n",
    flush=True,
  )


if __name__ == "__main__":
  main()
