"""Fetch every external source listed in README §2.4.

Four components, each independently selectable:

    zenodo      PDNA-* raw sequences + released ProtT5 features (record 10215073)
    uniprot     distillation corpus FASTA (REST API, release pinned in manifest)
    aaindex     AAindex1 flat file (GenomeNet)
    embeddings  PLM encoder checkpoints from the HF hub (choose which, see below)

Usage
-----
    python -m src.download --list                       # show sources, no network
    python -m src.download --all                        # everything
    python -m src.download --embeddings esm2-8m         # one encoder only
    python -m src.download --only zenodo uniprot        # skip the encoders
    python -m src.download --all --embeddings none      # data, no encoders

Every Zenodo file is MD5-verified against the checksum the Zenodo API reports
(README §7: these downloads have truncated silently). A partial file is written
as ``<name>.part`` and only renamed once the hash matches, so an interrupted run
never leaves a plausible-looking truncated file behind. Re-running is cheap:
anything already present and verified is skipped unless ``--force`` is given.

What was fetched, when, and with which revision is appended to
``data/download_manifest.json``. Pin from that file; do not pin from memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

try:
    import requests
except ImportError:  # pragma: no cover - dependency hint
    sys.exit("download.py needs `requests`: pip install requests")


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

DATA_DIR = Path(os.environ.get("PROJECT_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))

ZENODO_RECORD = "10215073"
ZENODO_API = "https://zenodo.org/api/records/{record}"

UNIPROT_STREAM = "https://rest.uniprot.org/uniprotkb/stream"
UNIPROT_QUERY = "reviewed:true AND go:0003677 AND length:[50 TO 1000]"

AAINDEX_URL = "https://www.genome.jp/ftp/db/community/aaindex/aaindex1"


@dataclass(frozen=True)
class Encoder:
    """One PLM checkpoint on the HF hub."""

    key: str
    repo_id: str
    note: str
    approx_gb: float
    # Pin this once a run is reproduced: the resolved commit is written to the
    # manifest on every download, so copy it from there rather than guessing.
    revision: str = "main"
    allow_patterns: tuple[str, ...] = field(
        default=(
            "*.json",
            "*.txt",
            "*.model",
            "*.safetensors",
        )
    )
    # Some repos never published safetensors. Fetch pytorch_model.bin and convert
    # it locally, because transformers 5.x will not load a .bin under torch >= 2.5
    # (CVE-2025-32434). The .bin is deleted once the conversion succeeds.
    convert_bin: bool = False


ENCODERS: dict[str, Encoder] = {
    "prott5": Encoder(
        key="prott5",
        repo_id="Rostlab/prot_t5_xl_half_uniref50-enc",
        note="teacher encoder; what the released Zenodo features were computed with",
        approx_gb=2.3,
        convert_bin=True,  # this repo ships pytorch_model.bin only
    ),
    "esm2-8m": Encoder(
        key="esm2-8m",
        repo_id="facebook/esm2_t6_8M_UR50D",
        note="the decisive baseline (README §3)",
        approx_gb=0.03,
    ),
    "esm2-35m": Encoder(
        key="esm2-35m",
        repo_id="facebook/esm2_t12_35M_UR50D",
        note="larger ESM-2 baseline",
        approx_gb=0.15,
    ),
}

COMPONENTS = ("zenodo", "uniprot", "aaindex", "embeddings")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} GB"


def _md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "dnabind-research-script/1.0 (+python-requests)"})
    return s


def stream_to_file(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    expected_size: int | None = None,
    params: dict | None = None,
    force: bool = False,
    retries: int = 3,
) -> dict:
    """Download ``url`` to ``dest``, verifying MD5 when one is known.

    Returns a manifest entry. Raises RuntimeError if the hash never matches.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        if expected_md5 is None:
            _log(f"skip {dest.name} (present; no checksum published to verify against)")
            return {"path": str(dest), "bytes": dest.stat().st_size, "status": "skipped"}
        actual = _md5_of(dest)
        if actual == expected_md5:
            _log(f"skip {dest.name} (present, MD5 ok)")
            return {"path": str(dest), "bytes": dest.stat().st_size, "md5": actual, "status": "skipped"}
        _log(f"re-fetch {dest.name}: MD5 mismatch on the existing file")

    part = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            with session.get(url, params=params, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                total = expected_size or int(r.headers.get("Content-Length") or 0)
                headers = dict(r.headers)
                h = hashlib.md5()
                written = 0
                tick = time.monotonic()
                with part.open("wb") as fh:
                    for block in r.iter_content(chunk_size=1 << 20):
                        if not block:
                            continue
                        fh.write(block)
                        h.update(block)
                        written += len(block)
                        if time.monotonic() - tick > 5:
                            pct = f" ({100 * written / total:.0f}%)" if total else ""
                            _log(f"  {dest.name}: {_human(written)}{pct}")
                            tick = time.monotonic()

            digest = h.hexdigest()
            if expected_size and written != expected_size:
                raise RuntimeError(
                    f"truncated: got {written} bytes, expected {expected_size}"
                )
            if expected_md5 and digest != expected_md5:
                raise RuntimeError(f"MD5 mismatch: got {digest}, expected {expected_md5}")

            part.replace(dest)
            _log(f"ok   {dest.name} ({_human(written)})")
            return {
                "path": str(dest),
                "url": url,
                "bytes": written,
                "md5": digest,
                "md5_verified": bool(expected_md5),
                "status": "downloaded",
                "response_headers": {
                    k: headers[k] for k in headers if k.lower().startswith("x-uniprot")
                },
            }
        except Exception as exc:  # network, truncation, hash mismatch
            last_error = exc
            part.unlink(missing_ok=True)
            if attempt < retries:
                wait = 2**attempt
                _log(f"  {dest.name}: {exc} — retry {attempt + 1}/{retries} in {wait}s")
                time.sleep(wait)

    raise RuntimeError(f"failed to download {url}: {last_error}")


# --------------------------------------------------------------------------
# Layout: one folder per dataset we actually use
# --------------------------------------------------------------------------

# The release ships everything in one flat namespace under inconsistent names
# (`PDNA_TEST_sequence.txt` vs `pdna316_seq.txt`, `.gz` that are really pickles).
# The three datasets README §2.1 selects get their own folder and uniform names;
# everything else in the record is moved to `other/` untouched.
PDNA_LAYOUT: dict[str, dict[str, str]] = {
    "pdna543": {
        "PDNA543_seq.txt": "sequences.fasta",
        "pdna543_label.pkl.gz": "labels.pkl.gz",
        "PDNA543_label.txt": "labels.txt",
        "LLM_features_pdna543.pkl.gz": "features.pkl.gz",
    },
    "pdna41": {
        "PDNA_TEST_sequence.txt": "sequences.fasta",
        "pdnatest_label.pkl.gz": "labels.pkl.gz",
        "PDNA-TEST_label.txt": "labels.txt",
        "LLM_features_pdna_test.gz": "features.pkl.gz",
    },
    "pdna316": {
        "pdna316_seq.txt": "sequences.fasta",
        "pdna316_label.pkl.gz": "labels.pkl.gz",
        "pdna316_label.txt": "labels.txt",
        "LLM_features_pdna316.gz": "features.pkl.gz",
    },
}


def organize_pdna(out: Path, *, dry_run: bool = False) -> dict:
    """Sort the flat Zenodo download into one folder per dataset.

    Idempotent: files already in place are left alone, so this is safe to re-run
    and safe to call after a partial download. Nothing is deleted.
    """
    moved: dict[str, list[str]] = {}
    claimed = {src for files in PDNA_LAYOUT.values() for src in files}

    for folder, files in PDNA_LAYOUT.items():
        for src, canonical in files.items():
            source = out / src
            target = out / folder / canonical
            if target.exists():
                continue
            if not source.exists():
                continue
            if dry_run:
                _log(f"  would move {src} -> {folder}/{canonical}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)
            moved.setdefault(folder, []).append(f"{src} -> {canonical}")
            _log(f"  {folder}/{canonical}  <- {src}")

    # everything else in the record: kept, just out of the way
    leftovers = [p for p in out.glob("*") if p.is_file() and p.name not in claimed]
    if leftovers and not dry_run:
        (out / "other").mkdir(exist_ok=True)
        for p in leftovers:
            p.replace(out / "other" / p.name)
        moved["other"] = [p.name for p in leftovers]
        _log(f"  other/  <- {len(leftovers)} files not used by this project")

    return moved


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------


def fetch_zenodo(session: requests.Session, out: Path, *, force: bool, dry_run: bool) -> dict:
    """PDNA-* raw data + released ProtT5 features. MD5 from the Zenodo API."""
    _log(f"zenodo record {ZENODO_RECORD}")
    meta = session.get(ZENODO_API.format(record=ZENODO_RECORD), timeout=60)
    meta.raise_for_status()
    record = meta.json()
    files = record.get("files", [])
    total = sum(f.get("size", 0) for f in files)
    _log(f"  {len(files)} files, {_human(total)} total")

    if dry_run:
        for f in files:
            _log(f"  would fetch {f['key']} ({_human(f.get('size', 0))})")
        return {"record": ZENODO_RECORD, "files": [f["key"] for f in files], "status": "dry-run"}

    # where organize_pdna() would have put each file, so an already-sorted
    # download is not fetched a second time into the flat directory
    organized = {
        src: out / folder / canonical
        for folder, mapping in PDNA_LAYOUT.items()
        for src, canonical in mapping.items()
    }

    entries = []
    for f in files:
        checksum = f.get("checksum", "")
        md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        if md5 is None:
            _log(f"  warning: no MD5 published for {f['key']}; size-checked only")
        dest = out / f["key"]
        settled = organized.get(f["key"]) or (out / "other" / f["key"])
        if settled.exists() and not dest.exists() and not force:
            dest = settled  # already sorted; verify in place rather than re-fetch
        entries.append(
            stream_to_file(
                session,
                f["links"]["self"],
                dest,
                expected_md5=md5,
                expected_size=f.get("size"),
                force=force,
            )
        )

    layout = organize_pdna(out, dry_run=dry_run)

    return {
        "record": ZENODO_RECORD,
        "doi": record.get("doi"),
        "version": record.get("metadata", {}).get("version"),
        "layout": layout,
        "files": entries,
    }


def fetch_uniprot(session: requests.Session, out: Path, *, force: bool, dry_run: bool) -> dict:
    """Distillation corpus: reviewed DNA-binding entries, 50-1000 aa, as FASTA."""
    dest = out / "uniprot_go0003677_reviewed_50-1000.fasta.gz"
    _log(f"uniprot stream -> {dest.name}")
    if dry_run:
        _log(f"  would query: {UNIPROT_QUERY}")
        return {"query": UNIPROT_QUERY, "status": "dry-run"}

    entry = stream_to_file(
        session,
        UNIPROT_STREAM,
        dest,
        params={"query": UNIPROT_QUERY, "format": "fasta", "compressed": "true"},
        force=force,
    )
    release = entry.get("response_headers", {})
    pinned = release.get("X-UniProt-Release") or release.get("x-uniprot-release")
    if pinned:
        _log(f"  UniProt release {pinned} — record this in the paper")
    else:
        _log("  warning: no X-UniProt-Release header returned; release not pinned")
    entry["query"] = UNIPROT_QUERY
    entry["uniprot_release"] = pinned
    return entry


def fetch_aaindex(session: requests.Session, out: Path, *, force: bool, dry_run: bool) -> dict:
    """AAindex1 flat file. Parse it at featurize time; never hardcode the scales."""
    dest = out / "aaindex1"
    _log(f"aaindex1 -> {dest.name}")
    if dry_run:
        _log(f"  would fetch {AAINDEX_URL}")
        return {"url": AAINDEX_URL, "status": "dry-run"}
    return stream_to_file(session, AAINDEX_URL, dest, force=force)


def fetch_encoders(
    which: Sequence[str], out: Path, *, force: bool, dry_run: bool
) -> dict:
    """Snapshot the selected PLM checkpoints from the HF hub.

    safetensors only: `transformers` 5.x refuses `pytorch_model.bin` under
    torch >= 2.5 (CVE-2025-32434), see README §7.
    """
    if not which:
        _log("embeddings: none selected")
        return {"selected": [], "models": {}}

    if dry_run:
        for key in which:
            enc = ENCODERS[key]
            _log(f"  would snapshot {enc.repo_id}@{enc.revision} (~{enc.approx_gb} GB)")
        return {"selected": list(which), "status": "dry-run"}

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit(
            "embedding download needs `huggingface_hub`: pip install huggingface_hub\n"
            "(or run with --embeddings none / --only zenodo uniprot aaindex)"
        )

    results = {}
    for key in which:
        enc = ENCODERS[key]
        target = out / key
        _log(f"hf  {enc.repo_id}@{enc.revision} -> {target}")
        path = snapshot_download(
            repo_id=enc.repo_id,
            revision=enc.revision,
            local_dir=str(target),
            allow_patterns=list(enc.allow_patterns),
            force_download=force,
        )
        weights = sorted(p.name for p in Path(path).glob("*.safetensors"))
        if not weights and enc.convert_bin:
            convert_bin_to_safetensors(enc, Path(path))
            weights = sorted(p.name for p in Path(path).glob("*.safetensors"))
        if not weights:
            raise RuntimeError(
                f"{enc.repo_id} produced no usable weights in {target}. The repo ships "
                "no .safetensors, and conversion is not enabled for it. transformers 5.x "
                "will not load a .bin under torch >= 2.5 (README §7), so this encoder "
                "cannot be used as downloaded."
            )
        commit = _resolve_commit(enc.repo_id, enc.revision)
        if commit:
            _log(f"  commit {commit} — pin this")
        results[key] = {
            "repo_id": enc.repo_id,
            "revision": enc.revision,
            "commit": commit,
            "path": str(target),
            "weight_files": weights,
            "bytes": sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()),
        }
    return {"selected": list(which), "models": results}


def convert_bin_to_safetensors(enc: Encoder, target: Path) -> Path:
    """Fetch ``pytorch_model.bin`` for ``enc`` and rewrite it as safetensors.

    ``torch.load(weights_only=True)`` reads only tensor data, so the pickle is
    never executed — that restriction is what makes handling the .bin acceptable
    at all. The .bin is removed once the conversion is written, so the encoder
    directory ends up looking like any other.
    """
    from huggingface_hub import hf_hub_download
    import torch
    from safetensors.torch import save_file

    _log(f"  no safetensors in {enc.repo_id}; fetching pytorch_model.bin to convert")
    bin_path = Path(
        hf_hub_download(
            repo_id=enc.repo_id,
            filename="pytorch_model.bin",
            revision=enc.revision,
            local_dir=str(target),
        )
    )
    _log(f"  loading {_human(bin_path.stat().st_size)} state dict (weights_only)")
    state = torch.load(bin_path, map_location="cpu", weights_only=True)

    tensors: dict[str, torch.Tensor] = {}
    seen: dict[tuple, str] = {}
    shared: list[str] = []
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            _log(f"  skipping non-tensor entry {name!r} ({type(value).__name__})")
            continue
        # safetensors rejects tensors that share storage; clone the duplicates
        # (T5 ties the embedding matrix across `shared` and `encoder.embed_tokens`)
        fingerprint = (value.data_ptr(), value.shape, value.stride())
        if value.data_ptr() and fingerprint in seen:
            shared.append(f"{name} == {seen[fingerprint]}")
            tensors[name] = value.clone()
        else:
            seen[fingerprint] = name
            tensors[name] = value.contiguous()

    if shared:
        _log(f"  cloned {len(shared)} tied tensor(s): {', '.join(shared[:3])}")

    out_path = target / "model.safetensors"
    save_file(tensors, str(out_path), metadata={"format": "pt"})
    _log(f"  wrote {out_path.name} ({_human(out_path.stat().st_size)}) from {len(tensors)} tensors")

    bin_path.unlink()
    _log("  removed pytorch_model.bin")
    return out_path


def _resolve_commit(repo_id: str, revision: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo_id, revision=revision).sha
    except Exception:
        return None


# --------------------------------------------------------------------------
# Manifest + CLI
# --------------------------------------------------------------------------


def write_manifest(data_dir: Path, payload: dict) -> Path:
    path = data_dir / "download_manifest.json"
    history = []
    if path.exists():
        try:
            history = json.loads(path.read_text())
            if isinstance(history, dict):
                history = [history]
        except json.JSONDecodeError:
            shutil.copy(path, path.with_suffix(".json.corrupt"))
    history.append(payload)
    path.write_text(json.dumps(history, indent=2))
    return path


def print_registry() -> None:
    print("Sources (README §2.4)\n")
    print(f"  zenodo      record {ZENODO_RECORD} — PDNA-* raw + released ProtT5 features")
    print(f"  uniprot     {UNIPROT_QUERY}")
    print(f"  aaindex     {AAINDEX_URL}")
    print("  embeddings  PLM encoders, select with --embeddings:\n")
    for key, enc in ENCODERS.items():
        print(f"      {key:<10} {enc.repo_id:<46} ~{enc.approx_gb:>4} GB  {enc.note}")
    print("\n      all | none  also accepted")


def resolve_embeddings(arg: Sequence[str] | None, *, components: Iterable[str]) -> list[str]:
    if "embeddings" not in components:
        return []
    if arg is None:
        return list(ENCODERS)  # --all implies every encoder
    keys: list[str] = []
    for item in arg:
        item = item.lower()
        if item == "none":
            return []
        if item == "all":
            keys = list(ENCODERS)
            continue
        if item not in ENCODERS:
            sys.exit(
                f"unknown embedding {item!r}. Choose from: "
                + ", ".join([*ENCODERS, "all", "none"])
            )
        if item not in keys:
            keys.append(item)
    return keys


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m src.download",
        description="Download the external sources listed in README §2.4.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage\n-----\n", 1)[1],
    )
    p.add_argument("--all", action="store_true", help="fetch every component")
    p.add_argument(
        "--only",
        nargs="+",
        choices=COMPONENTS,
        metavar="COMPONENT",
        help=f"fetch only these: {', '.join(COMPONENTS)}",
    )
    p.add_argument(
        "--embeddings",
        nargs="+",
        metavar="NAME",
        help=f"which encoders: {', '.join(ENCODERS)}, all, none (default: all)",
    )
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help=f"default {DATA_DIR}")
    p.add_argument("--force", action="store_true", help="re-download even if verified")
    p.add_argument("--dry-run", action="store_true", help="show what would be fetched")
    p.add_argument("--list", action="store_true", help="print the registry and exit")
    args = p.parse_args(argv)

    if args.list:
        print_registry()
        return 0

    if args.only:
        components = list(args.only)
    elif args.all:
        components = list(COMPONENTS)
    elif args.embeddings:
        components = ["embeddings"]
    else:
        p.error("nothing selected: pass --all, --only COMPONENT..., or --embeddings NAME...")

    encoders = resolve_embeddings(args.embeddings, components=components)

    data_dir: Path = args.data_dir
    _log(f"data dir {data_dir}")
    _log(f"components: {', '.join(components)}" + (f" (encoders: {', '.join(encoders) or 'none'})"
                                                   if "embeddings" in components else ""))

    session = _session()
    run: dict = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": list(argv if argv is not None else sys.argv[1:]),
        "components": components,
        "python": sys.version.split()[0],
    }

    opts = {"force": args.force, "dry_run": args.dry_run}
    if "zenodo" in components:
        run["zenodo"] = fetch_zenodo(session, data_dir / "raw" / "pdna", **opts)
    if "uniprot" in components:
        run["uniprot"] = fetch_uniprot(session, data_dir / "raw" / "uniprot", **opts)
    if "aaindex" in components:
        run["aaindex"] = fetch_aaindex(session, data_dir / "raw" / "aaindex", **opts)
    if "embeddings" in components:
        run["embeddings"] = fetch_encoders(encoders, data_dir / "encoders", **opts)

    run["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if args.dry_run:
        _log("dry run; manifest not written")
        return 0

    manifest = write_manifest(data_dir, run)
    _log(f"manifest {manifest}")
    _log("next: python -m src.datasets --verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
