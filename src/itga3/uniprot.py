"""Read the UniProt sequences used for structure validation."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

UNIPROT_FASTA_URL = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"


def parse_fasta(text: str) -> str:
    """Parse one protein FASTA record into an unwrapped sequence."""
    sequence = "".join(
        line.strip() for line in text.splitlines() if line.strip() and not line.startswith(">")
    )
    if not sequence or not sequence.isalpha():
        raise ValueError("FASTA did not contain one valid protein sequence")
    return sequence.upper()


def read_cached_sequence(accession: str, cache_dir: Path) -> str | None:
    """Read a cached FASTA sequence, returning ``None`` when it is absent."""
    path = cache_dir / f"{accession}.fasta"
    if not path.is_file():
        return None
    return parse_fasta(path.read_text(encoding="utf-8"))


def fetch_sequence(accession: str, cache_dir: Path | None = None) -> str:
    """Fetch a UniProt sequence, optionally storing or using a local cache."""
    if cache_dir is not None:
        cached = read_cached_sequence(accession, cache_dir)
        if cached is not None:
            return cached
    request = urllib.request.Request(
        UNIPROT_FASTA_URL.format(accession=accession),
        headers={"User-Agent": "itga3-t658r/0.1"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode("utf-8")
    sequence = parse_fasta(text)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{accession}.fasta").write_text(text, encoding="utf-8")
    return sequence


def sequence_sha256(sequence: str) -> str:
    """Return the SHA-256 digest of an unwrapped amino-acid sequence."""
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()
