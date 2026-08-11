"""Fetch and extract AlphaMissense predictions for ITGA3."""

from __future__ import annotations

import csv
import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path

UNIPROT_ACCESSION = "P26006"
PRIMARY_URL = "https://alphafold.ebi.ac.uk/files/AF-P26006-F1-aa-substitutions.csv"


@dataclass(frozen=True)
class AlphaMissensePrediction:
    protein_variant: str
    pathogenicity: float
    classification: str


def _dialect(path: Path) -> csv.Dialect:
    sample = path.read_text(encoding="utf-8")[:4096]
    return csv.Sniffer().sniff(sample, delimiters=",\t")


def read_predictions(path: Path) -> list[dict[str, str]]:
    """Read an AlphaMissense CSV or TSV without altering calibrated classes."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, dialect=_dialect(path)))


def extract_variant(path: Path, variant: str = "T658R") -> AlphaMissensePrediction:
    """Extract one protein variant from a per-protein AlphaMissense table."""
    for row in read_predictions(path):
        if row.get("protein_variant") == variant:
            return AlphaMissensePrediction(
                protein_variant=variant,
                pathogenicity=float(row["am_pathogenicity"]),
                classification=row["am_class"],
            )
    raise ValueError(f"{variant} not found in {path}")


def fetch_itga3(output: Path) -> int:
    """Download the small AlphaFold-EBI per-protein prediction table as TSV."""
    request = urllib.request.Request(PRIMARY_URL, headers={"User-Agent": "itga3-t658r/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        text = response.read().decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerows(rows)
    return max(0, len(rows) - 1)
