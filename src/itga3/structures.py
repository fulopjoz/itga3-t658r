"""Validate the deposited molecular-dynamics input structures."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from Bio.Data.PDBData import protein_letters_3to1

from .checksums import sha256_path

ALLOWED_PDB_RECORDS: Final = {"ATOM", "HETATM", "TER", "CONECT", "END"}
EXPECTED_SHA256: Final = {
    "wt": "15ad95ef43e1078aa9b7a914425c73d9a1862ae72cca650695211529481cc4f6",
    "t658r": "46321cb5f31e655e56034b3e465c02ae729d9ea0ba43e4a0eb7ca96b04b5c93b",
}
UNIPROT_URLS: Final = {
    "ITGA3": "https://www.uniprot.org/uniprotkb/P26006/entry",
    "ITGB1": "https://www.uniprot.org/uniprotkb/P05556/entry",
}
EXPECTED_SEQUENCE_SHA256: Final = {
    "wt_a": "a37c7140afa099fd647eb345d7739128060b631d2cc9348a28f9ce25d07ec9fb",
    "t658r_a": "3621d3640549fbc3d8d7b746c177280bee78ebac1805bcdf34c055b3c3328e57",
    "chain_b": "f0c958cec8754d018b16ee4a0bc64ab1fd6a98d4123c80fb7d4118019fae8df2",
}


@dataclass(frozen=True)
class PdbInventory:
    path: str
    sha256: str
    chain_a_ca: int
    chain_b_ca: int
    residue_658: str
    calcium: int
    magnesium: int
    record_types: tuple[str, ...]


def inventory_pdb(path: Path) -> PdbInventory:
    """Return the publication-relevant residue and metal inventory of a PDB."""
    ca = {"A": 0, "B": 0}
    residue_658 = ""
    calcium = 0
    magnesium = 0
    record_types: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        record_types.add(line[:6].strip())
        if line.startswith("ATOM"):
            chain = line[21].strip()
            if line[12:16].strip() == "CA" and chain in ca:
                ca[chain] += 1
                if chain == "A" and int(line[22:26]) == 658:
                    residue_658 = line[17:20].strip()
        elif line.startswith("HETATM"):
            element = line[76:78].strip().upper()
            residue = line[17:20].strip().upper()
            calcium += int(element == "CA" or residue == "CA")
            magnesium += int(element == "MG" or residue == "MG")
    return PdbInventory(
        path=str(path),
        sha256=sha256_path(path),
        chain_a_ca=ca["A"],
        chain_b_ca=ca["B"],
        residue_658=residue_658,
        calcium=calcium,
        magnesium=magnesium,
        record_types=tuple(sorted(record_types)),
    )


def extract_chain_sequence(path: Path, chain: str) -> str:
    """Extract a protein sequence from one C-alpha record per numbered residue."""
    residues: list[str] = []
    seen: set[tuple[int, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM") or line[21].strip() != chain:
            continue
        if line[12:16].strip() != "CA":
            continue
        key = (int(line[22:26]), line[26].strip())
        if key in seen:
            continue
        seen.add(key)
        residue = line[17:20].strip().upper()
        try:
            residues.append(protein_letters_3to1[residue])
        except KeyError as error:
            raise ValueError(f"unsupported residue {residue} in {path}") from error
    return "".join(residues)


def _sequence_sha256(sequence: str) -> str:
    """Return the SHA-256 digest of an unwrapped protein sequence."""
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def validate_structure_pair(
    wt: Path,
    t658r: Path,
    itga3_sequence: str | None = None,
    itgb1_sequence: str | None = None,
) -> dict[str, object]:
    """Validate residue ranges, mutation identity, and seven-metal inventory."""
    wt_inventory = inventory_pdb(wt)
    mutant_inventory = inventory_pdb(t658r)
    for role, inventory, residue in (
        ("wt", wt_inventory, "THR"),
        ("t658r", mutant_inventory, "ARG"),
    ):
        if inventory.sha256 != EXPECTED_SHA256[role]:
            raise ValueError(f"unexpected checksum for {inventory.path}: {inventory.sha256}")
        unexpected = set(inventory.record_types) - ALLOWED_PDB_RECORDS
        if unexpected:
            raise ValueError(f"metadata records remain in {inventory.path}: {sorted(unexpected)}")
        if (inventory.chain_a_ca, inventory.chain_b_ca) != (991, 728):
            raise ValueError(f"unexpected chain lengths in {inventory.path}: {inventory}")
        if inventory.residue_658 != residue:
            raise ValueError(f"unexpected residue 658 in {inventory.path}: {inventory.residue_658}")
        if inventory.calcium + inventory.magnesium != 7:
            raise ValueError(f"expected seven metals in {inventory.path}: {inventory}")
    wt_a = extract_chain_sequence(wt, "A")
    mutant_a = extract_chain_sequence(t658r, "A")
    wt_b = extract_chain_sequence(wt, "B")
    mutant_b = extract_chain_sequence(t658r, "B")
    observed_sequence_hashes = {
        "wt_a": _sequence_sha256(wt_a),
        "t658r_a": _sequence_sha256(mutant_a),
        "wt_b": _sequence_sha256(wt_b),
        "t658r_b": _sequence_sha256(mutant_b),
    }
    if observed_sequence_hashes["wt_a"] != EXPECTED_SEQUENCE_SHA256["wt_a"]:
        raise ValueError("WT chain A does not match UniProt P26006 residues 1-991")
    if observed_sequence_hashes["t658r_a"] != EXPECTED_SEQUENCE_SHA256["t658r_a"]:
        raise ValueError("T658R chain A does not match P26006 residues 1-991 with T658R")
    for key in ("wt_b", "t658r_b"):
        if observed_sequence_hashes[key] != EXPECTED_SEQUENCE_SHA256["chain_b"]:
            raise ValueError("chain B does not match UniProt P05556 residues 1-728")
    if itga3_sequence is not None and itgb1_sequence is not None:
        chain_b = itgb1_sequence[:728]
        expected_mutant = itga3_sequence[:657] + "R" + itga3_sequence[658:991]
        if wt_a != itga3_sequence[:991]:
            raise ValueError("WT chain A does not match UniProt P26006 residues 1-991")
        if mutant_a != expected_mutant:
            raise ValueError("T658R chain A does not match P26006 residues 1-991 with T658R")
        if wt_b != chain_b:
            raise ValueError("WT chain B does not match UniProt P05556 residues 1-728")
        if mutant_b != chain_b:
            raise ValueError("T658R chain B does not match UniProt P05556 residues 1-728")
    return {
        "wt": asdict(wt_inventory),
        "t658r": asdict(mutant_inventory),
        "uniprot": UNIPROT_URLS,
        "sequence_sha256": observed_sequence_hashes,
    }
