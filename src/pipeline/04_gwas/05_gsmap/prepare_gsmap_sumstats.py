#!/usr/bin/env python

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import gzip
from pathlib import Path

import pandas as pd

BASE = Path(f"{HOCA_DATA}/scDRS/analyses/gsmap_warner_salivary_dfss")
SC_DRS = Path(f"{HOCA_DATA}/scDRS")
BIM = Path(HOCA_DATA) / "resources" / "magma_grch37" / "g1000_eur.bim"
OUTDIR = BASE / "inputs/gwas"
TMPDIR = BASE / "tmp/prepare_sumstats"

def build_coord_map() -> dict[str, str]:
    mapping_path = TMPDIR / "g1000_coord_to_rsid.tsv.gz"
    if mapping_path.exists():
        mapping: dict[str, str] = {}
        with gzip.open(mapping_path, "rt") as handle:
            for line in handle:
                coord, rsid = line.rstrip("\n").split("\t")
                mapping.setdefault(coord, rsid)
        return mapping

    mapping = {}
    with BIM.open() as handle:
        for line in handle:
            chrom, rsid, _cm, pos, *_ = line.rstrip("\n").split()
            if rsid.startswith("rs"):
                mapping.setdefault(f"{chrom}:{pos}", rsid)
    with gzip.open(mapping_path, "wt") as out:
        for coord, rsid in sorted(mapping.items()):
            out.write(f"{coord}\t{rsid}\n")
    return mapping

def write_outputs(rows: list[dict[str, object]], trait: str, raw_n: int, valid_n: int, source: Path) -> None:
    full = OUTDIR / f"{trait}.gsmap.full.tsv.gz"
    minimal = OUTDIR / f"{trait}.gsmap.sumstats.gz"
    qc = OUTDIR / f"{trait}.gsmap.qc.tsv"
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No mapped rows for {trait}")
    df = df.drop_duplicates("SNP", keep="first").sort_values("SNP")
    full_cols = ["SNP", "A1", "A2", "Z", "N", "P", "MarkerName"]
    df[full_cols].to_csv(full, sep="\t", index=False, compression="gzip")
    df[["SNP", "A1", "A2", "Z", "N"]].to_csv(minimal, sep="\t", index=False, compression="gzip")
    with qc.open("w") as out:
        out.write("metric\tvalue\n")
        out.write(f"raw_gwas_rows\t{raw_n}\n")
        out.write(f"valid_rows_with_z_n_p\t{valid_n}\n")
        out.write(f"mapped_unique_rsid_rows\t{len(df)}\n")
        out.write(f"gwas_input\t{source}\n")
        out.write(f"bim_reference\t{BIM}\n")
        out.write(f"full_output\t{full}\n")
        out.write(f"gsmap_sumstats_output\t{minimal}\n")
    print(f"[{trait}] wrote {minimal} with {len(df):,} mapped rsIDs")

def prepare_dfss(coord_to_rsid: dict[str, str]) -> None:
    trait = "glide_dfss_eur"
    source = SC_DRS / "glide_ukb/glide_ukb/summary_statistics/single_trait/GLIDE/Autosomal/DFSS/All_EUR/EUR_DFSS_incl_HCHSSOL.txt"
    raw_n = 0
    valid_n = 0
    rows = []
    with source.open() as handle:
        header = next(handle).rstrip("\n").split("\t")
        idx = {name: i for i, name in enumerate(header)}
        for line in handle:
            raw_n += 1
            fields = line.rstrip("\n").split("\t")
            marker = fields[idx["MarkerName"]]
            beta = float(fields[idx["Effect"]])
            se = float(fields[idx["StdErr"]])
            p = float(fields[idx["P-value"]])
            n = float(fields[idx["N"]])
            if not marker or se <= 0 or n <= 0 or not (0 < p <= 1):
                continue
            valid_n += 1
            rsid = coord_to_rsid.get(marker)
            if not rsid:
                continue
            rows.append(
                {
                    "SNP": rsid,
                    "A1": fields[idx["Allele1"]].upper(),
                    "A2": fields[idx["Allele2"]].upper(),
                    "Z": beta / se,
                    "N": n,
                    "P": p,
                    "MarkerName": marker,
                }
            )
    write_outputs(rows, trait, raw_n, valid_n, source)

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    TMPDIR.mkdir(parents=True, exist_ok=True)
    coord_to_rsid = build_coord_map()
    prepare_dfss(coord_to_rsid)

if __name__ == "__main__":
    main()
