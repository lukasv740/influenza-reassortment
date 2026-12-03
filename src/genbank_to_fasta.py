"""
Converts given influenza A Genbank file into ordered Fasta file with all segments names and correct order.
Run by python src/genbank_to_fast.py <file1> <file2>
"""

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from pathlib import Path
import argparse

SEGMENT_ORDER = ["1_PB2","2_PB1","3_PA","4_HA","5_NP","6_NA","7_M","8_NS"]

def genbank_to_fasta(input_file: Path, output_file: Path):
    print(f"Extracting Fasta from: {input_file}")
    records = {}

    for rec in SeqIO.parse(input_file, "genbank"):
        full_seq = str(rec.seq).upper()
        segment_num = None

        for feat in rec.features:
            if feat.type == "source":
                segment_num = feat.qualifiers.get("segment", ["NA"])[0]
                break
        
        # Error handling
        if segment_num is None or segment_num == "NA":
            raise ValueError(f"Missing segment annotation: {input_file}")

        seg_name = SEGMENT_ORDER[int(segment_num)-1]

        # Create SeqRecord object into dictionaries
        records[seg_name] = SeqRecord(
            Seq(full_seq),
            id = seg_name,
            description = ""
        )

    ordered_records = [
        records[name] for name in SEGMENT_ORDER if name in records
    ]

    SeqIO.write(ordered_records, output_file, "fasta")

    print(f"Saved in: {output_file}")
    
def main():
    parser = argparse.ArgumentParser(
        description = "Convert influenza GenBank files to Fasta"
    )

    parser.add_argument(
        "input_files",
        type = Path,
        nargs = "+",
        help = "One or more GenBank files to convert"
    )

    args = parser.parse_args()

    for input_file in args.input_files:

        # Generates output files in the same dir
        output_file = input_file.with_name(
            f"{input_file.stem}_segments.fasta"
        )

        genbank_to_fasta(input_file, output_file)

if __name__ == "__main__":
    main()