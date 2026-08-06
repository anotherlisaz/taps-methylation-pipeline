#!/usr/bin/env python3
import pysam
import sys
import os
import glob

def get_trinuc_context(ref, chrom, pos_0based):
    """Извлечь тринуклеотидный контекст для цитозина на позиции pos_0based"""
    try:
        # pos_0based — это start из bedGraph (0-based, цитозин)
        # Нужны: pos-1, pos, pos+1 → в 0-based: [pos-1 : pos+2]
        seq = ref.fetch(chrom, pos_0based - 1, pos_0based + 2).upper()
        if len(seq) == 3 and seq[1] == 'C':
            return f"{seq[0]}pCp{seq[2]}"
        else:
            return "NA"
    except Exception:
        return "NA"

def process_bedgraph(ref, bedgraph_file, out_file):
    with open(out_file, 'w') as out:
        with open(bedgraph_file) as f:
            for line in f:
                if line.startswith('track'):
                    out.write(line)  # сохранить заголовок трека
                    continue
                parts = line.strip().split('\t')
                if len(parts) < 4:
                    continue
                chrom, start, end, value = parts[0], int(parts[1]), int(parts[2]), parts[3]
                ctx = get_trinuc_context(ref, chrom, start)
                out.write(f"{chrom}\t{start}\t{end}\t{value}\t{ctx}\n")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python annotate_bedgraph_batch.py <reference.fasta> <folder_with_bedgraph> [output_folder]")
        sys.exit(1)
    
    ref_path = sys.argv[1]
    input_folder = sys.argv[2]
    output_folder = sys.argv[3] if len(sys.argv) > 3 else os.path.join(input_folder, "annotated")
    
    os.makedirs(output_folder, exist_ok=True)
    ref = pysam.FastaFile(ref_path)
    
    bedgraph_files = glob.glob(os.path.join(input_folder, "*.bedGraph"))
    if not bedgraph_files:
        bedgraph_files = glob.glob(os.path.join(input_folder, "*.bedgraph"))
    
    print(f"Found {len(bedgraph_files)} bedGraph files")
    
    for bg in bedgraph_files:
        fname = os.path.basename(bg)
        out_path = os.path.join(output_folder, fname)
        print(f"Processing: {fname} → {out_path}")
        process_bedgraph(ref, bg, out_path)
    
    ref.close()
    print("Done!")