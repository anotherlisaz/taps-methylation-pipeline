trimmomatic PE -threads 4 \
  SRR6918157_1.fastq SRR6918157_2.fastq \
  SRR6918157_1_paired.fastq SRR6918157_1_unpaired.fastq \
  SRR6918157_2_paired.fastq SRR6918157_2_unpaired.fastq \
  ILLUMINACLIP:TruSeq3-PE.fa:2:30:10
