#!/bin/bash
cd "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction/6_noise_floor"
for ct in "NK cells" "T cells CD4+" "T cells CD8+" "T regulatory cells" "B cells" "Myeloid cells"; do
  for pc in BEL DAB; do for s in A B; do for r in A B C D E F G H; do printf "%s\0%s\0" "$ct" "${pc}_${s}_${r}"; done; done; done
done | xargs -0 -n 2 -P 24 bash logs/pc_job.sh
echo DONE > logs/pc_done.txt
