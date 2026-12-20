#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for ct in "NK cells" "T cells CD4+" "T cells CD8+" "T regulatory cells" "B cells" "Myeloid cells"; do
  for pc in BEL DAB; do for s in A B; do for r in A B C D E F G H; do printf "%s\0%s\0" "$ct" "${pc}_${s}_${r}"; done; done; done
done | xargs -0 -n 2 -P 24 bash drivers/pc_job.sh
echo DONE > logs/pc_done.txt
