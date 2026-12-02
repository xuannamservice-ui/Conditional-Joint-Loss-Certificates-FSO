#!/bin/sh
# Re-render every figure of paper 1 from the cached data ($FIGDATA) into the paper root ($FIGOUT, default next to main.tex).
# Main: fig_system, fig_diversity, fig_headline, fig_validity. Supplement: figS_diversity_detail, figS_strata_all,
# figS_bounds; figS_misspec is a hook (writes only when the E2-14 analysis exists).
set -e
cd "$(dirname "$0")"
for f in fig_system.py fig_diversity.py fig_headline.py fig_validity.py \
         figS_diversity_detail.py figS_strata_all.py figS_bounds.py figS_misspec.py; do
  echo "== $f"; python3 "$f" | grep -E "saved|pending" || true
done
