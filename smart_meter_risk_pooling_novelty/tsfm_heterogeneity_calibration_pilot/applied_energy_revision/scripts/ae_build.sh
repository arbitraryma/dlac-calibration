#!/bin/bash
# Compile main + supplement and build the self-contained Overleaf ZIP; then test it by compiling a fresh unzip.
# usage: bash scripts/ae_build.sh            (from applied_energy_revision/)
set -euo pipefail
export PATH="$(echo ~/Library/TinyTeX/bin/*):$PATH"
A="$(cd "$(dirname "$0")/.." && pwd)"
O="$A/manuscript/overleaf"
if grep -rlE 'ABSTRACT_TEXT|PATCHTST_[A-Z_]+' "$O"/main.tex "$O"/supplement.tex "$O"/sections; then
  echo "placeholders left"; exit 1; fi
cd "$O"
latexmk -C main.tex supplement.tex >/dev/null 2>&1 || true
for f in main supplement; do
  latexmk -pdf -interaction=nonstopmode -halt-on-error $f.tex >/dev/null 2>&1 || { tail -30 $f.log; exit 1; }
  grep -E "Warning: (Reference|Citation).*undefined|multiply defined" $f.log && { echo "unresolved in $f"; exit 1; } || true
  grep -o "Output written on .*" $f.log
done
cp main.pdf "$A/manuscript/main.pdf"; cp supplement.pdf "$A/manuscript/supplement.pdf"
Z="$A/APPLIED_ENERGY_REVISION_OVERLEAF.zip"; rm -f "$Z"
zip -qr "$Z" main.tex supplement.tex preamble.tex references.bib sections tables figures -x '*.DS_Store'
T=$(mktemp -d); unzip -q "$Z" -d "$T"; cd "$T"
for f in main supplement; do
  latexmk -pdf -interaction=nonstopmode -halt-on-error $f.tex >/dev/null 2>&1 || { echo "fresh-unzip compile FAILED: $f"; exit 1; }
  echo "fresh unzip $f: $(grep -o 'Output written on .*' $f.log)"
done
rm -rf "$T"; latexmk -c -cd "$O/main.tex" "$O/supplement.tex" >/dev/null 2>&1 || true
echo "zip ok: $Z ($(du -h "$Z" | cut -f1))"
