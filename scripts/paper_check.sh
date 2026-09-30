#!/usr/bin/env bash
# Compile paper/main.tex in a temporary directory and report what must be zero.
#   bash scripts/paper_check.sh
# Needs pdflatex and bibtex (texlive). Writes nothing into the repo.
set -u
cd "$(dirname "$0")/../paper" || exit 1
O=$(mktemp -d)
pdflatex -interaction=nonstopmode -output-directory="$O" main.tex >/dev/null
(cd "$O" && BIBINPUTS="$OLDPWD" bibtex main >/dev/null)
pdflatex -interaction=nonstopmode -output-directory="$O" main.tex >/dev/null
pdflatex -interaction=nonstopmode -output-directory="$O" main.tex >/dev/null
LOG="$O/main.log"
err=$(grep -c '^!' "$LOG")
undef=$(grep -cE 'Reference .* undefined|Citation .* undefined' "$LOG")
dup=$(grep -c 'multiply defined' "$LOG")
dash=$(grep -v '^\s*%' main.tex | grep -o -- '---' | wc -l)
pages=$(grep -oE 'Output written on .* \(([0-9]+) pages' "$LOG" | grep -oE '[0-9]+ pages')
echo "errors: $err   undefined refs/cites: $undef   duplicate labels: $dup   em-dashes: $dash   ($pages)"
[ "$err" -gt 0 ] && grep -A3 '^!' "$LOG" | head -20
[ "$undef" -gt 0 ] && grep -E 'undefined' "$LOG" | sort -u | head -20
[ "$dup" -gt 0 ] && grep 'multiply defined' "$LOG" | sort -u | head -20
echo "PDF: $O/main.pdf"
python3 ../scripts/paper_sentences.py --max 45
[ "$err" -eq 0 ] && [ "$undef" -eq 0 ] && [ "$dup" -eq 0 ] && echo "PASS" || { echo "FAIL"; exit 1; }
