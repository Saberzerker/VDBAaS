#!/bin/sh
export PATH="/c/Users/makar/miniconda3/Library/bin:$PATH"
cd /c/Users/makar/new_vdb_testing/non-src/paper/odi
tectonic -X compile main.tex 2>&1 | grep -iv "^note: downloading" | grep -iE "error|warning|Output written" | head -20
python - <<'PY'
import pypdf, re
r = pypdf.PdfReader('main.pdf')
n = len(r.pages)
# find page where References starts
ref = None
for i,p in enumerate(r.pages):
    t = p.extract_text() or ''
    if re.search(r'^\s*References\s*$', t, re.M) or 'References' in t.split('\n')[0:40] and ref is None and 'References' in t:
        ref = i+1; break
print(f"TOTAL PAGES: {n}   (References begin on page {ref})")
PY
