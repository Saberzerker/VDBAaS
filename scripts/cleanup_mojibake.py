"""Clean mojibake and stale markers from source files."""
import re
from pathlib import Path

REPLACEMENTS = {
    'âœ…': '',
    'âš¡': '',
    'âš ï¸': '',
    'â˜ ï¸': '',
    'âŒ': '',
    'â¬†ï¸': '',
    'ðŸŽ¯': '',
    'ðŸ"': '',
    'ðŸ'¾': '',
    'ðŸš€': '',
    'ðŸŠ': '',
    'Ã—': 'x',
    'â†'': '->',
    'â•': '',
}

STALE_PATTERNS = [
    (r'# \d+ vectors, read-only\)', '# read-only)'),
    (r'700 vectors', 'bounded capacity'),
    (r'300 vectors', 'bounded capacity'),
    (r'9,482 vectors', 'canonical truth'),
]

FILES = [
    'src/hybrid_router.py',
    'src/storage_engine.py',
    'src/local_vdb.py',
    'benchmark/benchmark.py',
    'src/cloud_client.py',
]

def clean_file(path):
    p = Path(path)
    if not p.exists():
        print(f"SKIP: {path} not found")
        return
    content = p.read_text(encoding='utf-8')
    original = content
    for old, new in REPLACEMENTS.items():
        content = content.replace(old, new)
    # Clean up double spaces from emoji removal
    content = re.sub(r'  +', ' ', content)
    # Clean section dividers (mojibake box-drawing chars)
    content = re.sub(r'[â•]{3,}', '-' * 60, content)
    if content != original:
        p.write_text(content, encoding='utf-8')
        print(f"CLEANED: {path}")
    else:
        print(f"OK: {path}")

if __name__ == '__main__':
    for f in FILES:
        clean_file(f)
