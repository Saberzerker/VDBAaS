"""Fix garbled characters in hybrid_router.py"""
with open('src/hybrid_router.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Fix line 173 - remove garbled emoji
lines[172] = '        logger.info("[ROUTER] Parallel tier search enabled")\n'

with open('src/hybrid_router.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("Fixed line 173")