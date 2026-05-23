import os, re
car_py = os.path.join(os.path.dirname(__import__('ir_datasets').__file__), 'datasets', 'car.py')
content = open(car_py, 'r', encoding='utf-8', errors='replace').read()
urls = re.findall(r'https?://[^\s"]+', content)
for u in urls[:20]:
    print(u)