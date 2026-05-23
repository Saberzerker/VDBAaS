import ir_datasets
# List all datasets that contain 'car' or 'cast'
registry = ir_datasets.registry
all_names = list(registry._registered.keys())
car_names = [n for n in all_names if 'car' in n.lower() or 'cast' in n.lower()]
for n in sorted(car_names):
    print(n)