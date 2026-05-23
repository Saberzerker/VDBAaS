import ir_datasets

# Try loading CAR v1.5 to get paragraph texts
ds = ir_datasets.load('car/v1.5')
print(f"Type: {type(ds)}")
print(f"Has docs: {hasattr(ds, 'docs_iter')}")
if hasattr(ds, 'docs_count'):
    print(f"Docs count: {ds.docs_count()}")

# Try getting a sample doc
if hasattr(ds, 'docs_iter'):
    docs = list(ds.docs_iter())
    print(f"Total docs: {len(docs)}")
    if docs:
        print(f"Sample doc: {docs[0]}")
        print(f"Doc fields: {docs[0]._fields}")