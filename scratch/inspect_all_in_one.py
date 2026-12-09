import nbformat
nb = nbformat.read('notebooks/Analyze_all_in_one.ipynb', as_version=4)
print(f"Total cells: {len(nb.cells)}")
for i, c in enumerate(nb.cells):
    print(f"\n================ CELL {i} ({c.cell_type}) ================")
    print(c.source)
