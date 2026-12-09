import nbformat

with open('notebooks/Analyze_bootstrap.ipynb', 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

print(nb.cells[2].source)
