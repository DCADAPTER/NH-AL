import nbformat
from nbclient import NotebookClient
from pathlib import Path
import time

nb_path = Path("notebooks/Analyze_hyperparameter_collapse.ipynb")
print(f"Reading {nb_path}...")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

client = NotebookClient(nb, timeout=600, kernel_name="python3")
print("Executing notebook...")
t0 = time.time()
client.execute()
print(f"Executed all cells successfully in {time.time() - t0:.2f}s!")

# Save back the executed notebook with cell outputs
with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Saved executed notebook to {nb_path} with all outputs.")
