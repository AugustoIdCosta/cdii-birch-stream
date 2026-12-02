"""Converte pipeline.py (celulas '# %%') em pipeline.ipynb."""
import re, sys, nbformat as nbf
src = open(sys.argv[1] if len(sys.argv) > 1 else "pipeline.py").read()
nb = nbf.v4.new_notebook()
for bloco in re.split(r"^# %%", src, flags=re.M)[1:]:
    if bloco.startswith(" [markdown]"):
        txt = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in bloco.split("\n")[1:]).strip()
        nb.cells.append(nbf.v4.new_markdown_cell(txt))
    else:
        nb.cells.append(nbf.v4.new_code_cell(bloco.strip("\n")))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "pipeline.ipynb")
print(len(nb.cells), "celulas")
