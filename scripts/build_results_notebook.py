"""Build notebooks/final_results.ipynb from its percent-cell source, notebooks/final_results.py.

With --execute, run the analysis cells in this process against saved files and keep their
real outputs. No model, kernel or notebook server is started. The cells read about 1.2 GB
of raw run records, so run it on a compute node:

    srun --account=cse595f26_class --partition=standard --qos=class --time=00:30:00 --mem=16G \\
        ~/.conda/envs/finalProject/bin/python scripts/build_results_notebook.py --execute
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import sys

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "notebooks/final_results.py"
OUTPUT = PROJECT / "notebooks/final_results.ipynb"


def build_notebook(source):
    """Convert percent-marked source cells into a notebook with source-hash metadata."""
    import nbformat

    cells, kind, lines = [], None, []

    def emit():
        if kind is None:
            return
        text = "\n".join(lines).strip()
        if kind == "markdown":
            text = "\n".join(line[2:] if line.startswith("# ") else "" if line == "#" else line
                             for line in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in source.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"# %%(?: \[(markdown)\])?", line)
        if match:
            emit()
            kind, lines = ("markdown" if match[1] else "code"), []
        elif kind is not None:
            lines.append(line)
    emit()
    return nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python (finalProject)", "language": "python", "name": "finalProject"},
        "language_info": {"name": "python"},
        "source_template": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    })


def execute(notebook, source_name):
    """Run code cells in one namespace and store their stdout, stderr and displays as outputs."""
    import nbformat
    from IPython.core.formatters import DisplayFormatter
    from unittest.mock import patch

    formatter, namespace = DisplayFormatter(), {"__name__": "__notebook__"}

    class Stream:
        def __init__(self, outputs, name):
            self.outputs, self.name = outputs, name

        def write(self, text):
            if text:
                if self.outputs and self.outputs[-1].output_type == "stream" and self.outputs[-1].name == self.name:
                    self.outputs[-1].text += text
                else:
                    self.outputs.append(nbformat.v4.new_output("stream", name=self.name, text=text))
            return len(text)

        def flush(self):
            pass

    count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        count += 1
        print(f"[notebook] cell {count}", file=sys.__stdout__, flush=True)
        outputs = []

        def display(*objects, **kwargs):
            for obj in objects:
                data, metadata = formatter.format(obj)
                outputs.append(nbformat.v4.new_output("display_data", data=data, metadata=metadata))

        # Rebind display for every cell, or a name imported earlier keeps writing into an earlier cell.
        namespace["display"] = display
        with patch("IPython.display.display", display), redirect_stdout(Stream(outputs, "stdout")), \
                redirect_stderr(Stream(outputs, "stderr")):
            exec(compile(cell.source, f"{source_name}:cell-{index + 1}", "exec"), namespace)
        cell.execution_count = count
        cell.outputs = outputs
    return notebook


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true", help="Run the cells against saved files (never runs a model)")
    args = parser.parse_args(argv)
    import nbformat

    notebook = build_notebook(SOURCE)
    os.environ["FIN_PROJECT"] = str(PROJECT)
    if args.execute:
        notebook.metadata["analysis_execution"] = {
            "executed_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "saved-record analysis only; executed in-process without a kernel",
        }
        execute(notebook, SOURCE.name)
    nbformat.validate(notebook)
    nbformat.write(notebook, OUTPUT)
    print(f"Notebook: {OUTPUT}")
    if not args.execute:
        print("Cells were built but not executed. Add --execute to fill in the outputs.")


if __name__ == "__main__":
    main()
