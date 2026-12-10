#!/usr/bin/env python3
"""Write paper/code_excerpt.py: the core statistical functions of run_analysis.py,
copied verbatim (via the AST) for the report's code appendix. Run before pdflatex."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FUNCS = ["load_and_filter", "fit_full", "month_conditional_effects", "lmg_shares",
         "forward_year_splits", "predictive_comparison"]

src = (ROOT / "run_analysis.py").read_text()
lines = src.splitlines()
tree = ast.parse(src)
found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
out = ["# Excerpt from run_analysis.py (functions copied verbatim). Full code:",
       "# https://github.com/zhengbrody/Final-Movie-Revenue-Prediction", ""]
for name in FUNCS:
    node = found[name]
    out += lines[node.lineno - 1: node.end_lineno] + ["", ""]
(Path(__file__).parent / "code_excerpt.py").write_text("\n".join(out).rstrip() + "\n")
print(f"wrote code_excerpt.py ({len(out)} lines)")
