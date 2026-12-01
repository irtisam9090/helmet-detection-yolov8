"""Patch the installed labelImg so it does not crash on new Python/PyQt5 (float -> int bugs).

Run once, inside your activated .venv:
    python fix_labelimg.py
"""
import importlib.util
import re
import sys
from pathlib import Path

spec = importlib.util.find_spec("labelImg")
if spec is None or not spec.submodule_search_locations:
    sys.exit("labelImg is not installed in this environment. Activate .venv and run: pip install labelImg")
pkg = Path(list(spec.submodule_search_locations)[0])
print("Patching:", pkg)

applied = 0


def patch(path, subs):
    global applied
    if not path.exists():
        print("  (missing)", path.name)
        return
    t = path.read_text(encoding="utf-8")
    orig = t
    for pat, rep in subs:
        t, n = re.subn(pat, rep, t)
        if n:
            applied += n
            print(f"  {path.name}: fixed {n} place(s)")
    if t != orig:
        path.with_suffix(path.suffix + ".bak").write_text(orig, encoding="utf-8")
        path.write_text(t, encoding="utf-8")


patch(pkg / "labelImg.py", [
    (r"bar\.setValue\(bar\.value\(\) \+ bar\.singleStep\(\) \* units\)",
     "bar.setValue(int(bar.value() + bar.singleStep() * units))"),
])
patch(pkg / "libs" / "canvas.py", [
    (r"p\.drawLine\(self\.prev_point\.x\(\), 0, self\.prev_point\.x\(\), self\.pixmap\.height\(\)\)",
     "p.drawLine(int(self.prev_point.x()), 0, int(self.prev_point.x()), int(self.pixmap.height()))"),
    (r"p\.drawLine\(0, self\.prev_point\.y\(\), self\.pixmap\.width\(\), self\.prev_point\.y\(\)\)",
     "p.drawLine(0, int(self.prev_point.y()), int(self.pixmap.width()), int(self.prev_point.y()))"),
    (r"p\.drawRect\(left_top\.x\(\), left_top\.y\(\), rect_width, rect_height\)",
     "p.drawRect(int(left_top.x()), int(left_top.y()), int(rect_width), int(rect_height))"),
])
print("Done." if applied else "Nothing to patch (already fixed, or a different labelImg version).")
