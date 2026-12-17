#!/usr/bin/env python3
"""Scrub machine-specific strings from result files, then check for leaks.

Replaces this checkout's path, the Python prefix, $HOME and the host name in
every .json/.md/.txt file under the given directory, then fails if anything
that looks like a private path or address is left.

  python scripts/sanitize_results.py results/<tag>
"""

from __future__ import annotations

import os
import pathlib
import re
import socket
import sys

ROOT = str(pathlib.Path(__file__).resolve().parents[1])
LEAK = re.compile(r"(/home/[^/\s\"']+|/data/[^/\s\"']+|/Users/[^/\s\"']+|\b10\.\d+\.\d+\.\d+\b)")


def replacements():
  pairs = [(ROOT, "<repo>"), (os.path.realpath(sys.prefix), "<venv>"), (sys.prefix, "<venv>"),
           (os.path.expanduser("~"), "~")]
  host = socket.gethostname()
  if len(host) >= 4:
    pairs.append((host, "<host>"))
  return sorted(pairs, key=lambda p: -len(p[0]))


def main(directory):
  pairs = replacements()
  leaks = []
  for path in pathlib.Path(directory).rglob("*"):
    if path.suffix not in {".json", ".md", ".txt"} or not path.is_file():
      continue
    text = path.read_text()
    new = text
    for old, rep in pairs:
      new = new.replace(old, rep)
    if new != text:
      path.write_text(new)
    for m in LEAK.finditer(new):
      leaks.append(f"{path}: {m.group(0)}")
  if leaks:
    print("possible leaks:\n" + "\n".join(sorted(set(leaks))[:50]))
    return 1
  print(f"sanitized {directory}: no leaks found")
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1]))
