"""python -m gin.mosaico {ingest|export|query-smoke} [options]"""
from __future__ import annotations

import sys

USAGE = __doc__ + """
  ingest       raw/ -> generated/<seq>/ + Mosaico sequences   (--offline, --kinds, --no-replace, --no-build)
  export       -> export/ for gin.curate                       (--max-images N, --out DIR)
  query-smoke  print counts and one example of every query function
"""


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "ingest":
        from gin.mosaico.ingest import main as m
    elif cmd == "export":
        from gin.mosaico.export import main as m
    elif cmd in ("query-smoke", "query"):
        from gin.mosaico.query import smoke as m
    else:
        print(f"unknown command {cmd!r}\n{USAGE}", file=sys.stderr)
        return 2
    return m(rest)


if __name__ == "__main__":
    sys.exit(main())
