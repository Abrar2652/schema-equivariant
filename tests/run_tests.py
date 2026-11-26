"""Driver for the schema-rewrite correctness suite.

Kept separate from the test module so that appending a new test can never end up
below an inline ``__main__`` block and be silently skipped -- which happened
twice while writing these.
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_rewrites  # noqa: E402

fns = [(k, v) for k, v in sorted(vars(test_rewrites).items())
       if k.startswith("test_") and callable(v)]
fails = 0
for name, fn in fns:
    try:
        fn()
        print(f"PASS {name}")
    except Exception:
        fails += 1
        print(f"FAIL {name}")
        traceback.print_exc()
print(f"\n{len(fns) - fails}/{len(fns)} passed")
sys.exit(1 if fails else 0)
