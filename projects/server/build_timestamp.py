"""Write the UTC packaging time included in the engine executable."""
from datetime import datetime, timezone
from pathlib import Path
import sys


if __name__ == "__main__":
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    Path(sys.argv[1]).write_text(stamp + "\n", encoding="ascii")
