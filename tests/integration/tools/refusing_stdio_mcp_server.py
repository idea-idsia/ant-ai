"""A stdio MCP server that answers every request with an error.

Its arguments are the code of the error and a file that gets a line per start.
The message of the error tells which start it is from.
"""

import json
import sys
from pathlib import Path

code, starts = int(sys.argv[1]), Path(sys.argv[2])
with starts.open("a") as file:
    file.write("started\n")
text: str = f"refused by start {len(starts.read_text().splitlines())}"

for line in sys.stdin:
    message: dict = json.loads(line)
    if "id" in message:
        error: dict = {"code": code, "message": text}
        print(
            json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": error}),
            flush=True,
        )
