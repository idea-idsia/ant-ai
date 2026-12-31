"""A stdio MCP server that speaks only the 2024-11-05 protocol, without the SDK.

Its argument is what it does with a method it does not know: answer, ignore or exit.
"""

import json
import sys

RESULTS: dict[str, dict] = {
    "initialize": {
        "protocolVersion": "2024-11-05",
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "old", "version": "1"},
    },
    "tools/list": {"tools": [{"name": "ping", "inputSchema": {"type": "object"}}]},
    "tools/call": {"content": [{"type": "text", "text": "pong"}]},
}

for line in sys.stdin:
    message: dict = json.loads(line)
    if "id" not in message:
        continue
    reply: dict = {"jsonrpc": "2.0", "id": message["id"]}
    if message["method"] in RESULTS:
        reply["result"] = RESULTS[message["method"]]
    elif sys.argv[1] == "exit":
        sys.exit(1)
    elif sys.argv[1] == "ignore":
        continue
    else:
        reply["error"] = {"code": -32601, "message": "Method not found"}
    print(json.dumps(reply), flush=True)
