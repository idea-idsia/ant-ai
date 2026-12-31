"""A stdio server that never answers and ignores the end of its input.

It writes its process id to the file named by its argument.
"""

import os
import sys
import time
from pathlib import Path

Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(60)
