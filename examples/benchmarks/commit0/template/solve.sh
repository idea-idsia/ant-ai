#!/bin/bash
set -euo pipefail
cd /testbed
# Files generated when the image was built are not in the archive: keep them.
git ls-files -z -- "{source_dir}" | xargs -0 rm -f --
mkdir -p "/testbed/{source_dir}"
tar -xzf /solution/source.tar.gz -C "/testbed/{source_dir}"
