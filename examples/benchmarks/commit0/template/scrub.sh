#!/bin/bash
# The image was built at the reference commit, which is still in its git history.
set -euo pipefail
cd /testbed
# Some repositories track files that their own .gitignore matches.
git ls-files -z | while IFS= read -r -d '' file; do
    if [ -f "$file" ] || [ -L "$file" ]; then printf '%s\0' "$file"; fi
done > /tmp/tracked
find . -name .git -not -path "./.venv/*" -prune -exec rm -rf {} +
find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
git init -q
git add -A
git --literal-pathspecs add -f --pathspec-from-file=/tmp/tracked --pathspec-file-nul
rm /tmp/tracked
git -c user.name=commit0 -c user.email=commit0@localhost commit -qm "Base commit"
