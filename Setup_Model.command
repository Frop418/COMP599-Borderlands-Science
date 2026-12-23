#!/bin/bash
cd "$(dirname "$0")" || exit 1
status=1
for py in .venv/bin/python python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 /opt/anaconda3/bin/python3.12 python3; do
    if "$py" -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))' 2>/dev/null; then
        "$py" -u scripts/check_model.py
        status=$?
        break
    fi
done
if [ "$status" -ne 0 ]; then
    echo "Setup incomplete. Check the message above and make sure Python 3.12 is installed. See README.md."
fi
if [ -t 0 ]; then read -r -p "Press Return to close..."; fi
exit "$status"
