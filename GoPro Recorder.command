#!/bin/zsh
# macOS: double-click to open the GoPro Recorder (gopro_app.py): start and stop both cameras.
here="${0:A:h}"
python="$here/venv/bin/python"
[[ -x "$python" ]] || python="${here:h}/venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Python environment not found ($here/venv) - see 'Setup on macOS' in README.md."
    read -s -k 1 "?Press any key to close..."
    exit 1
fi

cd "$here" && "$python" gopro_app.py
