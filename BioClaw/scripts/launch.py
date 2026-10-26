"""Launch the local workspace and open the browser."""
import os
import sys
import threading
import webbrowser
import json
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
if not (root/'dist/index.html').is_file():
    raise SystemExit('Please run npm ci and npm run build first.')
from services.api.server import main
port=int(os.environ.get('BIOCLAW_PORT','8765'))
try:
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health',timeout=1) as response:
        if json.load(response).get('product')=='bioclaw-portfolio':
            webbrowser.open(f'http://127.0.0.1:{port}')
            raise SystemExit(0)
except (OSError,ValueError):
    pass
timer=threading.Timer(1.0,lambda:webbrowser.open(f'http://127.0.0.1:{port}'))
timer.daemon=True;timer.start()
main()
