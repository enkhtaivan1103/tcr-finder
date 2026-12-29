"""Fetch McPAS-TCR into data/mcpas.csv.

The database used to sit behind a static URL that no longer resolves. What
replaced it is a Shiny app: its download button has no address at all until a
websocket session is established and the server hands one back, and the site
sits behind a WAF that answers a plain HTTP client's websocket handshake with
the SockJS greeting instead of upgrading it. So there is no URL to curl, and
the documented instruction is to open the page and press the button.

This does exactly that, in headless Chrome over the DevTools protocol. Chrome
is driven rather than emulated on purpose: the point is to perform the
site's own supported download action, not to find a way around the fact that
it wants a browser. The only dependency beyond the project's own is a Chrome
install, and the websocket client already in requirements.txt.

    python scripts/fetch_mcpas.py [--out data/mcpas.csv]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import requests
import websocket

URL = "https://friedmanlab.weizmann.ac.il/McPAS-TCR/"
DEBUG_PORT = 9333

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
)

# McPAS is ~8 MB and the app builds the file on demand, so the wait is for the
# server to render it, not for the transfer.
SESSION_TIMEOUT = 120
DOWNLOAD_TIMEOUT = 600


def find_chrome():
    for path in CHROME_CANDIDATES:
        if os.path.exists(path):
            return path
    found = shutil.which("google-chrome") or shutil.which("chromium")
    if found:
        return found
    raise SystemExit(
        "No Chrome or Chromium found. Install one, or download the database by "
        f"hand: open {URL}, press its download button, and save the CSV as "
        "data/mcpas.csv.")


class CDP:
    """The few DevTools calls this needs, over the browser's websocket."""

    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=60,
                                              suppress_origin=True)
        self.n = 0

    def send(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method,
                                 "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def _attach(port):
    for _ in range(60):
        time.sleep(0.5)
        try:
            tabs = requests.get(f"http://127.0.0.1:{port}/json", timeout=5).json()
        except Exception:
            continue
        pages = [t for t in tabs if t.get("type") == "page"]
        if pages:
            return CDP(pages[0]["webSocketDebuggerUrl"])
    raise SystemExit("Chrome started but never exposed a debugging target.")


def _await_completed_download(directory, timeout):
    """Wait for a download to finish, judged by its size going quiet.

    Chrome writes to a .crdownload file and renames it when it is done, but the
    rename lands before the last flush on some versions, so a file that merely
    exists is not yet a file that is complete.
    """
    stable, last = 0, -1
    for _ in range(timeout):
        time.sleep(1)
        files = [f for f in os.listdir(directory)
                 if not f.endswith((".crdownload", ".tmp"))]
        if files:
            path = os.path.join(directory, files[0])
            size = os.path.getsize(path)
            if size > 0 and size == last:
                stable += 1
                if stable >= 3:
                    return path
            else:
                stable = 0
            last = size
    return None


def fetch(out_path):
    chrome = find_chrome()
    downloads = tempfile.mkdtemp(prefix="mcpas_dl_")
    profile = tempfile.mkdtemp(prefix="mcpas_profile_")

    proc = subprocess.Popen(
        [chrome, "--headless=new", f"--remote-debugging-port={DEBUG_PORT}",
         f"--user-data-dir={profile}", "--no-first-run",
         "--no-default-browser-check", "--disable-gpu",
         "--window-size=1400,1000", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        cdp = _attach(DEBUG_PORT)
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Browser.setDownloadBehavior", behavior="allow",
                 downloadPath=downloads, eventsEnabled=True)

        print(f"Opening {URL} …", flush=True)
        cdp.send("Page.navigate", url=URL)

        # The download link's href stays empty until Shiny's session is up, so
        # the href is the readiness signal — the page finishing loading is not.
        href = None
        for second in range(SESSION_TIMEOUT):
            time.sleep(1)
            result = cdp.send("Runtime.evaluate", returnByValue=True, expression="""
                (function () {
                  var a = document.getElementById('downloadDB');
                  return a ? (a.getAttribute('href') || '') : null;
                })()
            """)
            href = result.get("result", {}).get("value")
            if href:
                break
            if second % 15 == 14:
                print(f"  still waiting for the Shiny session ({second + 1}s)…",
                      flush=True)
        if not href:
            raise SystemExit(
                "The download link never received a session address. The app "
                "may be down or its layout may have changed; fetch the CSV by "
                f"hand from {URL} and save it as {out_path}.")

        print("Session ready, pressing the download button …", flush=True)
        cdp.send("Runtime.evaluate",
                 expression="document.getElementById('downloadDB').click()")

        downloaded = _await_completed_download(downloads, DOWNLOAD_TIMEOUT)
        if not downloaded:
            raise SystemExit(
                f"No completed download appeared in {DOWNLOAD_TIMEOUT}s. "
                f"Fetch the CSV by hand from {URL}.")

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        shutil.move(downloaded, out_path)
        cdp.close()
        return out_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)
        shutil.rmtree(downloads, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join("data", "mcpas.csv"))
    args = ap.parse_args()

    path = fetch(os.path.abspath(args.out))

    # Report what arrived in the terms the loader will read it in, so a file
    # that downloaded but is not the database is caught here rather than as a
    # short library later.
    import pandas as pd
    frame = pd.read_csv(path, encoding="ISO-8859-1", low_memory=False)
    if "CDR3.beta.aa" not in frame.columns:
        raise SystemExit(
            f"{path} downloaded but has no CDR3.beta.aa column — its columns "
            f"are: {', '.join(map(str, frame.columns[:12]))}. The export format "
            f"may have changed.")
    human = frame[frame.get("Species", "Human").astype(str).str.strip()
                  .str.lower().eq("human")] if "Species" in frame else frame
    print(f"\nSaved {path}: {len(frame):,} rows ({len(human):,} human), "
          f"{int(frame['CDR3.beta.aa'].notna().sum()):,} with a beta CDR3, "
          f"{int(frame['CDR3.alpha.aa'].notna().sum()):,} with an alpha chain.")


if __name__ == "__main__":
    sys.exit(main())
