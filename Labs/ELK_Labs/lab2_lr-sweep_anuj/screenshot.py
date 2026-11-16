"""Screenshot a Kibana page with Kibana's bundled headless Chromium over CDP.
Usage: ES_PW=... python screenshot.py <kibana-path> <out.png> [width height wait_s]
"""
import base64, json, os, subprocess, sys, time, urllib.request
import websocket

CHROME = "/opt/elk/kibana-8.12.0/node_modules/@kbn/screenshotting-plugin/chromium/headless_shell-linux_x64/headless_shell"
path, out = sys.argv[1], sys.argv[2]
W, H, WAIT = (int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1600, 1300, 25)
auth = base64.b64encode(f"elastic:{os.environ['ES_PW']}".encode()).decode()

proc = subprocess.Popen([CHROME, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                         "--remote-debugging-port=9333", f"--window-size={W},{H}",
                         f"--user-data-dir={os.environ.get('TMPDIR', '/tmp')}/kbn-shot", "about:blank"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(50):
        try:
            tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
            break
        except OSError:
            time.sleep(0.2)
    ws = websocket.create_connection([t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"], timeout=60, suppress_origin=True)
    n = 0

    def cdp(method, **params):
        global n
        n += 1
        ws.send(json.dumps({"id": n, "method": method, "params": params}))
        while True:
            m = json.loads(ws.recv())
            if m.get("id") == n:
                return m.get("result", m.get("error"))

    cdp("Network.enable")
    cdp("Network.setExtraHTTPHeaders", headers={"Authorization": f"Basic {auth}"})
    cdp("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
    cdp("Page.navigate", url=f"http://localhost:5601{path}")
    time.sleep(WAIT)
    text = cdp("Runtime.evaluate", expression="document.body.innerText")["result"].get("value", "")
    png = cdp("Page.captureScreenshot", format="png", captureBeyondViewport=False)["data"]
    open(out, "wb").write(base64.b64decode(png))
    print(text)
finally:
    proc.kill()
