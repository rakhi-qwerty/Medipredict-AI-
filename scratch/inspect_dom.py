import json
import urllib.request
import websockets
import asyncio

async def main():
    try:
        tabs = json.loads(urllib.request.urlopen("http://127.0.0.1:9232/json").read())
        ws_url = [t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page"][0]
        async with websockets.connect(ws_url) as ws:
            js = """
            (function() {
                var sb = document.querySelector('section[data-testid="stSidebar"]');
                if (!sb) return 'No sidebar found';
                var res = [];
                function walk(el, depth) {
                    if (depth > 6) return;
                    var testId = el.getAttribute('data-testid') || (el.className ? el.className.toString().substring(0,30) : '');
                    var h = el.offsetHeight;
                    res.push('  '.repeat(depth) + el.tagName + ' [' + testId + '] h=' + h);
                    for (var i = 0; i < el.children.length; i++) {
                        walk(el.children[i], depth + 1);
                    }
                }
                walk(sb, 0);
                return res.join('\\n');
            })()
            """
            await ws.send(json.dumps({'id': 1, 'method': 'Runtime.evaluate', 'params': {'expression': js}}))
            resp = json.loads(await ws.recv())
            print(resp.get('result', {}).get('result', {}).get('value'))
    except Exception as e:
        print('Error:', e)

asyncio.run(main())
