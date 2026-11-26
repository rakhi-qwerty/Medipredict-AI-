import asyncio
import websockets
import json
import urllib.request

tabs = json.loads(urllib.request.urlopen('http://127.0.0.1:9226/json').read())
ws_url = [t['webSocketDebuggerUrl'] for t in tabs if t['type'] == 'page'][0]

async def check():
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({
            'id': 1,
            'method': 'Runtime.evaluate',
            'params': {'expression': 'Array.from(document.querySelectorAll("button[aria-pressed=\'true\']")).map(b => b.innerHTML)'}
        }))
        resp = json.loads(await ws.recv())
        print('Pill button innerHTML:', resp.get('result', {}).get('result', {}).get('value'))

asyncio.run(check())
