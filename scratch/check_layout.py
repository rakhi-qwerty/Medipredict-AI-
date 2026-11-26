import asyncio
import websockets
import json
import urllib.request
import subprocess
import time

tabs = json.loads(urllib.request.urlopen('http://127.0.0.1:9230/json').read())
ws_url = [t['webSocketDebuggerUrl'] for t in tabs if t['type'] == 'page'][0]

async def check():
    async with websockets.connect(ws_url) as ws:
        expr = """
        (() => {
            let sb = document.querySelector('section[data-testid="stSidebar"]');
            let main = document.querySelector('.stMain');
            let block = document.querySelector('.block-container');
            let sbStyle = window.getComputedStyle(sb);
            let mainStyle = window.getComputedStyle(main);
            let blockStyle = window.getComputedStyle(block);
            return {
                sidebarWidth: sbStyle.width,
                sidebarPos: sbStyle.position,
                sidebarLeft: sbStyle.left,
                mainMarginLeft: mainStyle.marginLeft,
                mainWidth: mainStyle.width,
                mainLeft: main.getBoundingClientRect().left,
                blockLeft: block.getBoundingClientRect().left,
                blockWidth: block.getBoundingClientRect().width,
                windowWidth: window.innerWidth
            };
        })()
        """
        await ws.send(json.dumps({
            'id': 1,
            'method': 'Runtime.evaluate',
            'params': {'expression': expr, 'returnByValue': True}
        }))
        resp = json.loads(await ws.recv())
        print(resp.get('result', {}).get('result', {}).get('value'))

asyncio.run(check())
