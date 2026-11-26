import asyncio
import websockets
import json
import urllib.request
import subprocess
import time
import base64
import os

os.makedirs('outputs', exist_ok=True)

# 1. Start Streamlit
st_proc = subprocess.Popen(['streamlit', 'run', 'app.py', '--server.port=8511', '--server.headless=true'])
time.sleep(8)

# 2. Start Chrome with remote debugging
chrome_path = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
c_proc = subprocess.Popen([
    chrome_path,
    '--headless=new',
    '--remote-debugging-port=9226',
    '--window-size=1726,920',
    'about:blank'
])
time.sleep(2)

async def take_screenshot():
    tabs = json.loads(urllib.request.urlopen('http://127.0.0.1:9226/json').read())
    ws_url = [t['webSocketDebuggerUrl'] for t in tabs if t['type'] == 'page'][0]
    
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({'id': 1, 'method': 'Page.enable'}))
        await ws.send(json.dumps({'id': 2, 'method': 'Runtime.enable'}))
        await ws.send(json.dumps({'id': 3, 'method': 'Page.navigate', 'params': {'url': 'http://127.0.0.1:8511'}}))
        
        # Poll until page is fully rendered
        for i in range(25):
            await asyncio.sleep(1)
            msg_id = 100 + i
            await ws.send(json.dumps({
                'id': msg_id,
                'method': 'Runtime.evaluate',
                'params': {'expression': 'document.body.innerText.indexOf("Differential Candidates") !== -1'}
            }))
            
            while True:
                resp = json.loads(await ws.recv())
                if resp.get('id') == msg_id:
                    break
            
            val = resp.get('result', {}).get('result', {}).get('value')
            if val:
                print(f'Page fully rendered after {i+1} seconds!')
                break
        
        await asyncio.sleep(1)
        # Capture screenshot
        await ws.send(json.dumps({'id': 200, 'method': 'Page.captureScreenshot', 'params': {'format': 'png'}}))
        while True:
            resp = json.loads(await ws.recv())
            if resp.get('id') == 200:
                img_data = base64.b64decode(resp['result']['data'])
                with open('outputs/rendered_app_1726x920.png', 'wb') as f:
                    f.write(img_data)
                print('Final Screenshot saved! File size:', len(img_data))
                break

try:
    asyncio.run(take_screenshot())
finally:
    c_proc.terminate()
    st_proc.terminate()
