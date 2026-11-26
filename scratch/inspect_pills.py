import asyncio
import websockets
import json
import urllib.request
import subprocess
import time

st_proc = subprocess.Popen(['streamlit', 'run', 'app.py', '--server.port=8513', '--server.headless=true'])
time.sleep(8)

chrome_path = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
c_proc = subprocess.Popen([
    chrome_path,
    '--headless=new',
    '--remote-debugging-port=9228',
    '--window-size=1726,920',
    'about:blank'
])
time.sleep(2)

async def inspect():
    tabs = json.loads(urllib.request.urlopen('http://127.0.0.1:9228/json').read())
    ws_url = [t['webSocketDebuggerUrl'] for t in tabs if t['type'] == 'page'][0]
    
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({'id': 1, 'method': 'Page.enable'}))
        await ws.send(json.dumps({'id': 2, 'method': 'Runtime.enable'}))
        await ws.send(json.dumps({'id': 3, 'method': 'Page.navigate', 'params': {'url': 'http://127.0.0.1:8513'}}))
        
        # Wait until page renders
        for _ in range(20):
            await asyncio.sleep(1)
            await ws.send(json.dumps({
                'id': 99,
                'method': 'Runtime.evaluate',
                'params': {'expression': 'document.body.innerText.includes("Clinical Symptoms")'}
            }))
            resp = json.loads(await ws.recv())
            while resp.get('id') != 99:
                resp = json.loads(await ws.recv())
            if resp.get('result', {}).get('result', {}).get('value'):
                print("Clinical Symptoms found!")
                break
        
        expr = """
        Array.from(document.querySelectorAll('button')).map(b => ({
            text: b.innerText,
            testId: b.getAttribute('data-testid'),
            ariaSelected: b.getAttribute('aria-selected'),
            ariaPressed: b.getAttribute('aria-pressed'),
            parentTestId: b.parentElement ? b.parentElement.getAttribute('data-testid') : null,
            classes: b.className
        }))
        """
        await ws.send(json.dumps({
            'id': 100,
            'method': 'Runtime.evaluate',
            'params': {'expression': expr, 'returnByValue': True}
        }))
        while True:
            resp = json.loads(await ws.recv())
            if resp.get('id') == 100:
                buttons = resp.get('result', {}).get('result', {}).get('value')
                for b in buttons:
                    if any(w in b['text'] for w in ['All', 'Respiratory', 'Fever', 'Cough', 'Reset']):
                        print(b)
                break

try:
    asyncio.run(inspect())
finally:
    c_proc.terminate()
    st_proc.terminate()
