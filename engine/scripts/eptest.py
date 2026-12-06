import asyncio, pathlib, sys, json
from playwright.async_api import async_playwright
root = pathlib.Path('/home/claude/hostlab')
MAP = {'https://cdn.jsdelivr.net/npm/three@0.169.0/': root/'node_modules/three/',
       'https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.6.1/': root/'node_modules/@pixiv/three-vrm/'}
VRM = sys.argv[1] if len(sys.argv) > 1 else '/tmp/nyx_v5.vrm'
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        pg = await b.new_page(viewport={'width':360,'height':640})
        logs=[]; pg.on('pageerror', lambda e: logs.append('ERR '+str(e))); pg.on('console', lambda m: logs.append(m.text) if m.type=='error' else None)
        async def route(r):
            u=r.request.url
            for k,v in MAP.items():
                if u.startswith(k): return await r.fulfill(path=str(v/u[len(k):]), headers={'content-type':'application/javascript'})
            await r.continue_()
        await pg.route('https://cdn.jsdelivr.net/**', route)
        await pg.goto('file://'+str(root/'episode.html')+'?render&ep=microwave'); await pg.wait_for_timeout(1500)
        await pg.set_input_files('#vrmFile', VRM)
        try: await pg.wait_for_function('window.__ready === true', timeout=60000)
        except Exception as e:
            print('\n'.join(logs[:20])); await b.close(); return
        lines = await pg.evaluate('studio.epLines()')
        await pg.evaluate('studio.epPlay()')
        cur = 0
        import os
        only = [int(x) for x in os.environ.get('LINES','').split(',') if x]
        for i, l in enumerate(lines):
            tgt = l['t'] + l['d'] * 0.7
            n = max(1, round((tgt - cur) * 30)); await pg.evaluate(f'studio.advance({n}/30, {n})'); cur = tgt
            if not only or i in only: await pg.locator('#frame').screenshot(path=f'/home/claude/scripts/ep_{i:02d}.png')
        print(json.dumps(lines)); print('\n'.join(logs[:10]))
        await b.close()
asyncio.run(main())
