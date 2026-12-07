import asyncio, pathlib, sys, json
from playwright.async_api import async_playwright
root = pathlib.Path('/home/claude/hostlab')
MAP = {'https://cdn.jsdelivr.net/npm/three@0.169.0/': root/'node_modules/three/',
       'https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.6.1/': root/'node_modules/@pixiv/three-vrm/'}
VRM = sys.argv[1] if len(sys.argv) > 1 else '/tmp/nyx_lp9.vrm'
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        pg = await b.new_page(viewport={'width':270,'height':480})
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
        await pg.evaluate('(d) => studio.gestLoad(d)', json.load(open(root/'gesture_lib.json')))
        vj = json.load(open('/home/claude/voice/jean_line.json')); await pg.evaluate('([a, t, e, w]) => { studio.setLineTimes(a, t); studio.setMouthEnv(e); if (w) studio.setWordTimes(w); }', [vj['times'], vj['total'], vj['env'], vj.get('wt')])
        await pg.evaluate('studio.epPlay()'); import os, time
        A = int(os.environ.get('A', '0')); B = int(os.environ.get('B', '99999')); OUT = os.environ.get('OUT', '/home/claude/prev13'); os.makedirs(OUT, exist_ok=True)
        n = min(B, int(await pg.evaluate('studio.epLength()') * 30)); t0 = time.time()
        for i in range(n):
            await pg.evaluate('studio.advance(1/30, 2)')
            if i >= A: await pg.locator('#frame').screenshot(path=f'{OUT}/{i:05d}.png')
        print('frames', A, n, round(time.time() - t0, 1))
        print(await pg.evaluate('studio.penStats()')); print('\n'.join(logs[:10]))
        await b.close()
asyncio.run(main())
