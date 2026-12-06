import asyncio, pathlib, time, os
from playwright.async_api import async_playwright
root = pathlib.Path('/home/claude/hostlab')
MAP = {'https://cdn.jsdelivr.net/npm/three@0.169.0/': root/'node_modules/three/',
       'https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.6.1/': root/'node_modules/@pixiv/three-vrm/'}
OUT = pathlib.Path('/home/claude/epframes'); OUT.mkdir(exist_ok=True)
FPS = 30
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        pg = await b.new_page(viewport={'width':720,'height':1280})
        async def route(r):
            u=r.request.url
            for k,v in MAP.items():
                if u.startswith(k): return await r.fulfill(path=str(v/u[len(k):]), headers={'content-type':'application/javascript'})
            await r.continue_()
        await pg.route('https://cdn.jsdelivr.net/**', route)
        await pg.goto('file://'+str(root/'episode.html')+'?render&ep=microwave'); await pg.wait_for_timeout(1500)
        await pg.set_input_files('#vrmFile', '/tmp/nyx_v4.vrm')
        await pg.wait_for_function('window.__ready === true', timeout=90000)
        for i in range(15): await pg.evaluate('studio.advance(1/30, 1)')
        await pg.evaluate('studio.epPlay()')
        n = int(await pg.evaluate('studio.epLength()') * FPS)
        fr = pg.locator('#frame'); t0=time.time(); states=[]
        for i in range(n):
            await pg.evaluate('studio.advance(1/30, 4)')
            await pg.evaluate('new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
            await fr.screenshot(path=str(OUT/f'f{i:04d}.jpg'), quality=93)
            states.append(await pg.evaluate('studio.epState()'))
            if i % 100 == 0: print(i, n, round(time.time()-t0,1), flush=True)
        import json
        t_play = states[0]['t'] - 1/FPS if states else 0
        json.dump({'fps': FPS, 't0': t_play, 'states': states, 'events': await pg.evaluate('studio.epEvents()')}, open('/home/claude/scripts/ep_track.json','w'))
        await b.close()
asyncio.run(main())
