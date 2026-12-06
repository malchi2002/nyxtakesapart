import asyncio, pathlib, time, json, base64, sys, os
from playwright.async_api import async_playwright
root = pathlib.Path('/home/claude/hostlab')
MAP = {'https://cdn.jsdelivr.net/npm/three@0.169.0/': root/'node_modules/three/', 'https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.6.1/': root/'node_modules/@pixiv/three-vrm/'}
OUT = pathlib.Path('/home/claude/bake'); (OUT/'ov').mkdir(parents=True, exist_ok=True)
FPS = 30; LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        pg = await b.new_page(viewport={'width':720,'height':1280}); logs=[]
        pg.on('pageerror', lambda e: logs.append('ERR '+str(e)))
        async def route(r):
            u=r.request.url
            for k,v in MAP.items():
                if u.startswith(k): return await r.fulfill(path=str(v/u[len(k):]), headers={'content-type':'application/javascript'})
            await r.continue_()
        await pg.route('https://cdn.jsdelivr.net/**', route)
        await pg.goto('file://'+str(root/'episode.html')+'?render&ep=microwave&bake'); await pg.wait_for_timeout(1500)
        await pg.set_input_files('#vrmFile', '/tmp/nyx_v5.vrm')
        await pg.wait_for_function('window.__ready === true', timeout=120000)
        for i in range(15): await pg.evaluate('studio.advance(1/30, 1)')
        info = await pg.evaluate('studio.bakeInit()'); json.dump(info, open(OUT/'rest.json','w'))
        glb = await pg.evaluate('studio.bakeGLB()'); open(OUT/'sets.glb','wb').write(base64.b64decode(glb))
        print('objs', info['objs'], 'mats', info['mats'], 'bones', len(info['rest'])//2, 'glb MB', round(len(glb)*0.75/1e6,1), logs[:3], flush=True)
        V = os.environ.get('VOICE')
        if V:
            vj = json.load(open(V)); await pg.evaluate('([a, t, e]) => { studio.setLineTimes(a, t); studio.setMouthEnv(e); }', [vj['times'], vj['total'], vj['env']])
        await pg.evaluate('studio.epPlay()')
        n = int(await pg.evaluate('studio.epLength()') * FPS)
        if LIMIT: n = min(n, LIMIT)
        fr = pg.locator('#frame'); t0 = time.time()
        with open(OUT/'frames.jsonl','w') as fo:
            for i in range(n):
                await pg.evaluate('studio.advance(1/30, 4)')
                fo.write(json.dumps(await pg.evaluate('studio.bakeFrame()'), separators=(',',':')) + '\n')
                await fr.screenshot(path=str(OUT/'ov'/f'o{i:04d}.png'), omit_background=True)
                if i % 100 == 0: print(i, n, round(time.time()-t0,1), flush=True)
        json.dump({'fps': FPS, 'n': n, 'events': await pg.evaluate('studio.epEvents()')}, open(OUT/'meta.json','w'))
        print('logs', logs[:5]); await b.close()
asyncio.run(main())
