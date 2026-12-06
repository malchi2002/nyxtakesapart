import asyncio, pathlib, json, sys
from playwright.async_api import async_playwright
root = pathlib.Path('/home/claude/hostlab')
MAP = {'https://cdn.jsdelivr.net/npm/three@0.169.0/': root/'node_modules/three/', 'https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.6.1/': root/'node_modules/@pixiv/three-vrm/'}
B = sys.argv[1]
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        pg = await b.new_page(viewport={'width':360,'height':640}); logs=[]
        pg.on('pageerror', lambda e: logs.append('ERR '+str(e)))
        async def route(r):
            u=r.request.url
            for k,v in MAP.items():
                if u.startswith(k): return await r.fulfill(path=str(v/u[len(k):]), headers={'content-type':'application/javascript'})
            await r.continue_()
        await pg.route('https://cdn.jsdelivr.net/**', route)
        await pg.add_init_script(f'window.__bust = {B};')
        await pg.goto('file://'+str(root/'episode.html')+'?render&ep=mika'); await pg.wait_for_timeout(1500)
        await pg.set_input_files('#vrmFile', '/tmp/nyx_v5.vrm')
        await pg.wait_for_function('window.__ready === true', timeout=120000)
        await pg.evaluate('(d) => studio.mkLoad(d)', json.load(open(root/'mika_motion.json')))
        await pg.evaluate('(c) => studio.mkSetCams(c)', json.load(open('/home/claude/mika/cams.json')))
        await pg.evaluate('studio.bustDev()'); await pg.evaluate('studio.mkPlay()'); v=[]
        for i in range(240):
            await pg.evaluate('studio.advance(1/30, 2)'); v.append(await pg.evaluate('studio.bustDev()'))
        import numpy as np; v=np.array(v[30:]); print([round(x) for x in v[::8]]); print(B, 'peak', round(v.max(),1), 'p95', round(np.percentile(v,95),1), 'mean', round(v.mean(),1))
        print(logs[:3]); await b.close()
asyncio.run(main())
