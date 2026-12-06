# NyxTakesApart

"How things work" Shorts hosted by Nyx (our own VRoid character), rendered in Blender.

- `models/` – Nyx VRM files (latest: `nyx_v5.vrm`)
- `blender/` – ready-to-render Blender projects (Eevee, ray tracing on)
- `videos/` – finished/preview episodes
- `voices/` – narration audio (ElevenLabs)
- `renders/` – stills
- `engine/` – the animation engine (three.js + three-vrm) and pipeline scripts
  - `engine/episode.html` – episode engine (`?ep=microwave`)
  - `engine/scripts/bake_ep.py` – bakes the animation (bones, objects, camera, captions) for Blender
  - `engine/blend/assemble.py` – builds the Blender scene from a bake
  - `engine/blend/build_v5.py` – builds Nyx v5 from the VRoid export (outfit, fold, pocket, physics bones)

## Render an episode
1. Open `blender/<episode>.blend` in Blender 5.x
2. Render > Render Animation (Ctrl+F12). The MP4 is written next to the .blend.

Note: the episode .blend (~100 MB) is over GitHub's file limit, so it lives in the vroid stuff folder on the PC; rebuild it with engine/scripts/bake_ep.py + engine/blend/assemble.py.
