# v4: the unstrapped half of the bib has torn loose and droops forward/down on spring bones.
# Shirt (with the NyxTakesApart crest) shows where it used to sit. Painted pocket replaced by a real 3D pocket.
from mathutils.geometry import intersect_point_tri_2d, barycentric_transform
from PIL import ImageDraw, ImageFont
TEX = 2048
me_b = body.data; me_b.calc_loop_triangles(); uvd = me_b.uv_layers.active.data; Mw = body.matrix_world
cloth_mats = {i for i, m in enumerate(me_b.materials) if m and 'Onepiece' in m.name}
TRIS = []
for lt in me_b.loop_triangles:
    if lt.material_index not in cloth_mats: continue
    uvs = [Vector(((uvd[l].uv.x % 1) * TEX, (1 - (uvd[l].uv.y % 1)) * TEX, 0)) for l in lt.loops]
    if not (860 < sum(u.x for u in uvs) / 3 < 1260 and 150 < sum(u.y for u in uvs) / 3 < 900): continue
    TRIS.append((uvs, [Mw @ me_b.vertices[v].co for v in lt.vertices], Mw.to_3x3() @ lt.normal, lt.vertices))
def surf(px, py, want_tri=False):
    q = Vector((px, py, 0)); hits = []
    for uvs, ps, n, vs in TRIS:
        if intersect_point_tri_2d(q, uvs[0], uvs[1], uvs[2]):
            hits.append((barycentric_transform(q, uvs[0], uvs[1], uvs[2], ps[0], ps[1], ps[2]), n.normalized(), vs))
    if not hits:
        best = sorted(TRIS, key=lambda t: ((t[0][0] + t[0][1] + t[0][2]) / 3 - q).length)[:6]
        hits = [(barycentric_transform(q, u[0], u[1], u[2], p[0], p[1], p[2]), n.normalized(), vs) for u, p, n, vs in best]
    p, n, vs = min(hits, key=lambda h: h[0].y)
    if n.y > 0: n = -n
    return (p, n, vs) if want_tri else (p, n)

# ---------------- shirt: plaid button-up, open V collar; overalls: orange ----------------
import colorsys
def plaid(X, Y):
    base = np.stack([np.full_like(X, 0.95), np.full_like(X, 0.92), np.full_like(X, 0.84)], -1)
    def band(c, w, per, off): return (np.abs(((c + off) % per) - per / 2) < w / 2).astype(np.float32)
    bx, by = band(X, 18, 52, 0), band(Y, 18, 52, 0)
    teal = np.array([0.16, 0.52, 0.50]); navy = np.array([0.12, 0.17, 0.32])
    out = base * (1 - 0.55 * np.maximum(bx, by)[..., None]) + teal * 0.55 * np.maximum(bx, by)[..., None]
    both = (bx * by)[..., None]; out = out * (1 - 0.35 * both) + teal * 0.6 * 0.35 * both
    tx, ty = band(X, 3, 52, 26), band(Y, 3, 52, 26); thin = np.maximum(tx, ty)[..., None]
    out = out * (1 - 0.8 * thin) + navy * 0.8 * thin
    tw = (((X + Y) % 4) < 1).astype(np.float32)[..., None] * 0.05
    return np.clip(out * (1 - tw), 0, 1)
def orangeify(a):     # float RGBA 0..1, in place: blue denim -> orange denim
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    den = (b > r + 0.06) & (b > 0.18) & (a[..., 3] > 0.3)
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b); v = mx; s_ = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    v2 = np.clip(v * 1.12, 0, 1); s2 = np.clip(s_ * 1.25 + 0.15, 0, 0.92); h = 0.065
    i = np.floor(h * 6); f = h * 6 - i; p = v2 * (1 - s2); q = v2 * (1 - f * s2); t = v2 * (1 - (1 - f) * s2)
    # h in sector 0: (v, t, p)
    a[..., 0] = np.where(den, v2, r); a[..., 1] = np.where(den, t, g); a[..., 2] = np.where(den, p, b)
    return a
yyF, xxF = np.mgrid[0:TEX, 0:TEX].astype(np.float32)
lumT = (TOP[..., 0] + TOP[..., 1] + TOP[..., 2]) / 3
shirt_m = (TOP[..., 0] > 0.62) & (np.abs(TOP[..., 0] - TOP[..., 2]) < 0.16) & (TOP[..., 3] > 0.5)
TOP = orangeify(TOP)
ref = np.median(lumT[shirt_m])
PL = plaid(xxF, yyF) * np.clip(lumT / ref, 0.6, 1.1)[..., None]
for c in range(3): TOP[..., c] = np.where(shirt_m, PL[..., c], TOP[..., c])
# open V neckline (cleavage): cut the shirt inside a V under the scoop
Vt = ((xxF - 1027) / 125) ** 2 + ((yyF - 232) / 170) ** 2 < 1
def vside(px0, py0): return (yyF - py0) * (1027 - px0) - (xxF - px0) * (VB - py0)
VB = 405
Vm = (yyF < VB) & (yyF > 200) & (vside(905, 230) * vside(905, 230)[300, 1027] >= 0) & (vside(1149, 230) * vside(1149, 230)[300, 1027] >= 0)
cutV = (Vt | Vm) & (np.abs(xxF - 1027) < 130) & (yyF < VB + 6) & shirt_m
TOP[..., 3] = np.where(cutV, 0, TOP[..., 3])
# a darker placket line + collar edge shading along the V
edge = (~cutV) & shirt_m & (np.abs(yyF - 300) < 160)
from scipy import ndimage
dist_cut = ndimage.distance_transform_edt(~cutV)
rim = edge & (dist_cut < 9)
for c in range(3): TOP[..., c] = np.where(rim, TOP[..., c] * 0.82, TOP[..., c])
for nm in ('N00_001_02_Bottoms_01_CLOTH',):
    bim = mat_img(mats[nm]); BA = img_np(bim); np_img(bim, orangeify(BA))

# ---------------- texture ----------------
yy, xx = np.mgrid[0:TEX, 0:TEX]
H1, H2 = np.array([1021., 465.]), np.array([1146., 598.])     # fold line: middle of the bib top -> right edge
P1, P2 = np.array([1146., 465.]), np.array([1146., 465.])     # the corner that folds down
hv = (H2 - H1) / np.linalg.norm(H2 - H1); perp = np.array([-hv[1], hv[0]])
if np.dot(P1 - H1, perp) > 0: perp = -perp                    # perp points DOWN, toward where the flap lands
def refl(P): return P - 2 * np.dot(P - H1, perp) * perp
P1r, P2r = refl(P1), refl(P2)
y0, y1, x0, x1 = 430, 720, 990, 1180
sy, sx = yy[y0:y1, x0:x1].astype(float), xx[y0:y1, x0:x1].astype(float)
dl = (sx - H1[0]) * perp[0] + (sy - H1[1]) * perp[1]          # <0 above hinge
gone = (dl < 0) & (sx >= H1[0] - 2) & (sx <= P2[0] + 3) & (sy >= P1[1] - 3)
reg = TOP[y0:y1, x0:x1]
shirt = np.array([0.955, 0.945, 0.915])
lum = 0.88 + 0.05 * np.sin((sx - x0) / 50) + 0.03 * np.sin((sy - y0) / 23)
SH = plaid(sx, sy) * 0.99
for c in range(3): reg[..., c] = np.where(gone, SH[..., c], reg[..., c])
reg[..., 3] = np.where(gone, 1.0, reg[..., 3])
# ---- crest: gear + wordmark (no face), printed on the shirt ----
crest = PILImage.new('RGBA', (240, 200), (0, 0, 0, 0)); d = ImageDraw.Draw(crest)
cx, cy, R = 120, 70, 46
for i in range(10):
    a = i / 10 * 2 * math.pi; d.regular_polygon((cx + math.cos(a) * (R + 6), cy + math.sin(a) * (R + 6), 14), 4, rotation=math.degrees(a) + 45, fill=(226, 74, 52, 255))
d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=(226, 74, 52, 255)); d.ellipse((cx - 20, cy - 20, cx + 20, cy + 20), fill=(0, 0, 0, 0))
d.line((cx - 34, cy + 34, cx + 34, cy - 34), fill=(30, 36, 60, 255), width=11)               # screwdriver through the gear
d.polygon([(cx + 30, cy - 42), (cx + 42, cy - 30), (cx + 50, cy - 46), (cx + 46, cy - 50)], fill=(30, 36, 60, 255))
f = ImageFont.truetype('/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf', 34)
f = ImageFont.truetype('/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf', 30)
d.text((120, 142), 'Nyx', font=f, fill=(30, 36, 60, 255), anchor='mm'); d.text((120, 174), 'TakesApart', font=f, fill=(30, 36, 60, 255), anchor='mm')
crest = np.asarray(crest.resize((72, 60), PILImage.LANCZOS)).astype(np.float32) / 255
bg = np.zeros_like(crest); bg[..., :3] = 0.97; m_ = crest[..., 3] > 0.05

LX, LY = 1116 - 36, 492 - 30
area = TOP[LY:LY + 60, LX:LX + 72]; g2 = (gone | (sx > 1146))[LY - y0:LY - y0 + 60, LX - x0:LX - x0 + 72]
a = crest[..., 3] * g2 * 0.93
shd = np.clip((area[..., 0] + area[..., 1] + area[..., 2]) / 3 / 0.9, 0.55, 1.05)
for c in range(3): area[..., c] = area[..., c] * (1 - a) + crest[..., c] * shd * a
TOP[LY:LY + 60, LX:LX + 72] = area
reg = TOP[y0:y1, x0:x1]
# soft shadow on the shirt under the folded lip and next to the torn edge of the bib that stayed
sh_h = np.clip(1 + dl / 18, 0, 1) * gone
sh_v = np.clip(1 - (sx - P1[0]) / 10, 0, 1) * gone
for c in range(3): reg[..., c] *= 1 - 0.2 * sh_h ** 2
# rounded highlight on the denim right below the hinge (the roll)
band = np.exp(-((dl - 4) / 5) ** 2) * (dl > 0) * (sx >= H1[0]) * (sx <= P2[0] + 2) * (sy >= H1[1] - 2)
for c, v in enumerate([0.98, 0.72, 0.45]): reg[..., c] = reg[..., c] * (1 - 0.5 * band) + v * 0.5 * band
TOP[y0:y1, x0:x1] = reg
# ---- erase the painted pocket (a real 3D one goes on top) ----
saved = TOP[y0:y1, x0:x1].copy()
src = TOP[700:768, 952:1090].copy()
TOP[548:616, 952:1090] = src; TOP[616:684, 952:1090] = src; TOP[684:694, 952:1090] = src[:10]
# keep the shirt part we just painted (pocket area overlapped the gone region?)
reg2 = TOP[y0:y1, x0:x1]
for c in range(4): reg2[..., c] = np.where(gone, saved[..., c], reg2[..., c])
TOP[y0:y1, x0:x1] = reg2
np_img(top_img, TOP)

# ---------------- flap texture (inside of the denim) ----------------
poly = [H1, H2, P2r, P1r]
FX0 = min(p[0] for p in poly) - 4; FY0 = min(p[1] for p in poly) - 4
FS = max(max(p[0] for p in poly) - FX0, max(p[1] for p in poly) - FY0) + 8
FT = 256; FK = FT / FS
fy, fx = np.mgrid[0:FT, 0:FT].astype(float); X = fx / FK + FX0; Y = fy / FK + FY0
def side(P, Q, X, Y): return (Q[0] - P[0]) * (Y - P[1]) - (Q[1] - P[1]) * (X - P[0])
cen = sum(poly) / 4
inside = np.ones_like(X, bool)
for i in range(4):
    P, Q = poly[i], poly[(i + 1) % 4]; inside &= side(P, Q, X, Y) * side(P, Q, *cen) >= 0
def seg_dist(P, Q):
    PQ = Q - P; t = np.clip(((X - P[0]) * PQ[0] + (Y - P[1]) * PQ[1]) / PQ.dot(PQ), 0, 1)
    return np.hypot(X - P[0] - t * PQ[0], Y - P[1] - t * PQ[1])
e_top, e_side, e_torn = seg_dist(P1r, P2r), seg_dist(H2, P2r), seg_dist(H1, P1r)
d_fold = (X - H1[0]) * perp[0] + (Y - H1[1]) * perp[1]
FL = np.zeros((FT, FT, 4), np.float32); base = np.array([0.47, 0.58, 0.74]); rf = np.random.default_rng(7)
tw = 0.06 * np.sin((X + Y) * 1.7) + 0.03 * rf.standard_normal((FT, FT))
for c in range(3): FL[..., c] = base[c] * (1 + tw)
roll = np.exp(-(d_fold / 9) ** 2)
for c, v in enumerate([0.75, 0.82, 0.92]): FL[..., c] = FL[..., c] * (1 - 0.5 * roll) + v * 0.5 * roll
hem = np.minimum(e_torn, e_side) < 5
for c, v in enumerate([0.30, 0.40, 0.58]): FL[..., c] = np.where(hem, v, FL[..., c])
stitch = (np.abs(np.minimum(e_torn, e_side) - 7.5) < 0.9) & ((np.floor((X + Y) / 4) % 2) == 0)
for c, v in enumerate([0.84, 0.57, 0.23]): FL[..., c] = np.where(stitch, v, FL[..., c])
alpha = inside.copy()
fray = np.zeros_like(inside)
for c, v in enumerate([0.88, 0.9, 0.93]): FL[..., c] = np.where(fray, v, FL[..., c])
# the ripped strap corner
tipd = np.hypot(X - P2r[0], Y - P2r[1]); alpha &= ~(tipd < 9 + 3 * np.sin(np.arctan2(Y - P2r[1], X - P2r[0]) * 7))
FL[..., 3] = alpha
FL = orangeify(FL)
FLAP_TEX = (np.clip(FL, 0, 1) * 255).astype(np.uint8)

# ---------------- 3D ----------------
M_PER_PX = (surf(*H1)[0] - surf(*H2)[0]).length / np.linalg.norm(H1 - H2)
hmid = (H1 + H2) / 2
hinge, hn = surf(*hmid)
def flap_rest(Q2, lift_extra=0.0):
    """position of the (unrolled) flap texture point Q2 when folded down over the hinge, rolled at the fold"""
    dist = np.dot(Q2 - H1, perp); par = H1 + hv * np.dot(Q2 - H1, hv)
    d_m = abs(dist) * M_PER_PX
    if d_m < RR * math.pi: th = d_m / RR; lat = -RR * math.sin(th); lift = RR * (1 - math.cos(th))
    else: lat = d_m - RR * math.pi; lift = 2 * RR
    p, n = surf(*(par + perp * (lat / M_PER_PX)))
    return p + n * (lift + 0.004 + lift_extra), d_m
RR = 0.007
fmid, _ = flap_rest(refl((P1 + P2) / 2 * 0.5 + hmid * 0.5), 0.006)
flap_tip, _ = flap_rest(refl((P1 + P2) / 2), 0.01)
flap_mid = fmid
corner_tip, _ = flap_rest(refl(P2), 0.012)

def build_flap_mesh(mat):
    NS, NV = 18, 16; verts, uvs, dm = [], [], []
    for i in range(NS + 1):
        s = i / NS; a = H1 + (H2 - H1) * s; b = P1 + (P2 - P1) * s           # unfolded line from hinge to old top edge
        for j in range(NV + 1):
            v = j / NV; Qo = a + (b - a) * v; Q2 = refl(Qo)                    # texture point where it lands when folded
            p, d = flap_rest(Q2, 0.004 * v); verts.append(p); dm.append(d)
            uvs.append(((Q2[0] - FX0) * FK / FT, 1 - (Q2[1] - FY0) * FK / FT))
    faces = [(i * (NV + 1) + j, (i + 1) * (NV + 1) + j, (i + 1) * (NV + 1) + j + 1, i * (NV + 1) + j + 1) for i in range(NS) for j in range(NV)]
    c = verts[(NS // 2) * (NV + 1) + NV // 2]; f0 = faces[(NS // 2) * NV + NV // 2]
    if (verts[f0[1]] - verts[f0[0]]).cross(verts[f0[2]] - verts[f0[0]]).dot(hn) < 0: faces = [tuple(reversed(f)) for f in faces]
    me = bpy.data.meshes.new('Nyx_BibFlap'); me.from_pydata([inv @ v for v in verts], [], faces); me.update()
    for pl in me.polygons: pl.use_smooth = True
    uvl = me.uv_layers.new()
    for pl in me.polygons:
        for li in pl.loop_indices: uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    me.materials.append(mat)
    ob = bpy.data.objects.new('Nyx_BibFlap', me); bpy.context.scene.collection.objects.link(ob); ob.parent = arm
    mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = arm
    g1 = ob.vertex_groups.new(name='J_Sec_L_BibFlap'); g2 = ob.vertex_groups.new(name='J_Sec_L_BibFlap2'); gc = ob.vertex_groups.new(name='J_Bip_C_UpperChest')
    dmax = max(dm)
    for vi, d in enumerate(dm):
        w = min(1.0, d / (RR * math.pi)) ** 1.5; t = d / dmax
        w2 = w * max(0.0, (t - 0.45) / 0.55); w1 = w - w2
        if w1 > 0: g1.add([vi], w1, 'REPLACE')
        if w2 > 0: g2.add([vi], w2, 'REPLACE')
        if w < 1: gc.add([vi], 1 - w, 'REPLACE')
    return ob

# ---- real pocket + rivets/buttons (pop out of the bib) ----
POCKET_C = np.array([950., 668.])
def dominant_bone(vs):
    best = {}
    for v in vs:
        for g in me_b.vertices[v].groups:
            nm = body.vertex_groups[g.group].name; best[nm] = best.get(nm, 0) + g.weight
    return max(best, key=best.get)
def pocket_tex():
    a = np.zeros((128, 128, 4), np.uint8); a[..., :3] = (66, 102, 156); a[..., 3] = 255; r = np.random.default_rng(5)
    for y in range(128):
        for x in range(128):
            if (x + y) % 3 == 0: a[y, x, :3] = np.clip(a[y, x, :3].astype(int) + 14, 0, 255)
    a[:, :, :3] = np.clip(a[:, :, :3].astype(int) + r.integers(-8, 8, (128, 128, 1)), 0, 255)
    a[:6, :, :3] = (40, 64, 104); a[-4:, :, :3] = (40, 64, 104); a[:, :4, :3] = (40, 64, 104); a[:, -4:, :3] = (40, 64, 104)
    for k in range(10, 118, 8): a[12:14, k:k + 5, :3] = (214, 146, 58); a[k:k + 5, 9:11, :3] = (214, 146, 58); a[k:k + 5, 117:119, :3] = (214, 146, 58); a[115:117, k:k + 5, :3] = (214, 146, 58)
    # small stitched gear on the pocket
    yy2, xx2 = np.mgrid[0:128, 0:128]; rr = np.hypot(xx2 - 64, yy2 - 68); ang = np.arctan2(yy2 - 68, xx2 - 64)
    gear = ((rr < 22 + 5 * (np.cos(ang * 8) > 0.3)) & (rr > 9))
    a[gear, :3] = (226, 74, 52)
    return a
def build_extras(add_bone_fn):
    p, n, vs = surf(*POCKET_C, want_tri=True); par = dominant_bone(vs)
    return p, n, par
