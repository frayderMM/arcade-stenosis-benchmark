"""Auditoría ampliada (S5): duplicados md5/pHash entre todas las particiones de stenosis y syntax,
máscaras vacías, cortes de terciles y estadísticas de lesiones por partición.
Uso: python code/audit_splits.py arcade/arcade"""
import json, hashlib, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
import imagehash
R = Path(sys.argv[1])
def load(task, split):
    d = R/task/split/'images'
    ps = sorted(d.glob('*.png'))
    md5 = [hashlib.md5(p.read_bytes()).hexdigest() for p in ps]
    ph = np.array([np.array(imagehash.phash(Image.open(p)).hash).flatten() for p in ps])
    return [p.name for p in ps], md5, ph
S = {}
for t in ['stenosis','syntax']:
    for s in ['train','val','test']:
        S[(t,s)] = load(t,s)
def cross(a, b, thr=6):
    na, ma, pa = S[a]; nb, mb, pb = S[b]
    setb = set(mb)
    exact = sum(m in setb for m in ma)
    D = (pa[:,None,:] != pb[None,:,:]).sum(-1)
    near = int((D.min(1) <= thr).sum())
    return exact, near
pairs = [(('stenosis','val'),('stenosis','train')),(('stenosis','test'),('stenosis','train')),(('stenosis','test'),('stenosis','val')),
         (('stenosis','test'),('syntax','train')),(('stenosis','test'),('syntax','val')),(('stenosis','test'),('syntax','test')),
         (('stenosis','val'),('syntax','train')),(('stenosis','train'),('syntax','train'))]
for a,b in pairs:
    print(a, '->', b, 'exact=%d near(<=6)=%d' % cross(a,b))
# within-split
for k in [('stenosis','train'),('stenosis','val'),('stenosis','test')]:
    n,m,p = S[k]; print(k, 'n', len(n), 'md5 dup', len(m)-len(set(m)))
# masks: empty, tercile cuts, lesions per image
for s in ['train','val','test']:
    coco = json.loads((R/'stenosis'/s/'annotations'/f'{s}.json').read_text())
    anns = {}
    for a in coco['annotations']:
        if a['category_id']==26: anns.setdefault(a['image_id'],[]).append(a)
    empty=0; areas=[]; nles=[]
    for im in coco['images']:
        m = np.zeros((512,512),np.uint8)
        for a in anns.get(im['id'],[]):
            for poly in a['segmentation']:
                pts=np.round(np.array(poly,np.float32).reshape(-1,2)).astype(np.int32); cv2.fillPoly(m,[pts],1)
        if m.max()==0: empty+=1
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        areas += list(st[1:, cv2.CC_STAT_AREA]); nles.append(n-1)
    areas=np.array(areas); nles=np.array(nles)
    print(s, 'empty', empty, 'lesions', len(areas), 'median area', np.median(areas), 'terciles', np.percentile(areas,[100/3,200/3]),
          'frac<300', (areas<300).mean().round(3), 'single-lesion', (nles==1).mean().round(3))
