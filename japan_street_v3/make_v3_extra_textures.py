import numpy as np, os
from PIL import Image, ImageFilter
rng=np.random.default_rng(1729)
OUT='japan_street_v3/assets/textures_ai'
os.makedirs(OUT, exist_ok=True)
def save(name, arr):
    Image.fromarray(np.clip(arr,0,255).astype(np.uint8)).save(os.path.join(OUT,name))
    print('saved',name)
# denim: indigo twill weave, tileable
n=1024; yy,xx=np.mgrid[0:n,0:n]
twill=np.sin(((xx+yy)%4)/4*2*np.pi)*10
slub=np.sin(yy*0.11)*5+rng.normal(0,4,(n,n))
den=np.dstack([np.full((n,n),44.)+twill+slub, np.full((n,n),60.)+twill+slub, np.full((n,n),96.)+twill*1.4+slub])
save('denim_color.png', den)
# cotton weave (neutral, tinted in material)
ca=((xx//2+yy//2)%2)*14-7+rng.normal(0,3,(n,n))
cot=np.dstack([150+ca,150+ca,148+ca])
save('cotton_color.png', cot)
# skin micro texture (subtle)
base=np.dstack([198*np.ones((n,n)),160*np.ones((n,n)),134*np.ones((n,n))])
noise=np.array(Image.fromarray((rng.normal(128,16,(n,n))).clip(0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)),float)-128
pores=np.array(Image.fromarray((rng.normal(128,22,(n,n))).clip(0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)),float)-128
skin=base+noise[...,None]*0.35+pores[...,None]*0.18
save('skin_color.png', skin)
# bump companions from AI color maps
for name in ['asphalt','sidewalk','kawara','stucco','shutter','canopy']:
    im=Image.open(f'{OUT}/{name}_color.png').convert('L')
    im=im.filter(ImageFilter.GaussianBlur(0.7))
    im.save(f'{OUT}/{name}_bump_ai.png')
    print('bump',name)
# bakery interior: crop cafe right half (pastry case) + warm boost
cafe=Image.open(f'{OUT}/cafe_interior.png').convert('RGB')
w,h=cafe.size
crop=cafe.crop((int(w*0.52),int(h*0.18),int(w*0.99),int(h*0.82))).resize((1024,768),Image.LANCZOS)
arr=np.array(crop).astype(float); arr[...,0]*=1.06; arr[...,1]*=1.0; arr[...,2]*=0.9
Image.fromarray(np.clip(arr,0,255).astype(np.uint8)).save(f'{OUT}/bakery_interior.png')
print('bakery done')
# vending front: crop machine body to 1.03:1.83 ratio, drop header logo band
v=Image.open(f'{OUT}/vending_front.png').convert('RGB')
w,h=v.size  # 720x1280
cw=int(w*0.82); ch=int(cw/0.563)
x0=(w-cw)//2; y0=int(h*0.10)
v.crop((x0,y0,x0+cw,y0+ch)).save(f'{OUT}/vending_front_crop.png')
print('vending crop done', cw, ch)
