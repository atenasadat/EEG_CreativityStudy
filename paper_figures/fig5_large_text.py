"""Fig. 5 with larger text. The plotted areas of the original 300-dpi image are reused; only the old
text and legend keys inside them are removed (filled from the nearest background pixel) and re-set larger.
Drawn at \\linewidth (371 pt), so font sizes below are the sizes on the page.
The texts and numbers are set by hand for the current figure: if the data change, update them too.

Usage: python fig5_large_text.py ORIGINAL_PNG OUT_PREFIX"""
import io, sys, fitz, numpy as np
from PIL import Image
SRC,OUT=sys.argv[1:3]   # original = output of robustness_checks/08_fig_noninsight.py, paper colors
REG='/usr/share/fonts/opentype/urw-base35/NimbusRoman-Regular.otf'; BLD='/usr/share/fonts/opentype/urw-base35/NimbusRoman-Bold.otf'
FS,FT,FP=9,10.5,13; W,H=371,276; S=.128
K=(0,0,0); BLUE=(39/255,64/255,127/255); RED=(228/255,74/255,51/255); GR=(.55,.57,.6)
src=np.asarray(Image.open(SRC).convert('RGB')).astype(int); clean=src.copy()
# boxes (x0,y0,x1,y1) holding old text / legend keys, and the background colours allowed there
def fill(box):
    x0,y0,x1,y1=box; r=src[y0:y1,x0:x1]
    # background = light pixels that are not anti-aliased text: all palette colours in these boxes are lighter than 215
    ok=r.min(2)>=215
    k=np.pad(ok,2,constant_values=True); ok2=ok.copy()
    for dy in range(-2,3):
        for dx in range(-2,3): ok2&=k[2+dy:2+dy+ok.shape[0],2+dx:2+dx+ok.shape[1]]
    ys,xs=np.nonzero(ok2); by,bx=np.nonzero(~ok2); pts=np.stack([ys,xs],1)
    for i in range(0,len(by),400):
        d=(by[i:i+400,None]-ys[None])**2+(bx[i:i+400,None]-xs[None])**2; j=d.argmin(1)
        clean[y0+by[i:i+400],x0+bx[i:i+400]]=r[ys[j],xs[j]]
BOX={'A':[(214,704,496,794)],'B':[(1537,700,1820,794)],'C':[(206,1108,728,1212),(868,1664,1266,1760)],'D':[(1539,1138,1600,1182),(2236,1104,2600,1146)]}
for v in BOX.values():
    for b in v: fill(b)
doc=fitz.open(); pg=doc.new_page(width=W,height=H)
fr,fb=fitz.Font(fontfile=REG),fitz.Font(fontfile=BLD); pg.insert_font(fontname='R',fontfile=REG); pg.insert_font(fontname='B',fontfile=BLD)
def text(x,y,s,fs=FS,ha='c',col=K,bold=False,rot=0):
    f=fb if bold else fr; w=f.text_length(s,fs); d={'l':0,'c':w/2,'r':w}[ha]
    pg.insert_text((x-d,y) if rot==0 else (x,y+d),s,fontname='B' if bold else 'R',fontsize=fs,color=col,rotate=rot)
def line(x0,y0,x1,y1,w=.8,col=K,dash=None): pg.draw_line((x0,y0),(x1,y1),color=col,width=w,dashes=dash)
M='\u2212'
def panel(L,title,x,y,x0,y0,yt,xt,xl,yl,ylx):
    x1,y1=x0+1105,y0+706
    b=io.BytesIO(); Image.fromarray(clean[y0:y1+1,x0:x1].astype('uint8')).save(b,'PNG')
    X=lambda p:x+(p-x0)*S
    Y=lambda p:y+(p-y0)*S
    pg.insert_image(fitz.Rect(X(x0),Y(y0),X(x1),Y(y1+1)),stream=b.getvalue())
    line(X(x0),Y(y0),X(x0),Y(y1)); line(X(x0),Y(y1),X(x1-2),Y(y1))
    for l,p in yt: line(X(x0)-3,Y(p),X(x0),Y(p)); text(X(x0)-5,Y(p)+3,l,ha='r')
    for l,p in xt: line(X(p),Y(y1),X(p),Y(y1)+3); text(X(p),Y(y1)+12,l)
    text(X((x0+x1)/2),Y(y1)+23,xl); text(X((x0+x1)/2),y-6,title,fs=FT); text(x-30,y-5,L,fs=FP,bold=True,ha='l')
    if yl: text(x-ylx,(Y(y0)+Y(y1))/2,yl,rot=90)
    return X,Y
def key(x,y,col,name):
    line(x,y-3,x+11,y-3,1.5,col); text(x+14,y,name,ha='l')
    line(x,y+7,x+11,y+7,1.5,GR,"[4 3] 0"); text(x+14,y+10,'Random moments',ha='l')
XA,XB=32,222; Y1,Y2=18,157
t0=[(M+'0.5',0),(M+'0.4',220),(M+'0.3',441),(M+'0.2',661),(M+'0.1',881),('0.0',1102)]
ya=[('6',125),('4',251),('2',376),('0',501),(M+'2',627),(M+'4',752)]
mu='\u00b5V'
panel('A','Unassisted',XA,Y1,189,118,ya,[(l,189+p) for l,p in t0],'Time relative to event (s)',f'Cluster amplitude ({mu})',19)
panel('B','LLM-assisted',XB,Y1,1512,118,ya,[(l,1512+p) for l,p in t0],'Time relative to event (s)','',19)
key(XA+58,Y1+76,BLUE,'Insight'); key(XB+58,Y1+76,RED,'Insight')
panel('C',f'Unassisted {M} LLM-assisted',XA,Y2,189,1085,[('2',1166),('0',1270),(M+'2',1374),(M+'4',1478),(M+'6',1581),(M+'8',1685),(M+'10',1789)],
      [(l,189+p) for l,p in t0],'Time relative to event (s)',f'Difference ({mu})',20)
key(XA+58,Y2+76,K,'Insight')
text(XA+3,Y2+7,'Random moments, Wilcoxon:',ha='l'); text(XA+3,Y2+17,'W = 54, p = 0.762',ha='l')
X,Y=panel('D','1,000 random-moment draws',XB,Y2,1512,1085,[('0',1791),('20',1656),('40',1520),('60',1384),('80',1249),('100',1113)],
      [(M+'4',1681),(M+'2',1912),('0',2144),('2',2375),('4',2606)],f'Window-mean difference ({mu})','Number of draws',21)
text(X(1534)+2,Y2+15,'Insight',ha='l'); text(XB+145,Y2+4,'p < 0.05 in',ha='r'); text(XB+145,Y2+14,'4.4% of draws',ha='r')
doc.save(OUT+'.pdf',garbage=4,deflate=True); pg.get_pixmap(dpi=600,alpha=False).save(OUT+'.png')
sp=[s for b in pg.get_text('dict')['blocks'] if b['type']==0 for l in b['lines'] for s in l['spans']]
print('font min %.1f max %.1f'%(min(s['size'] for s in sp),max(s['size'] for s in sp)),'outside:',[s['text'] for s in sp if s['bbox'][0]<0 or s['bbox'][2]>W or s['bbox'][3]>H])
# changed source pixels must all lie inside the old-text boxes, and must not include curve pixels
ch=np.abs(clean-src).max(2)>0; ins=np.zeros_like(ch)
for v in BOX.values():
    for x0,y0,x1,y1 in v: ins[y0:y1,x0:x1]=True
print('changed pixels outside old-text boxes:',int((ch&~ins).sum()))
