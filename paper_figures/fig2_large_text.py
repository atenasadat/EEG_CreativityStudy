"""Fig. 2 with larger text. Panels A-C reuse the plotted area of the original 300-dpi image unchanged
(only the star / n.s. labels inside it are re-set); all text, axes and panel D bars are redrawn.
Drawn at 371 pt (= \\linewidth); used at 0.92\\linewidth so figure + caption fit one page, which makes 9 pt text 8.3 pt.
The texts and numbers are set by hand for the current figure: if the data change, update them too.

Usage: python fig2_large_text.py ORIGINAL_PNG OUT_PREFIX"""
import io, sys, fitz
from PIL import Image, ImageDraw
SRC,OUT=sys.argv[1:3]   # original = output of fig2_behaviour.py
REG='/usr/share/fonts/opentype/urw-base35/NimbusRoman-Regular.otf'
BLD='/usr/share/fonts/opentype/urw-base35/NimbusRoman-Bold.otf'
FS=9; FT=10.5; FP=13
W,H=371,411
BLUE=(39/255,64/255,127/255); RED=(228/255,74/255,51/255); K=(0,0,0); G=(.6,.6,.6)
src=Image.open(SRC).convert('RGB')
doc=fitz.open(); pg=doc.new_page(width=W,height=H)
fr,fb=fitz.Font(fontfile=REG),fitz.Font(fontfile=BLD)
pg.insert_font(fontname='R',fontfile=REG); pg.insert_font(fontname='B',fontfile=BLD)
def text(x,y,s,fs=FS,ha='c',col=K,bold=False,rot=0):
    f=fb if bold else fr; w=f.text_length(s,fs); n='B' if bold else 'R'
    d={'l':0,'c':w/2,'r':w}[ha]
    p=fitz.Point(x-d,y) if rot==0 else fitz.Point(x,y+d)
    pg.insert_text(p,s,fontname=n,fontsize=fs,color=col,rotate=rot)
def line(x0,y0,x1,y1,w=.8,col=K,dash=None): pg.draw_line((x0,y0),(x1,y1),color=col,width=w,dashes=dash)
S=.152
def panel(letter,title,x,y,box,yt,ylabel,xt,masks,ylx=25):
    """box: crop in source px (left axis, top, right, bottom axis). yt: {label: source y}. masks: (cx, cy, half w, half h, new label)"""
    x0,y0,x1,y1=box; im=src.crop((x0-1,y0,x1+1,y1+2)); d=ImageDraw.Draw(im)
    for cx,cy,hw,hh,_ in masks: d.rectangle((cx-hw-x0+1,cy-hh-y0,cx+hw-x0+1,cy+hh-y0),fill='white')
    b=io.BytesIO(); im.save(b,'PNG')
    X=lambda p:x+(p-x0)*S
    Y=lambda p:y+(p-y0)*S
    pg.insert_image(fitz.Rect(X(x0-1),Y(y0),X(x1+1),Y(y1+2)),stream=b.getvalue())
    line(X(x0),Y(y0),X(x0),Y(y1)); line(X(x0),Y(y1),X(x1),Y(y1))
    for lab,p in yt.items(): line(X(x0)-3,Y(p),X(x0),Y(p)); text(X(x0)-5,Y(p)+3,lab,ha='r')
    for p,labs in xt:
        line(X(p),Y(y1),X(p),Y(y1)+3)
        for i,l in enumerate(labs): text(X(p),Y(y1)+12+10*i,l)
    for cx,cy,_,_,l in masks: text(X(cx),Y(cy)+(5.5 if '*' in l else 3),l,fs=12 if '*' in l else FS)
    text(X((x0+x1)/2),y-5,title,fs=FT); text(x-34,y-4,letter,fs=FP,bold=True,ha='l')
    text(x-ylx+3,(Y(y0)+Y(y1))/2,ylabel,rot=90)
    return X,Y
U,L=['Unassisted'],['LLM-assisted']
Y1=16; XA,XB=38,38+118+40+22
panel('A','Insights',XA,Y1,(274,106,1010,876),{str(v):841-44.5*v for v in range(0,17,2)},'Confirmed aha moments',
      [(475,U),(809,L)],[(642,155,40,16,'**')],ylx=22)
panel('B','Time on task',XB,Y1,(1173,106,1909,876),{'10':876,'20':743,'30':611,'40':478,'50':346,'60':213},'Time on task (min, 2 tasks)',
      [(1374,U),(1708,L)],[(1541,143,45,16,'n.s.')],ylx=22)
Y2=Y1+117+33; XC=38
L2=['LLM-','assisted']
X,Y=panel('C','Time use',XC,Y2,(2072,106,3065,876),{'0':876,'20':739,'40':601,'60':464,'80':327,'100':189},'Share of coded task time (%)',
      [(2188,U),(2418,L2),(2718,U),(2949,L2)],[(2303,222,45,16,'***'),(2833,317,45,16,'***')],ylx=26)
text(X(2303),Y2+9,'Edit code',fs=10); text(X(2833),Y2+9,'Read',fs=10)
# key to the right of C
kx,ky=XB+4,Y2+3; tx=kx+24
line(kx,ky-3,kx+18,ky-3,.9,G); text(tx,ky,'In the main ERP sample',ha='l'); text(tx,ky+11,'(N = 15)',ha='l')
ky+=28; line(kx,ky-3,kx+18,ky-3,.9,G,'[3 2] 0'); text(tx,ky,'No aha moment in at',ha='l'); text(tx,ky+11,'least one condition',ha='l')
ky+=28; c=(kx+9,ky-3); r=4; pg.draw_polyline([(c[0],c[1]-r),(c[0]+r,c[1]),(c[0],c[1]+r),(c[0]-r,c[1]),(c[0],c[1]-r)],color=K,fill=(1,1,1),width=.9)
text(tx,ky,'Mean (A, B)',ha='l'); text(tx,ky+11,'Box: median and IQR',ha='l')
ky+=28; line(kx,ky-3,kx+18,ky-3,2,(.3,.3,.3)); text(tx,ky,'Mean (C)',ha='l')
ky+=20; text(kx,ky,'Paired Wilcoxon tests:',ha='l'); text(kx,ky+11,'** p < 0.01, *** p < 0.001,',ha='l'); text(kx,ky+22,'n.s. not significant',ha='l')
# panel D: bar edges measured in the original image, 0% at px 274.5, 100% at px 3064
Y3=Y2+117+41; x0,x1=58,361
P=lambda px:x0+(px-274.5)/(3064-274.5)*(x1-x0)
rgb=lambda *c:tuple(v/255 for v in c)
C=dict(edit=rgb(27,111,106),read=rgb(124,196,187),idea=rgb(233,196,106),ai=rgb(142,107,176),help=rgb(201,182,222),run=rgb(154,163,173),oth=rgb(217,221,225))
rows=[('Unassisted',BLUE,[('edit',274.5,1895,'58%'),('read',1895,2295,'14%'),('idea',2295,2890,'21%'),('run',2890,3032,'5%'),('oth',3032,3064,'')]),
      ('LLM-assisted',RED,[('edit',274.5,1046,'28%'),('read',1046,1895,'30%'),('idea',1895,2287,'14%'),('ai',2287,2810,'19%'),('help',2810,2872,''),('run',2872,3033,'6%'),('oth',3033,3064,'')])]
text(4,Y3-4,'D',fs=FP,bold=True,ha='l'); text((x0+x1)/2,Y3-5,'Time budget',fs=FT)
y=Y3+1
for name,col,seg in rows:
    text(x0-4,y+10,name,ha='r',col=col)
    for k,a,b,l in seg:
        pg.draw_rect(fitz.Rect(P(a),y,P(b),y+14),color=(1,1,1),fill=C[k],width=.7)
        if l: text((P(a)+P(b))/2,y+10,l,col=(1,1,1) if k in('edit','ai') else K)
    y+=17
line(x0,y-1,x1,y-1)
for v in range(0,101,20):
    xx=x0+v/100*(x1-x0); line(xx,y-1,xx,y+2); text(xx,y+11,str(v))
text((x0+x1)/2,y+22,'Share of coded task time (%), mean of 19 participants')
leg=[[('edit','Edit code'),('read','Read'),('idea','Ideate'),('ai','Prompt or accept Copilot')],[('help','Edit with Copilot help'),('run','Run code'),('oth','Other or uncoded')]]
y+=35
for r in leg:
    w=sum(13+fr.text_length(t,FS) for _,t in r)+12*(len(r)-1); xx=(W-w)/2
    for k,t in r:
        pg.draw_rect(fitz.Rect(xx,y-7,xx+10,y),color=None,fill=C[k]); text(xx+13,y,t,ha='l'); xx+=13+fr.text_length(t,FS)+12
    y+=13
print('content bottom',y,'page',H)
doc.save(OUT+'.pdf',garbage=4,deflate=True)
pg.get_pixmap(dpi=600,alpha=False).save(OUT+'.png')
sizes=[s['size'] for b in pg.get_text('dict')['blocks'] if b['type']==0 for l in b['lines'] for s in l['spans']]
off=[s['text'] for b in pg.get_text('dict')['blocks'] if b['type']==0 for l in b['lines'] for s in l['spans'] if s['bbox'][0]<0 or s['bbox'][2]>W]
print('font sizes on the page: min %.1f max %.1f pt'%(min(sizes),max(sizes)),'| text outside page:',off)
