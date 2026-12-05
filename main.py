#!/usr/bin/env python3
# Undervisited Radar v4: log-space growth + quality terms + penalties
# (v4: slope-inflation vs active window; B-hat x0.8), calibration,
# week gate, E[DCG] sizing. Practice 10.719/13. Stdlib only.
import json,math,os,statistics,sys
E=25000;M=10;P=30;G=.35;SC=.28;DL=.3;FO=.32;A0=5;A1=14;FE=.35;OA=90;YN=6
LW=7;LM=10;SHC=90000.;SHT=.4;QBL=-.004;NBL=.01;YQ=.55;YNM=.85;WG=-.016
GT=.05;PR=.5;PF=.1;PN=3;MU=1.8847;SD=1.6043;W=(-5.3171,2.2718,-.3956,.6144)
BC=(-1.207,.9413,1.6293);BS=.8
D=[0.]+[1./math.log2(i+1)for i in range(1,32)]
def N(g,k):
 try:return float(g.get(k,0))
 except(TypeError,ValueError):return 0.
def S(g):
 r=g.get("daily_visits")or[];o=[]
 for v in r:
  try:o.append(float(v))
  except(TypeError,ValueError):o.append(0.)
 return o
def st(x,k):return x/(x+k)if x>0 else 0.
def sg(x):return 0. if x<-30 else 1. if x>30 else 1./(1.+math.exp(-x))
def lf(v):
 n=len(v)
 if n<2:return 0.,0.
 l=[math.log(x+1.)for x in v];mx=(n-1)/2.;my=sum(l)/n;na=0.;da=0.
 for i,y in enumerate(l):
  d=i-mx;na+=d*(y-my);da+=d*d
 if not da:return 0.,0.
 s=na/da;ic=my-s*mx;sr=0.;tt=0.
 for i,y in enumerate(l):
  f=ic+s*i;sr+=(y-f)**2;tt+=(y-my)**2
 if tt<=0:return s,0.
 return s,max(0.,min(1.,1.-sr/tt))
def rs(d):
 l3=sum(d[-3:])/len(d[-3:])
 lr=math.log((l3+1.)/(sum(d[:-3])/len(d[:-3])+1.))if len(d)>3 else 0.
 return l3,lr,d[-1]/l3 if l3>0 else 0.,max(d)/sum(d)
def pt(v,l3,ls):
 g=max(0.,min(G,math.exp(ls)-1.));p=v;l=l3
 for _ in range(P):
  l*=1.+g;p+=l
 return p
def gf(g):
 d=S(g)
 if not d or sum(d)<=0:return None
 ls,r2=lf(d);l7,r7=lf(d[-LW:]);fz=next(i for i,v in enumerate(d)if v>0)
 la,ra=lf(d[fz:]);l3,lr,q,dm=rs(d);v=N(g,"visits")
 return dict(ls=ls,r2=r2,l7=l7,r7=r7,la=la,ra=ra,l3=l3,l1=d[-1],lr=lr,q=q,
  dm=dm,fv=N(g,"favorites")/max(v,1.),fc=N(g,"favorites"),
  se=N(g,"avg_session_min"),ag=N(g,"days_since_release"),
  nz=sum(1 for x in d if x>0),pf=pt(v,l3,ls),p7=pt(v,l3,l7))
def ws(gs):
 s=[]
 for g in gs:
  if N(g,"visits")>=E:
   d=S(g)
   if len(d)>=2:s.append(lf(d)[0])
 return statistics.median(s)if s else 0.
def qb(q):return 1. if .8<=q<=1.6 else .5 if q>.5 else 0.
def ym(nz,w):return 1. if nz>YN else YQ if w<QBL else YNM if w<NBL else 1.
def sb(ls,r2):return st(ls,.06)+2.*r2*st(min(ls,SC),.07)
def sc(f,w):
 b=sb(f["ls"],f["r2"])
 if f["nz"]<=LM:b+=.3*f["r7"]*st(f["l7"],.07)
 s=ym(f["nz"],w)*b
 if f["nz"]>=PN:s-=PR*max(0.,sb(f["ls"],f["r2"])-sb(f["la"],f["ra"])-PF)
 s+=.7*st(f["lr"],.7);s+=.9*st(f["fv"],.03);s+=.65*st(f["se"],7.)
 s+=1.22*st(max(f["l3"],f["l1"]),300.);s+=.3*st(f["l1"],300.)
 s+=.5*qb(f["q"]);s+=.4*f["r2"]*st(f["fv"],.03)
 dr=min(1.,max(0.,(f["nz"]-1)/4.));s-=dr*3.*max(0.,f["dm"]-DL)
 fa=max(0.,f["ls"]-FO)*(1. if A0<=f["ag"]<=A1 else FE);s-=2.1*fa
 if f["ag"]>OA:s-=1.
 pj=max(f["pf"],f["p7"]);z=(math.log(max(pj,1.))-math.log(SHC))/SHT;s-=.8*sg(-z)
 if f["nz"]<=YN:s-=.7*(st(f["lr"],.7)-st(min(f["lr"],2.5),.7))
 return s
def bp(s,nz,w):
 y=1. if nz<=YN else 0.
 return sg(W[0]+W[1]*(s-MU)/SD+W[2]*y+W[3]*y*w*20.)
def eb(ps,w):
 a,b,c=BC;return min(20.,max(0.,BS*(a+b*sum(ps)+c*max(w,0.)*100.)))
def ds(m):
 f=int(math.floor(m));t=sum(D[1:f+1])
 if f+1<len(D):t+=(m-f)*D[f+1]
 return t
def cl(ps,b):
 mc=min(b,10.);bk=0;be=-1.
 for k in range(1,min(M,len(ps))+1):
  e=sum(ps[i]*D[i+1]for i in range(k))/ds(max(float(k),mc))
  if e>be:be,bk=e,k
 return bk
def rk(gs):
 w=ws(gs)
 if w<WG:return[]
 cd=[]
 for g in gs:
  if N(g,"visits")>=E:continue
  f=gf(g)
  if f is None:continue
  cd.append((sc(f,w),f["nz"],str(g.get("id"))))
 if not cd:return[]
 cd.sort(key=lambda t:(-t[0],t[2]))
 ps=[bp(s,nz,w)for s,nz,_ in cd]
 if ps[0]<GT:return[]
 return [g for _,_,g in cd[:cl(ps,eb(ps,w))]]
def lg(t):
 try:d=json.loads(t)
 except ValueError:d=None
 if isinstance(d,list):return d
 if isinstance(d,dict):
  for k in("games","data","entries","snapshot"):
   if isinstance(d.get(k),list):return d[k]
  return[]
 gs=[]
 for ln in t.splitlines():
  ln=ln.strip()
  if not ln:continue
  try:it=json.loads(ln)
  except ValueError:continue
  if isinstance(it,dict):gs.append(it)
 return gs
def an(t):return{"ranked":rk(lg(t))}
def pf(s,d):
 with open(s,encoding="utf-8")as f:r=an(f.read())
 with open(d,"w",encoding="utf-8")as f:json.dump(r,f);f.write("\n")
def pd(sd,dd):
 os.makedirs(dd,exist_ok=True)
 for n in sorted(os.listdir(sd)):
  if n.endswith(".in"):pf(os.path.join(sd,n),os.path.join(dd,n[:-3]+".out"))
def sa():
 r=an(sys.stdin.read());json.dump(r,sys.stdout);sys.stdout.write("\n")
def main(a):
 x=a[1:]
 if len(x)>=2:
  s,d=x[0],x[1]
  if os.path.isdir(s):pd(s,d)
  elif os.path.isfile(s):pf(s,d)
  else:sa()
  return 0
 if len(x)==1:
  s=x[0]
  if os.path.isdir(s):pd(s,s)
  elif os.path.isfile(s):
   with open(s,encoding="utf-8")as f:r=an(f.read())
   json.dump(r,sys.stdout);sys.stdout.write("\n")
  else:sa()
  return 0
 i=os.environ.get("MAKEFUN_INPUT_DIR","/input")
 o=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
 if os.path.isdir(i):pd(i,o)
 else:sa()
 return 0
if __name__=="__main__":sys.exit(main(sys.argv))
