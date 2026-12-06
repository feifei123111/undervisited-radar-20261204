import json,os,sys;from math import*;from statistics import median
D=[0.]+[1/log2(i+1)for i in range(1,32)]
def t(x):
 try:return float(x)
 except(TypeError,ValueError):return 0.
n=lambda g,k:t(g.get(k,0))
b=lambda g:[t(v)for v in g.get("daily_visits")or[]]
c=lambda x,k:x/(x+k)if x>0 else 0.
g=lambda x:0.if x<-30 else 1.if x>30 else 1./(1.+exp(-x))
def i(v):
 n=len(v)
 if n<2:return 0.,0.
 l=[log(x+1.)for x in v];mx=(n-1)/2.;my=sum(l)/n;na=0.;da=0.
 for j,y in enumerate(l):d=j-mx;na+=d*(y-my);da+=d*d
 if not da:return 0.,0.
 s=na/da;ic=my-s*mx;sr=0.;tt=0.
 for j,y in enumerate(l):f=ic+s*j;sr+=(y-f)**2;tt+=(y-my)**2
 if tt<=0:return s,0.
 return s,max(0.,min(1.,1.-sr/tt))
def l(v,m,s):
 a=max(0.,min(.35,exp(s)-1.));p=v;q=m
 for _ in range(30):q*=1.+a;p+=q
 return p
def m(g):
 d=b(g)
 if not d or sum(d)<=0:return None
 s,r2=i(d);l7,r7=i(d[-7:]);fz=next(j for j,v in enumerate(d)if v>0)
 la,ra=i(d[fz:]);l3=sum(d[-3:])/len(d[-3:]);lr=log((l3+1.)/(sum(d[:-3])/len(d[:-3])+1.))if len(d)>3 else 0.;q=d[-1]/l3 if l3>0 else 0.;dm=max(d)/sum(d);v=n(g,"visits")
 return s,r2,l7,r7,la,ra,l3,d[-1],lr,q,dm,n(g,"favorites")/max(v,1.),n(g,"avg_session_min"),n(g,"days_since_release"),sum(x>0 for x in d),l(v,l3,s),l(v,l3,l7)
r=lambda x,y:c(x,.06)+2.*y*c(min(x,.28),.07)
def s(f,w):
 ls,r2,l7,r7,la,ra,l3,l1,lr,qq,dm,fv,se,ag,nz,pf,p7=f;F=c(fv,.03);L=c(lr,.7)
 b=r(ls,r2)
 if nz<=10:b+=.3*r7*c(l7,.07)
 e=(1.if nz>6 else .55 if w<-.004 else .85 if w<.01 else 1.)*b
 if nz>=3:e-=.5*max(0.,r(ls,r2)-r(la,ra)-.1)
 e+=.7*L;e+=.9*F;e+=.65*c(se,7.);e+=1.22*c(max(l3,l1),300.);e+=.3*c(l1,300.);e+=.5*(1.if .8<=qq<=1.6 else .5 if qq>.5 else 0.);e+=.4*r2*F
 dr=min(1.,max(0.,(nz-1)/4.));e-=dr*3.*max(0.,dm-.3)
 fa=max(0.,ls-.32)*(1.if 5<=ag<=14 else .35);e-=2.1*fa
 if ag>90:e-=1.
 pj=max(pf,p7);z=(log(max(pj,1.))-log(90000.))/.4;e-=.8*g(-z)
 if nz<=6:e-=.7*(L-c(min(lr,2.5),.7))
 return e
def w(m):f=int(floor(m));t=sum(D[1:f+1]);return t+(m-f)*D[f+1]if f+1<len(D)else t
def x(ps,b):
 mc=min(b,10.);bk=0;be=-1.
 for k in range(1,min(10,len(ps))+1):e=sum(ps[i]*D[i+1]for i in range(k))/w(max(float(k),mc));be,bk=(e,k)if e>be else(be,bk)
 return bk
def y(gs):
 s_=[i(z)[0]for h in gs if n(h,"visits")>=25000 and len(z:=b(h))>=2];w=median(s_)if s_ else 0.
 if w<-.016:return[]
 cd=[(s(f,w),f[14],str(h.get("id")))for h in gs if not n(h,"visits")>=25000 and (f:=m(h))is not None]
 if not cd:return[]
 cd.sort(key=lambda z:(-z[0],z[2]))
 ps=[g(-5.3171+2.2718*(a-1.8847)/1.6043-.3956*(e:=1.if b<=6 else 0.)+.6144*e*w*20.)for a,b,_ in cd]
 if ps[0]<.05:return[]
 return[h for _,_,h in cd[:x(ps,min(20.,max(0.,.8*(-1.207+.9413*sum(ps)+1.6293*max(w,0.)*100.))))]]
def j(x):
 try:return json.loads(x)
 except ValueError:return None
def z(x):
 d=j(x)
 if isinstance(d,list):return d
 if isinstance(d,dict):return next((d[k]for k in("games","data","entries","snapshot")if isinstance(d.get(k),list)),[])
 return[it for ln in x.splitlines()if ln.strip()for it in[j(ln.strip())]if isinstance(it,dict)]
A=lambda x:{"ranked":y(z(x))}
def B(s,d):open(d,"w").write(json.dumps(A(open(s,encoding="utf-8").read()))+"\n")
def C(s,d):
 os.makedirs(d,exist_ok=True)
 for e in sorted(os.listdir(s)):B(os.path.join(s,e),os.path.join(d,e[:-3]+".out"))if e.endswith(".in")else 0
def F(r):sys.stdout.write(json.dumps(r)+"\n")
def G():F(A(sys.stdin.read()))
def main(a):
 x=a[1:]
 if x:s=x[0];d=x[1]if len(x)>1 else s
 else:s=os.environ.get("MAKEFUN_INPUT_DIR","/input");d=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
 C(s,d)if os.path.isdir(s)else B(s,d)if len(x)>1 and os.path.isfile(s)else F(A(open(s,encoding="utf-8").read()))if len(x)==1 and os.path.isfile(s)else G()
 return 0
if __name__=="__main__":sys.exit(main(sys.argv))
