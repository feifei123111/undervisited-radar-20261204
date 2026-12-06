import json,os;from math import*;from statistics import median
n=lambda g,k:float(g.get(k,0)or 0)
b=lambda g:[v or 0 for v in g.get("daily_visits")or[]]
c=lambda x,k:x/(x+k)if x>0 else 0
g=lambda x:0 if x<-30 else 1 if x>30 else 1/(1+exp(-x))
def i(v):
 n=len(v)
 if n<2:return 0,0
 a=b=c=0
 for j,x in enumerate(v):y=log(x+1);a+=y;b+=j*y;c+=y*y
 u=n*(n-1)/2;s=(b-u*a/n)/(u*(n+1)/6);e=(a-s*u)/n;tt=c-a*a/n
 if tt<=0:return s,0
 return s,max(0,min(1,1-(c-e*a-s*b)/tt))
def l(v,m,s):
 a=max(0,min(.35,exp(s)-1));r=1+a
 return v+30*m if a<=0 else v+m*r*(r**30-1)/a
h=lambda x,y:c(x,.06)+2*y*c(min(x,.28),.07)
def m(o,d):
 S=sum(d)
 if S<=0:return None
 s,R,l7,r7,la,ra=i(d)+i(d[-7:])+i(d[d.index(next(x for x in d if x>0)):]);l3=sum(d[-3:])/len(d[-3:]);lr=log((l3+1)/((S-3*l3)/(len(d)-3)+1))if len(d)>3 else 0;q=d[-1]/l3 if l3>0 else 0;v=n(o,"visits");ag=n(o,"days_since_release");z=sum(x>0 for x in d);F=c(n(o,"favorites")/max(v,1),.03);r=h(s,R);B=r+.3*r7*c(l7,.07)if z<=10 else r
 e=.7*(c(min(lr,2.5),.7)if z<=6 else c(lr,.7))+.9*F+.65*c(n(o,"avg_session_min"),7)+1.22*c(max(l3,d[-1]),300)+.3*c(d[-1],300)+.25*((q>.5)+(.8<=q<=1.6))+.4*R*F
 if z>=3:e-=.5*max(0,r-h(la,ra)-.1)
 e-=min(1,max(0,(z-1)/4))*3*max(0,max(d)/S-.3)
 e-=2.1*max(0,s-.32)*(1 if 5<=ag<=14 else .35)
 e-=ag>90
 e-=.8*g(-(log(max(l(v,l3,s),l(v,l3,l7),1)/90000)/.4))
 return e,B,z
def y(gs):
 sl=[];cd=[]
 for h in gs:
  d=b(h)
  if n(h,"visits")>=25000:
   if len(d)>1:sl.append(i(d)[0])
  elif f:=m(h,d):cd.append((f,str(h.get("id"))))
 w=median(sl)if sl else 0
 if not cd or w<-.016:return[]
 cd=[((1 if nz>6 or w>=.01 else .55 if w<-.004 else .85)*bs+e,nz,gid)for(e,bs,nz),gid in cd];cd.sort(key=lambda z:(-z[0],z[2]))
 ps=[g(-5.3171+2.2718*(a-1.8847)/1.6043-.3956*(e:=1 if u<=6 else 0)+.6144*e*w*20)for a,u,_ in cd]
 if ps[0]<.05:return[]
 mc=min(round(.8*max(0,-1.207+.9413*sum(ps)+162.93*max(w,0))),10);bk=0;be=-1;sm=0
 for k in range(1,min(10,len(ps))+1):
  sm+=ps[k-1]/log2(k+1);e=sm/sum(1/log2(j+1)for j in range(1,max(k,mc)+1))
  if e>be:be,bk=e,k
 return[gid for _,_,gid in cd[:bk]]
def R(p):
 try:d=json.loads(open(p,"rb").read())
 except:d=None
 return json.dumps({"ranked":y(d if type(d)is list else next((v for v in d.values()if type(v)is list),[])if type(d)is dict else[])})+"\n"
s=os.getenv("MAKEFUN_INPUT_DIR","/input");d=os.getenv("MAKEFUN_OUTPUT_DIR","/output")
if os.path.isdir(s):
 os.makedirs(d,exist_ok=True)
 for e in os.listdir(s):
  if e.endswith(".in"):open(f"{d}/{e[:-3]}.out","w").write(R(s+"/"+e))
elif os.path.isfile(s):open(d,"w").write(R(s))
