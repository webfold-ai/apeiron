import struct,sys,collections
f=open(sys.argv[1],'rb')
def rd(fmt):
    n=struct.calcsize(fmt); return struct.unpack('<'+fmt,f.read(n))
magic,ver,nt,nkv=rd('I I Q Q')
kv={}
for _ in range(nkv):
    kl,=rd('Q'); key=f.read(kl).decode()
    t,=rd('I')
    if t==0: v,=rd('B'); v=bool(v)
    elif t==1: v,=rd('b')
    elif t==2: v,=rd('H')
    elif t==3: v,=rd('h')
    elif t==4: v,=rd('I')
    elif t==5: v,=rd('i')
    elif t==6: v,=rd('f')
    elif t==7: v,=rd('?')
    elif t==8: l,=rd('Q'); v=f.read(l).decode()
    elif t==9:
        at,=rd('I'); n,=rd('Q'); v=[None]*n
        for i in range(n):
            if at==8: l,=rd('Q'); v[i]=f.read(l).decode()
            elif at==4: v[i],=rd('I')
            elif at==5: v[i],=rd('i')
            elif at==6: v[i],=rd('f')
            else: raise SystemExit('arr %d'%at)
    elif t==10: v,=rd('Q')
    elif t==11: v,=rd('q')
    elif t==12: v,=rd('d')
    else: raise SystemExit('kv type %d'%t)
    kv[key]=v
tens=[]
for _ in range(nt):
    nl,=rd('Q'); nm=f.read(nl).decode()
    nd,=rd('I'); dims=tuple(rd('Q')[0] for _ in range(nd))
    ty,=rd('I'); off,=rd('Q')
    tens.append((nm,ty,dims,off))
def sz(ty,dims):
    import math
    n=1
    for d in dims: n*=d
    blk={0:1,1:1,2:32,3:32,6:32,7:32,8:32,9:32,10:256,11:256,12:256,13:256,14:256,15:256,16:256}[ty]
    bb={0:4,1:2,2:18,3:20,6:22,7:24,8:34,9:36,10:84,11:110,12:144,13:176,14:210,15:292,16:66}[ty]
    bpb=bb/blk
    return n*bpb
names={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS'}
tot=0; emb=0
agg=collections.defaultdict(int)
for nm,ty,dims,off in tens:
    b=sz(ty,dims); tot+=b
    if nm=='token_embd.weight': emb+=b
    key=nm.split('.',2)
    kind=key[2] if len(key)>2 else nm
    agg[(kind,names.get(ty,ty))]+=b
print(f"tensors={len(tens)} total={tot/1e6:.2f} MB excl token_embd={(tot-emb)/1e6:.3f} MB ({tot-emb} B)")
for (k,t),b in sorted(agg.items()):
    print(f"  {k:14s} {str(t):6s} {b/1e6:8.1f} MB")
