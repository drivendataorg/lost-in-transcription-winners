"""9 Sep: pengaman loop dekode — runtuhkan pengulangan n-gram beruntun (per sampel, deterministik)."""
def potong_ulang(t, maks1=3, maks2=3, maks3=2):
    out=t.split()
    for n,maks in ((5,maks3),(4,maks3),(3,maks3),(2,maks2),(1,maks1)):
        j=0; res=[]
        while j<len(out):
            g=out[j:j+n]
            if len(g)<n: res.extend(out[j:]); break
            k=1
            while out[j+k*n:j+(k+1)*n]==g: k+=1
            res.extend(g*min(k,maks)); j+=k*n
        out=res
    return ' '.join(out)
