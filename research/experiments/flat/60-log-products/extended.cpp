// Independent accumulation of polynomial products using two binary64 limbs.
// Build with -ffp-contract=off. std::fma is explicit where required.
#include <cmath>
#include <algorithm>
#include <vector>

struct Pair {
    double hi,lo;
    Pair(double x=0,double y=0):hi(x),lo(y){}
};
inline Pair normalize(double x,double y){
    const double s=x+y;
    return Pair(s,y-(s-x));
}
inline Pair operator+(Pair a, Pair b){
    const double s=a.hi+b.hi,t=s-a.hi;
    const double e=(a.hi-(s-t))+(b.hi-t);
    return normalize(s,e+(a.lo+b.lo));
}
inline Pair operator*(Pair a,Pair b){
    const double p=a.hi*b.hi;
    return normalize(p,std::fma(a.hi,b.hi,-p)+a.lo*b.hi+a.hi*b.lo);
}
inline Pair reciprocal(int n){
    const double r=1./n;
    return Pair(r,std::fma(-r,double(n),1.)/n);
}
struct Term {int i,j,k; Pair c;};
extern "C" int extended(const Pair *poly,const Pair *weights,int size,double eps,Pair *answer){
    std::vector<Term> kernel,prev{{0,0,0,Pair(1)}};
    for(int i=0;i<450;i++) if(std::abs(poly[i].hi)>eps)
        kernel.push_back({i/90,i/18%5,i%18,poly[i]});
    std::sort(kernel.begin(),kernel.end(),[](auto a,auto b){return std::abs(a.c.hi)>std::abs(b.c.hi);});
    Pair sum(1);
    int X=1,Y=1,Z=1;
    for(int n=1;n<150;n++){
        X+=4;Y+=4;Z+=17;
        if(std::max({X,Y,Z})>=size)return -1;
        std::vector<Pair> layer(X*Y*Z);
        const Pair scale=reciprocal(n);
        for(auto u:prev){
            const Pair v=u.c*scale;
            for(auto t:kernel){
                if(std::abs(v.hi*t.c.hi)<eps)break;
                const Pair w=v*t.c;
                // Collapse coincident product-to-sum terms.
                const int nx=u.i*t.i?2:1,ny=u.j*t.j?2:1,nz=u.k*t.k?2:1;
                const double factor=1./(nx*ny*nz);
                const Pair add(w.hi*factor,w.lo*factor);
                for(int i=0;i<nx;i++)for(int j=0;j<ny;j++)for(int k=0;k<nz;k++){
                    int x=i?std::abs(u.i-t.i):u.i+t.i;
                    int y=j?std::abs(u.j-t.j):u.j+t.j;
                    int z=k?std::abs(u.k-t.k):u.k+t.k;
                    Pair &cell=layer[(x*Y+y)*Z+z];
                    cell=cell+add;
                }
            }
        }
        prev.clear();
        int nx=1,ny=1,nz=1;
        for(int i=0;i<X;i++)for(int j=0;j<Y;j++){
            Pair dot;
            for(int k=0;k<Z;k++){
                const Pair v=layer[(i*Y+j)*Z+k];
                if(std::abs(v.hi)<eps)continue;
                prev.push_back({i,j,k,v});
                nx=std::max(nx,i+1);ny=std::max(ny,j+1);nz=std::max(nz,k+1);
                dot=dot+v*weights[2*size+k];
            }
            sum=sum+dot*weights[i]*weights[size+j];
        }
        X=nx;Y=ny;Z=nz;
        if(prev.empty()){*answer=sum;return n;}
    }
    return -2;
}
