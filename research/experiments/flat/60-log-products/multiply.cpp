// Direct polynomial algebra. No values of the model or of its target on a grid.
#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
using namespace std;
struct Item {int x,y,z; double v;};

extern "C" int series(const double *coeff,const double *moments,int limit,int order,
                      double threshold,double *stats){
    vector<Item> poly;
    for(int i=0;i<450;i++)if(coeff[i]!=0)
        poly.push_back({i/90,(i/18)%5,i%18,coeff[i]});
    sort(poly.begin(),poly.end(),[](auto a,auto b){ return abs(a.v)>abs(b.v); });
    vector<double> tails(poly.size()+1);
    for(int i=int(poly.size())-1;i>=0;i--)tails[i]=tails[i+1]+abs(poly[i].v);
    vector<Item> layer={{0,0,0,1}};
    double total=1, carry=0, lost=0;
    int X=1,Y=1,Z=1;
    const double *mx=moments,*my=mx+limit,*mz=my+limit;
    for(int n=1;n<=order;n++){
        X+=4;Y+=4;Z+=17;
        if(max(X,max(Y,Z))>=limit)return -1;
        vector<double> acc(size_t(X)*Y*Z);
        double dropped=0;
        for(auto t:layer){
            const double val=t.v/n;
            int i=0;
            for(auto f:poly){
                double weight=val*f.v;
                if(abs(weight)<threshold)break;
                ++i;
                const int x1=(t.x+f.x)*Y*Z, x2=abs(t.x-f.x)*Y*Z;
                const int y1=(t.y+f.y)*Z,y2=abs(t.y-f.y)*Z;
                const int z1=t.z+f.z,z2=abs(t.z-f.z);
                weight*=0.125;
                for(auto a:{x1,x2})for(auto b:{y1,y2}){
                    auto q=acc.data()+a+b;
                    q[z1]+=weight;
                    q[z2]+=weight;
                }
            }
            dropped+=abs(val)*tails[i];
        }
        layer.clear();
        double norm=0,delta=0;
        int nx=1,ny=1,nz=1;
        for(int i=0;i<X;i++)for(int j=0;j<Y;j++){
            const double* q=acc.data()+(i*Y+j)*Z;
            double dot=0;
            for(int k=0;k<Z;k++){
                const double v=q[k];
                if(abs(v)<threshold){dropped+=abs(v);continue;}
                dot+=v*mz[k];
                norm+=abs(v);
                layer.push_back({i,j,k,v});
                nx=max(nx,i+1);ny=max(ny,j+1);nz=max(nz,k+1);
            }
            delta+=dot*mx[i]*my[j];
        }
        X=nx;Y=ny;Z=nz;
        carry=carry*tails[0]/n+dropped;
        lost+=carry;
        total+=delta;
        stats[0]=total;stats[1]=lost;stats[2]=norm;stats[3]=n;
        if(n>tails[0]+3 && norm<1e-18)break;
    }
    return 0;
}
