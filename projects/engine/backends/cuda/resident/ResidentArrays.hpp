#pragma once
#include "ResidentCore.hpp"
#include "../../threads/ThreadPool.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace resident {
// Shape includes the two ghost faces along each axis. Bound all integer
// expressions before using raw NumPy buffers across the ABI.
inline void check_shape(int sites,int col,int row,int lay) {
    if (sites<1 || sites>100000000 || col<3 || row<3 || lay<3 ||
        col>sites || row>sites || lay>sites || int64_t(col)*row>sites ||
        int64_t(col)*row*lay!=sites)
        throw std::invalid_argument("Invalid HCP dimensions");
}

inline void geometry(int sites,int col,int row,int lay,bool periodic,int threads,
                     int* base,int* neighbors) {
    check_shape(sites,col,row,lay);
    if (threads<1 || threads>256) throw std::invalid_argument("Invalid geometry thread count");
    // Disjoint runs of complete rows, with no atomics and no Python objects.
    const int plane=col*row;
    const int grain=std::max(1,8192/row);
    lsym::ThreadPool workers(std::min(threads,1+(col*lay-1)/grain));
    workers.parallel_for(col*lay,grain,[&](size_t begin,size_t end) {
        for (int line=int(begin);line<int(end);++line) {
            int c=line%col, l=line/col, odd=(c^l)&1, jump=(1-2*(c&1))*plane;
            const int offsets[12]={-1,1,odd-row-1,odd-row,odd+row-1,odd+row,
                jump-row,jump+row,odd-plane-1,odd-plane,odd+plane-1,odd+plane};
            for (int r=0;r<row;++r) {
                int i=line*row+r;
                int* out=neighbors+12*i;
                if (!c || !l || !r || c==col-1 || l==lay-1 || r==row-1) {
                    base[i]=-2;
                    std::fill_n(out,12,i);
                    continue;
                }
                base[i]=-1;
                const bool wrap=periodic && (c==1 || c==col-2 || l==1 ||
                                              l==lay-2 || r==1 || r==row-2);
                for (int d=0;d<12;++d) {
                    int t=i+offsets[d];
                    if (wrap) {
                        int tr=t%row,tc=(t/row)%col,tl=t/plane;
                        if (!tr) t+=row-2; else if (tr==row-1) t-=row-2;
                        if (!tc) t+=row*(col-2); else if (tc==col-1) t-=row*(col-2);
                        if (!tl) t+=plane*(lay-2); else if (tl==lay-1) t-=plane*(lay-2);
                    }
                    out[d]=t;
                }
            }
        }
    });
}

// Invert the native HCP coordinates in the same arithmetic order as the
// original converter. Reject invalid coordinates before integer conversion.
inline void supports(int sites,int col,int row,int lay,double radius,const double* xyz,
                     int n,int species,int* base) {
    check_shape(sites,col,row,lay);
    if (!(radius>0) || !std::isfinite(radius) || n<0 || n>sites)
        throw std::invalid_argument("Invalid HCP support");
    auto axis=[](double x,int extent) {
        double i=std::floor(x+.5);
        if (!(i>=-1 && i<=extent-2)) throw std::invalid_argument("Support outside HCP space");
        return int(i);
    };
    for (int i=0;i<n;++i) {
        int c=axis(xyz[3*i]/(radius*std::sqrt(8.0/3)),col);
        int l=axis((xyz[3*i+1]-(c&1)*radius/std::sqrt(3.0))/(radius*std::sqrt(3.0)),lay);
        int r=axis((xyz[3*i+2]/radius-((l+c)&1))/2,row);
        base[r+1+row*(c+1+col*(l+1))]=-species-1;
    }
}

// One native call per pool instead of constructing a Python tuple for each
// particle. Check signed values before narrowing the native checkpoint fields.
inline void unpack_pool(const int64_t* rows,int n,int species,int sites,Particle* out) {
    for (int i=0;i<n;++i) {
        const int64_t site=rows[3*i], lot=rows[3*i+1], id=rows[3*i+2];
        if (site<0 || site>=sites || lot || id<=0 || id>UINT32_MAX)
            throw std::invalid_argument("Unsupported initial particle site/ID");
        out[i]={int(site),species,uint64_t(id)};
    }
}
inline void place(const Model& m,Particle* parts,int n,int* owner) {
    if (n<0 || n>m.capacity) throw std::invalid_argument("Invalid particle count");
    std::sort(parts,parts+n,[](const Particle& a,const Particle& b){return a.id<b.id;});
    for (int i=0;i<n;++i) {
        const auto& p=parts[i];
        if (p.site<0 || p.site>=m.sites || p.species<0 || p.species>=m.species ||
            (i && p.id==parts[i-1].id) || owner[p.site]>=0)
            throw std::invalid_argument("Duplicate or invalid initial occupancy/ID");
        if (owner[p.site]!=-m.sp[p.species].location-1)
            throw std::invalid_argument("Initial support differs from prepared model");
        owner[p.site]=i;
    }
}

// Stable slot order. Copy only live particles and produce three contiguous
// doubles per position. No lattice, checkpoint padding or owner array needed.
inline int export_positions(const Particle* slots,int high,int col,int row,double radius,
                            Particle* parts,double* xyz) {
    int written=0;
    for (int i=0;i<high;++i) {
        const Particle& p=slots[i];
        if (p.species<0) continue;
        int c=p.site/row%col-1,l=p.site/(row*col)-1,r=p.site%row-1;
        parts[written]=p;
        xyz[3*written]=c*radius*std::sqrt(8.0/3);
        xyz[3*written+1]=(c&1)*radius/std::sqrt(3.0)+l*radius*std::sqrt(3.0);
        xyz[3*written+2]=(2*r+((l+c)&1))*radius;
        ++written;
    }
    return written;
}
}
