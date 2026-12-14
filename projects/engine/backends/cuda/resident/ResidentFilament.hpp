#pragma once
#include "../../threads/ThreadPool.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Host-only. The canonical world still owns its pools, voxel IDs and RNG.
// Both CPU and GPU simulations consume the same ordered geometrical result.
namespace resident {
namespace filament {
constexpr int segment_width = 15;
constexpr int max_cells = 8 * 1024 * 1024;
enum Cell : unsigned char { Outside, Inside, Skin, CheckSkin, CheckVolume };
enum Distance : unsigned char { Exterior, Interior, Deep, NearSurface, NearCutoff };

inline double distance(const double* part, double x, double y, double z) {
    // The rotation is a row-major matrix. Points are row vectors as in NumPy.
    x -= part[0]; y -= part[1]; z -= part[2];
    const double u = x*part[3] + y*part[6] + z*part[9];
    const double v = x*part[4] + y*part[7] + z*part[10];
    const double w = x*part[5] + y*part[8] + z*part[11];
    const double half = part[12], k = part[13], radius = part[14];
    double a = std::clamp(u, -half, half), b = 0;
    if (k != 0) {
        const double limit = std::abs(k)*half;
        const double angle = std::clamp(std::atan2(k*u, 1-k*v), -limit, limit);
        a = std::sin(angle)/k;
        const double s = std::sin(angle/2);
        b = 2*(s*s)/k;
    }
    const double du = u-a, dv = v-b;
    return std::sqrt(du*du + dv*dv + w*w) - radius;
}

inline void classify(const double* parts, int count, double r,
                     const int* box, int size, int threads, unsigned char* output) {
    if (!parts || !box || !output || count<1 || count>16 || threads<1 || threads>256 ||
        !std::isfinite(r) || r<=0 || size<1 || size>max_cells)
        throw std::invalid_argument("Invalid filament parameters");
    const int nc=box[3], nl=box[4], nr=box[5];
    for (int d=0; d<3; ++d)
        if (box[d]<0 || box[d]>100000000 || box[d+3]<1 || box[d+3]>size)
            throw std::invalid_argument("Invalid filament bounding box");
    if (int64_t(nc)*nl*nr != size)
        throw std::invalid_argument("Invalid filament output size");
    double scale = r * (double(box[0])+nc+box[1]+nl+box[2]+nr)*2;
    for (int i=0; i<count; ++i) {
        const double* p=parts+segment_width*i;
        for (int j=0; j<segment_width; ++j)
            if (!std::isfinite(p[j])) throw std::invalid_argument("Non-finite filament geometry");
        if (p[12]<0 || p[14]<=0) throw std::invalid_argument("Invalid filament dimensions");
        for (int j : {0,1,2,12,14}) scale=std::max(scale,std::abs(p[j]));
    }
    // Guard both signs at the two decision boundaries. The caller resolves
    // these cases with the original NumPy evaluation, including its row shape.
    const double guard = scale*1.e-10;
    const double dx=r*std::sqrt(8.0/3), dy=r*std::sqrt(3.0), shift=r/std::sqrt(3.0);
    const int lines=nc*nl, plane=nl*nr;
    std::vector<unsigned char> field(size);
    const int grain=std::max(1,512/nr);
    lsym::ThreadPool pool(std::min(threads,1+(lines-1)/grain));
    pool.parallel_for(lines,grain,[&](size_t first,size_t end) {
        for (int line=int(first); line<int(end); ++line) {
            const int c=box[0]+line/nl, l=box[1]+line%nl;
            const double x=c*dx, y=(c%2)*shift+l*dy;
            for (int j=0; j<nr; ++j) {
                const double z=(box[2]+j)*(2*r)+((l+c)%2)*r;
                double d=distance(parts,x,y,z);
                for (int i=1; i<count; ++i)
                    d=std::min(d,distance(parts+i*segment_width,x,y,z));
                field[line*nr+j]=!std::isfinite(d) || std::abs(d)<=guard ? NearSurface :
                    d>0 ? Exterior : std::abs(d+2*r)<=guard ? NearCutoff :
                    d < -2*r ? Deep : Interior;
            }
        }
    });
    // The entire union is classified before any neighbor is read. Adjacent
    // segments therefore cannot create a spurious internal membrane.
    pool.parallel_for(lines,grain,[&](size_t first,size_t end) {
        for (int line=int(first); line<int(end); ++line) {
            const int col=line/nl, layer=line%nl;
            const int c=box[0]+col, l=box[1]+layer, odd=(c+l)&1;
            const int jump=(2*(c&1)-1)*nr;
            // HCPLatticeSpace offsets transposed to (column, layer, row).
            const int offsets[12]={-1,1,odd-plane-1,odd-plane,odd+plane-1,odd+plane,
                jump-plane,jump+plane,odd-nr-1,odd-nr,odd+nr-1,odd+nr};
            for (int j=0; j<nr; ++j) {
                const int idx=line*nr+j;
                const auto mark=field[idx];
                if (mark==Exterior) { output[idx]=Outside; continue; }
                if (mark==NearSurface) { output[idx]=CheckVolume; continue; }
                if (mark==Deep) { output[idx]=Inside; continue; }
                if (mark==NearCutoff || !col || !layer || !j ||
                    col+1==nc || layer+1==nl || j+1==nr) {
                    output[idx]=CheckSkin;
                    continue;
                }
                Cell result=Inside;
                for (int offset : offsets) {
                    const auto neighbor=field[idx+offset];
                    if (neighbor==Exterior) { result=Skin; break; }
                    if (neighbor==NearSurface) result=CheckSkin;
                }
                output[idx]=result;
            }
        }
    });
}
} // namespace filament
} // namespace resident
