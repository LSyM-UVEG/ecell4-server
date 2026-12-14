// Pure HCP query: no RNG, particle movement or reaction writes on the device.
// Directions and periodic wrapping match HCPLatticeSpace exactly. Keep integer
// coordinates: floating point geometry would add unnecessary rounding changes.
using I = long long;
extern "C" __global__ void volume_neighbors(const unsigned char* periodic,
        const I* sources, I* neighbors, I n, I cols, I rows, I layers) {
    const I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const I s=sources[i],plane=cols*rows;
    const I z=s/plane,x=(s%plane)/rows,y=s%rows;
    if(x==0||x==cols-1||y==0||y==rows-1||z==0||z==layers-1) {
        for(int d=0;d<12;++d) neighbors[i*12+d]=-1;
        return;
    }
    const I odd=(x&1)^(z&1),sign=2*(x&1)-1;
    const I offsets[12]={-1,1,odd-rows-1,odd-rows,odd+rows-1,odd+rows,
        -sign*plane-rows,-sign*plane+rows,odd-plane-1,odd-plane,odd+plane-1,odd+plane};
    for(int d=0;d<12;++d) {
        I q=s+offsets[d];
        if(periodic[q]) {
            I a=(q%plane)/rows-1,b=q%rows-1,c=q/plane-1;
            a=(a+cols-2)%(cols-2); b=(b+rows-2)%(rows-2); c=(c+layers-2)%(layers-2);
            q=(b+1)+rows*((a+1)+cols*(c+1));
        }
        neighbors[i*12+d]=q;
    }
}
extern "C" __global__ void reaction_thresholds(const I* offsets,
        const double* rates,const double* factors,double alpha,double* output,I n) {
    const I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double accumulated=0.;
    for(I k=offsets[i];k<offsets[i+1];++k) {
        // Explicit IEEE operations: no FMA or reassociation of competing channels.
        const double probability=__dmul_rn(__dmul_rn(rates[k],factors[i]),alpha);
        accumulated=__dadd_rn(accumulated,probability);
        output[k]=accumulated;
    }
}
extern "C" __global__ void update_flags(unsigned char* flags, const I* sites,
                                       const unsigned char* values, I n) {
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) flags[sites[i]] = values[i]; // sites are unique, no atomics needed
}
extern "C" __global__ void surface_masks(const unsigned char* flags,
        const I* sources, unsigned short* masks, I n, I cols, I rows, I layers) {
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const I s = sources[i], plane = cols * rows;
    const I z = s / plane, x = (s % plane) / rows, y = s % rows;
    if (x == 0 || x == cols-1 || y == 0 || y == rows-1 || z == 0 || z == layers-1) {
        masks[i] = 0x8000; return;
    }
    const I odd = (x & 1) ^ (z & 1), sign = 2*(x & 1)-1;
    const I offsets[12] = {-1,1,odd-rows-1,odd-rows,odd+rows-1,odd+rows,
                          -sign*plane-rows,-sign*plane+rows,odd-plane-1,
                          odd-plane,odd+plane-1,odd+plane};
    unsigned short mask = 0;
    for (int d=0; d<12; ++d) {
        I q=s+offsets[d];
        if (flags[q]==3) { // the same periodic marker tested by CPU get_neighbor
            I a=(q%plane)/rows-1, b=q%rows-1, c=q/plane-1;
            // Only boundary coordinates wrap. Interior values remain unchanged.
            a=(a+cols-2)%(cols-2); b=(b+rows-2)%(rows-2); c=(c+layers-2)%(layers-2);
            q=(b+1)+rows*((a+1)+cols*(c+1));
        }
        const unsigned char eligible=flags[q];
        if (eligible>=2) { masks[i]=0x8000; return; }
        if (eligible) mask |= static_cast<unsigned short>(1u<<d);
    }
    masks[i]=mask;
}
