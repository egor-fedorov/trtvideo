// P010 words are MSB-aligned. All strides crossing the Python boundary are bytes.
using u16 = unsigned short;
using u64 = unsigned long long;

__device__ float unit(float x) { return fminf(1.f, fmaxf(0.f, x)); }
__device__ float3 bound(float3 c) { return make_float3(unit(c.x),unit(c.y),unit(c.z)); }
__device__ int code(const u16 *p, int pitch, int x, int y) {
    return p[(long long)y*(pitch/2)+x] >> 6;
}
__device__ float mixf(float a, float b, float t) { return a+(b-a)*t; }
__device__ float chroma(const u16 *uv, int pitch, int w, int h, int x, int y, int c, int top) {
    float v = (y-(top ? 0.f : .5f))*.5f;
    int i=x/2, j=__float2int_rd(v);
    int i1=min(i+1,w/2-1), j0=max(0,j), j1=min(j+1,h/2-1);
    float a=mixf(code(uv,pitch,2*i+c,j0),code(uv,pitch,2*i1+c,j0),(x&1)*.5f);
    float b=mixf(code(uv,pitch,2*i+c,j1),code(uv,pitch,2*i1+c,j1),(x&1)*.5f);
    return mixf(a,b,v-j);
}
__device__ float3 rgb_at(const u16 *p, int pitch, int w,int h,int x,int y,int full,int top) {
    const u16 *uv=p+(long long)h*(pitch/2);
    float l=(code(p,pitch,x,y)-(full?0:64))/(full?1023.f:876.f);
    float cb=(chroma(uv,pitch,w,h,x,y,0,top)-512.f)/(full?1023.f:896.f);
    float cr=(chroma(uv,pitch,w,h,x,y,1,top)-512.f)/(full?1023.f:896.f);
    float r=l+1.4746f*cr, b=l+1.8814f*cb;
    return bound(make_float3(r,(l-.2627f*r-.0593f*b)/.678f,b));
}
__device__ float read_model(const void *p, int i, int half) {
    if(!half) return ((const float*)p)[i];
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(((const u16*)p)[i]));
    return f;
}
__device__ void write_model(void *p,int i,int half,float f) {
    if(half) {
        u16 v;
        asm("cvt.rn.f16.f32 %0,%1;" : "=h"(v) : "f"(f));
        ((u16*)p)[i]=v;
    } else ((float*)p)[i]=f;
}
extern "C" __global__ void p010_input(const u16 *src,void *dst,int pitch,int w,int h,
                                      int half,int full,int top) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    float3 c=rgb_at(src,pitch,w,h,x,y,full,top);
    int i=y*w+x,n=w*h;
    write_model(dst,i,half,c.x);write_model(dst,i+n,half,c.y);write_model(dst,i+2*n,half,c.z);
}
__device__ float3 ycbcr(const void *p,int w,int h,int x,int y,int half) {
    int i=min(h-1,max(0,y))*w+min(w-1,max(0,x)), n=w*h;
    float r=unit(read_model(p,i,half)),g=unit(read_model(p,i+n,half)),b=unit(read_model(p,i+2*n,half));
    float l=.2627f*r+.678f*g+.0593f*b;
    return make_float3(l,(b-l)/1.8814f,(r-l)/1.4746f);
}
__device__ u16 pack10(float v) { return (u16)(min(1023,max(0,__float2int_rn(v)))<<6); }
extern "C" __global__ void p010_output(const void *src,u16 *dst,int pitch,int w,int h,
                                       int half,int full,int top) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    long long off=(long long)y*(pitch/2)+x;
    dst[off]=pack10(ycbcr(src,w,h,x,y,half).x*(full?1023.f:876.f)+(full?0.f:64.f));
    if((x|y)&1) return;
    float cb=0,cr=0;
    // Low-pass at the signalled chroma sample centre, with replicated borders.
    for(int j=(top?-1:0);j<=1;++j) for(int i=-1;i<=1;++i) {
        float weight=(i==0?.5f:.25f)*(top?(j==0?.5f:.25f):.5f);
        float3 q=ycbcr(src,w,h,x+i,y+j,half); cb+=q.y*weight; cr+=q.z*weight;
    }
    off=(long long)(h+y/2)*(pitch/2)+x;
    dst[off]=pack10(cb*(full?1023.f:896.f)+512.f);
    dst[off+1]=pack10(cr*(full?1023.f:896.f)+512.f);
}

__device__ float pq_light(float v) {
    const float p=powf(unit(v),32.f/2523.f);
    return 10000.f*powf(fmaxf(p-3424.f/4096.f,0.f)/(2413.f/128.f-(2392.f/128.f)*p),16384.f/2610.f);
}
__device__ float hlg_scene(float v) {
    return v<=.5f?v*v/3.f:(expf((v-.55991073f)/.17883277f)+.28466892f)/12.f;
}
__device__ float3 display_light(float3 c,int hlg) {
    if(!hlg) return make_float3(pq_light(c.x),pq_light(c.y),pq_light(c.z));
    float r=hlg_scene(c.x),g=hlg_scene(c.y),b=hlg_scene(c.z);
    float f=1000.f*powf(.2627f*r+.678f*g+.0593f*b,.2f);
    return make_float3(r*f,g*f,b*f);
}
// CTA content light uses maxRGB, not matrix luma. Fixed-point sums are order independent.
extern "C" __global__ void light_blocks(const u16 *src,u64 *stats,int pitch,int w,int h,
                                        int full,int top,int hlg) {
    __shared__ unsigned sum[256], hi[256];
    int t=threadIdx.y*16+threadIdx.x,x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y;
    unsigned q=0;
    if(x<w && y<h) {
        float3 c=display_light(rgb_at(src,pitch,w,h,x,y,full,top),hlg);
        q=__float2uint_ru(fminf(10000.f,fmaxf(c.x,fmaxf(c.y,c.z)))*256.f);
    }
    sum[t]=hi[t]=q; __syncthreads();
    for(int s=128;s;s/=2) { if(t<s){sum[t]+=sum[t+s]; hi[t]=max(hi[t],hi[t+s]);} __syncthreads(); }
    if(!t) {atomicAdd(stats,(u64)sum[0]); atomicMax(stats+1,(u64)hi[0]);}
}
extern "C" __global__ void light_frame(u64 *s,int pixels) {
    u64 denom=(u64)pixels*256;
    s[2]=max(s[2],(s[1]+255)/256); s[3]=max(s[3],(s[0]+denom-1)/denom);
    s[0]=s[1]=0;
}
