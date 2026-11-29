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
template<bool sdr> __device__ float3 ycbcr(const void *p,int w,int h,int x,int y,int half) {
    int i=min(h-1,max(0,y))*w+min(w-1,max(0,x)), n=w*h;
    float r=unit(read_model(p,i,half)),g=unit(read_model(p,i+n,half)),b=unit(read_model(p,i+2*n,half));
    constexpr float kr=sdr?.2126f:.2627f, kb=sdr?.0722f:.0593f;
    float l=kr*r+(1.f-kr-kb)*g+kb*b;
    return make_float3(l,(b-l)/(2.f*(1.f-kb)),(r-l)/(2.f*(1.f-kr)));
}
template<bool sdr> __device__ int pack(float v) {
    return min(sdr?255:1023,max(0,__float2int_rn(v))) << (sdr?0:6);
}
template<bool sdr, typename T> __device__ void output(const void *src,T *dst,int pitch,int w,int h,
                                                       int half,int full,int top) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    long long stride=pitch/sizeof(T), off=y*stride+x;
    dst[off]=pack<sdr>(ycbcr<sdr>(src,w,h,x,y,half).x*(sdr?219.f:(full?1023.f:876.f))+
                       (sdr?16.f:(full?0.f:64.f)));
    if((x|y)&1) return;
    float cb=0,cr=0;
    // Low-pass at the signalled chroma sample centre, with replicated borders.
    for(int j=(top?-1:0);j<=1;++j) for(int i=-1;i<=1;++i) {
        float weight=(i==0?.5f:.25f)*(top?(j==0?.5f:.25f):.5f);
        float3 q=ycbcr<sdr>(src,w,h,x+i,y+j,half); cb+=q.y*weight; cr+=q.z*weight;
    }
    off=(h+y/2)*stride+x;
    float span=sdr?224.f:(full?1023.f:896.f), center=sdr?128.f:512.f;
    dst[off]=pack<sdr>(cb*span+center); dst[off+1]=pack<sdr>(cr*span+center);
}
extern "C" __global__ void p010_output(const void *src,u16 *dst,int pitch,int w,int h,
                                       int half,int full,int top) {
    output<false>(src,dst,pitch,w,h,half,full,top);
}
extern "C" __global__ void bt709_output(const void *src,unsigned char *dst,int pitch,int w,int h,
                                        int half) {
    output<true>(src,dst,pitch,w,h,half,0,0);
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
__device__ float pq_signal(float nits) {
    float u=powf(unit(nits/10000.f),2610.f/16384.f);
    return powf((3424.f/4096.f+(2413.f/128.f)*u)/(1.f+(2392.f/128.f)*u),2523.f/32.f);
}
// BT.2390 EETF on maxRGB in normalized PQ. Both display black points are zero.
__device__ float mapped_light(float nits, float source_pq, float target) {
    constexpr float black=7.309559e-7f;  // ST 2084 inverse EOTF at zero nits
    float x=unit((pq_signal(nits)-black)/(source_pq-black));
    float knee=1.5f*target-.5f;
    if(x>knee && target<1.f) {
        float t=(x-knee)/(1.f-knee), t2=t*t, t3=t2*t;
        x=(2*t3-3*t2+1)*knee+(t3-2*t2+t)*(1.f-knee)+(3*t2-2*t3)*target;
    }
    return pq_light(black+x*(source_pq-black));
}
__device__ float bt709(float nits) {
    float v=unit(nits/100.f);
    return v<.018f?4.5f*v:1.099f*powf(v,.45f)-.099f;
}
extern "C" __global__ void tonemap_input(const u16 *src,void *dst,int pitch,int w,int h,
                                         int half,int full,int top,int hlg,float source_pq,float target) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    float3 c=display_light(rgb_at(src,pitch,w,h,x,y,full,top),hlg);
    float peak=fmaxf(c.x,fmaxf(c.y,c.z));
    float gain=peak>0.f?mapped_light(peak,source_pq,target)/peak:0.f;
    // BT.2020 -> BT.709 linear primaries (D65), gamut clip, then BT.709 OETF.
    float r=bt709(gain*(1.660491f*c.x-.587641f*c.y-.072850f*c.z));
    float g=bt709(gain*(-.124550f*c.x+1.132900f*c.y-.008350f*c.z));
    float b=bt709(gain*(-.018151f*c.x-.100579f*c.y+1.118730f*c.z));
    int i=y*w+x,n=w*h;
    write_model(dst,i,half,r);write_model(dst,i+n,half,g);write_model(dst,i+2*n,half,b);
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
