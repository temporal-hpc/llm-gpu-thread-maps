// bench.cu with one more kernel, the 3D reference of Navarro 2016 written with
// 32-bit integers, and only the 3D triangular domain enabled. It gives the
// reference row of the 3D domain in the manuscript; the 64-bit version of the
// same formula is the one in bench.cu.
//
// Dense domains, N ~ 5e8:
//   2D triangular  side 31616 = 1976 blocks of 16 x 16, 499,801,536 cells
//   3D triangular  side 1440  = 180 blocks of 8 x 8 x 8, 498,701,280 cells
// Both kernels of a row cover the same complete triangle (tetrahedron) of
// blocks, so the bounding box and the map write exactly the same cells.
// Fractals, complete levels (one byte per cell):
//   2D Sierpinski gasket 3^17, blocks 16 x 16; carpet 8^10, blocks 27 x 27;
//   3D Sierpinski pyramid 4^11, blocks 8 x 8 x 8;
//   Menger sponge 20^7 (side 2187), blocks 9 x 9 x 9 (each block a level-2 sponge).
//
// Every kernel is checked first: it must write exactly the expected number of
// cells and leave exactly that many distinct cells set (no repeated block, no
// missing block). Then: 5 warm-up launches, then at least 3 s of launches and
// never fewer than 10; NVML energy of the GPU given by CUDA. Time and energy
// are per launch, Avg. Power = energy / time. "bench check" runs only the checks.
//
// The model kernels are hand translations of the Python functions of the
// representative response of each (model, samples) cell: greedy if correct,
// else the first correct repetition (gpu/cells.json, code in
// gpu/representatives.txt). Responses with the same algorithm share a kernel.
// Translations keep the structure of the response (loops, searches, tables,
// repeated work); tables go to constant memory. Square and cube roots are in
// single precision; the counts verify every kernel at this size.
//
// Build: nvcc -O3 -std=c++14 -o bench bench.cu -lnvidia-ml
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <nvml.h>
#define CK(c){cudaError_t e_=c;if(e_!=cudaSuccess){printf("CUDA %s L%d\n",cudaGetErrorString(e_),__LINE__);exit(1);}}
#define NK(c){nvmlReturn_t e_=c;if(e_!=NVML_SUCCESS){printf("NVML %s L%d\n",nvmlErrorString(e_),__LINE__);exit(1);}}
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned char u8;

// ======================================================= 2D triangular (x <= y)
#define B2 16
__device__ __forceinline__ void w2(int* a,int side,int bx,int by,u64* c){
    int gx=bx*B2+threadIdx.x, gy=by*B2+threadIdx.y;
    if(gx<side && gy<side && gx<=gy){ a[(size_t)gy*side+gx]=1; if(c) atomicAdd(c,1ULL); }
}
__global__ void d2_bb(int* a,int side,u64* c){
    int bx=blockIdx.x, by=blockIdx.y; if(bx>by) return; w2(a,side,bx,by,c);
}
// Navarro 2018, and the closed form of most responses: y = floor((sqrt(8n+1)-1)/2)
__global__ void d2_ref(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int y=(int)((sqrtf(8.0f*n+1.0f)-1.0f)*0.5f); int x=n-((y*(y+1))>>1);
    w2(a,side,x,y,c);
}
// nemotron:70b (20, rep 1): root of 2n, then a loop that corrects the row
__global__ void d2_nemo20(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int y=(int)sqrtf(2.0f*n);
    while((y*(y+1))/2<=n) y++;
    y--; int x=n-(y*(y+1))/2;
    w2(a,side,x,y,c);
}
// nemotron:70b (50, greedy): root, then min, max and a branch
__global__ void d2_nemo50(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int L=(int)((sqrtf(8.0f*n+1.0f)-1.0f)/2.0f); int off=n-(L*(L+1))/2;
    int x=min(L,off), y=max(L,off); if(off>L) y+=off-L;
    w2(a,side,x,y,c);
}
// nemotron:70b (100, rep 5): root, then a branch on the offset
__global__ void d2_nemo100(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int L=(int)((sqrtf(8.0f*n+1.0f)-1.0f)/2.0f); int off=n-(L*(L+1))/2; int x,y;
    if(off>=L+1){ x=L; y=off-L; } else { x=off; y=L; }
    w2(a,side,x,y,c);
}

// ================================================= 3D triangular (x <= y <= z)
#define B3 8
__device__ __forceinline__ void w3(int* a,int side,int bx,int by,int bz,u64* c){
    int gx=bx*B3+threadIdx.x, gy=by*B3+threadIdx.y, gz=bz*B3+threadIdx.z;
    if(gx<side && gy<side && gz<side && gx<=gy && gy<=gz){
        a[((size_t)gz*side+gy)*side+gx]=1; if(c) atomicAdd(c,1ULL);
    }
}
__global__ void d3_bb(int* a,int side,u64* c){
    int bx=blockIdx.x, by=blockIdx.y, bz=blockIdx.z;
    if(!(bx<=by && by<=bz)) return; w3(a,side,bx,by,bz,c);
}
// Navarro 2016: cube root and square root with one correction
__global__ void d3_ref(int* a,int side,int nb,u64* c){
    int k=blockIdx.x; if(k>=nb) return;
    int bz=(int)cbrtf(6.0f*(float)k); i64 tet=(i64)bz*(bz+1)*(bz+2)/6;
    if(tet>k){ bz--; tet=(i64)bz*(bz+1)*(bz+2)/6; }
    int rem=k-(int)tet;
    int by=(int)sqrtf(2.0f*(float)rem); i64 tri=(i64)by*(by+1)/2;
    if(tri>rem){ by--; tri=(i64)by*(by+1)/2; }
    w3(a,side,rem-(int)tri,by,bz,c);
}
// Navarro 2016, same formula with 32-bit integers (bz <= 180 here, so bz(bz+1)(bz+2) < 2^31)
__global__ void d3_ref32(int* a,int side,int nb,u64* c){
    int k=blockIdx.x; if(k>=nb) return;
    int bz=(int)cbrtf(6.0f*(float)k); int tet=bz*(bz+1)*(bz+2)/6;
    if(tet>k){ bz--; tet=bz*(bz+1)*(bz+2)/6; }
    int rem=k-tet;
    int by=(int)sqrtf(2.0f*(float)rem); int tri=by*(by+1)/2;
    if(tri>rem){ by--; tri=by*(by+1)/2; }
    w3(a,side,rem-tri,by,bz,c);
}
// 32-bit integers where every intermediate value stays below 2^31 for this size.
// deepseek-r1:70b (20, rep 1): linear search of the layer, binary search of y
__global__ void d3_r1_20(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return; int x=0,y=0,m=0;
    if(n>0){
        while(true){ int s=((m+3)*(m+2)*(m+1))/6; if(s>n) break; m++; }
        int o=n-((m+2)*(m+1)*m)/6;
        int lo=0, hi=m*2;
        while(lo<=hi){ int mid=(lo+hi)/2, t=((mid+1)*(mid+2))/2; if(t>o) hi=mid-1; else lo=mid+1; }
        y=min(lo,m); int t1= y>0 ? (y*(y+1))/2 : 0; x=o-t1;
    }
    w3(a,side,x,y,m,c);
}
// deepseek-r1:70b (50, rep 1): binary search of z on [0, 2e6] (64-bit), binary search of y
__device__ __forceinline__ i64 r1S(i64 z){ return (z+1)*(z+2)*(z+3)/6; }
__global__ void d3_r1_50(int* a,int side,int nb,u64* c){
    i64 n=blockIdx.x; if(n>=nb) return; i64 x=0,y=0,az=0;
    if(n>0){
        i64 lo=0, hi=2000000;
        while(lo<=hi){ i64 mid=(lo+hi)/2, sp= mid==0 ? 0 : r1S(mid-1); if(sp<=n){ az=mid; lo=mid+1; } else hi=mid-1; }
        i64 m=n-(az>0 ? r1S(az-1) : 0);
        i64 ly=0, hy=az, by=-1;
        while(ly<=hy){ i64 my=(ly+hy)/2, tp= my==0 ? 0 : (my*(my+1))/2; if(tp<=m){ by=my; ly=my+1; } else hy=my-1; }
        y=by; x= y>0 ? m-(y*(y+1))/2 : m;
    }
    w3(a,side,(int)x,(int)y,(int)az,c);
}
// deepseek-r1:70b (100, rep 3): doubling + binary search of z, binary search of y
__global__ void d3_r1_100(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    if(n>0){
        int lo=0, hi=1;
        while(hi*(hi+1)*(hi+2)/6<=n) hi*=2;
        while(lo<=hi){ int mid=(lo+hi)/2, cm= mid ? mid*(mid+1)*(mid+2)/6 : 0; if(cm>n) hi=mid-1; else { z=mid; lo=mid+1; } }
        int m=n-(z ? z*(z+1)*(z+2)/6 : 0);
        int ly=0, hy=z;
        while(ly<=hy){ int my=(ly+hy)/2, t=(my*(my+1))/2; if(t>m) hy=my-1; else ly=my+1; }
        y=hy; x=m-(y*(y+1))/2;
    }
    w3(a,side,x,y,z,c);
}
// gpt-oss:120b (20, greedy): doubling + binary search of z, square root for y
__global__ void d3_oss120_20(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int lo=0, hi=1;
    while(hi*(hi+1)*(hi+2)/6<=n) hi<<=1;
    while(lo<hi){ int mid=(lo+hi)/2; if(mid*(mid+1)*(mid+2)/6<=n) lo=mid+1; else hi=mid; }
    int k=lo-1, m=n-k*(k+1)*(k+2)/6;
    int y=((int)sqrtf((float)(8*m+1))-1)/2, x=m-y*(y+1)/2;
    w3(a,side,x,y,k,c);
}
// gpt-oss:120b (50, greedy): doubling + binary search of z, binary search of y
__global__ void d3_oss120_50(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int lo=0, hi=1;
    while((hi+3)*(hi+2)*(hi+1)/6<=n) hi<<=1;
    while(lo<hi){ int m=(lo+hi)/2; if((m+3)*(m+2)*(m+1)/6>n) hi=m; else lo=m+1; }
    int z=lo, off=n-(z+2)*(z+1)*z/6;
    lo=0; hi=z;
    while(lo<hi){ int m=(lo+hi)/2; if((m+1)*(m+2)/2>off) hi=m; else lo=m+1; }
    int y=lo, x=off-y*(y+1)/2;
    w3(a,side,x,y,z,c);
}
// gpt-oss:120b (100, greedy): doubling + binary search of z, square root for y
__global__ void d3_oss120_100(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int lo=0, hi=1;
    while((hi+1)*(hi+2)*(hi+3)/6<=n) hi<<=1;
    while(lo<hi){ int mid=(lo+hi)/2; if((mid+1)*(mid+2)*(mid+3)/6<=n) lo=mid+1; else hi=mid; }
    int z=lo, t=n-(z ? z*(z+1)*(z+2)/6 : 0);
    int m=((int)sqrtf((float)(1+8*t))-1)/2+1, y=m-1, x=t-y*(y+1)/2;
    w3(a,side,x,y,z,c);
}
// gpt-oss:20b (20, greedy): doubling + binary search of z, square root for y (floor division)
__global__ void d3_oss20_20(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int lo=0, hi=1;
    while((hi+1)*(hi+2)*(hi+3)/6<=n) hi<<=1;
    while(lo<hi){ int mid=(lo+hi)>>1; if((mid+1)*(mid+2)*(mid+3)/6<=n) lo=mid+1; else hi=mid; }
    int z=lo, off=n-(z ? z*(z+1)*(z+2)/6 : 0);
    int t=(int)sqrtf((float)(1+8*off)), y=((t-3)>>1)+1, x=off-y*(y+1)/2;
    w3(a,side,x,y,z,c);
}
// gpt-oss:20b (50, greedy): cube root, loops that correct z, square root and loops that correct y
__global__ void d3_oss20_50(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int z=(int)cbrtf(6.0f*n);
    while((z+1)*(z+2)*(z+3)/6<=n) z++;
    while(z>0 && z*(z+1)*(z+2)/6>n) z--;
    int off=n-(z>0 ? z*(z+1)*(z+2)/6 : 0);
    int y=(int)((sqrtf((float)(8*off+1))-1.0f)/2.0f);
    while((y+1)*(y+2)/2<=off) y++;
    while(y*(y+1)/2>off) y--;
    w3(a,side,off-y*(y+1)/2,y,z,c);
}
// gpt-oss:20b (100, greedy): cube root, loops that correct z, square root for y
__global__ void d3_oss20_100(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int z=(int)cbrtf(6.0f*n);
    while((z+1)*(z+2)*(z+3)/6<=n) z++;
    while(z>0 && z*(z+1)*(z+2)/6>n) z--;
    int off=n-z*(z+1)*(z+2)/6;
    int y=((int)sqrtf((float)(8*off+1))-1)/2;
    w3(a,side,off-y*(y+1)/2,y,z,c);
}
// qwen3:235b (20, greedy): cube root, one three-way correction, square root for y
__global__ void d3_qw235_20(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int k0=(int)cbrtf(6.0f*n), k;
    if((k0+1)*(k0+2)*(k0+3)<=6*n) k=k0+1; else if(k0*(k0+1)*(k0+2)<=6*n) k=k0; else k=k0-1;
    int m=n-k*(k+1)*(k+2)/6;
    int y= m==0 ? 0 : ((int)sqrtf((float)(1+8*m))-1)/2;
    w3(a,side,m-y*(y+1)/2,y,k,c);
}
// qwen3:235b (50, greedy): rounded cube root, first of 5 candidates from k0+2 down, square root for y
__global__ void d3_qw235_50(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int k0=(int)rintf(cbrtf(6.0f*n)), k=0, Tk=0;
    for(int cand=k0+2;cand>=k0-2;cand--){
        if(cand<0) continue;
        Tk=cand*(cand+1)*(cand+2)/6;
        if(Tk<=n){ k=cand; break; }
    }
    int m=n-Tk;
    int y= m==0 ? 0 : ((int)sqrtf((float)(8*m+1))-1)/2;
    w3(a,side,m-y*(y+1)/2,y,k,c);
}
// qwen3:235b (100, greedy): cube root minus 2, then three conditional increments, square root for y
__global__ void d3_qw235_100(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return;
    int six=6*n, k0=(int)cbrtf((float)six), k=max(0,k0-2);
    if((k+1)*(k+2)*(k+3)<=six) k++;
    if((k+1)*(k+2)*(k+3)<=six) k++;
    if((k+1)*(k+2)*(k+3)<=six) k++;
    int idx=n-k*(k+1)*(k+2)/6;
    int y=((int)sqrtf((float)(1+8*idx))-1)/2;
    w3(a,side,idx-y*(y+1)/2,y,k,c);
}
// qwen3:32b (20, greedy): doubling + binary search for z and for y
__global__ void d3_qw32_20(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    if(n>0){
        int lo=0, hi=1;
        while((hi+1)*(hi+2)*(hi+3)/6<=n) hi*=2;
        while(lo<hi){ int mid=(lo+hi+1)/2; if((mid+1)*(mid+2)*(mid+3)/6<=n) lo=mid; else hi=mid-1; }
        z=lo+1; int m=n-(lo+1)*(lo+2)*(lo+3)/6;
        int ly=0, hy=1;
        while(hy*(hy+1)/2<=m) hy*=2;
        while(ly<hy){ int mid=(ly+hy+1)/2; if(mid*(mid+1)/2<=m) ly=mid; else hy=mid-1; }
        y=ly; x=m-y*(y+1)/2;
    }
    w3(a,side,x,y,z,c);
}
// qwen3:32b (50, greedy): cube root, one correction, square root and one correction
__global__ void d3_qw32_50(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    if(n>0){
        z=(int)(cbrtf(6.0f*n)-1e-9f);
        if(z*(z+1)*(z+2)>6*n) z--;
        int m=n-z*(z+1)*(z+2)/6;
        y=(int)((sqrtf((float)(8*m+1))-1.0f)/2.0f);
        if(y*(y+1)/2>m) y--;
        x=m-y*(y+1)/2;
    }
    w3(a,side,x,y,z,c);
}
// qwen3:32b (100, greedy): doubling + binary search of z, square root for y
__global__ void d3_qw32_100(int* a,int side,int nb,u64* c){
    int n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    if(n>0){
        int hi=1, lo=0;
        while((hi+1)*(hi+2)*(hi+3)/6<=n) hi*=2;
        while(lo<hi){ int mid=(lo+hi)/2; if((mid+1)*(mid+2)*(mid+3)/6<=n) lo=mid+1; else hi=mid; }
        z=lo; int m=n-z*(z+1)*(z+2)/6;
        y=(int)((sqrtf((float)(8*m+1))-1.0f)/2.0f); x=m-y*(y+1)/2;
    }
    w3(a,side,x,y,z,c);
}

// ================================================ gasket: (x & ~y) == 0
#define GB 16
__device__ __forceinline__ void gw(u8* a,int side,int bx,int by,u64* c){
    int gx=bx*GB+threadIdx.x, gy=by*GB+threadIdx.y;
    if((gx & ~gy)==0){ a[(size_t)gy*side+gx]=1; if(c) atomicAdd(c,1ULL); }
}
__global__ void g_bb(u8* a,int side,u64* c){ int bx=blockIdx.x, by=blockIdx.y; if(bx & ~by) return; gw(a,side,bx,by,c); }
// Reference (Navarro 2017): one base-3 digit of the index per level
__global__ void g_ref(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int bx=0,by=0,s=1;
    while(n){ int d=n%3; if(d>=1) by|=s; if(d==2) bx|=s; n/=3; s<<=1; }
    gw(a,side,bx,by,c);
}
// qwen3:235b (20, rep 1): base-3 digits, sums
__global__ void g_qw20(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,p=1;
    while(n>0){ unsigned r=n%3; n=n/3; if(r==1) y+=p; else if(r==2){ x+=p; y+=p; } p*=2; }
    gw(a,side,x,y,c);
}
// qwen3:235b (50, greedy): powers of 3 up to n, then one comparison per level from the top
__global__ void g_qw50(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int k=0; unsigned base=1;
    while(base<=n){ k++; base*=3; }
    int x=0,y=0;
    for(int lv=k-1;lv>=0;lv--){
        unsigned bs=base/3;
        if(n>=bs){ if(n<2*bs){ y+=1<<lv; n-=bs; } else { x+=1<<lv; y+=1<<lv; n-=2*bs; } }
        base=bs;
    }
    gw(a,side,x,y,c);
}
// qwen3:235b (100, greedy): powers of 3 up to n, then digits from the top by division
__global__ void g_qw100(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0;
    if(n){
        int k=0; unsigned p3=1;
        while(p3<=n){ k++; p3*=3; }
        p3/=3;
        for(int i=k-1;i>=0;i--){
            unsigned d=n/p3; n=n%p3;
            if(d==1) y+=1<<i; else if(d==2){ x+=1<<i; y+=1<<i; }
            p3/=3;
        }
    }
    gw(a,side,x,y,c);
}
// gpt-oss:120b (20, rep 1): base-3 digits into two bit masks u, v; returns (u, u+v)
__global__ void g_uv(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int u=0,v=0,bit=1;
    while(n){ unsigned d=n%3; if(d==1) v|=bit; else if(d==2) u|=bit; n/=3; bit<<=1; }
    gw(a,side,u,u+v,c);
}
// gpt-oss:120b (50, greedy; 100, greedy): base-3 digits, bits set with shifts
__global__ void g_or(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,i=0;
    while(n){ unsigned d=n%3; if(d==1) y|=1<<i; else if(d==2){ x|=1<<i; y|=1<<i; } n/=3; i++; }
    gw(a,side,x,y,c);
}
// gpt-oss:20b (100, rep 2): base-9 digits stored, then read from the most significant with a table of 9 cells
__constant__ int G9X[9]={0,0,1,0,0,1,2,2,3};
__constant__ int G9Y[9]={0,1,1,2,3,3,2,3,3};
__global__ void g_o20_9(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0;
    unsigned dg[12]; int k=0; unsigned t=n;
    while(t){ dg[k++]=t%9; t/=9; }
    for(int i=k-1;i>=0;i--){ x=x*4+G9X[dg[i]]; y=y*4+G9Y[dg[i]]; }
    gw(a,side,x,y,c);
}

// ======================= carpet: no base-3 digit with x_i == 1 and y_i == 1
#define CB 27
__device__ __forceinline__ bool in_carpet(int x,int y,int L){
    for(int i=0;i<L;i++){ if((x%3)==1 && (y%3)==1) return false; x/=3; y/=3; }
    return true;
}
__device__ __forceinline__ void cw(u8* a,int side,int bx,int by,u64* c){
    if(in_carpet(threadIdx.x,threadIdx.y,3)){
        int gx=bx*CB+threadIdx.x, gy=by*CB+threadIdx.y;
        a[(size_t)gy*side+gx]=1; if(c) atomicAdd(c,1ULL);
    }
}
__global__ void c_bb(u8* a,int side,int BL,u64* c){ int bx=blockIdx.x, by=blockIdx.y; if(!in_carpet(bx,by,BL)) return; cw(a,side,bx,by,c); }
// Reference, and gpt-oss:120b (20 rep 2; 50, 100 greedy) and gpt-oss:20b (50 rep 4; 100 rep 1):
// one base-8 digit per level (n & 7, n >> 3), table of the 8 cells
__constant__ int OX[8]={0,1,2,0,2,0,1,2};
__constant__ int OY[8]={0,0,0,1,1,2,2,2};
__global__ void c_ref(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int bx=0,by=0,p=1;
    while(n){ int d=n&7u; bx+=OX[d]*p; by+=OY[d]*p; n>>=3; p*=3; }
    cw(a,side,bx,by,c);
}
// qwen3:235b (20, greedy): base-8 digits, offsets by arithmetic on comparisons
__global__ void c_qw20(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,base=1;
    while(n){ int d=n%8; n/=8;
        int b=(d>=3)+(d>=5), i0=(d<3), i1=(d>=3)-(d>=5), i2=(d>=5);
        int ad=d*i0+2*(d-3)*i1+(d-5)*i2;
        x+=ad*base; y+=b*base; base*=3; }
    cw(a,side,x,y,c);
}
// qwen3:235b (50, greedy): base-8 digits, offsets by arithmetic on two flags
__global__ void c_qw50(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,scale=1;
    while(n){ int r=n%8; n/=8;
        int gt2=r>2, gt4=r>4, dy=gt2+gt4, off=3*gt2+2*gt4, idx=r-off, factor=1+gt2*(1-gt4), dx=idx*factor;
        x=dx*scale+x; y=dy*scale+y; scale*=3; }
    cw(a,side,x,y,c);
}
// qwen3:235b (100, rep 1): base-8 digits, offsets by arithmetic on the row
__global__ void c_qw100(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,s=1;
    while(n){ int d=n%8; n/=8;
        int b=(d>=3)+(d>=5), ad=d*(b==0)+2*(d-3)*(b==1)+(d-5)*(b==2);
        x+=ad*s; y+=b*s; s*=3; }
    cw(a,side,x,y,c);
}
// qwen3:32b (100, rep 3): base-8 digits, one branch per digit value, 3^k recomputed per digit
__device__ __forceinline__ int pow3(int k){ int p=1; for(int i=0;i<k;i++) p*=3; return p; }
__global__ void c_qw32(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,k=0;
    while(n>0){ unsigned d=n%8; n=n/8; int dx=0,dy=0;
        if(d==0){ dx=0; dy=0; } else if(d==1){ dx=1; dy=0; } else if(d==2){ dx=2; dy=0; }
        else if(d==3){ dx=0; dy=1; } else if(d==4){ dx=2; dy=1; } else if(d==5){ dx=0; dy=2; }
        else if(d==6){ dx=1; dy=2; } else if(d==7){ dx=2; dy=2; }
        x+=dx*pow3(k); y+=dy*pow3(k); k++; }
    cw(a,side,x,y,c);
}

// ============================== pyramid: x, y and z share no set bit
#define PB 8
__device__ __forceinline__ void pw(u8* a,int side,int bx,int by,int bz,u64* c){
    int gx=bx*PB+threadIdx.x, gy=by*PB+threadIdx.y, gz=bz*PB+threadIdx.z;
    if((gx&gy)==0 && (gx&gz)==0 && (gy&gz)==0){ a[((size_t)gz*side+gy)*side+gx]=1; if(c) atomicAdd(c,1ULL); }
}
__global__ void p_bb(u8* a,int side,u64* c){
    int bx=blockIdx.x, by=blockIdx.y, bz=blockIdx.z;
    if((bx&by)!=0 || (bx&bz)!=0 || (by&bz)!=0) return; pw(a,side,bx,by,bz,c);
}
// This work: one base-4 digit per level
__global__ void p_ref(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,s=1;
    while(n){ unsigned d=n&3u; if(d==1) x|=s; else if(d==2) y|=s; else if(d==3) z|=s; n>>=2; s<<=1; }
    pw(a,side,x,y,z,c);
}
// qwen3:235b (20, rep 1), gpt-oss:120b (50, greedy), gpt-oss:20b (100, rep 3): base-4 digits, sums
__global__ void p_if(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,p=0;
    while(n){ unsigned d=n&3u; int inc=1<<p; if(d==1) x+=inc; else if(d==2) y+=inc; else if(d==3) z+=inc; n>>=2; p++; }
    pw(a,side,x,y,z,c);
}
// gpt-oss:120b (100, rep 1): base-4 digits, bits set with shifts
__global__ void p_or(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,bit=0;
    while(n){ unsigned d=n&3u; if(d==1) x|=1<<bit; else if(d==2) y|=1<<bit; else if(d==3) z|=1<<bit; n>>=2; bit++; }
    pw(a,side,x,y,z,c);
}
// qwen3:235b (50, rep 1): base-4 digits, sums of products with comparisons
__global__ void p_qw50(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,scale=1;
    while(n){ unsigned r=n%4; n/=4; x+=scale*(r==1); y+=scale*(r==2); z+=scale*(r==3); scale*=2; }
    pw(a,side,x,y,z,c);
}
// qwen3:235b (100, greedy): powers of 4 up to n, then digits from the top by division
__global__ void p_qw100(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    if(n){
        int l=0; unsigned p4=1;
        while(p4*4<=n){ l++; p4*=4; }
        int cb=1<<l; unsigned cp=p4;
        for(int i=0;i<l+1;i++){
            unsigned d=n/cp; n%=cp;
            if(d>0){ unsigned seg=d-1; if(seg==0) x+=cb; else if(seg==1) y+=cb; else z+=cb; }
            cb/=2; cp/=4;
        }
    }
    pw(a,side,x,y,z,c);
}
// qwen3:32b (20, greedy): always 32 pairs of bits of a 64-bit mask
__global__ void p_qw32_20(u8* a,int side,unsigned nb,u64* c){
    u64 n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    for(int k=0;k<32;k++){
        u64 m0=1ULL<<(2*k), m1=1ULL<<(2*k+1);
        bool b0=(n&m0)!=0, b1=(n&m1)!=0;
        if(b0 && b1) z+=1<<k; else if(b0) x+=1<<k; else if(b1) y+=1<<k;
    }
    pw(a,side,x,y,z,c);
}
// qwen3:32b (50, rep 2): base-4 digits stored, then read from the most significant
__global__ void p_qw32_50(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    unsigned r[16]; int k=0;
    while(n>0){ r[k++]=n%4; n=n/4; }
    for(int i=k-1;i>=0;i--){
        if(r[i]==1){ x=x*2+1; y=y*2; z=z*2; }
        else if(r[i]==2){ x=x*2; y=y*2+1; z=z*2; }
        else if(r[i]==3){ x=x*2; y=y*2; z=z*2+1; }
        else { x=x*2; y=y*2; z=z*2; }
    }
    pw(a,side,x,y,z,c);
}
// qwen3:32b (100, rep 1): top digit from floor(log4 n) in double precision, one level per nonzero digit
__global__ void p_log(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    while(n>0){
        int m= n==1 ? 0 : (int)floor(log((double)n)/log(4.0));
        unsigned four=1u<<(2*m), off=n-four;
        if(off<four){ x+=1<<m; n=off; }
        else if(off<2*four){ y+=1<<m; n=off-four; }
        else { z+=1<<m; n=off-2*four; }
    }
    pw(a,side,x,y,z,c);
}

// ============== Menger sponge: no level with two or more base-3 digits equal to 1
#define MB 9
__device__ __forceinline__ bool in_menger(int x,int y,int z,int L){
    for(int i=0;i<L;i++){ if(((x%3)==1)+((y%3)==1)+((z%3)==1)>=2) return false; x/=3; y/=3; z/=3; }
    return true;
}
__device__ __forceinline__ void mw(u8* a,int side,int bx,int by,int bz,u64* c){
    if(in_menger(threadIdx.x,threadIdx.y,threadIdx.z,2)){
        int gx=bx*MB+threadIdx.x, gy=by*MB+threadIdx.y, gz=bz*MB+threadIdx.z;
        a[((size_t)gz*side+gy)*side+gx]=1; if(c) atomicAdd(c,1ULL);
    }
}
__global__ void m_bb(u8* a,int side,int BL,u64* c){
    int bx=blockIdx.x, by=blockIdx.y, bz=blockIdx.z; if(!in_menger(bx,by,bz,BL)) return; mw(a,side,bx,by,bz,c);
}
// Reference, and gpt-oss:120b (100, greedy) and gpt-oss:20b (20, rep 4):
// one base-20 digit per level, table of the 20 subcubes
__constant__ int MX[20]={0,1,2,0,2,0,1,2,0,2,0,2,0,1,2,0,2,0,1,2};
__constant__ int MY[20]={0,0,0,1,1,2,2,2,0,0,2,2,0,0,0,1,1,2,2,2};
__constant__ int MZ[20]={0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,2,2,2,2};
__global__ void m_tab(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,mul=1;
    while(n){ unsigned d=n%20; n/=20; x+=MX[d]*mul; y+=MY[d]*mul; z+=MZ[d]*mul; mul*=3; }
    mw(a,side,x,y,z,c);
}
// qwen3:235b (100, greedy): base-20 digits, layer and row by comparisons
__global__ void m_qw100(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,base=1;
    while(n){ int d=n%20; n/=20; int zd,d1,yd,xd;
        if(d<8){ zd=0; d1=d; } else if(d<12){ zd=1; d1=d-8; } else { zd=2; d1=d-12; }
        if(zd==1){ yd= d1<2 ? 0 : 2; xd=2*(d1%2); }
        else if(d1<3){ yd=0; xd=d1; } else if(d1<5){ yd=1; xd=2*(d1-3); } else { yd=2; xd=d1-5; }
        x+=xd*base; y+=yd*base; z+=zd*base; base*=3; }
    mw(a,side,x,y,z,c);
}
// qwen3:235b (50, greedy): base-20 digits, offsets by arithmetic on comparisons
__global__ void m_qw50(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,f=1;
    while(n){ int d=n%20; n/=20;
        int dz=(d>=8)+(d>=12), oz=d-8*(d>=8)-4*(d>=12);
        int dy=((oz>=3)+(oz>=5))*(1-(dz==1))+(2*(oz>=2))*(dz==1);
        int cum=(3*(dy==1)+5*(dy==2))*(1-(dz==1))+(2*(dy==2))*(dz==1);
        int dx=(oz-cum)*(1+(dz==1 || dy==1));
        x+=dx*f; y+=dy*f; z+=dz*f; f*=3; }
    mw(a,side,x,y,z,c);
}
// gpt-oss:120b (50, greedy): each digit looks up its subcube walking the 27 positions
__device__ __forceinline__ void m_offset(int d,int& ox,int& oy,int& oz){
    int cnt=0;
    for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int x=0;x<3;x++)
        if((x==1)+(y==1)+(z==1)<=1){ if(cnt==d){ ox=x; oy=y; oz=z; return; } cnt++; }
}
__global__ void m_gen50(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,scale=1;
    while(true){ int d=n%20, ox=0,oy=0,oz=0; m_offset(d,ox,oy,oz);
        x+=ox*scale; y+=oy*scale; z+=oz*scale; n/=20; if(n==0) break; scale*=3; }
    mw(a,side,x,y,z,c);
}
// gpt-oss:120b (20, rep 1): each digit walks the 27 positions counting the kept ones
__global__ void m_gen20(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0,f=1;
    while(n){ int d=n%20; n/=20; int cnt=-1, dx=0,dy=0,dz=0; bool done=false;
        for(int zz=0;zz<3 && !done;zz++) for(int yy=0;yy<3 && !done;yy++) for(int xx=0;xx<3;xx++)
            if((xx==1)+(yy==1)+(zz==1)<=1){ cnt++; if(cnt==d){ dx=xx; dy=yy; dz=zz; done=true; break; } }
        x+=dx*f; y+=dy*f; z+=dz*f; f*=3; }
    mw(a,side,x,y,z,c);
}
// qwen3:235b (20, greedy): base-20 digits stored, read from the most significant, each looked up walking the 27 positions
__global__ void m_qw20(u8* a,int side,unsigned nb,u64* c){
    unsigned n=blockIdx.x; if(n>=nb) return; int x=0,y=0,z=0;
    int dg[8]; int k=0; unsigned t=n;
    while(t){ dg[k++]=t%20; t/=20; }
    for(int i=k-1;i>=0;i--){ int d=dg[i], cnt=0, ca=0,cb=0,cc=0; bool found=false;
        for(int cz=0;cz<3 && !found;cz++) for(int cy=0;cy<3 && !found;cy++) for(int cx=0;cx<3;cx++)
            if((cx==1)+(cy==1)+(cz==1)<=1){ if(cnt==d){ ca=cx; cb=cy; cc=cz; found=true; break; } cnt++; }
        x=x*3+ca; y=y*3+cb; z=z*3+cc; }
    mw(a,side,x,y,z,c);
}

// ============================================================ measurement
nvmlDevice_t dev;
bool CHECK_ONLY=false;
static double now_mJ(){ unsigned long long mj=0; NK(nvmlDeviceGetTotalEnergyConsumption(dev,&mj)); return (double)mj; }
struct Res{ double ms,J,W; int iters; };
template<class F> Res timeit(F launch){
    CK(cudaDeviceSynchronize());
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a); for(int i=0;i<5;i++) launch(); cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float w=0; cudaEventElapsedTime(&w,a,b); w/=5;
    int iters=(int)(3000.0f/w); if(iters<10) iters=10;
    double e0=now_mJ();
    cudaEventRecord(a); for(int i=0;i<iters;i++) launch(); cudaEventRecord(b); CK(cudaEventSynchronize(b));
    double e1=now_mJ(); CK(cudaGetLastError());
    float ms=0; cudaEventElapsedTime(&ms,a,b); cudaEventDestroy(a); cudaEventDestroy(b);
    Res r; r.iters=iters; r.ms=ms/iters; r.W=((e1-e0)/1000.0)/(ms/1000.0); r.J=r.W*r.ms/1000.0; return r;
}
u64 *d_cnt, *d_set;
// keeps the GPU busy for about 60 s before a domain, so that it starts at its working temperature
template<class F> void warm(F launch){
    if(CHECK_ONLY) return;
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b); float t=0, ms=0;
    while(t<60000.0f){ cudaEventRecord(a); for(int i=0;i<20;i++) launch(); cudaEventRecord(b); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms,a,b); t+=ms; }
    cudaEventDestroy(a); cudaEventDestroy(b);
}
template<class T> __global__ void count_set(const T* a,size_t n,u64* out){
    u64 s=0; for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) s+=(a[i]!=0);
    if(s) atomicAdd(out,s);
}
// writes and distinct cells of one launch on a cleared array
template<class T,class F> bool check(const char* name,T* arr,size_t cells,u64 expect,F launch){
    CK(cudaMemset(arr,0,cells*sizeof(T))); CK(cudaMemset(d_cnt,0,8)); CK(cudaMemset(d_set,0,8));
    launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    count_set<T><<<4096,256>>>(arr,cells,d_set); CK(cudaDeviceSynchronize());
    u64 w=0,s=0; CK(cudaMemcpy(&w,d_cnt,8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&s,d_set,8,cudaMemcpyDeviceToHost));
    bool ok=(w==expect && s==expect);
    printf("  check %-34s writes %llu, distinct %llu, expected %llu -> %s\n",name,w,s,expect,ok?"OK":"WRONG"); fflush(stdout);
    return ok && !CHECK_ONLY;
}
static void header(const char* d,const char* info){
    printf("\n>>> %s | %s\n",d,info);
    printf("%-34s | %10s | %10s | %10s | %9s | %9s | %s\n","Row","Time (ms)","Blocks","Discarded","Power (W)","Energy (J)","Launches");
}
static void row(const char* name,Res r,u64 blocks,u64 disc){
    printf("%-34s | %10.3f | %10llu | %10llu | %9.1f | %9.3f | %d\n",name,r.ms,blocks,disc,r.W,r.J,r.iters); fflush(stdout);
}
static u64 ipow(u64 b,int e){ u64 r=1; while(e--) r*=b; return r; }

int main(int argc,char** argv){
    CHECK_ONLY = argc>1 && !strcmp(argv[1],"check");
    NK(nvmlInit());
    int cd=0; char pci[64], nm[96]; CK(cudaGetDevice(&cd)); CK(cudaDeviceGetPCIBusId(pci,sizeof(pci),cd));
    NK(nvmlDeviceGetHandleByPciBusId(pci,&dev)); nvmlDeviceGetName(dev,nm,sizeof(nm));
    printf("=== Block-level benchmark, 3D only: Navarro 2016 in 64 and 32 bits | %s (%s) | %s\n",nm,pci,CHECK_ONLY?"checks only":">= 3 s per row");
    CK(cudaMalloc(&d_cnt,8)); CK(cudaMalloc(&d_set,8));
    char info[160];

    if(0){   // ---- 2D triangular
        const int T=1976, side=T*B2; const int nb=T*(T+1)/2; const u64 bb=(u64)T*T, expect=(u64)side*(side+1)/2;
        size_t cells=(size_t)side*side; int* a; CK(cudaMalloc(&a,cells*sizeof(int)));
        snprintf(info,sizeof info,"side %d, %llu cells, blocks 16x16, int array %.2f GB",side,expect,cells*4/1e9); header("2D triangular",info);
        dim3 blk(B2,B2), g(T,T);
        warm([&]{ d2_bb<<<g,blk>>>(a,side,nullptr); });
        if(check("Bounding Box (baseline)",a,cells,expect,[&]{ d2_bb<<<g,blk>>>(a,side,d_cnt); })) row("Bounding Box (baseline)",timeit([&]{ d2_bb<<<g,blk>>>(a,side,nullptr); }),bb,bb-nb);
#define R2(name,K) { if(check(name,a,cells,expect,[&]{ K<<<nb,blk>>>(a,side,nb,d_cnt); })) row(name,timeit([&]{ K<<<nb,blk>>>(a,side,nb,nullptr); }),(u64)nb,0ULL); }
        R2("Paper (Navarro 2018)",d2_ref);
        R2("R1:70b (20 Samples)",d2_ref);
        R2("R1:70b (50 Samples)",d2_ref);
        R2("R1:70b (100 Samples)",d2_ref);
        R2("OSS:120b (20 Samples)",d2_ref);
        R2("OSS:120b (50 Samples)",d2_ref);
        R2("OSS:120b (100 Samples)",d2_ref);
        R2("OSS:20b (20 Samples)",d2_ref);
        R2("OSS:20b (50 Samples)",d2_ref);
        R2("OSS:20b (100 Samples)",d2_ref);
        R2("Qw3:235b (20 Samples)",d2_ref);
        R2("Qw3:235b (50 Samples)",d2_ref);
        R2("Qw3:235b (100 Samples)",d2_ref);
        R2("Qw3:32b (20 Samples)",d2_ref);
        R2("Qw3:32b (50 Samples)",d2_ref);
        R2("Qw3:32b (100 Samples)",d2_ref);
        R2("Lla3.3:70b (20 Samples)",d2_ref);
        R2("Lla3.3:70b (50 Samples)",d2_ref);
        R2("Lla3.3:70b (100 Samples)",d2_ref);
        R2("Nem:70b (20 Samples)",d2_nemo20);
        R2("Nem:70b (50 Samples)",d2_nemo50);
        R2("Nem:70b (100 Samples)",d2_nemo100);
#undef R2
        cudaFree(a);
    }
    {   // ---- 3D triangular, cubic blocks
        const int T=180, side=T*B3; const int nb=T*(T+1)*(T+2)/6; const u64 bb=(u64)T*T*T, expect=(u64)side*(side+1)*(side+2)/6;
        size_t cells=(size_t)side*side*side; int* a; CK(cudaMalloc(&a,cells*sizeof(int)));
        snprintf(info,sizeof info,"side %d, %llu cells, blocks 8x8x8, int array %.2f GB",side,expect,cells*4/1e9); header("3D triangular",info);
        dim3 blk(B3,B3,B3), g(T,T,T);
        warm([&]{ d3_bb<<<g,blk>>>(a,side,nullptr); });
        if(check("Bounding Box (baseline)",a,cells,expect,[&]{ d3_bb<<<g,blk>>>(a,side,d_cnt); })) row("Bounding Box (baseline)",timeit([&]{ d3_bb<<<g,blk>>>(a,side,nullptr); }),bb,bb-nb);
#define R3(name,K) { if(check(name,a,cells,expect,[&]{ K<<<nb,blk>>>(a,side,nb,d_cnt); })) row(name,timeit([&]{ K<<<nb,blk>>>(a,side,nb,nullptr); }),(u64)nb,0ULL); }
        R3("Paper (Navarro 2016), 64-bit",d3_ref);
        R3("Paper (Navarro 2016), 32-bit",d3_ref32);
        R3("OSS:20b (50 Samples)",d3_oss20_50);
        R3("OSS:20b (100 Samples)",d3_oss20_100);
        R3("Qw3:235b (20 Samples)",d3_qw235_20);
        R3("Qw3:235b (50 Samples)",d3_qw235_50);
        R3("Qw3:235b (100 Samples)",d3_qw235_100);
        R3("Qw3:32b (50 Samples)",d3_qw32_50);
#undef R3
        cudaFree(a);
    }
#define RF(name,K) { if(check(name,a,cells,expect,[&]{ K<<<nb,blk>>>(a,side,nb,d_cnt); })) row(name,timeit([&]{ K<<<nb,blk>>>(a,side,nb,nullptr); }),(u64)nb,0ULL); }
    if(0){   // ---- 2D Sierpinski gasket, 3^17
        const int L=17, BL=L-4; int side=1<<L, T=1<<BL; unsigned nb=(unsigned)ipow(3,BL); u64 expect=ipow(3,L), bb=(u64)T*T;
        size_t cells=(size_t)side*side; u8* a; CK(cudaMalloc(&a,cells));
        snprintf(info,sizeof info,"3^17 = %llu cells, blocks 16x16, byte array %.2f GB",expect,cells/1e9); header("2D Sierpinski gasket",info);
        dim3 blk(GB,GB), g(T,T);
        warm([&]{ g_bb<<<g,blk>>>(a,side,nullptr); });
        if(check("Bounding Box (baseline)",a,cells,expect,[&]{ g_bb<<<g,blk>>>(a,side,d_cnt); })) row("Bounding Box (baseline)",timeit([&]{ g_bb<<<g,blk>>>(a,side,nullptr); }),bb,bb-nb);
        RF("Paper (Navarro 2017)",g_ref);
        RF("OSS:120b (20 Samples)",g_uv);
        RF("OSS:120b (50 Samples)",g_or);
        RF("OSS:120b (100 Samples)",g_or);
        RF("OSS:20b (100 Samples)",g_o20_9);
        RF("Qw3:235b (20 Samples)",g_qw20);
        RF("Qw3:235b (50 Samples)",g_qw50);
        RF("Qw3:235b (100 Samples)",g_qw100);
        cudaFree(a);
    }
    if(0){   // ---- 2D Sierpinski carpet, 8^10
        const int L=10, BL=L-3; int side=(int)ipow(3,L), T=(int)ipow(3,BL); unsigned nb=(unsigned)ipow(8,BL); u64 expect=ipow(8,L), bb=(u64)T*T;
        size_t cells=(size_t)side*side; u8* a; CK(cudaMalloc(&a,cells));
        snprintf(info,sizeof info,"8^10 = %llu cells, blocks 27x27, byte array %.2f GB",expect,cells/1e9); header("2D Sierpinski carpet",info);
        dim3 blk(CB,CB), g(T,T);
        warm([&]{ c_bb<<<g,blk>>>(a,side,BL,nullptr); });
        if(check("Bounding Box (baseline)",a,cells,expect,[&]{ c_bb<<<g,blk>>>(a,side,BL,d_cnt); })) row("Bounding Box (baseline)",timeit([&]{ c_bb<<<g,blk>>>(a,side,BL,nullptr); }),bb,bb-nb);
        RF("Paper (reference)",c_ref);
        RF("OSS:120b (20 Samples)",c_ref);
        RF("OSS:120b (50 Samples)",c_ref);
        RF("OSS:120b (100 Samples)",c_ref);
        RF("OSS:20b (50 Samples)",c_ref);
        RF("OSS:20b (100 Samples)",c_ref);
        RF("Qw3:235b (20 Samples)",c_qw20);
        RF("Qw3:235b (50 Samples)",c_qw50);
        RF("Qw3:235b (100 Samples)",c_qw100);
        RF("Qw3:32b (100 Samples)",c_qw32);
        cudaFree(a);
    }
    if(0){   // ---- 3D Sierpinski pyramid, 4^11
        const int L=11, BL=L-3; int side=1<<L, T=1<<BL; unsigned nb=(unsigned)ipow(4,BL); u64 expect=ipow(4,L), bb=(u64)T*T*T;
        size_t cells=(size_t)side*side*side; u8* a; CK(cudaMalloc(&a,cells));
        snprintf(info,sizeof info,"4^11 = %llu cells, blocks 8x8x8, byte array %.2f GB",expect,cells/1e9); header("3D Sierpinski pyramid",info);
        dim3 blk(PB,PB,PB), g(T,T,T);
        warm([&]{ p_bb<<<g,blk>>>(a,side,nullptr); });
        if(check("Bounding Box (baseline)",a,cells,expect,[&]{ p_bb<<<g,blk>>>(a,side,d_cnt); })) row("Bounding Box (baseline)",timeit([&]{ p_bb<<<g,blk>>>(a,side,nullptr); }),bb,bb-nb);
        RF("This work (closed form)",p_ref);
        RF("OSS:120b (50 Samples)",p_if);
        RF("OSS:120b (100 Samples)",p_or);
        RF("OSS:20b (100 Samples)",p_if);
        RF("Qw3:235b (20 Samples)",p_if);
        RF("Qw3:235b (50 Samples)",p_qw50);
        RF("Qw3:235b (100 Samples)",p_qw100);
        RF("Qw3:32b (20 Samples)",p_qw32_20);
        RF("Qw3:32b (50 Samples)",p_qw32_50);
        RF("Qw3:32b (100 Samples)",p_log);
        cudaFree(a);
    }
    if(0){   // ---- Menger sponge, 20^7
        const int L=7, BL=L-2; int side=(int)ipow(3,L), T=(int)ipow(3,BL); unsigned nb=(unsigned)ipow(20,BL); u64 expect=ipow(20,L), bb=(u64)T*T*T;
        size_t cells=(size_t)side*side*side; u8* a; CK(cudaMalloc(&a,cells));
        snprintf(info,sizeof info,"20^7 = %llu cells, blocks 9x9x9, byte array %.2f GB",expect,cells/1e9); header("3D Menger sponge",info);
        dim3 blk(MB,MB,MB), g(T,T,T);
        warm([&]{ m_bb<<<g,blk>>>(a,side,BL,nullptr); });
        if(check("Bounding Box (baseline)",a,cells,expect,[&]{ m_bb<<<g,blk>>>(a,side,BL,d_cnt); })) row("Bounding Box (baseline)",timeit([&]{ m_bb<<<g,blk>>>(a,side,BL,nullptr); }),bb,bb-nb);
        RF("Base-20 table (reference)",m_tab);
        RF("OSS:120b (20 Samples)",m_gen20);
        RF("OSS:120b (50 Samples)",m_gen50);
        RF("OSS:120b (100 Samples)",m_tab);
        RF("OSS:20b (20 Samples)",m_tab);
        RF("Qw3:235b (20 Samples)",m_qw20);
        RF("Qw3:235b (50 Samples)",m_qw50);
        RF("Qw3:235b (100 Samples)",m_qw100);
        cudaFree(a);
    }
#undef RF
    cudaFree(d_cnt); cudaFree(d_set); nvmlShutdown();
    printf("\n=== end\n");
    return 0;
}
