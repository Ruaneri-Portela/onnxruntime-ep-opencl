/* NVIDIA/Blackwell: OpenCL C 1.2 FP32; 3x3 sliding window variant.
 * NCHW, OIHW, groups=1, stride=1, dilation=1, pad=1, output HxW.
 * Global (ceil(W/4),H,N*OC); local implementation-selected.
 * Work-item computes 4 adjacent outputs; interior reuses a single vload4
 * and two halo scalars per input row. Borders use checked scalar loads.
 * All dimensions positive, finite inputs; host checks coordinate and byte bounds.
 */
typedef size_t idx_t;
typedef long coord_t;
#define MAC(a,b,c) fma((b),(c),(a))
__kernel void conv3x3_slide(__global const float* x,__global const float* w,
 __global const float* bias,__global float* y,uint N,uint IC,uint OC,uint H,uint W,
 uint has_bias,uint silu){
 idx_t bx=get_global_id(0),oy=get_global_id(1),nc=get_global_id(2);
 if(bx>=W/4+(W%4!=0)||oy>=H||nc/(idx_t)OC>=N)return;
 idx_t ox=bx*4,n=nc/OC,oc=nc%OC;
 float4 acc=(float4)(0);
 for(uint ic=0;ic<IC;++ic){
  for(uint ky=0;ky<3;++ky){
   coord_t iy=(coord_t)oy+(coord_t)ky-1;
   if(iy<0||iy>=(coord_t)H)continue;
   idx_t row=((n*IC+ic)*H+(idx_t)iy)*W;
   float4 v0,v1,v2;
   if(W-ox>=4){
    v1=vload4(0,x+row+ox);
    float left=ox?x[row+ox-1]:0;
    float right=W-ox>4?x[row+ox+4]:0;
    v0=(float4)(left,v1.s0,v1.s1,v1.s2);
    v2=(float4)(v1.s1,v1.s2,v1.s3,right);
   }else{
    v0=(float4)(0);v1=(float4)(0);v2=(float4)(0);
    for(uint j=0;j<4;++j){coord_t xx=(coord_t)ox+(coord_t)j;
     if(xx>0&&xx-1<(coord_t)W)v0[j]=x[row+(idx_t)(xx-1)];
     if(xx<(coord_t)W)v1[j]=x[row+(idx_t)xx];
     if(xx+1<(coord_t)W)v2[j]=x[row+(idx_t)(xx+1)];
    }
   }
   idx_t wi=((oc*IC+ic)*3+ky)*3;
   float3 k=vload3(0,w+wi);
   acc=MAC(acc,v0,(float4)(k.s0));
   acc=MAC(acc,v1,(float4)(k.s1));
   acc=MAC(acc,v2,(float4)(k.s2));
  }
 }
 acc+=has_bias?bias[oc]:0;
 if(silu)acc=acc/(1.0f+exp(-acc));
 idx_t dst=(nc*H+oy)*W+ox;
 if(W-ox>=4)vstore4(acc,0,y+dst);
 else for(uint j=0;j<W-ox;++j)y[dst+j]=acc[j];
}
