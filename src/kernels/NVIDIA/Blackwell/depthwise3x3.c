/* NVIDIA/Blackwell: OpenCL C 1.2, FP32. Experimental standalone kernel. */
/* NCHW depthwise, multiplier=1, weights [C,1,3,3], dilation 1, pad 1, stride 1 or 2. Global (ceil(OW/V),OH,N*C); local implementation-selected. */
#define V 4
typedef size_t idx_t;typedef long coord_t;
#define MAC(a,b,c) fma((b),(c),(a))
__kernel void depthwise3x3(__global const float* x,__global const float* w,__global const float* b,__global float* y,uint N,uint C,uint H,uint W,uint OH,uint OW,uint stride,uint has_bias,uint silu){
 idx_t block=get_global_id(0),oy=get_global_id(1),nc=get_global_id(2);
 if(block>=OW/V+(OW%V!=0)||oy>=OH||nc/(idx_t)C>=N)return;
 idx_t ox=block*V,c=nc%C;
 float4 acc=(float4)(0);
 for(uint ky=0;ky<3;++ky){coord_t iy=(coord_t)oy*(coord_t)stride+(coord_t)ky-1;
  if(iy<0||iy>=(coord_t)H)continue;
  idx_t row=(nc*H+(idx_t)iy)*W;
  for(uint kx=0;kx<3;++kx){coord_t ix=(coord_t)ox*(coord_t)stride+(coord_t)kx-1;float wt=w[c*9+ky*3+kx];
   float4 val=(float4)(0);
   if(stride==1&&ix>=0&&(idx_t)ix<W&&W-(idx_t)ix>=V)val=vload4(0,x+row+(idx_t)ix);
   else for(uint j=0;j<V;++j){coord_t xx=ix+(coord_t)j*(coord_t)stride;if(xx>=0&&xx<(coord_t)W)val[j]=x[row+(idx_t)xx];}
   acc=MAC(acc,val,(float4)(wt));
  }
 }
 acc+=has_bias?b[c]:0.0f;if(silu)acc=acc/(1.0f+exp(-acc));
 idx_t dst=(nc*OH+oy)*OW+ox;
 if(OW-ox>=V)vstore4(acc,0,y+dst);else for(uint j=0;j<OW-ox;++j)y[dst+j]=acc[j];
}
