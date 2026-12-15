/* NVIDIA/Blackwell: OpenCL C 1.2, FP32. Experimental standalone kernel. */
/* NCHW/OIHW Conv 3x3, groups=1, stride=1, dilation=1, symmetric pad=1, output HxW. Global (ceil(W/V),H,N*OC); driver chooses local. */
#define V 4
typedef size_t idx_t;typedef long coord_t;
#define MAC(a,b,c) fma((b),(c),(a))
__kernel void conv3x3_direct(__global const float* x,__global const float* w,__global const float* b,__global float* y,uint N,uint IC,uint OC,uint H,uint W,uint has_bias,uint silu){
 idx_t block=get_global_id(0),oy=get_global_id(1),nc=get_global_id(2);
 if(block>=W/V+(W%V!=0)||oy>=H||nc/(idx_t)OC>=N)return;
 idx_t ox=block*V,n=nc/OC,oc=nc%OC;
 float4 acc=(float4)(0);
 for(uint ic=0;ic<IC;++ic)for(uint ky=0;ky<3;++ky){
  coord_t iy=(coord_t)oy+(coord_t)ky-1;
  if(iy<0||iy>=(coord_t)H)continue;
  idx_t row=((n*IC+ic)*H+(idx_t)iy)*W;
  for(uint kx=0;kx<3;++kx){
   coord_t ix=(coord_t)ox+(coord_t)kx-1;float wt=w[((oc*IC+ic)*3+ky)*3+kx];
   float4 val=(float4)(0);
   if(ix>=0&&(idx_t)ix<W&&W-(idx_t)ix>=V)val=vload4(0,x+row+(idx_t)ix);
   else for(uint j=0;j<V;++j){coord_t xx=ix+(coord_t)j;if(xx>=0&&xx<(coord_t)W)val[j]=x[row+(idx_t)xx];}
   acc=MAC(acc,val,(float4)(wt));
  }
 }
 acc+=has_bias?b[oc]:0.0f;
 if(silu)acc=acc/(1.0f+exp(-acc));
 idx_t dst=(nc*H+oy)*W+ox;
 if(W-ox>=V)vstore4(acc,0,y+dst);else for(uint j=0;j<W-ox;++j)y[dst+j]=acc[j];
}
