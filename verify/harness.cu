#include "pufferfly.cu"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cassert>
static void chk(cudaError_t x){if(x!=cudaSuccess){fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(x));exit(2);}}
static void need(bool v,const char* s){if(!v){fprintf(stderr,"FAIL %s\n",s);exit(3);}}
static float maxerr=0;
static void nearf(float x,float y,float eps,const char* s){maxerr=std::max(maxerr,std::fabs(x-y));if(!std::isfinite(x)||!std::isfinite(y)||std::fabs(x-y)>eps){fprintf(stderr,"FAIL %s: %.9g != %.9g\n",s,x,y);exit(4);}}
template<class T> std::vector<T> pull(T* ptr,size_t n){std::vector<T> v(n);chk(cudaMemcpy(v.data(),ptr,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
static const int N=9;
static const int E=15;
static uint64_t row[]={0,3,6,7,8,10,12,13,14,15};
static uint32_t post[]={4,7,8,5,7,8,6,6,7,8,7,8,4,8,7};
static uint32_t wt[]={2000,2200,1000,2000,1000,2200,1800,1800,900,700,700,900,250,200,200};
static int8_t signs[]={1,1,1,1,1,-1,-1,1,1};
static uint32_t roles[]={1,2,4,8,16,32,64,128,256};
static void graph(const char* name){
 uint64_t ids[N];for(int i=0;i<N;i++)ids[i]=i+1;
 PfGraphHeader h={};memcpy(h.magic,"PFLYv001",8);h.version=1;h.header_bytes=sizeof(h);h.n=N;h.e=E;
 uint64_t q=sizeof(h);h.off_neuron_ids=q;q+=sizeof(ids);h.off_row_ptr=q;q+=sizeof(row);h.off_post=q;q+=sizeof(post);h.off_weight=q;q+=sizeof(wt);h.off_nt_sign=q;q+=sizeof(signs);h.off_roles=q;
 FILE*f=fopen(name,"wb");need(f!=nullptr,"graph open");fwrite(&h,sizeof(h),1,f);fwrite(ids,sizeof(ids),1,f);fwrite(row,sizeof(row),1,f);fwrite(post,sizeof(post),1,f);fwrite(wt,sizeof(wt),1,f);fwrite(signs,sizeof(signs),1,f);fwrite(roles,sizeof(roles),1,f);fclose(f);
}
static float clip(float x,float lo,float hi){return std::min(hi,std::max(lo,x));}
static float dist(float x,float y,float a,float b){return std::hypot(x-a,y-b);}
static float odor(float d,const PfConfig&c){float u=c.odor_scale/(d*d+1e-6f);float a=powf(u,c.odor_hill_n),b=powf(c.odor_half_saturation,c.odor_hill_n);return a/(a+b);}
static void sensory(const Env&e,const PfConfig&c,float*s){
 float hx=-sinf(e.heading)*c.antenna_separation*.5f,hy=cosf(e.heading)*c.antenna_separation*.5f;
 s[0]=odor(dist(e.fly_x+hx,e.fly_y+hy,e.food_x,e.food_y),c);
 s[1]=odor(dist(e.fly_x-hx,e.fly_y-hy,e.food_x,e.food_y),c);
 float dx=e.predator_x-e.fly_x,dy=e.predator_y-e.fly_y,d=std::max(std::hypot(dx,dy),1e-6f);
 float rr=std::max(c.predator_radius,1e-6f),delta=2.f*(atanf(rr/d)-atanf(rr/std::max(e.previous_predator_distance,1e-6f)));
 float f=cosf(e.heading)*dx+sinf(e.heading)*dy,l=-sinf(e.heading)*dx+cosf(e.heading)*dy;
 float loom=clip(c.loom_gain*std::max(0.f,delta/(c.world_dt_ms*.001f))*std::max(0.f,f/d),0,1);
 float lg=.5f*(1+sinf(atan2f(l,std::max(f,1e-9f))));
 s[2]=loom*(.25f+.75f*lg);s[3]=loom*(.25f+.75f*(1-lg));
}
static void oracle(const PfConfig&c,int n,const std::vector<Env>&old,std::vector<float>&v,std::vector<float>&syn,std::vector<float>&refr,std::vector<uint8_t>&sp,std::vector<uint32_t>&mot,std::vector<float>&sense){
 float md=expf(-c.brain_dt_ms/c.tau_mem_ms),sd=expf(-c.brain_dt_ms/c.tau_syn_ms);
 for(int b=0;b<n;b++)sensory(old[b],c,&sense[b*4]);
 for(int t=0;t<c.brain_substeps;t++){
  for(int b=0;b<n;b++)for(int i=0;i<N;i++){
   int j=b*N+i; float drive=0;for(int role=0;role<4;role++)if(roles[i]&(1u<<role))drive+=sense[b*4+role];
   bool avail=refr[j]<=0; float curr=syn[j]*sd; float r=std::max(0.f,refr[j]-c.brain_dt_ms);
   float z=avail?c.v_rest_mv+(v[j]-c.v_rest_mv)*md+curr+drive*c.sensory_gain_mv:c.v_reset_mv;
   bool fire=avail&&z>=c.threshold_mv; if(fire){z=c.v_reset_mv;r=c.refractory_ms;for(int m=0;m<5;m++){int bits[]={4,5,7,8,6};if(roles[i]&(1u<<bits[m]))mot[b*5+m]++;}}
   syn[j]=curr;v[j]=z;refr[j]=r;sp[j]=fire;
  }
  for(int b=0;b<n;b++)for(int i=0;i<N;i++)if(sp[b*N+i])for(uint64_t e=row[i];e<row[i+1];e++)syn[b*N+post[e]]+=float(wt[e])*float(signs[i])*c.synapse_gain_mv; 
 }
}
static void observe(const Env&e,const PfConfig&c,const obs_t*o){float expect[]={e.fly_x/c.arena_width,e.fly_y/c.arena_height,e.heading/3.14159265358979323846f,e.speed/c.max_speed,(e.food_x-e.fly_x)/c.arena_width,(e.food_y-e.fly_y)/c.arena_height,(e.predator_x-e.fly_x)/c.arena_width,(e.predator_y-e.fly_y)/c.arena_height,e.food_count/10.f,e.predator_hits/10.f,e.wall_hits/10.f,e.tick/float(c.episode_ticks)};for(int j=0;j<12;j++)nearf(__bfloat162float(o[j]),__bfloat162float(__float2bfloat16(expect[j])),.00001f,"bf16 observation");}
static unsigned long active=0,worldchecks=0;
static std::vector<float> run(int n,int action){
 Ini ini={};puf_ini_load_file(&ini,"config/pufferfly.ini");Dict*cfg=puf_ini_section(&ini,"env",0);dict_set(cfg,"episode_seconds",.08);
 obs_t*o;float*a,*r,*t;chk(cudaMalloc(&o,n*12*sizeof(obs_t)));chk(cudaMalloc(&a,n*sizeof(float)));chk(cudaMalloc(&r,n*sizeof(float)));chk(cudaMalloc(&t,n*sizeof(float)));
 Env* e=puf_vec_create(n,cfg,o,a,r,t);cudaStream_t stream;chk(cudaStreamCreate(&stream));puf_bind_stream(stream);puf_reset(e);chk(cudaStreamSynchronize(stream));chk(cudaGetLastError());
 const PfConfig c=g_pf.cfg; auto reset=pull(e,n);auto ob=pull(o,n*12);auto rw=pull(r,n);auto term=pull(t,n);auto volt=pull(g_pf.voltage,n*N);auto sc=pull(g_pf.syn_current,n*N);
 for(int b=0;b<n;b++){need(reset[b].tick==0&&rw[b]==0&&term[b]==0,"reset flags");nearf(reset[b].fly_x,c.arena_width/2,0,"reset x");observe(reset[b],c,&ob[b*12]);for(int i=0;i<N;i++){nearf(volt[b*N+i],c.v_rest_mv,0,"reset volts");nearf(sc[b*N+i],0,0,"reset current");}}
 // Force known diverse deterministic synthetic states; no biological data.
 for(int b=0;b<n;b++){auto&x=reset[b];x.heading=.13f*b;x.fly_x=10.f;x.fly_y=10.f;x.food_x=11.4f+.04f*b;x.food_y=10.1f;x.predator_x=16.f;x.predator_y=12.f;x.previous_predator_distance=12.f;}
 chk(cudaMemcpy(e,reset.data(),n*sizeof(Env),cudaMemcpyHostToDevice));std::vector<float> act(n,float(action));chk(cudaMemcpy(a,act.data(),n*sizeof(float),cudaMemcpyHostToDevice));
 std::vector<float> fingerprint;
 for(int k=0;k<4;k++){
 auto old=pull(e,n);auto v=pull(g_pf.voltage,n*N);auto syn=pull(g_pf.syn_current,n*N);auto ref=pull(g_pf.refractory,n*N);auto sp=pull(g_pf.spikes,n*N);
 std::vector<uint32_t> motors(n*5,0);std::vector<float> sense(n*4,0);oracle(c,n,old,v,syn,ref,sp,motors,sense);
 puf_step(e);chk(cudaStreamSynchronize(stream));chk(cudaGetLastError());
 auto cur=pull(e,n);auto vo=pull(g_pf.voltage,n*N);auto sy=pull(g_pf.syn_current,n*N);auto re=pull(g_pf.refractory,n*N);auto spi=pull(g_pf.spikes,n*N);auto mo=pull(g_pf.motor_accum,n*5);auto se=pull(g_pf.sensory,n*4);ob=pull(o,n*12);rw=pull(r,n);term=pull(t,n);
 for(int b=0;b<n;b++){
  for(int z=0;z<4;z++)nearf(se[b*4+z],sense[b*4+z],2e-5f,"sensory CPU/GPU");
  for(int m=0;m<5;m++){need(mo[b*5+m]==motors[b*5+m],"motor spike count parity");active+=mo[b*5+m];}
  bool done=(k==3);need(term[b]==float(done),"terminal timing");auto &x=old[b];auto &y=cur[b];
  for(int i=0;i<N;i++){int j=b*N+i;nearf(vo[j],done?c.v_rest_mv:v[j],.003f,"LIF voltage parity");nearf(sy[j],done?0:syn[j],.003f,"synaptic parity");nearf(re[j],done?0:ref[j],.0001f,"refractory parity");need(spi[j]==(done?0:sp[j]),"spike flag parity");}
  float hz=1000.f/c.world_dt_ms;float ml=motors[b*5+2]*hz,mr=motors[b*5+3]*hz;float mean=(ml+mr)*.5f;
  float speed=clip(c.max_speed*mean/(c.motor_half_hz+mean+1e-6f)+(motors[b*5+4]*hz>=c.dnp01_escape_threshold_hz?c.escape_speed:0),0,c.max_speed+c.escape_speed);
  float h=x.heading+c.max_turn_rate*tanhf((motors[b*5+1]*hz-motors[b*5+0]*hz)/c.dna02_turn_scale_hz)*c.world_dt_ms*.001f;if(h>3.14159265f)h-=6.2831853f;if(h< -3.14159265f)h+=6.2831853f;
  float dt=c.world_dt_ms*.001f,nx=x.fly_x+cosf(h)*speed*dt,ny=x.fly_y+sinf(h)*speed*dt;float xx=clip(nx,c.fly_radius,c.arena_width-c.fly_radius),yy=clip(ny,c.fly_radius,c.arena_height-c.fly_radius);
  float d=std::max(dist(xx,yy,x.predator_x,x.predator_y),1e-6f),px=x.predator_x+(xx-x.predator_x)/d*c.predator_speed*dt,py=x.predator_y+(yy-x.predator_y)/d*c.predator_speed*dt;
  float reward=-c.time_penalty_per_second*dt;if(nx!=xx||ny!=yy)reward-=c.penalty_wall;
  bool food=dist(xx,yy,x.food_x,x.food_y)<=c.fly_radius+c.food_radius;bool hit=dist(xx,yy,px,py)<=c.fly_radius+c.predator_radius;need(!food&&!hit,"controlled fixture collision");
  nearf(rw[b],reward,1e-6f,"world reward");if(!done){nearf(y.fly_x,xx,.0001f,"world x");nearf(y.fly_y,yy,.0001f,"world y");nearf(y.heading,h,.0001f,"world heading");nearf(y.speed,speed,.0001f,"world speed");nearf(y.predator_x,px,.0001f,"predator x");nearf(y.predator_y,py,.0001f,"predator y");need(y.tick==k+1,"world tick");}else{need(y.tick==0&&y.log.n==1&&y.log.episode_length==4,"terminal reset/log");nearf(y.fly_x,c.arena_width*.5f,0,"terminal centre");}
  observe(y,c,&ob[b*12]);worldchecks++;fingerprint.push_back(rw[b]);fingerprint.push_back(term[b]);for(int i=0;i<12;i++)fingerprint.push_back(__bfloat162float(ob[b*12+i]));for(int i=0;i<5;i++)fingerprint.push_back(float(mo[b*5+i]));
 }
 }
 puf_close(e);chk(cudaStreamSynchronize(stream));chk(cudaGetLastError());need(!g_pf.envs&&!g_pf.voltage&&!g_pf.graph.row_ptr,"close cleared state");chk(cudaFree(o));chk(cudaFree(a));chk(cudaFree(r));chk(cudaFree(t));chk(cudaStreamDestroy(stream));puf_ini_free(&ini);return fingerprint;
}
int main(){graph("synthetic.pfb");setenv("PUFFERFLY_GRAPH","synthetic.pfb",1);auto a=run(8,0);auto b=run(8,1);need(a==b,"replay and action invariance");auto one=run(1,1);need(one.size()==4*19,"single batch shape");for(int k=0;k<4;k++)for(int j=0;j<19;j++)nearf(a[k*8*19+j],one[k*19+j],.0001f,"batch isolation");need(active>0,"nontrivial motor events");printf("PASS independent scalar parity worlds=%lu active_motor_spikes=%lu max_abs_error=%.9g batch1_vs8_and_action_replay=PASS\n",worldchecks,active,maxerr);}
