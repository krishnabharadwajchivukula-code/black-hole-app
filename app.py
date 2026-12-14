import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Black Hole Simulator", page_icon="🕳️", layout="wide")
st.markdown("<style>.block-container{padding-top:1rem}</style>", unsafe_allow_html=True)

st.title("Black Hole Simulator")
st.caption("Real-time GPU ray tracing of a Schwarzschild black hole. Drag to orbit, scroll to zoom, "
           "open the Controls panel inside the view to tweak everything live.")
height = st.sidebar.slider("View height (px)", 400, 1100, 720, step=20)

HTML = r"""
<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:#000;overflow:hidden;font:12px system-ui,sans-serif;color:#ddd}
canvas{width:100%;height:100%;display:block;cursor:grab;touch-action:none}
#hud{position:absolute;left:10px;bottom:8px;opacity:.6;pointer-events:none}
#tg{position:absolute;right:10px;top:10px;background:#000a;color:#fff;border:1px solid #555;border-radius:6px;padding:5px 10px;cursor:pointer}
#panel{position:absolute;right:10px;top:46px;bottom:10px;width:250px;overflow-y:auto;background:#000b;border:1px solid #444;border-radius:8px;padding:8px 10px;display:none}
#panel label{display:flex;justify-content:space-between;margin-top:6px}
#panel input[type=range]{width:100%}
#panel select,#panel button{width:100%;margin-top:6px;background:#222;color:#eee;border:1px solid #555;border-radius:4px;padding:3px}
h4{margin:10px 0 2px;color:#ffb060}
#err{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;padding:20px}
</style></head><body>
<canvas id="c"></canvas><div id="hud"></div><div id="err"></div>
<button id="tg">Controls</button><div id="panel"></div>

<script id="vs" type="x-shader">#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0.,1.);}
</script>

<script id="fs" type="x-shader">#version 300 es
precision highp float;
out vec4 O;
uniform vec2 uRes; uniform float uT;
uniform vec3 uCam,uR,uU,uF,uC0,uC1,uC2,uC3;
uniform float uFov,uIn,uOut,uSpin,uTurb,uDet,uExp,uDop,uLens,uHaze,uStars,uRing,uJet;
uniform int uSteps;

float h31(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float nz3(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
  return mix(mix(mix(h31(i),h31(i+vec3(1,0,0)),f.x),mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x),mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fbm(vec3 p){float a=.5,s=0.;for(int i=0;i<4;i++){s+=a*nz3(p);p=p*2.03+vec3(1.7,9.2,3.1);a*=.5;}return s;}
vec3 ramp(float t){t=clamp(t,0.,1.);
  if(t<.33)return mix(uC0,uC1,t/.33);
  if(t<.66)return mix(uC1,uC2,(t-.33)/.33);
  return mix(uC2,uC3,(t-.66)/.34);}

vec3 stars(vec3 d){
  vec3 c=vec3(0.);
  float band=exp(-pow(dot(d,normalize(vec3(.3,.9,.2)))*3.,2.));
  c+=vec3(.45,.5,.8)*band*pow(fbm(d*4.+7.),2.)*.15;
  for(int L=0;L<3;L++){
    float S=60.*exp2(float(L));
    vec3 q=d*S,id=floor(q);
    float h=h31(id+float(L)*7.);
    if(h>1.-.05*uStars*(1.+3.*band)){
      vec3 cen=id+.5+(vec3(h31(id+1.7),h31(id+4.1),h31(id+9.3))-.5)*.6;
      float r=.06+.1*h31(id+2.2);
      float s=1.-smoothstep(0.,r,length(q-cen));
      float tw=.8+.2*sin(uT*3.+h*600.);
      c+=s*tw*mix(vec3(1.,.8,.6),vec3(.7,.85,1.),h31(id+5.5))*(.4+2.*pow(h31(id+3.3),3.));
    }
  }
  return c;
}

void main(){
  vec2 uv=(gl_FragCoord.xy-.5*uRes)/uRes.y;
  vec3 v=normalize(uF+uFov*(uv.x*uR+uv.y*uU));
  vec3 p=uCam;
  vec3 hv=cross(p,v);
  float h2=dot(hv,hv)*uLens;
  vec3 acc=vec3(0.);
  float T=1.;
  bool fell=false;
  for(int i=0;i<700;i++){
    if(i>=uSteps)break;
    float r=length(p);
    if(r<1.){fell=true;break;}
    if(r>70.&&dot(p,v)>0.)break;
    float dt=clamp(.03*r,.01,1.2);
    vec3 a=-1.5*h2*p/(r*r*r*r*r);
    vec3 v2=normalize(v+a*dt);
    vec3 p2=p+v2*dt;
    float dr=r-1.5;acc+=T*uRing*exp(-dr*dr*40.)*dt*.5*ramp(.75);

    float rr0=length(p.xz);
    if(abs(p.y)<2.5&&rr0<uOut*1.2){
      float rad=smoothstep(uIn*.8,uIn*1.5,rr0)*(1.-smoothstep(uOut*.5,uOut*1.2,rr0));
      float k=pow(uIn/max(rr0,.1),1.5);
      acc+=T*uHaze*.25*exp(-p.y*p.y*1.8)*rad*k*dt*ramp(.3+.4*k);
    }

    if(uJet>0.){float ay=abs(p.y);if(ay>1.&&ay<40.){float jw=.3+.07*ay;float jd=exp(-dot(p.xz,p.xz)/(jw*jw));
      acc+=T*uJet*jd*dt*.5/(1.+ay*.15)*mix(ramp(.8),vec3(.45,.65,1.),.7)*(.6+.4*sin(ay*2.-uT*6.));}}
    if(p.y*p2.y<0.){
      vec3 hit=mix(p,p2,p.y/(p.y-p2.y));
      float rr=length(hit.xz);
      if(rr>uIn&&rr<uOut){
        float rad=smoothstep(uIn,uIn+.45,rr)*(1.-smoothstep(uOut-3.5,uOut,rr));
        float ang=uSpin*3.*uT/pow(rr,1.5);
        float cs=cos(ang),sn=sin(ang);
        vec2 q=vec2(hit.x*cs+hit.z*sn,-hit.x*sn+hit.z*cs)/rr;
        float n1=fbm(vec3(rr*2.2*uDet,q*2.5*uDet));
        float n2=nz3(vec3(rr*9.*uDet,q*6.*uDet));
        float nz=mix(1.,.25+1.5*n1*(.6+.8*n2),uTurb);
        float rings=.85+.15*sin(rr*14.+3.*n1);
        vec3 orb=normalize(vec3(-hit.z,0.,hit.x));
        float beta=min(sqrt(.5/rr)*.9*uDop,.95);
        float D=sqrt(1.-beta*beta)/(1.-beta*dot(orb,-v2));
        float shift=D*sqrt(max(1.-1./rr,.02));
        float temp=pow(uIn/rr,.75);
        float tt=clamp(temp*pow(shift,.6)*1.1,0.,1.);
        float I=nz*rad*rings*pow(shift,3.)*(1.+2.5*temp);
        float al=clamp(rad*(.5+.4*nz),0.,.95);
        acc+=T*I*al*.9*ramp(tt);
        T*=1.-al;
      }
    }
    p=p2;v=v2;
    if(T<.02)break;
  }
  if(!fell&&length(p)<6.)fell=true;
  vec3 col=acc;
  if(!fell)col+=T*stars(normalize(v));
  col*=uExp;
  col=clamp((col*(2.51*col+.03))/(col*(2.43*col+.59)+.14),0.,1.);
  col=pow(col,vec3(1./2.2));
  vec2 q=gl_FragCoord.xy/uRes-.5;
  col*=1.-.9*dot(q,q);
  col+=(h31(vec3(gl_FragCoord.xy,fract(uT)*50.))-.5)*.025;
  O=vec4(col,1.);
}
</script>

<script id="fsb" type="x-shader">#version 300 es
precision highp float;out vec4 O;uniform sampler2D uTex;uniform vec2 uOut,uDir;uniform float uTh;
void main(){vec2 uv=gl_FragCoord.xy/uOut;vec2 st=uDir/uOut*1.6;
  float w[5]=float[](.227027,.1945946,.1216216,.054054,.0162162);
  vec3 s=vec3(0.);
  for(int i=-4;i<=4;i++){vec3 c=texture(uTex,uv+st*float(i)).rgb;if(uTh>=0.)c=max(c-uTh,0.)*2.;s+=c*w[abs(i)];}
  O=vec4(s,1.);}
</script>
<script id="fsc" type="x-shader">#version 300 es
precision highp float;out vec4 O;uniform sampler2D uA,uB1,uB2,uB3;uniform vec2 uRes;uniform float uBloom,uFlare;
void main(){vec2 uv=gl_FragCoord.xy/uRes;
  vec3 c=texture(uA,uv).rgb;
  c+=(texture(uB1,uv).rgb*.35+texture(uB2,uv).rgb*.5+texture(uB3,uv).rgb*.7)*uBloom;
  c+=uFlare*(texture(uB2,.5+(uv-.5)*(-.6)).rgb*.5+texture(uB3,.5+(uv-.5)*(-1.4)).rgb*.4)*vec3(.7,.9,1.);
  vec3 st=vec3(0.);for(int i=-6;i<=6;i++)st+=texture(uB2,uv+vec2(float(i)*.012,0.)).rgb;
  c+=uFlare*st/13.*.5*vec3(.6,.8,1.);
  O=vec4(c,1.);}
</script>

<script>
const $=id=>document.getElementById(id);
const cv=$('c'),gl=cv.getContext('webgl2',{antialias:false,preserveDrawingBuffer:true});
if(!gl){const e=$('err');e.style.display='flex';e.textContent='WebGL2 is not available in this browser.';throw 0;}

const _ri=gl.getExtension('WEBGL_debug_renderer_info');
const RN=_ri?gl.getParameter(_ri.UNMASKED_RENDERER_WEBGL):'unknown GPU';
const SOFT=/swiftshader|llvmpipe|software|softpipe/i.test(RN);
$('hud').textContent='Rendering first frame on '+RN+(SOFT?'  |  SOFTWARE RENDERING: very slow, enable GPU acceleration in chrome://settings/system':'')+' ...';
cv.addEventListener('webglcontextlost',e=>{e.preventDefault();const x=$('err');x.style.display='flex';x.textContent='WebGL context lost (the GPU hung). Reload the page and lower Resolution scale and Ray steps.';});
function sh(t,src){const s=gl.createShader(t);gl.shaderSource(s,src.trim());gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const e=$('err');e.style.display='flex';e.textContent=gl.getShaderInfoLog(s);throw 0;}return s;}
const pr=gl.createProgram();
gl.attachShader(pr,sh(gl.VERTEX_SHADER,$('vs').textContent));
gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,$('fs').textContent));
gl.linkProgram(pr);gl.useProgram(pr);
const U={};['uRes','uT','uCam','uR','uU','uF','uC0','uC1','uC2','uC3','uFov','uIn','uOut','uSpin','uTurb','uDet','uExp','uDop','uLens','uHaze','uStars','uSteps','uRing','uJet']
  .forEach(n=>U[n]=gl.getUniformLocation(pr,n));
function prog(src){const p=gl.createProgram();gl.attachShader(p,sh(gl.VERTEX_SHADER,$('vs').textContent));gl.attachShader(p,sh(gl.FRAGMENT_SHADER,src));gl.linkProgram(p);return p;}
const pb=prog($('fsb').textContent),pc=prog($('fsc').textContent);
const loc=(p,ns)=>Object.fromEntries(ns.map(n=>[n,gl.getUniformLocation(p,n)]));
const Ub=loc(pb,['uTex','uOut','uDir','uTh']),Uc=loc(pc,['uA','uB1','uB2','uB3','uRes','uBloom','uFlare']);
function tgt(w,h){const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
  [[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]].forEach(a=>gl.texParameteri(gl.TEXTURE_2D,a[0],a[1]));
  const f=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,f);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);return{t,f,w,h};}
let TG=null,sz='';
function ensure(w,h){if(sz===w+'x'+h)return;sz=w+'x'+h;
  if(TG)TG.forEach(x=>{gl.deleteTexture(x.t);gl.deleteFramebuffer(x.f);});
  TG=[tgt(w,h)];for(let l=1;l<=3;l++){const ww=Math.max(2,w>>l),hh=Math.max(2,h>>l);TG.push(tgt(ww,hh),tgt(ww,hh));}
  TG.forEach(x=>{gl.bindFramebuffer(gl.FRAMEBUFFER,x.f);if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error('Framebuffer incomplete on '+RN);});}
function blur(src,dst,dx,dy,th){gl.bindFramebuffer(gl.FRAMEBUFFER,dst.f);gl.viewport(0,0,dst.w,dst.h);gl.useProgram(pb);
  gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,src.t);gl.uniform1i(Ub.uTex,0);
  gl.uniform2f(Ub.uOut,dst.w,dst.h);gl.uniform2f(Ub.uDir,dx,dy);gl.uniform1f(Ub.uTh,th);gl.drawArrays(gl.TRIANGLES,0,3);}

const PAL=[
  [[.35,.07,.015],[1,.45,.1],[1,.78,.42],[1,.95,.85]],
  [[.6,.12,.03],[1,.55,.2],[1,.9,.7],[.8,.9,1]],
  [[.05,.1,.4],[.2,.45,1],[.6,.8,1],[1,1,1]],
  [[.2,0,.02],[.8,.05,.05],[1,.4,.2],[1,.85,.7]]];

const S=[
 ['dist','Camera distance',3,60,.5,26],['pitch','Camera height angle',-85,85,1,6],['fov','Field of view',20,100,1,50],
 ['in','Disk inner edge',2,4,.1,2.6],['out','Disk outer edge',5,20,.5,13],
 ['spin','Disk spin speed',0,4,.05,.8],['turb','Turbulence',0,1,.05,.55],['det','Texture detail',.3,3,.05,1],
 ['exp','Brightness',.2,3,.05,1],['dop','Doppler beaming',0,1.5,.05,.5],['lens','Gravity (lensing)',0,2,.05,1],
 ['haze','Glow / corona',0,2,.05,.4],['ring','Photon ring glow',0,2,.05,.5],['jet','Relativistic jets',0,2,.05,0],['bloom','Bloom',0,2,.05,.8],['flare','Lens flare',0,2,.05,.4],['stars','Star density',0,3,.1,1],
 ['orbit','Auto-orbit (deg/s)',-15,15,.5,2],['dive','Dive / zoom speed',-3,3,.1,0],['speed','Time speed',0,4,.1,1],
 ['steps','Ray steps (quality)',100,700,20,220],['res','Resolution scale',.2,1,.05,.4]];
const INIT=__INIT__;
const P={yaw:INIT.yaw,pal:INIT.pal};S.forEach(s=>P[s[0]]=INIT[s[0]]);

const PRESETS={
 'Gargantua (Interstellar)':{pal:0,pitch:6,out:13,turb:.55,dop:.5,haze:.4,spin:.8,lens:1},
 'Edge-on':{pitch:1,dist:30},
 'Face-on':{pitch:80,dist:24},
 'Blue quasar + jets':{pal:2,turb:1,dop:1,haze:.8,spin:1.5,jet:1,pitch:12,dist:34},
 'Crimson storm':{pal:3,turb:1,det:1.8,haze:.7,spin:2},
 'No gravity (flat disk)':{lens:0},
 'Strong lensing':{lens:1.6,pitch:15}};

const panel=$('panel');
panel.innerHTML='<h4>Preset</h4><select id="pre">'+Object.keys(PRESETS).map(k=>`<option>${k}</option>`).join('')+'</select>'+
 '<h4>Colors</h4><select id="pal"><option value="0">Interstellar gold</option><option value="1">White-hot</option><option value="2">Blue quasar</option><option value="3">Crimson</option></select>'+
 '<h4>Settings</h4>'+S.map(s=>`<label>${s[1]}<span id="v_${s[0]}"></span></label><input type="range" id="i_${s[0]}" min="${s[2]}" max="${s[3]}" step="${s[4]}" value="${s[5]}">`).join('')+
 '<label>Auto quality (keeps fps smooth)<input type="checkbox" id="auto" checked></label><button id="pause">Pause</button><button id="shot">Save screenshot</button><button id="rec">Record video</button><button id="hide">Cinematic mode (H)</button><button id="rst">Reset</button>';
function sync(){S.forEach(s=>{$('i_'+s[0]).value=P[s[0]];$('v_'+s[0]).textContent=(+P[s[0]]).toFixed(2).replace(/\.?0+$/,'')});$('pal').value=P.pal;}
S.forEach(s=>$('i_'+s[0]).oninput=e=>{P[s[0]]=+e.target.value;sync();});
$('pal').onchange=e=>P.pal=+e.target.value;
$('pre').onchange=e=>{Object.assign(P,PRESETS[e.target.value]);sync();};
$('rst').onclick=()=>{S.forEach(s=>P[s[0]]=s[5]);P.pal=0;P.yaw=30;sync();};
let paused=false,shot=false;
$('pause').onclick=e=>{paused=!paused;e.target.textContent=paused?'Resume':'Pause';};
$('shot').onclick=()=>shot=true;
let rec=null,chunks=[];
$('rec').onclick=e=>{if(rec){rec.stop();return;}
  try{rec=new MediaRecorder(cv.captureStream(30),{mimeType:'video/webm',videoBitsPerSecond:8e6});}catch(x){e.target.textContent='Recording not supported';return;}
  chunks=[];rec.ondataavailable=d=>chunks.push(d.data);
  rec.onstop=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(chunks,{type:'video/webm'}));a.download='black_hole.webm';a.click();rec=null;e.target.textContent='Record video';};
  rec.start();e.target.textContent='Stop and save';};
let ui=true;
function hideUI(){ui=!ui;['tg','hud'].forEach(i=>$(i).style.display=ui?'':'none');if(!ui)panel.style.display='none';}
$('hide').onclick=hideUI;
addEventListener('keydown',e=>{const k=e.key.toLowerCase();
  if(k===' '){e.preventDefault();$('pause').click();}
  else if(k==='h')hideUI();
  else if(k==='r')$('rst').click();
  else if(k==='f'){const d=document.documentElement;if(document.fullscreenElement)document.exitFullscreen();else if(d.requestFullscreen)d.requestFullscreen().catch(()=>{});}});
$('tg').onclick=()=>panel.style.display=panel.style.display==='block'?'none':'block';
sync();

let drag=false,lx=0,ly=0;
cv.onpointerdown=e=>{drag=true;lx=e.clientX;ly=e.clientY;cv.setPointerCapture(e.pointerId);cv.style.cursor='grabbing';};
cv.onpointerup=()=>{drag=false;cv.style.cursor='grab';};
cv.onpointermove=e=>{if(!drag)return;P.yaw-=(e.clientX-lx)*.3;P.pitch=Math.max(-85,Math.min(85,P.pitch+(e.clientY-ly)*.3));lx=e.clientX;ly=e.clientY;sync();};
cv.addEventListener('wheel',e=>{e.preventDefault();P.dist=Math.max(3,Math.min(60,P.dist*Math.exp(e.deltaY*.001)));sync();},{passive:false});

const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>{const l=Math.hypot(...a);return a.map(x=>x/l)};

let T=0,last=performance.now(),fr=0,ft=0;
function frame(now){try{frame0(now);}catch(x){const e=$('err');e.style.display='flex';e.textContent='Render error: '+x.message;console.error(x);return;}requestAnimationFrame(frame);}
function frame0(now){
  const rdt=(now-last)/1000,dt=Math.min(rdt,.1);last=now;
  if(!paused)T+=dt*P.speed;
  if(!drag)P.yaw+=P.orbit*dt;
  if(P.dive&&!paused)P.dist=Math.max(3,Math.min(60,P.dist-P.dive*dt));
  const w=Math.max(2,Math.floor(cv.clientWidth*P.res)),h=Math.max(2,Math.floor(cv.clientHeight*P.res));
  if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}
  ensure(w,h);for(let i=3;i>=0;i--){gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,null);}gl.bindFramebuffer(gl.FRAMEBUFFER,TG[0].f);gl.viewport(0,0,w,h);gl.useProgram(pr);
  const y=P.yaw*Math.PI/180,pt=P.pitch*Math.PI/180;
  const cam=[P.dist*Math.cos(pt)*Math.cos(y),P.dist*Math.sin(pt),P.dist*Math.cos(pt)*Math.sin(y)];
  const f=cam.map(x=>-x/P.dist),r=norm(cross(f,[0,1,0])),u=cross(r,f);
  const pc=PAL[P.pal];
  gl.uniform2f(U.uRes,w,h);gl.uniform1f(U.uT,T);
  gl.uniform3fv(U.uCam,cam);gl.uniform3fv(U.uR,r);gl.uniform3fv(U.uU,u);gl.uniform3fv(U.uF,f);
  gl.uniform3fv(U.uC0,pc[0]);gl.uniform3fv(U.uC1,pc[1]);gl.uniform3fv(U.uC2,pc[2]);gl.uniform3fv(U.uC3,pc[3]);
  gl.uniform1f(U.uFov,2*Math.tan(P.fov*Math.PI/360));
  gl.uniform1f(U.uIn,P.in);gl.uniform1f(U.uOut,Math.max(P.out,P.in+1));
  gl.uniform1f(U.uSpin,P.spin);gl.uniform1f(U.uTurb,P.turb);gl.uniform1f(U.uDet,P.det);
  gl.uniform1f(U.uExp,P.exp);gl.uniform1f(U.uDop,P.dop);gl.uniform1f(U.uLens,P.lens);
  gl.uniform1f(U.uHaze,P.haze);gl.uniform1f(U.uRing,P.ring);gl.uniform1f(U.uJet,P.jet);gl.uniform1f(U.uStars,P.stars);gl.uniform1i(U.uSteps,P.steps);
  gl.drawArrays(gl.TRIANGLES,0,3);
  let s0=TG[0];
  for(let l=0;l<3;l++){blur(s0,TG[1+2*l],1,0,l?-1:.5);blur(TG[1+2*l],TG[2+2*l],0,1,-1);s0=TG[2+2*l];}
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,w,h);gl.useProgram(pc);
  [0,2,4,6].forEach((k,i)=>{gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,TG[k].t);});
  gl.uniform1i(Uc.uA,0);gl.uniform1i(Uc.uB1,1);gl.uniform1i(Uc.uB2,2);gl.uniform1i(Uc.uB3,3);
  gl.uniform2f(Uc.uRes,w,h);gl.uniform1f(Uc.uBloom,P.bloom);gl.uniform1f(Uc.uFlare,P.flare);
  gl.drawArrays(gl.TRIANGLES,0,3);
  if(shot){shot=false;cv.toBlob(b=>{const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='black_hole.png';a.click();});}
  fr++;ft+=rdt;if(ft>.5){$('hud').textContent=`${Math.round(fr/ft)} fps · ${w}x${h} · drag orbit · scroll zoom · space pause · H hide UI · F fullscreen`;if($('auto').checked){const f2=fr/ft;if(f2<10)P.res=Math.max(.2,+(P.res*.6).toFixed(2));else if(f2<28)P.res=Math.max(.2,+(P.res-.05).toFixed(2));else if(f2>52&&P.res<.9)P.res=+(P.res+.05).toFixed(2);}sync();fr=0;ft=0;}
}
requestAnimationFrame(frame);
</script></body></html>
"""

D = {"yaw": 30.0, "dist": 26.0, "pitch": 6.0, "fov": 50.0, "in": 2.6, "out": 13.0, "spin": 0.8,
     "turb": 0.55, "det": 1.0, "exp": 1.0, "dop": 0.5, "lens": 1.0, "haze": 0.4, "stars": 1.0,
     "orbit": 2.0, "dive": 0.0, "ring": 0.5, "jet": 0.0, "bloom": 0.8, "flare": 0.4, "speed": 1.0, "steps": 220, "res": 0.4, "pal": 0}
PRESETS = {
    "Gargantua (Interstellar)": {},
    "Edge-on": {"pitch": 1.0, "dist": 30.0},
    "Face-on": {"pitch": 80.0, "dist": 24.0},
    "Blue quasar": {"pal": 2, "turb": 1.0, "dop": 1.0, "haze": 0.8, "spin": 1.5, "jet": 1.0, "pitch": 12.0, "dist": 34.0},
    "Crimson storm": {"pal": 3, "turb": 1.0, "det": 1.8, "haze": 0.7, "spin": 2.0},
    "No gravity (flat disk)": {"lens": 0.0},
    "Strong lensing": {"lens": 1.6, "pitch": 15.0},
}
PALETTES = ["Interstellar gold", "White-hot", "Blue quasar", "Crimson"]

for k, v in D.items():
    st.session_state.setdefault("k_" + k, v)


def load_preset():
    for k, v in {**D, **PRESETS[st.session_state["preset"]]}.items():
        st.session_state["k_" + k] = v


def sl(label, key, lo, hi, step, help=None):
    return st.slider(label, float(lo), float(hi), step=float(step), key="k_" + key, help=help)


def fmt_time(s):
    for u, n in (("days", 86400), ("h", 3600), ("min", 60)):
        if s >= n:
            return f"{s / n:,.1f} {u}"
    return f"{s:,.1f} s"


@st.fragment
def physics():
    mass = st.select_slider("Black hole mass (solar masses)", options=[10, 1e3, 1e5, 1e6, 4.0e6, 1e8, 6.5e9],
                            value=4.0e6, format_func=lambda m: f"{m:,.0f}",
                            help="4,000,000 is about Sagittarius A*. 6.5 billion is about M87*.")
    rs = 2.9532 * mass
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Schwarzschild radius", f"{rs:,.1f} km" if rs < 1e6 else f"{rs:.3e} km")
    c2.metric("Photon sphere", f"{1.5 * rs:,.3g} km")
    c3.metric("Shadow radius", f"{1.5 * 3 ** 0.5 * rs:,.3g} km", help="3\u221a3/2 \u00b7 r_s: light passing closer is captured")
    c4.metric("Orbit period at ISCO", fmt_time(2 * 3.14159265 * 54 ** 0.5 * rs / 299792.458))


tab3d, tab2d = st.tabs(["Live 3D (GPU)", "2D ray lensing"])

with tab3d:
    left, right = st.columns([1, 3])
    with left:
        st.selectbox("Preset", list(PRESETS), key="preset", on_change=load_preset)
        with st.form("controls"):
            st.subheader("Camera")
            sl("Starting orbit angle", "yaw", 0, 360, 5)
            sl("Distance (r_s)", "dist", 3, 60, 0.5)
            sl("Height angle", "pitch", -85, 85, 1, "0 = edge-on, 90 = looking down on the disk")
            sl("Field of view", "fov", 20, 100, 1)
            st.subheader("Accretion disk")
            sl("Inner edge (r_s)", "in", 2, 4, 0.1)
            sl("Outer edge (r_s)", "out", 5, 20, 0.5)
            st.selectbox("Colors", [0, 1, 2, 3], key="k_pal", format_func=lambda i: PALETTES[i])
            sl("Spin speed", "spin", 0, 4, 0.05)
            sl("Turbulence", "turb", 0, 1, 0.05)
            sl("Texture detail", "det", 0.3, 3, 0.05)
            st.subheader("Physics and look")
            sl("Gravity / lensing", "lens", 0, 2, 0.05, "0 = flat space, 1 = real Schwarzschild")
            sl("Doppler beaming", "dop", 0, 1.5, 0.05, "Side moving toward you gets brighter")
            sl("Glow / corona", "haze", 0, 2, 0.05)
            sl("Photon ring glow", "ring", 0, 2, 0.05, "Bright thin ring of light orbiting at the edge of the shadow")
            sl("Brightness", "exp", 0.2, 3, 0.05)
            sl("Star density", "stars", 0, 3, 0.1)
            sl("Relativistic jets", "jet", 0, 2, 0.05, "Beams of plasma shot out along the spin axis")
            sl("Bloom", "bloom", 0, 2, 0.05, "Soft glow around bright regions")
            sl("Lens flare", "flare", 0, 2, 0.05, "Anamorphic streak and ghost reflections")
            st.subheader("Motion")
            sl("Auto-orbit (deg/s)", "orbit", -15, 15, 0.5)
            sl("Time speed", "speed", 0, 4, 0.1)
            sl("Dive / zoom speed", "dive", -3, 3, 0.1, "Positive = fall toward the hole, negative = back away")
            st.subheader("Performance")
            st.slider("Ray steps", 100, 700, step=20, key="k_steps", help="More = sharper near the hole, slower")
            sl("Resolution scale", "res", 0.2, 1, 0.05, "Lower this if it runs slowly")
            st.form_submit_button("Apply to view", type="primary")
        st.caption("Changes here apply when you press **Apply to view** (the view restarts). "
                   "The **Controls** button inside the view changes things live without a restart.")

    with right:
        cfg = {k: st.session_state["k_" + k] for k in D}
        components.html(HTML.replace("__INIT__", json.dumps(cfg)), height=height, scrolling=False)
        physics()



def trace(b_values, x_start=-40.0, dt=0.1, max_steps=6000, bound=45.0):
    n = len(b_values)
    pos = np.column_stack([np.full(n, x_start), b_values]).astype(float)
    d = np.tile([1.0, 0.0], (n, 1))
    alive, captured = np.ones(n, bool), np.zeros(n, bool)
    trails = [[p.copy()] for p in pos]

    def bend(p, v):
        to = -p
        r = np.linalg.norm(to, axis=1)
        h = to[:, 0] * v[:, 1] - to[:, 1] * v[:, 0]
        return to * (1.5 * h * h / r**5)[:, None]

    for _ in range(max_steps):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        p, v = pos[idx], d[idx]
        k1p, k1d = v, bend(p, v)
        k2p, k2d = v + k1d * dt / 2, bend(p + k1p * dt / 2, v + k1d * dt / 2)
        k3p, k3d = v + k2d * dt / 2, bend(p + k2p * dt / 2, v + k2d * dt / 2)
        k4p, k4d = v + k3d * dt, bend(p + k3p * dt, v + k3d * dt)
        p = p + (k1p + 2 * k2p + 2 * k3p + k4p) * dt / 6
        v = v + (k1d + 2 * k2d + 2 * k3d + k4d) * dt / 6
        v /= np.linalg.norm(v, axis=1)[:, None]
        pos[idx], d[idx] = p, v
        r = np.linalg.norm(p, axis=1)
        fell = r < 1.0
        out = (np.abs(p[:, 0]) > bound) | (np.abs(p[:, 1]) > bound)
        captured[idx[fell]] = True
        alive[idx[fell | out]] = False
        for i in idx:
            trails[i].append(pos[i].copy())
    return [np.array(t) for t in trails], captured


@st.cache_data(show_spinner=False)
def run2d(n_rays, spread, dt):
    b = np.linspace(-spread, spread, n_rays)
    trails, captured = trace(b, dt=dt)
    return b, trails, captured


with tab2d:
    c1, c2 = st.columns([1, 3])
    with c1:
        n_rays = st.slider("Number of rays", 11, 121, 61, step=2)
        spread = st.slider("Ray spread (r_s)", 3.0, 15.0, 8.0, step=0.5)
        step = st.select_slider("Step size (smaller = more accurate)", [0.2, 0.1, 0.05, 0.025], value=0.1)
        show_ring = st.checkbox("Photon sphere (1.5 r_s)", True)
        show_isco = st.checkbox("Innermost stable orbit (3 r_s)", False)
    b2, trails, cap = run2d(n_rays, spread, step)
    b_crit = 3 * np.sqrt(3) / 2
    lo = np.abs(b2)[cap].max() if cap.any() else 0.0
    hi = np.abs(b2)[~cap].min() if (~cap).any() else float("inf")
    with c2:
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.patch.set_facecolor("#14141f")
        ax.set_facecolor("#14141f")
        for t, c in zip(trails, cap):
            ax.plot(t[:, 0], t[:, 1], color="#ff5a36" if c else "#ffe97a", lw=0.9, alpha=0.9)
        ax.add_patch(plt.Circle((0, 0), 1.0, color="black", zorder=5))
        if show_ring:
            ax.add_patch(plt.Circle((0, 0), 1.5, fill=False, ls="--", color="#8a8aa8", zorder=6))
        if show_isco:
            ax.add_patch(plt.Circle((0, 0), 3.0, fill=False, ls=":", color="#6a8aa8", zorder=6))
        ax.set_xlim(-20, 20)
        ax.set_ylim(-15, 15)
        ax.set_aspect("equal")
        ax.tick_params(colors="white")
        ax.set_xlabel("distance (r_s)", color="white")
        ax.set_ylabel("distance (r_s)", color="white")
        st.pyplot(fig)
        plt.close(fig)
    st.write(f"**Check against theory:** theory says {b_crit:.3f} r_s. The simulation puts it between "
             f"{lo:.2f} and {hi:.2f} r_s ({int(cap.sum())} of {len(cap)} rays captured).")

with st.expander("How it works"):
    st.markdown(
        """
- **Light bending:** every pixel is a light ray marched backwards through curved space, bent each step by
  `1.5 · r_s · h² / r⁵`, where `h` is the ray's angular momentum. This runs on your GPU as a WebGL2 shader.
- **Accretion disk:** where a ray crosses the disk plane it picks up color from a temperature gradient,
  **Doppler beaming** (the side moving toward you is brighter) and **gravitational redshift**.
  The disk rotates differentially (inner rings faster) with turbulent, sheared gas.
- **Lensed halo:** the ring above and below the hole is the far side of the disk, bent over the top and
  under the bottom by gravity. Background stars are lensed too.
- **Tips:** if it runs slowly, lower *Resolution scale* or *Ray steps*. Try the *No gravity* preset to see
  what the disk looks like without lensing.
        """
    )
