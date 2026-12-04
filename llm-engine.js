"use strict";
function createEngine(){
 const zeros=n=>new Float32Array(n);
 const copy=X=>X.map(x=>Float32Array.from(x));
 const rms=x=>Math.sqrt(x.reduce((s,v)=>s+v*v,0)/x.length);
 const distance=(a,b)=>Math.sqrt(a.reduce((s,v,i)=>s+(v-b[i])**2,0)/a.length);
 const mat=(w,x,n,off=0)=>{const y=zeros(n),d=x.length;for(let i=0;i<n;i++){let s=0,p=off+i*d;for(let j=0;j<d;j++)s+=w[p+j]*x[j];y[i]=s}return y};
 const norm=(x,w,off=0)=>{let r=1/Math.sqrt(rms(x)**2+1e-5);return x.map((v,i)=>v*r*w[off+i])};
 const add=(a,b)=>a.map((v,i)=>v+b[i]);
 const softmax=a=>{let m=Math.max(...a),s=0;const out=a.map(v=>{let e=Math.exp(v-m);s+=e;return e});return out.map(v=>v/s)};
 function parseModel(buf){
  if(buf.byteLength<28||buf.byteLength%4)throw Error("Not a legacy float32 llama2.c checkpoint");
  const h=new DataView(buf),[d,f,L,H,K,sv,S]=Array.from({length:7},(_,i)=>h.getInt32(i*4,true)),V=Math.abs(sv);
  if(![d,f,L,H,K,V,S].every(v=>v>0)||d>2048||L>48||V>100000||d%H||H%K||(d/H)%2)throw Error("Unsupported checkpoint header");
  const kv=d/H*K,hd=d/H,w=new Float32Array(buf,28);let at=0;
  function take(n){if(at+n>w.length)throw Error("Truncated checkpoint");const v=w.subarray(at,at+n);at+=n;return v}
  const W={emb:take(V*d),an:take(L*d),q:take(L*d*d),k:take(L*kv*d),v:take(L*kv*d),o:take(L*d*d),fn:take(L*d),w1:take(L*f*d),w2:take(L*d*f),w3:take(L*f*d),last:take(d)};
  take(S*hd);W.cls=sv>0?W.emb:take(V*d);
  if(at!==w.length)throw Error("Unexpected checkpoint size: "+at+" / "+w.length);
  return {d,f,L,H,K,V,S,kv,hd,W};
 }
 function tokenizer(buf,V){
  const dv=new DataView(buf),dec=new TextDecoder(),enc=new TextEncoder(),vocab=[],scores=[],map=new Map();let at=4;
  for(let i=0;i<V;i++){if(at+8>buf.byteLength)throw Error("Truncated tokenizer");const score=dv.getFloat32(at,true),n=dv.getInt32(at+4,true);at+=8;if(n<0||at+n>buf.byteLength)throw Error("Bad tokenizer length");const piece=dec.decode(new Uint8Array(buf,at,n));at+=n;vocab.push(piece);scores.push(score);map.set(piece,i)}
  if(at!==buf.byteLength)throw Error("Tokenizer size mismatch");
  function encode(s,bos=true){const ids=bos?[1]:[];if(s){const space=map.get(" ");if(space===undefined)throw Error("Missing space token");ids.push(space)}
    for(const c of s){if(map.has(c))ids.push(map.get(c));else for(const b of enc.encode(c))ids.push(b+3)}
    while(true){let best=-Infinity,idx=-1,id=-1;for(let i=bos?1:0;i<ids.length-1;i++){const m=map.get(vocab[ids[i]]+vocab[ids[i+1]]);if(m!==undefined&&scores[m]>best){best=scores[m];idx=i;id=m}}if(idx<0)break;ids.splice(idx,2,id)}return ids
  }
  function piece(id){return vocab[id]??"?"}
  function decode(ids){const bytes=[];for(const id of ids){if(id===1||id===2)continue;const p=piece(id),m=/^<0x([0-9A-Fa-f]{2})>$/.exec(p);if(m)bytes.push(parseInt(m[1],16));else bytes.push(...enc.encode(p))}return dec.decode(Uint8Array.from(bytes))}
  return {encode,decode,piece}
 }
 function rope(x,pos,hd){for(let i=0;i<x.length;i+=2){const angle=pos*Math.pow(10000,-(i%hd)/hd),c=Math.cos(angle),s=Math.sin(angle),a=x[i],b=x[i+1];x[i]=a*c-b*s;x[i+1]=a*s+b*c}return x}
 function block(m,X,l,opt={}){
  const {d,f,H,K,kv,hd,W}=m,N=X.length,full=opt.full??false, fatigue=opt.fatigue, gain=opt.gain??0;
  const Q=[],Kx=[],V=[];for(let i=0;i<N;i++){const z=norm(X[i],W.an,l*d);Q.push(rope(mat(W.q,z,d,l*d*d),i,hd));Kx.push(rope(mat(W.k,z,kv,l*kv*d),i,hd));V.push(mat(W.v,z,kv,l*kv*d))}
  const A=Array.from({length:N},()=>zeros(N)),Y=[];
  for(let i=0;i<N;i++){const att=zeros(d);for(let h=0;h<H;h++){const qoff=h*hd,koff=Math.floor(h/(H/K))*hd,n=full?N:i+1,scores=zeros(n);for(let j=0;j<n;j++){let s=0;for(let a=0;a<hd;a++)s+=Q[i][qoff+a]*Kx[j][koff+a];scores[j]=s/Math.sqrt(hd)-gain*(fatigue?.[i]?.[j]??0)}const p=softmax(scores);for(let j=0;j<n;j++){A[i][j]+=p[j]/H;for(let a=0;a<hd;a++)att[qoff+a]+=p[j]*V[j][koff+a]}}
    const z=add(X[i],mat(W.o,att,d,l*d*d)),b=norm(z,W.fn,l*d),a=mat(W.w1,b,f,l*f*d),c=mat(W.w3,b,f,l*f*d);for(let j=0;j<f;j++)a[j]=a[j]/(1+Math.exp(-a[j]))*c[j];Y.push(add(z,mat(W.w2,a,d,l*d*f)))
  }
  return {X:Y,A}
 }
 function band(m,X,start,end,opt={}){let A;for(let l=start;l<end;l++){const r=block(m,X,l,opt);X=r.X;A=r.A}return {X,A}}
 const embed=(m,ids)=>ids.map(i=>m.W.emb.slice(i*m.d,(i+1)*m.d));
 const logits=(m,X)=>mat(m.W.cls,norm(X[X.length-1],m.W.last),m.V);
 function top(z,k=12){const best=[];for(let i=0;i<z.length;i++){if(best.length<k||z[i]>best[best.length-1].logit){best.push({id:i,logit:z[i]});best.sort((a,b)=>b.logit-a.logit);if(best.length>k)best.pop()}}let max=best[0].logit,sum=0;for(const v of z)sum+=Math.exp(v-max);return best.map(v=>({...v,p:Math.exp(v.logit-max)/sum}))}
 function mix(old,next,alpha,anchor,leak){return old.map((x,i)=>x.map((v,j)=>(1-leak)*((1-alpha)*v+alpha*next[i][j])+leak*anchor[i][j]))}
 function tick(m,s,opt){const r=band(m,s.X,s.start,s.end,{full:opt.full,fatigue:s.D,gain:opt.gain});const X=mix(s.X,r.X,opt.alpha,s.anchor,opt.leak);const D=s.D.map((a,i)=>a.map((v,j)=>.85*v+.15*r.A[i][j]));return {...s,X,D,A:r.A,t:s.t+1}}
 function initial(m,ids,start,end){const X=band(m,embed(m,ids),0,start).X;return {X,anchor:copy(X),D:X.map(()=>zeros(X.length)),A:X.map(()=>zeros(X.length)),start,end,t:0}}
 function read(m,s){return logits(m,band(m,s.X,s.end,m.L).X)}
 function metrics(m,s,previous){let delta=0,drift=0,scale=0,div=0;const n=s.X.length;for(let i=0;i<n;i++){delta+=distance(s.X[i],previous.X[i]);drift+=distance(s.X[i],s.anchor[i]);scale+=rms(s.X[i]);if(i)div+=distance(s.X[i],s.X[i-1])}return {delta:delta/n,drift:drift/n,rms:scale/n,neighborDistance:div/Math.max(1,n-1)}}
 return {parseModel,tokenizer,block,band,embed,logits,top,tick,initial,read,metrics,copy,distance,rms}
}
const Engine=createEngine();
if(typeof module!=="undefined")module.exports=Engine;
