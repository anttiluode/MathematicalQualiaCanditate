"use strict";
importScripts("llm-engine.js");
const MODEL="https://huggingface.co/karpathy/tinyllamas/resolve/58e1696980dcbdf80b2dfe876819104a174f5e78/stories15M.bin";
const TOK="https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin";
let m,tok,s,ids,baseline,trace=[],config;
const send=(type,data={})=>postMessage({type,...data});
async function fetchBuf(url,label){
 const r=await fetch(url);if(!r.ok)throw Error(label+" HTTP "+r.status);
 const total=Number(r.headers.get("content-length"))||0;
 if(!r.body)return r.arrayBuffer();
 const reader=r.body.getReader(),chunks=[];let n=0;
 for(;;){const {done,value}=await reader.read();if(done)break;chunks.push(value);n+=value.length;send("progress",{label,bytes:n,total})}
 const all=new Uint8Array(n);let p=0;for(const c of chunks){all.set(c,p);p+=c.length}return all.buffer
}
function score(z){return Engine.top(z,10).map(x=>({...x,word:tok.piece(x.id)}))}
function rmsArray(a){return Math.sqrt(a.reduce((s,v)=>s+v*v,0)/a.length)}
function snapshot(prev,stepOptions=null){
 const z=Engine.read(m,s);
 if(!z.every(Number.isFinite)||!s.X.every(x=>x.every(Number.isFinite)))throw Error("Non-finite latent state; reset with lower gain / more anchor");
 const stat={tick:s.t,stepOptions,...Engine.metrics(m,s,prev),logitShift:Engine.distance(z,baseline),top:score(z)};
 trace.push(stat);send("state",{stat,trace:trace.slice(-150),attention:s.A.map(a=>Array.from(a)),fatigue:s.D.map(a=>Array.from(a)),tokens:ids.map(i=>tok.piece(i)),heat:s.X.map(x=>Array.from(x.slice(0,32))),baseline:score(baseline),config});
}
function options(o){return {full:!!o.full,gain:Math.min(8,Math.max(0,+o.gain||0)),alpha:Math.min(1,Math.max(0,+o.alpha||0)),leak:Math.min(1,Math.max(0,+o.leak||0))}}
function tick(o){let prev=s;const used=options(o);s=Engine.tick(m,s,used);snapshot(prev,used)}
function setPrompt(p,start,end){
 ids=tok.encode(p);if(ids.length>Math.min(48,m.S-1))throw Error("Prompt exceeds 48 tokens; shorten it");if(ids.length<2)throw Error("Enter a nonempty prompt");
 start=Math.max(0,Math.min(m.L-1,start|0));end=Math.max(start+1,Math.min(m.L,end|0));
 config={start,end,prompt:p};s=Engine.initial(m,ids,start,end);
 baseline=Engine.logits(m,Engine.band(m,Engine.embed(m,ids),0,m.L).X);trace=[];snapshot(s)
}
function audit(msg){
 const i=+msg.i,j=+msg.j,k=Math.max(1,Math.min(4,msg.horizon|0)),eps=.2,o=options(msg.options);
 if(i===j||!s.X[i]||!s.X[j])throw Error("Choose two distinct token positions");
 // Two independent 20% attenuations of actual register vectors, holding the anchor and initial fatigue fixed.
 const evolve=(a,b)=>{let q={...s,X:Engine.copy(s.X),D:Engine.copy(s.D)};if(a)q.X[i]=q.X[i].map(v=>v*(1-eps));if(b)q.X[j]=q.X[j].map(v=>v*(1-eps));for(let h=0;h<k;h++)q=Engine.tick(m,q,o);return {z:Engine.read(m,q),x:q.X}};
 const A=evolve(false,false),B=evolve(true,false),C=evolve(false,true),D=evolve(true,true);
 const inter=D.z.map((v,l)=>v-B.z[l]-C.z[l]+A.z[l]),main1=B.z.map((v,l)=>v-A.z[l]),main2=C.z.map((v,l)=>v-A.z[l]);
 const rows=D.x.map((x,r)=>rmsArray(x.map((v,l)=>v-B.x[r][l]-C.x[r][l]+A.x[r][l])));
 const idx=Array.from(inter.keys()).sort((a,b)=>Math.abs(inter[b])-Math.abs(inter[a])).slice(0,10);
 send("audit",{i,j,k,eps,interaction:rmsArray(inter),main1:rmsArray(main1),main2:rmsArray(main2),ratio:rmsArray(inter)/(rmsArray(main1)+rmsArray(main2)+1e-12),rows,terms:idx.map(id=>({word:tok.piece(id),value:inter[id]})),options:o,tick:s.t});
}
function speak(count){
 // First word comes from the current latent state. Subsequent words use ordinary causal decoding of the extended prompt.
 let seq=ids.slice(),out=[],z=Engine.read(m,s);
 for(let k=0;k<Math.min(24,Math.max(1,count|0))&&seq.length<m.S;k++){
   let best=0;for(let i=1;i<z.length;i++)if(z[i]>z[best])best=i;if(best===2)break;seq.push(best);out.push(best);send("speech",{text:tok.decode(out),done:false});
   if(k+1<count)z=Engine.logits(m,Engine.band(m,Engine.embed(m,seq),0,m.L).X)
 }
 send("speech",{text:tok.decode(out),done:true});
}
let busy=false;
onmessage=async({data:a})=>{
 if(busy){send("error",{message:"Worker already busy"});return}busy=true;
 try{
  if(a.type==="load"){
   const mb=a.model?await a.model.arrayBuffer():await fetchBuf(MODEL,"Model weights");
   const tb=a.tokenizer?await a.tokenizer.arrayBuffer():await fetchBuf(TOK,"Tokenizer");
   m=Engine.parseModel(mb);tok=Engine.tokenizer(tb,m.V);send("loaded",{d:m.d,L:m.L,V:m.V,S:m.S,H:m.H});
  }else if(!m)throw Error("Load weights first");
  else if(a.type==="init")setPrompt(a.prompt,a.start,a.end);
  else if(!s)throw Error("Initialize a prompt first");
  else if(a.type==="step")tick(a.options);
  else if(a.type==="audit")audit(a);
  else if(a.type==="speak")speak(a.count);
 }catch(e){send("error",{message:String(e.message||e)})}finally{busy=false;send("idle")}
};
