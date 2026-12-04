"use strict";
const assert=require("node:assert/strict"),e=require("./llm-engine.js");
const d=4,f=8,L=3,H=2,K=1,V=10,S=8,kv=2,hd=2;
const n=V*d+L*d+L*d*d+2*L*kv*d+L*d*d+L*d+3*L*f*d+d+S*hd;
const buf=new ArrayBuffer(28+n*4),head=new Int32Array(buf,0,7);head.set([d,f,L,H,K,V,S]);const w=new Float32Array(buf,28);for(let i=0;i<w.length;i++)w[i]=Math.sin(i*1.17)*.25+.1;
const m=e.parseModel(buf),ids=[1,4,5],s=e.initial(m,ids,1,2),o={full:false,alpha:1,leak:0,gain:0},a=e.tick(m,s,o);
assert.deepEqual(e.read(m,a),e.logits(m,e.band(m,e.embed(m,ids),0,L).X));
const x=e.embed(m,ids),xp=e.copy(x);xp[2][0]+=1;
assert.equal(e.distance(e.block(m,x,0).X[0],e.block(m,xp,0).X[0]),0);
assert.ok(e.distance(e.block(m,x,0,{full:true}).X[0],e.block(m,xp,0,{full:true}).X[0])>0);
assert.ok(e.distance(e.tick(m,a,o).X[2],a.X[2])>0);
assert.deepEqual(e.tick(m,a,{...o,alpha:0}).X,a.X);
assert.deepEqual(e.tick(m,a,{...o,leak:1}).X,a.anchor);
console.log("Six synthetic-weight engine checks passed.");

const fs=require("node:fs"),vm=require("node:vm");
const html=fs.readFileSync("index.html","utf8");
const scripts=Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g));
assert.equal(scripts.length,1);new vm.Script(scripts[0][1]);console.log("Site script syntax checked.");
