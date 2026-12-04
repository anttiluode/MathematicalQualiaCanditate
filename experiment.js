"use strict";
function experiment() {
  // Synthetic recurrent single-head attention with explicit identity routing.
  const N=8, D=2, eta=.42, rho=.86, beta=.18, lambda=2;
  const groups=[[4,5],[4,5],[4,5],[4,5],[0,1,2,3,6,7],[0,1,2,3,6,7],[4,5],[4,5]];
  const object=i=>i%2;
  const fresh=(swap=false, hidden=false)=>({
    x:[[1,0],[-1,0],[0,swap?-1:1],[0,swap?1:-1],[0,0],[0,0],[0,0],[0,0]],
    f:Array.from({length:N},(_,i)=>Array.from({length:N},(_,j)=>hidden && i===4 && j===2?3:0))
  });
  const clone=s=>({x:s.x.map(r=>r.slice()),f:s.f.map(r=>r.slice())});
  function step(s,mode="structured",cut=false) {
    const out=clone(s);
    for(let i=0;i<N;i++){
      const allowed=groups[i].filter(j=>!cut || !(i<4 && j>=4));
      const a=Array(N).fill(0);
      if(allowed.length && mode!=="independent"){
        const logits=allowed.map(j=>{
          let target=object(i);
          // Swapping color routes preserves link count and the magnitude of the bias.
          if(mode==="shuffled" && ((i>=4&&i<6&&j>=2&&j<4)||(j>=4&&j<6&&i>=2&&i<4)))target=1-target;
          const bias=mode==="uniform"?0:(target===object(j)?3:-3);
          return bias + .25*(s.x[i][0]*s.x[j][0]+s.x[i][1]*s.x[j][1])- (mode==="fatigue"?lambda*s.f[i][j]:0);
        });
        const max=Math.max(...logits), e=logits.map(v=>Math.exp(v-max)), sum=e.reduce((a,b)=>a+b,0);
        allowed.forEach((j,k)=>a[j]=e[k]/sum);
        for(let k=0;k<D;k++)out.x[i][k]=(1-eta)*s.x[i][k]+eta*s.x.reduce((v,r,j)=>v+a[j]*r[k],0);
      }
      for(let j=0;j<N;j++)out.f[i][j]=rho*s.f[i][j]+beta*a[j];
    }
    return out;
  }
  function evolve(s,k,mode,cut=false){for(let t=0;t<k;t++)s=step(s,mode,cut);return s}
  const flat=s=>s.x.flat().concat(s.f.flat());
  const unflat=v=>({x:Array.from({length:N},(_,i)=>v.slice(i*D,(i+1)*D)),f:Array.from({length:N},(_,i)=>v.slice(N*D+i*N,N*D+(i+1)*N))});
  const norm=v=>Math.hypot(...v), sub=(a,b)=>a.map((v,i)=>v-b[i]);
  const read=s=>s.x.slice(6).flat();
  const correct=(s,swap)=>read(s).reduce((a,v,i)=>a+(Math.sign(v)===[1,swap?-1:1,-1,swap?1:-1][i]?1:0),0);
  const modes=["independent","uniform","structured","shuffled","fatigue"];
  const binding={};
  for(const mode of modes){
    binding[mode]={};
    for(const k of [1,2,4,8]){
      const a=evolve(fresh(false),k,mode),b=evolve(fresh(true),k,mode);
      binding[mode][k]={correct_components:correct(a,false)+correct(b,true),total_components:8,scene_distance:norm(sub(read(a),read(b))),readout_A:read(a),readout_B:read(b)};
    }
  }
  const s=evolve(fresh(false),2,"structured"), p=clone(s);
  p.x[0][0]+=.01;
  const response={};
  for(const k of [1,2,4,8]){
    const a=evolve(s,k,"structured"),b=evolve(p,k,"structured"),
          c=evolve(s,k,"structured",true),d=evolve(p,k,"structured",true);
    response[k]={readout_gain:norm(sub(read(b),read(a)))/.01,
      cut_readout_gain:norm(sub(read(d),read(c)))/.01,
      source_return_contrast:(b.x[0][0]-a.x[0][0]-(d.x[0][0]-c.x[0][0]))/.01,
      cut_baseline_readout_distance:norm(sub(read(a),read(c)))};
  }
  const h0=fresh(false),h1=fresh(false,true);
  const history={initial_readout_distance:norm(sub(read(h0),read(h1))),
    initial_concept_distance:norm(sub(h0.x.flat(),h1.x.flat())),
    future_readout_distance:norm(sub(read(evolve(h0,4,"fatigue")),read(evolve(h1,4,"fatigue"))))};
  // Central-difference full Jacobian, including edge fatigue state.
  function jac(s,k,mode){
    const v=flat(s),eps=1e-5;
    return v.map((_,j)=>{
      const a=v.slice(),b=v.slice();a[j]+=eps;b[j]-=eps;
      return sub(flat(evolve(unflat(a),k,mode)),flat(evolve(unflat(b),k,mode))).map(z=>z/(2*eps));
    }); // stored by columns
  }
  const a=jac(h0,1,"fatigue"), b=jac(step(h0,"fatigue"),1,"fatigue"), c=jac(h0,2,"fatigue");
  let maxError=0;
  for(let j=0;j<c.length;j++)for(let i=0;i<c.length;i++){
    const predicted=a[j].reduce((z,v,k)=>z+v*b[k][i],0);
    maxError=Math.max(maxError,Math.abs(predicted-c[j][i]));
  }
  function sensitivity(mode){
    const j=jac(s,1,mode);let cross=0,total=0;
    for(let a=0;a<N*D;a++)for(let b=0;b<N*D;b++){
      const z=j[a][b]**2;total+=z;if(Math.floor(a/D)!==Math.floor(b/D))cross+=z;
    }
    return {cross_fraction:cross/total,absolute_cross_squared:cross};
  }
  const sensitivity_by_mode=Object.fromEntries(modes.map(m=>[m,sensitivity(m)]));
  const tests={
    structured_binding:binding.structured[4].correct_components===8,
    no_one_step_relay:binding.structured[1].scene_distance===0,
    shuffled_binding_worse:binding.shuffled[4].correct_components<8,
    same_visible_state_different_future:history.initial_concept_distance===0&&history.future_readout_distance>1e-4,
    full_jacobian_chain:maxError<1e-6,
    independent_cross_zero:sensitivity_by_mode.independent.cross_fraction===0
  };
  return {description:"Hand-wired synthetic mechanism check; not learned binding or evidence of qualia. No matched-budget performance claim.",binding,response,history,sensitivity_by_mode,full_jacobian_chain_max_error:maxError,tests,pass:Object.values(tests).every(Boolean)};
}
const result = experiment();
if (typeof module !== "undefined" && module.exports) {
  module.exports = {experiment};
  if (require.main === module) { console.log(JSON.stringify(result,null,2)); if (!result.pass) process.exitCode=1; }
} else { globalThis.workspaceResult=result; }
