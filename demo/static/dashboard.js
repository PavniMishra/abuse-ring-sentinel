"use strict";
const $=id=>document.getElementById(id);
const state={offset:0,limit:12,status:"all",query:"",selected:null,request:0,queueRequest:0,graph:null,report:null};
const pct=n=>Number.isFinite(n)?(n*100).toFixed(1)+"%":"—";
const dec=(n,d=2)=>Number.isFinite(n)?n.toFixed(d):"—";
const num=n=>Number(n).toLocaleString("en-IN");
const currency=n=>"₹"+num(n);
const formatName=s=>({"transaction_only":"Transaction only","graph_only":"Graph only","strong_graph_plus_transaction":"Strong graph + transaction","combined":"Combined graph + transaction"})[s]||s;
function node(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;}
async function api(path,opts){const resp=await fetch("/api"+path,opts);const data=await resp.json();if(!resp.ok)throw Error(data.error||"Request failed");return data;}
function error(message){$("global-error").textContent=message;$("global-error").hidden=false;}
function clearError(){$("global-error").hidden=true;}
function tag(verdict){return node("span",verdict==="review"?"Review":"Below threshold","tag "+verdict);}
function statusMsg(text,type="ok"){const box=$("record-message");box.textContent=text;box.className=type==="error"?"notice error":"notice";box.hidden=false;}
function cell(text,cls){return node("td",text,cls);}
const headings={investigate:["Investigation console","Prioritize account review using observed graph relationships and transaction behavior."],evaluation:["Model evaluation","Compare the four feature variants on the same chronological test snapshot."],audit:["Audit trail","Review previously recorded risk scores and model versions."],monitor:["Stream & drift lab","Replay a bounded synthetic transaction stream and inspect changing model scores."]};
document.querySelectorAll(".nav").forEach(b=>b.addEventListener("click",()=>{
  document.querySelectorAll(".nav").forEach(i=>i.classList.toggle("active",i===b));
  document.querySelectorAll(".view").forEach(v=>v.hidden=v.id!==b.dataset.view);
  [$("page-title").textContent,$("page-description").textContent]=headings[b.dataset.view];
  if(b.dataset.view==="audit")loadAudit();
  if(b.dataset.view==="investigate")drawGraph();
}));
async function init(){
  try{
    const [summary,report]=await Promise.all([api("/summary"),api("/metrics")]);
    state.report=report;$("ready").textContent="Model ready";$("snapshot").textContent=summary.snapshot;$("version").textContent="Model "+summary.model_version;
    $("count").textContent=num(summary.candidate_count);$("review-count").textContent=num(summary.review_count);
    $("clear-count").textContent=num(summary.clear_count);$("ap").textContent=dec(report.variants.combined.test.average_precision,3);
    renderEvaluation(report);renderCalibration(report);await loadQueue(true);
  }catch(e){$("ready").textContent="Unavailable";error("Unable to load the trained snapshot: "+e.message);}
}
async function loadQueue(selectFirst=false){
  const current=++state.queueRequest;
  try{
    const q=new URLSearchParams({limit:state.limit,offset:state.offset,q:state.query,status:state.status});
    const result=await api("/accounts?"+q);
    if(current!==state.queueRequest)return;
    const rows=$("account-rows");rows.replaceChildren();$("queue-total").textContent=num(result.total);
    $("page-info").textContent=result.total?num(state.offset+1)+"–"+num(Math.min(state.offset+state.limit,result.total))+" of "+num(result.total):"No matches";
    $("prev").disabled=state.offset===0;$("next").disabled=state.offset+state.limit>=result.total;
    for(const item of result.items){
      const tr=node("tr",undefined,"account-row"+(state.selected===item.account_id?" selected":""));
      const a=node("td");const b=node("button",item.account_id,"account-button");
      b.addEventListener("click",()=>selectAccount(item.account_id));a.append(b);
      const risk=cell(undefined,"risk-cell");const score=node("strong",pct(item.risk_score),item.verdict==="review"?"warning":"positive");
      risk.append(score,node("small",item.verdict==="review"?"Review":"Below threshold"));tr.append(a,risk);rows.append(tr);
    }
    if(!result.items.length){const tr=node("tr");const td=cell("No matching accounts.");td.colSpan=2;tr.append(td);rows.append(tr);}
    if(selectFirst&&result.items.length)await selectAccount(result.items[0].account_id);
  }catch(e){error("Account queue: "+e.message);}
}
function search(){state.query=$("search").value.trim();state.offset=0;loadQueue();}
$("search-button").addEventListener("click",search);$("search").addEventListener("keydown",e=>{if(e.key==="Enter")search();});
document.querySelectorAll(".filter").forEach(b=>b.addEventListener("click",()=>{
  state.status=b.dataset.status;state.offset=0;document.querySelectorAll(".filter").forEach(i=>i.classList.toggle("active",i===b));loadQueue();
}));
$("prev").onclick=()=>{state.offset=Math.max(0,state.offset-state.limit);loadQueue();};
$("next").onclick=()=>{state.offset+=state.limit;loadQueue();};
async function selectAccount(aid,refresh=true){
  const requestId=++state.request;state.selected=aid;clearError();$("record").disabled=true;$("record-message").hidden=true;
  if(refresh)document.querySelectorAll(".account-row").forEach(r=>r.classList.toggle("selected",r.querySelector("button").textContent===aid));
  $("selected-id").textContent=aid;$("selected-status").textContent="Loading account evidence…";
  try{
    const [score,graph]=await Promise.all([api("/score/"+encodeURIComponent(aid)),api("/network/"+encodeURIComponent(aid))]);
    if(requestId!==state.request)return;
    renderScore(score);state.graph=graph;drawGraph();$("record").disabled=false;
  }catch(e){if(requestId===state.request)error("Account evidence: "+e.message);}
}
const featureNames={account_age_days:"Account age (days)",is_new_account:"New account",txn_count:"Transactions (30d)",amount_mean:"Mean amount (₹)",amount_std:"Amount deviation (₹)",amount_max:"Maximum amount (₹)",velocity_per_day:"Transactions/day",txn_count_24h:"Transactions (24h)",component_size:"Strong component size",confirmed_in_component:"Confirmed peers",distance_to_fraud:"Weighted seed distance",reachable_within_cutoff:"Prior evidence reachable"};
function renderScore(r){
  $("selected-id").textContent=r.account_id;$("selected-status").textContent="As of "+r.snapshot+" · Model "+r.model_version;
  $("score").textContent=pct(r.risk_score);$("score-fill").style.width=(r.risk_score*100)+"%";
  $("score-fill").style.background=r.verdict==="review"?"#c4802f":"#087c62";
  $("threshold-marker").style.left=Math.min(r.threshold*100,100)+"%";$("score-threshold").textContent="Review threshold "+pct(r.threshold);
  const verdict=$("verdict");verdict.textContent=r.verdict==="review"?"Review recommended":"Below review threshold";verdict.className="tag "+r.verdict;
  $("explanation").textContent=r.explanation;$("signals").replaceChildren(...r.signals.map(s=>node("li",s)));
  const grid=$("features");grid.replaceChildren();
  for(const [k,v] of Object.entries(r.features)){
    const d=node("div");let value=dec(v);
    if(k==="distance_to_fraud"&&!r.features.reachable_within_cutoff)value="Not reached";
    if(k==="reachable_within_cutoff"||k==="is_new_account")value=v?"Yes":"No";
    if(["component_size","confirmed_in_component","txn_count","txn_count_24h"].includes(k))value=num(v);
    d.append(node("span",featureNames[k]||k),node("strong",value));grid.append(d);
  }
  const path=$("evidence-path");path.replaceChildren();
  if(!r.evidence_path.length){path.textContent="No confirmed evidence reachable within the configured cutoff.";}
  else for(const item of r.evidence_path){path.append(node("span",item.account_id||({"ip":"shared IP","device_id":"shared device","bank_fp":"shared bank"})[item.type]||item.type,item.account_id?"path-node":"path-rel"));}
}
$("record").onclick=async()=>{
  const id=state.selected;$("record").disabled=true;
  try{const result=await api("/score",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({account_id:id})});
    if(id===state.selected)statusMsg("Recorded. Audit event "+result.audit_event.id.slice(0,8)+"…");
  }catch(e){if(id===state.selected)statusMsg("Could not record: "+e.message,"error");}
  finally{if(id===state.selected)$("record").disabled=false;}
};
function drawGraph(){
  const canvas=$("network"),g=state.graph;
  if(!g||$("investigate").hidden)return;
  $("graph-empty").hidden=true;$("graph-count").textContent=g.nodes.length+" accounts";
  const rect=canvas.getBoundingClientRect(),w=rect.width,h=rect.height,ratio=window.devicePixelRatio||1;
  canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
  const ctx=canvas.getContext("2d");ctx.scale(ratio,ratio);ctx.clearRect(0,0,w,h);
  const cx=w/2,cy=h/2;
  const positions=new Map([[g.focus,[cx,cy]]]);
  const others=g.nodes.filter(n=>n.id!==g.focus),radius=Math.min(w*.36,h*.33);
  for(let i=0;i<others.length;i++){const theta=2*Math.PI*i/Math.max(1,others.length)-Math.PI/2;positions.set(others[i].id,[cx+Math.cos(theta)*radius,cy+Math.sin(theta)*radius]);}
  for(const e of g.edges){
    const a=positions.get(e.source),b=positions.get(e.target);if(!a||!b)continue;
    ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);
    ctx.strokeStyle=e.relation==="bank_fp"?"#ad782a":e.relation==="device_id"?"#5e80b4":"#9eafc0";
    ctx.lineWidth=e.relation==="bank_fp"?2.2:1.3;ctx.setLineDash(e.relation==="ip"?[4,4]:[]);ctx.stroke();ctx.setLineDash([]);
    if(others.length<=7){ctx.font="10px system-ui";ctx.fillStyle="#63778f";ctx.textAlign="center";ctx.fillText(e.relation==="bank_fp"?"Bank":e.relation==="device_id"?"Device":"IP",(a[0]+b[0])/2,(a[1]+b[1])/2-5);}
  }
  for(const n of g.nodes){
    const [x,y]=positions.get(n.id);const focus=n.kind==="focus",r=focus?15:n.kind==="confirmed"?12:9;
    ctx.beginPath();ctx.arc(x,y,r+4,0,Math.PI*2);ctx.fillStyle="#fff";ctx.fill();
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=focus?"#2563c4":n.kind==="confirmed"?"#c4802f":"#8fa8c3";ctx.fill();
    ctx.font=(focus?"bold ":"")+"10px system-ui";ctx.fillStyle="#28405e";ctx.textAlign="center";
    ctx.fillText(focus?n.id:n.id.slice(-5),x,y+r+15);
  }
}
window.addEventListener("resize",drawGraph);
function renderEvaluation(r){
  const splits=$("splits");splits.replaceChildren();
  for(const name of ["train","validation","test"]){const s=r.splits[name];const d=node("div");d.append(node("h3",name),node("strong",num(s.candidates)+" accounts"),node("small",s.snapshots.join(" · ")),node("small",num(s.positive)+" positive outcomes"));splits.append(d);}
  const comp=$("comparison");comp.replaceChildren();const chart=$("ap-chart");chart.replaceChildren(node("div","Average precision · higher is better","chart-title"));
  for(const [name,v] of Object.entries(r.variants)){const s=v.test;const tr=node("tr",undefined,name==="combined"?"combined-row":"");
    for(const txt of [formatName(name),dec(s.average_precision,3),pct(s.precision),pct(s.recall),dec(s.f1,3),pct(s.false_positive_rate),currency(s.estimated_error_cost_inr)])tr.append(cell(txt));comp.append(tr);
    const row=node("div",undefined,"bar-row"),track=node("div",undefined,"bar-track"),bar=node("div",undefined,"bar"+(name==="combined"?" combined":""));bar.style.width=(s.average_precision*100)+"%";track.append(bar);row.append(node("span",formatName(name)),track,node("strong",dec(s.average_precision,3)));chart.append(row);
  }
  const c=r.variants.combined.test;const con=$("confusion");con.replaceChildren();for(const [k,v] of [["True positive",c.true_positive],["False positive",c.false_positive],["True negative",c.true_negative],["False negative",c.false_negative]]){let d=node("div");d.append(node("span",k),node("strong",num(v)));con.append(d);}
}
async function loadAudit(){const body=$("audit-rows");try{const r=await api("/audit?limit=100");body.replaceChildren();for(const item of r.items){let tr=node("tr");tr.append(cell(item.created_at.replace("T"," ").slice(0,19)),cell(item.account_id),cell(pct(item.score)));let td=cell();td.append(tag(item.verdict));tr.append(td,cell(item.model_version),cell(item.id.slice(0,8)+"…"));body.append(tr);}
 if(!r.items.length){const tr=node("tr"),td=cell("No decisions yet. Record a score from the investigation console.");td.colSpan=6;tr.append(td);body.append(tr);}
 }catch(e){error("Audit history: "+e.message);}}
$("refresh-audit").onclick=loadAudit;
let replay=null,replayIndex=-1,replayTimer=null;
function stopReplay(){if(replayTimer!==null){clearInterval(replayTimer);replayTimer=null}$("stream-play").textContent="Play replay"}
function showFrame(){if(!replay||replayIndex>=replay.frames.length-1){stopReplay();return}const f=replay.frames[++replayIndex];$("stream-status").textContent="Interval "+f.step+"/"+replay.step_count+" · "+f.timestamp+" · "+(f.alert?"Distribution shift alert":"Within configured drift threshold");
 const metrics=$("stream-metrics");metrics.replaceChildren();for(const [k,v] of [["New events",num(f.event_count)],["Review count",num(f.review_count)+" (baseline "+num(replay.baseline_review_count)+")"],["Mean score",pct(f.mean_risk)]]){const d=node("div");d.append(node("h3",k),node("strong",v));metrics.append(d)}
 const drift=$("stream-drift");drift.replaceChildren();for(const [k,v] of Object.entries(f.psi)){const row=node("div",undefined,"bar-row"),track=node("div",undefined,"bar-track"),bar=node("div",undefined,"bar"+(v>=replay.alert_threshold?" combined":""));bar.style.width=Math.min(100,v*100)+"%";track.append(bar);row.append(node("span",k),track,node("strong",dec(v,3)+(v>=replay.alert_threshold?" · alert":"")));drift.append(row)}
 $("stream-changes").replaceChildren(...f.changed.map(x=>{const tr=node("tr");tr.append(cell(x.account_id),cell(pct(x.previous)),cell(pct(x.current)),cell((x.delta>=0?"+":"")+dec(x.delta*100,1)+" pp"));return tr}));
 $("stream-events").replaceChildren(...f.events.map(x=>{const tr=node("tr");tr.append(cell(x.event_id),cell(x.account_id),cell(currency(x.amount)));return tr}));
 if(replayIndex>=replay.frames.length-1){stopReplay();$("stream-step").disabled=true;$("stream-play").disabled=true}
}
$("stream-run").addEventListener("click",async()=>{stopReplay();const b=$("stream-run");b.disabled=true;$("stream-step").disabled=true;$("stream-play").disabled=true;$("stream-status").textContent="Recomputing six time-ordered intervals…";try{replay=await api("/stream?scenario="+encodeURIComponent($("stream-scenario").value));replayIndex=-1;$("stream-step").disabled=false;$("stream-play").disabled=false;showFrame()}catch(e){$("stream-status").textContent="Replay unavailable: "+e.message}finally{b.disabled=false}});
$("stream-step").addEventListener("click",showFrame);
$("stream-play").addEventListener("click",()=>{if(replayTimer!==null){stopReplay();return}$("stream-play").textContent="Pause replay";replayTimer=setInterval(showFrame,1300)});
function renderCalibration(r){const c=r.calibration;if(!c)return;$("calibration-info").textContent="Selected "+c.selected.kind+" mapping based on disjoint validation Brier score. Fit: "+c.validation.fit_n+"; selection: "+c.validation.selection_n+" records. Serving threshold "+pct(c.serving_threshold)+".";
 const rows=$("calibration-rows");for(const k of ["brier","log_loss","ece_10"]){const tr=node("tr");tr.append(cell(k),cell(dec(c.test_raw[k],4)),cell(dec(c.test_serving[k],4)));rows.append(tr)}
}

init();
