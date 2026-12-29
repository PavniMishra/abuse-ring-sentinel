/** Browser-only API adapter for precomputed synthetic snapshot + replay. */
let localAudit=[];try{const x=JSON.parse(localStorage.getItem("sentinel.public-audit")||"[]");if(Array.isArray(x))localAudit=x}catch{}
async function publicApi(path,opts={}){
 const u=new URL(path,"https://demo.invalid"),p=u.pathname,d=PUBLIC_DATA;
 if(p==="/summary")return d.summary;if(p==="/metrics")return d.report;
 if(p==="/accounts"){const q=(u.searchParams.get("q")||"").toLowerCase(),s=u.searchParams.get("status")||"all",l=Math.max(1,Math.min(100,Number(u.searchParams.get("limit"))||12)),o=Math.max(0,Number(u.searchParams.get("offset"))||0);const items=d.accounts.filter(x=>x.account_id.toLowerCase().includes(q)&&(s==="all"||x.verdict===s));return {total:items.length,offset:o,limit:l,items:items.slice(o,o+l)}}
 if(p==="/stream"){const name=u.searchParams.get("scenario")||"steady";if(!Object.hasOwn(d.stream,name))throw Error("Unknown scenario");return d.stream[name]}
 if(p==="/audit"){const aid=u.searchParams.get("account_id");return {items:localAudit.filter(x=>!aid||x.account_id===aid).slice(0,100)}}
 for(const [prefix,table] of [["/score/",d.scores],["/network/",d.networks]])if(p.startsWith(prefix)){const id=decodeURIComponent(p.slice(prefix.length));if(!Object.hasOwn(table,id))throw Error("Not in public sample");return table[id]}
 if(p==="/score"&&opts.method==="POST"){const {account_id:id}=JSON.parse(opts.body||"{}");if(!Object.hasOwn(d.scores,id))throw Error("Not in public sample");const r=d.scores[id],item={id:crypto.randomUUID?.()||"local-"+Date.now(),created_at:new Date().toISOString(),account_id:id,score:r.risk_score,verdict:r.verdict,model_version:r.model_version};localAudit.unshift(item);localAudit=localAudit.slice(0,100);try{localStorage.setItem("sentinel.public-audit",JSON.stringify(localAudit))}catch{}return {...r,audit_event:item}}
 throw Error("Public demo uses a limited synthetic snapshot.")
}
