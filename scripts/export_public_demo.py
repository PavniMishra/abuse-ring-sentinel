"""Export an offline-capable public demo using actual trained synthetic artifacts.
No real customer data, raw identifiers, labels, backend credentials or pickles enter the bundle.
"""
import json
from pathlib import Path
from config import load_config,artifact_dir,ROOT
from api.service import RiskService

def main():
    cfg=load_config();service=RiskService(cfg,artifact_dir(cfg))
    ids=list(service.scores.sort_values(ascending=False,kind="stable").index)
    sample=list(dict.fromkeys(ids[:30]+ids[-15:]))
    accounts=[{"account_id":i,"risk_score":float(service.scores.loc[i]),
        "verdict":"review" if service.scores.loc[i]>=service.threshold else "clear",
        "component_size":int(service.features.loc[i,"component_size"])} for i in sample]
    data={"summary":service.summary(),"report":service.report,"accounts":accounts,
          "scores":{i:service.result(i) for i in sample},
          "networks":{i:service.network(i) for i in sample},
          "stream":{k:service.stream(k) for k in ("steady","surge")}}
    html=(ROOT/"demo/templates/index.html").read_text()
    css=(ROOT/"demo/static/dashboard.css").read_text()
    js=(ROOT/"demo/static/dashboard.js").read_text()
    adapter=(ROOT/"demo/static/public_adapter.js").read_text()
    payload=json.dumps(data,allow_nan=False,separators=(",",":")).replace("</","<\\/")
    html=html.replace('<link rel="stylesheet" href="{{ url_for(\'static\', filename=\'dashboard.css\') }}">',"<style>"+css+"</style>")
    html=html.replace('<script src="{{ url_for(\'static\', filename=\'dashboard.js\') }}" defer></script>',"")
    html=html.replace('href="/" aria-label="Abuse-Ring Sentinel home"', 'href="./" aria-label="Abuse-Ring Sentinel home"')
    html=html.replace("Current synthetic snapshot","Full synthetic snapshot · sample queue")
    html=html.replace("Ranked by model score","45-account demonstration sample (or fewer)")
    html=html.replace("SQLite audit events from explicit score-recording requests","Public demo: explicit review records remain on this browser")
    html=html.replace("Abuse-Ring Sentinel · Decision-support prototype","Public offline demo · precomputed replay of actual synthetic model outputs · browser-local audit · Abuse-Ring Sentinel")
    old='async function api(path,opts){const resp=await fetch("/api"+path,opts);const data=await resp.json();if(!resp.ok)throw Error(data.error||"Request failed");return data;}'
    if old not in js:raise RuntimeError("Dashboard API adapter needs updating.")
    js=js.replace(old,"async function api(path,opts){return publicApi(path,opts)}")
    html=html.replace("</body>","<script>const PUBLIC_DATA="+payload+";\n"+adapter+"\n"+js.replace("</script","<\\/script")+"</script></body>")
    if "{{ url_for" in html:raise RuntimeError("Unresolved template asset.")
    out=ROOT/"public-demo";out.mkdir(exist_ok=True)
    (out/"index.html").write_text(html,encoding="utf-8")
    print(f"Exported static public demo: {len(sample)} synthetic candidates, two six-step replay scenarios.")
if __name__=="__main__":
    main()
