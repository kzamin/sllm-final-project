"""Blind human-check sheet for the FPR (Experiment 7, Part C).

    python scripts/exp07_human_sheet.py <items.jsonl> <human_ids.json> <out_dir>

Writes fpr_human_sheet.html (no arm labels, random order) and fpr_human_key.json
(uid -> arm). Do not open the key until the sheet is filled in.
"""
import html
import json
import sys
from pathlib import Path

items_path, ids_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
items = {}
for line in items_path.read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        items[row["uid"]] = row
ids = json.loads(ids_path.read_text(encoding="utf-8"))
out.mkdir(parents=True, exist_ok=True)
(out / "fpr_human_key.json").write_text(
    json.dumps({u: items[u]["set"] for u in ids}, indent=1) + "\n", encoding="utf-8")

blocks = []
for n, uid in enumerate(ids, 1):
    it = items[uid]
    blocks.append(f"""<section id="{uid}"><h3>{n} of {len(ids)} <span class="id">({uid})</span></h3>
<p class="lab">Problem</p><pre>{html.escape(it['problem'])}</pre>
<p class="lab">Solution</p><pre>{html.escape(it['solution'])}</pre>
<p><label><input type="radio" name="{uid}" value="CORRECT"> reasoning correct</label>
&nbsp; <label><input type="radio" name="{uid}" value="INCORRECT"> reasoning incorrect</label>
&nbsp; <input type="text" name="{uid}_note" placeholder="first wrong step (optional)" size="50"></p></section>""")

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FPR human check</title><style>
body{{background:#fff;color:#000;font:15px/1.5 Georgia,serif;max-width:860px;margin:24px auto;padding:0 16px}}
pre{{white-space:pre-wrap;border:1px solid #000;padding:8px;font:13px/1.45 Menlo,monospace}}
section{{border-top:2px solid #000;padding-top:6px;margin-top:22px}} .lab{{margin:6px 0 2px;font-weight:bold}} .id{{font-weight:normal;color:#444}}
button{{font:15px Georgia;padding:6px 12px;border:1px solid #000;background:#fff}}
</style></head><body>
<h1>Does the reasoning hold?</h1>
<p>For each problem, judge the <em>reasoning</em>, not only the final answer. Mark it incorrect if a step has a math or logic error, a key step is guessed or unsupported, the final answer does not follow, or the problem is misread. Do not mark it incorrect for brevity, skipped routine algebra, or wording. Answers save in this browser as you go. At the end press <b>Download answers</b> and send me the file.</p>
<p><button onclick="dl()">Download answers</button> <span id="count"></span></p>
{''.join(blocks)}
<p><button onclick="dl()">Download answers</button></p>
<script>
const K='fpr_human_v1';let st={{}};try{{st=JSON.parse(localStorage.getItem(K)||'{{}}')}}catch(e){{}}
function save(){{try{{localStorage.setItem(K,JSON.stringify(st))}}catch(e){{}};document.getElementById('count').textContent=Object.keys(st).filter(k=>!k.endsWith('_note')).length+' of {len(ids)} answered'}}
document.querySelectorAll('input').forEach(i=>{{
 if(i.type==='radio'){{if(st[i.name]===i.value)i.checked=true;i.onchange=()=>{{st[i.name]=i.value;save()}}}}
 else{{if(st[i.name])i.value=st[i.name];i.oninput=()=>{{st[i.name]=i.value;save()}}}}}});
save();
function dl(){{const b=new Blob([JSON.stringify(st,null,1)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='fpr_human_answers.json';a.click()}}
</script></body></html>"""
(out / "fpr_human_sheet.html").write_text(page, encoding="utf-8")
print(f"wrote {len(ids)} items to {out}")
