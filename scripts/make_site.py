"""Builds docs/index.html (GitHub Pages) with the dataset embedded. Re-run after updating the JSONL."""
import json, pathlib, html, collections
root = pathlib.Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(root / "instruction_dataset.jsonl", encoding="utf-8")]
src = json.load(open(root / "data/sources.json"))
types = collections.Counter(r["type"] for r in rows)
nb_html = (root / "docs/notebook.html").exists()

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Group 62 · Assignment 1B — Domain LLM Adaptation &amp; Production Optimization</title>
<style>
:root{{--ink:#1d2433;--mute:#5b6475;--line:#e3e6ec;--bg:#fafbfc;--acc:#1f5fbf;--chip:#eef3fb}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.6 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--ink);background:var(--bg)}}
header{{background:#13233f;color:#fff;padding:40px 24px}}header .w{{max-width:1000px;margin:auto}}
header h1{{margin:0 0 6px;font-size:28px;line-height:1.25}}header p{{margin:0;color:#c9d4e8}}
main{{max-width:1000px;margin:auto;padding:24px}}section{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:22px 24px;margin:0 0 20px}}
h2{{margin:0 0 12px;font-size:19px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{color:var(--mute);font-weight:600}}a{{color:var(--acc)}}.flow{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:14px}}
.flow span{{background:var(--chip);padding:6px 10px;border-radius:6px}}.flow b{{color:var(--mute)}}
.btn{{display:inline-block;background:var(--acc);color:#fff;text-decoration:none;padding:8px 14px;border-radius:6px;margin:4px 8px 4px 0}}
.btn.alt{{background:#fff;color:var(--acc);border:1px solid var(--acc)}}
.qa{{border-top:1px solid var(--line);padding:10px 0}}.qa .q{{font-weight:600}}.tag{{font-size:12px;background:var(--chip);color:var(--acc);padding:1px 7px;border-radius:10px;margin-right:4px}}
input,select{{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;margin:0 8px 10px 0}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}.kpi div{{background:var(--chip);border-radius:8px;padding:10px 12px}}.kpi b{{display:block;font-size:22px}}
footer{{color:var(--mute);font-size:13px;text-align:center;padding:10px 0 40px}}
</style></head><body>
<header><div class="w">
<h1>Assignment 1B — Domain LLM Adaptation &amp; Production Optimization</h1>
<p>Large Language Models for Generative AI (S1-26_AIMLCZG536) · Group 62 · BITS Pilani WILP · Variant V3: Regulatory Compliance Q&amp;A Assistant</p>
</div></header><main>
<section><h2>Pipeline</h2>
<div class="flow"><span>8 BCBS PDFs (&gt;300 pages)</span><b>→</b><span>clean <code>domain_corpus/*.txt</code></span><b>→</b><span>{len(rows)} instruction pairs</span><b>→</b><span>QLoRA Adapter B (r16/α32)</span><b>→</b><span>decoding strategies</span><b>→</b><span>speculative decoding</span><b>→</b><span>4-bit NF4 + ₹/1M tokens</span></div>
<p style="margin-top:14px">
{'<a class="btn" href="notebook.html">Executed notebook (HTML)</a>' if nb_html else '<span class="btn alt">Executed notebook: published after the Colab run</span>'}
<a class="btn alt" href="https://github.com/2025aa05599-WILP-Bits-Pilani/Group62-LLM-S1-26_AIMLCZG536">GitHub repository</a>
<a class="btn alt" href="https://github.com/2025aa05599-WILP-Bits-Pilani/Group62-LLM-S1-26_AIMLCZG536/blob/main/instruction_dataset.jsonl">instruction_dataset.jsonl</a></p>
</section>
<section><h2>Setup</h2><table>
<tr><th>Base / target model</th><td>Qwen/Qwen2.5-1.5B-Instruct (bf16 baseline; 4-bit NF4 for QLoRA and Part C)</td></tr>
<tr><th>Draft model</th><td>Qwen/Qwen2.5-0.5B-Instruct (same tokenizer, needed for speculative decoding)</td></tr>
<tr><th>Adapter</th><td>Adapter B (Balanced): r = 16, α = 32, q_proj + v_proj</td></tr>
<tr><th>Hardware / rate</th><td>Google Colab T4 (16 GB) · ₹3.50 per hour</td></tr>
<tr><th>Dataset</th><td>{len(rows)} pairs · {types['factual']} factual · {types['procedural']} procedural · {types['comparative']} comparative · 80/20 split, seed 42</td></tr>
</table></section>
<section><h2>Domain corpus: Basel Committee publications</h2><table><tr><th>ID</th><th>Document</th></tr>
{''.join(f'<tr><td><code>{s["id"]}</code></td><td><a href="{s["url"]}">{html.escape(s["title"])}</a></td></tr>' for s in src)}
</table></section>
<section><h2>Instruction dataset explorer</h2>
<input id="q" placeholder="Search…" size="28"><select id="t"><option value="">All types</option><option>factual</option><option>procedural</option><option>comparative</option></select>
<select id="s"><option value="">All sources</option>{''.join(f'<option>{s["id"]}</option>' for s in src)}</select>
<span id="n" style="color:var(--mute)"></span><div id="list"></div></section>
</main><footer>Group 62 · S1-26_AIMLCZG536 · Assignment 1B</footer>
<script>
const D={json.dumps(rows, ensure_ascii=False)};
const L=document.getElementById('list'),q=document.getElementById('q'),t=document.getElementById('t'),s=document.getElementById('s'),n=document.getElementById('n');
const esc=x=>x.replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]));
function draw(){{const k=q.value.toLowerCase();const r=D.filter(d=>(!t.value||d.type==t.value)&&(!s.value||d.source==s.value)&&(!k||(d.instruction+' '+d.response).toLowerCase().includes(k)));
n.textContent=r.length+' of '+D.length+' pairs';L.innerHTML=r.map(d=>`<div class="qa"><span class="tag">${{d.type}}</span><span class="tag">${{d.source}}</span><div class="q">${{esc(d.instruction)}}</div><div>${{esc(d.response)}}</div></div>`).join('');}}
[q,t,s].forEach(e=>e.addEventListener('input',draw));draw();
</script></body></html>"""
(root / "docs").mkdir(exist_ok=True)
(root / "docs/index.html").write_text(page, encoding="utf-8")
(root / "docs/.nojekyll").write_text("")
print("docs/index.html written; notebook link live:", nb_html)
