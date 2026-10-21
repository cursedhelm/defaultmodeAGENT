"""Rebuild the static interface index and offline interaction-map artifacts.

Reads Python source only. Does not import the agent, inspect credentials, connect
to services, launch bots, or alter runtime state.
"""
from __future__ import annotations

import ast
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
REVIEWED = '2026-10-18'


def source_index():
    entries = []

    def add(kind, name, path, node, **extra):
        entries.append(dict(kind=kind, name=name, source=path, line=node.lineno, **extra))

    for directory in ('agent', 'tui', 'gui'):
        for path in sorted((ROOT / directory).rglob('*.py')):
            if '__pycache__' in path.parts:
                continue
            rel = path.relative_to(ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name in (
                    'PlatformAdapter', 'AgentRuntime', 'NormalizedMessage', 'NormalizedAttachment', 'HistoryMessage',
                    'Identity', 'SurfaceRef', 'Reaction', 'InteractionEvent', 'Output', 'Artifact', 'DeliveryReceipt',
                    'Capabilities', 'CommandRequest', 'CommandResult', 'SurfaceGateway', 'TurnCoordinator',
                    'DeliveryLedger', 'InteractionBridge'):
                    for member in node.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            add('contract method', node.name + '.' + member.name, rel, member,
                                signature=ast.unparse(member.args), asynchronous=isinstance(member, ast.AsyncFunctionDef))
                        elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                            add('contract field', node.name + '.' + member.target.id, rel, member,
                                annotation=ast.unparse(member.annotation))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for decorator in node.decorator_list:
                        if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and decorator.func.id == 'on':
                            add('TUI event binding', node.name, rel, node, binding=ast.unparse(decorator))
                        if isinstance(decorator, ast.Attribute) and ast.unparse(decorator) == 'bot.event':
                            add('Discord gateway event', node.name, rel, node)
                        if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                            continue
                        method = decorator.func.attr
                        if method in ('command', 'group', 'get', 'post', 'put', 'delete', 'patch'):
                            named = next((k.value.value for k in decorator.keywords if k.arg == 'name' and isinstance(k.value, ast.Constant)), None)
                            argument = decorator.args[0].value if decorator.args and isinstance(decorator.args[0], ast.Constant) else None
                            owner = ast.unparse(decorator.func.value)
                            kind = 'HTTP route' if directory == 'gui' else 'command registration'
                            add(kind, str(named or argument or node.name), rel, node, owner=owner, method=method, implementation=node.name)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ToolSpec':
                    name = next((k.value.value for k in node.keywords if k.arg == 'name' and isinstance(k.value, ast.Constant)), None)
                    if name:
                        add('tool declaration', name, rel, node)
                if rel == 'agent/agent_commands.py' and isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'COMMANDS' for t in node.targets):
                    for name in sorted(ast.literal_eval(node.value.args[0])):
                        add('shared command', name, rel, node)
    entries.sort(key=lambda e: (e['kind'], e['source'], e['line'], e['name']))
    counts = {kind: sum(e['kind'] == kind for e in entries) for kind in sorted({e['kind'] for e in entries})}
    return dict(reviewed=REVIEWED, method='Static AST declarations; no runtime reachability or service-availability guarantee.',
                counts=counts, entries=entries)


MERMAID = '''flowchart TD
  subgraph INPUTS[Input surfaces]
    D[Discord messages and DMs]
    T[TUI messages, rooms and replies]
    A[Operator UI, web editors and CLIs]
    B[Background ticks and orphan memories]
  end
  D --> H[Normalized identity and shared response policy]
  T --> H
  H --> Q[TurnCoordinator: admission, ownership and lifecycle]
  Q --> N[NormalizedMessage and attachment callbacks]
  N --> C[agent_core: conversation and file processing]
  C <--> P[PlatformAdapter: normalized history, formatting, typed output]
  C <--> R[AgentRuntime: identity, inference and foreground tool factory]
  R --> L[Model providers and embeddings]
  C --> W[Web and media ingestion]
  R --> F[Request-bound TODO and bookshelf tools]
  H --> CMD[Shared command policy and execution]
  P --> CMD
  P --> DL[DeliveryLedger: sent receipt or explicit uncertain outcome]
  DL --> O[Utterance, artifact, private result or status]
  CMD --> O
  CMD --> S[Domain services and persistent state]
  F --> S
  C --> S
  B --> BG[DMN, READER and SPIKE]
  BG --> R
  BG --> S
  BG --> G[SurfaceGateway: authorized lookup, history and delivery]
  G --> O
  A --> Q
  A --> S
  O -. TUI response feedback .-> H
  N -. explicit routes and attached endpoints .-> BR[InteractionBridge: attribution, origins and deduplication]
  BR --> DL
'''


def visual_map():
    # The SVG uses explicit text baselines. PNG preview uses the same geometry.
    width, height = 1500, 1890
    bg, ink, muted = '#f5f7fb', '#18243a', '#52637b'
    colors = {'host': ('#fff1d8', '#b27018'), 'hook': ('#e4f2ff', '#246eae'),
              'service': ('#e8f5ee', '#317b56'), 'gap': ('#fce8eb', '#a9364d')}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
           '<title id="title">defaultMODE interaction I/O map</title>',
           '<desc id="desc">Implemented inputs, host policies, explicit hooks, command and tool effects, external services, state, and missing contracts. Detailed source evidence is in interaction_io_map.md.</desc>',
           '<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="none" stroke="#687c96" stroke-width="1.5"/></marker></defs>',
           f'<rect width="{width}" height="{height}" fill="{bg}"/>']
    from PIL import Image, ImageDraw, ImageFont
    preview = Image.new('RGB', (width, height), bg)
    draw = ImageDraw.Draw(preview)
    fontpath = Path('C:/Windows/Fonts/segoeui.ttf')
    boldpath = Path('C:/Windows/Fonts/segoeuib.ttf')

    def text(x, y, value, size=19, color=ink, bold=False):
        weight = '700' if bold else '400'
        svg.append(f'<text x="{x}" y="{y}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(value)}</text>')
        font = ImageFont.truetype(str(boldpath if bold else fontpath), size) if fontpath.exists() else ImageFont.load_default()
        draw.text((x, y), value, font=font, fill=color, anchor='ls')

    def box(x, y, w, h, title, lines, kind, link):
        fill, stroke = colors[kind]
        svg.append(f'<a href="{html.escape(link, quote=True)}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        draw.rounded_rectangle((x,y,x+w,y+h), radius=14, fill=fill, outline=stroke, width=2)
        text(x+20, y+35, title, 23, bold=True)
        for i, line in enumerate(lines):
            text(x+20, y+67+i*27, line, 18)
        svg.append('</a>')

    def arrow(points):
        pts = ' '.join(f'{x},{y}' for x,y in points)
        svg.append(f'<polyline points="{pts}" fill="none" stroke="#687c96" stroke-width="2" marker-end="url(#arrow)"/>')
        draw.line(points, fill='#687c96', width=2)
        x,y=points[-1]
        draw.ellipse((x-3,y-3,x+3,y+3), fill='#687c96')

    text(48, 57, 'defaultMODE / Interaction I/O', 39, bold=True)
    text(48, 91, 'Shared contracts 2026-10-18  |  Implemented boundaries; optional capabilities stay explicit', 20, muted)
    x=48
    for key,label in [('host','Host-specific'),('hook','Explicit hook'),('service','Domain / service'),('gap','Optional / unavailable')]:
        fill,stroke=colors[key]
        svg.append(f'<rect x="{x}" y="114" width="15" height="15" rx="3" fill="{fill}" stroke="{stroke}"/>')
        draw.rectangle((x,114,x+15,129),fill=fill,outline=stroke)
        text(x+24,128,label,17,muted)
        x+=250
    text(48, 169, '01 / INPUT SURFACES', 19, muted, True)
    box(48,190,327,142,'Discord',['Messages / DMs / mentions','Files and referenced messages','History includes reactions'],'host','../agent/discord/discord_bot.py')
    box(407,190,327,142,'Local TUI rooms',['Human and agent utterances','Mentions / replies / attachments','Room membership and commands'],'host','../tui/chat_environment.py')
    box(766,190,327,142,'Background stimuli',['DMN and READER ticks','Pruned orphan associations','Saved pending events'],'service','../agent/defaultmode.py')
    box(1125,190,327,142,'Operator surfaces',['TUI pages and launch CLIs','Two browser admin apps','Local Viz snapshot requests'],'host','interaction_io_map.md#5-operator-service-and-persistent-state-io')
    arrow([(211,332),(211,392)])
    arrow([(570,332),(570,392)])
    arrow([(930,332),(930,392)])
    arrow([(1288,332),(1288,392)])
    box(48,392,686,132,'Routing and turn ownership',['Shared addressing, authority and command catalog','TurnCoordinator: admission / dedup / deadlines / ownership'],'hook','interaction_contracts.md')
    box(766,392,686,132,'Autonomous and operator control',['DMN -> orphan -> SPIKE; READER -> book progress','Startup / shutdown / config / prompts / memory / observation'],'host','interaction_io_map.md#5-operator-service-and-persistent-state-io')
    text(48, 573, '02 / SHARED FOREGROUND BOUNDARY', 19, muted, True)
    box(48,597,446,176,'PlatformAdapter',['Normalized history / reactions / labels','Sanitize / context / response format','Typed kind / visibility / artifact output','Remote receipts and capability checks'],'hook','../agent/adapters/base.py')
    box(527,597,446,176,'agent_core',['NormalizedMessage + attachments','Recall / context / URLs / file analysis','Inference -> delivery -> memory','Follow-up reflection task'],'service','../agent/agent_core.py')
    box(1006,597,446,176,'AgentRuntime',['Agent identity and state','Resolve users / call inference','Sampling updates and logger','Foreground tool factory'],'hook','../agent/runtime.py')
    arrow([(391,524),(391,557),(750,557),(750,597)])
    arrow([(1109,524),(1229,524),(1229,597)])
    arrow([(527,680),(494,680)])
    arrow([(973,680),(1006,680)])
    text(48, 829, '03 / ACTION PATHS AND FEEDBACK', 19, muted, True)
    box(48,852,327,186,'Communication',['Utterance / status / error','Discord: chunked channel text','TUI: utterance re-enters routing','Private / artifact output is typed'],'hook','interaction_contracts.md')
    box(407,852,327,186,'Shared commands',['Prefix / slash / TUI / LLM !text','State / memory / summary / repo','TODO / logs / background control','One policy and execution path'],'hook','../agent/agent_commands.py')
    box(766,852,327,186,'Structured tools',['Model -> bound function -> result','6 TODO tools; 3-4 bookshelf tools','READER candidate-only selection','SPIKE actions + domain tools'],'service','../agent/tools/bundle.py')
    box(1125,852,327,186,'SurfaceGateway',['Eligible channel or human DM','Cooldown / bounded actions','DiscordSurfaces / LocalSurfaces','Shared SPIKE has no Discord I/O'],'hook','../agent/adapters/discord_surfaces.py')
    arrow([(270,773),(211,852)])
    arrow([(750,773),(750,804),(570,804),(570,852)])
    arrow([(1229,773),(1229,804),(930,804),(930,852)])
    arrow([(1420,524),(1475,524),(1475,822),(1288,822),(1288,852)])
    text(48, 1093, '04 / SERVICE AND STATE I/O', 19, muted, True)
    box(48,1116,446,181,'Model and embedding providers',['8 provider names; actual model support varies','Completed text / reasoning / calls / vectors','Request-bound tools, retries and logging','Model discovery + server/tokenizer probes'],'service','../agent/api_client.py')
    box(527,1116,446,181,'Web, media and repository',['HTTP / optional Playwright / subtitles','Document decode / images / ffmpeg','GitHub read / index / query','Fixed application subprocesses'],'service','../agent/tools/webSCRAPE.py')
    box(1006,1116,446,181,'Durable stores and observation',['Memories; rooms and attachments; TODOs','Bookshelf/progress; SPIKE action outbox','Logs; prompts; overrides; derived caches','Local Viz socket + browser admin APIs'],'service','interaction_io_map.md#5-operator-service-and-persistent-state-io')
    arrow([(570,1038),(570,1070),(1229,1070),(1229,1116)])
    arrow([(930,1038),(930,1070),(1229,1070),(1229,1116)])
    arrow([(750,773),(750,1052),(450,1052),(450,1116)])
    arrow([(750,1052),(750,1116)])
    text(48, 1350, '05 / SHARED GUARANTEES AND EXPLICIT INTEGRATION', 19, muted, True)
    box(48,1373,686,181,'Delivery and lifecycle',['Typed output and durable keyed receipts; no blind resend','Interrupted sends are uncertain, not exactly-once promises','Shared command authority; bot actions cannot inherit admin','Owned tasks, admission limits, deadlines and shutdown'],'hook','interaction_contracts.md')
    box(766,1373,686,181,'Identity and bridge boundary',['Explicit principal aliases; no automatic memory merging','Opt-in routes and attached in-process endpoints','Durable origin tracking, source attribution and dedup','No default forwarding or automatic process connection'],'hook','../agent/bridge.py')
    text(48, 1607, '06 / POTENTIALS WITH NO ACTIVE SHARED IMPLEMENTATION FOUND', 19, muted, True)
    box(48,1630,1404,154,'Extension space — not current capabilities',['Reactive edit/delete/reaction handlers, components, general webhooks and cross-process bridge connections','Live voice / speech, token streaming, generated-media inference, read receipts and automatic uncertain replay','Historical reactions, audio-file analysis, web editors and processor ticks already exist; they are different paths.'],'gap','interaction_contracts.md')
    text(48, 1827, 'Read interaction_contracts.md for the current contract and audit closure matrix.', 22, bold=True)
    text(48, 1861, 'Arrows show principal flow families; the detailed matrix includes direct host bypasses and service feedback.', 18, muted)
    svg.append('</svg>')
    output='\n'.join(svg)
    ET.fromstring(output)
    (DOCS/'interaction_io_map.svg').write_text(output,encoding='utf-8')
    preview_path=ROOT/'scratch/interaction_io_map_preview.png'
    preview_path.parent.mkdir(exist_ok=True)
    preview.save(preview_path)


def offline_page(index):
    payload=json.dumps(index,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>defaultMODE interaction I/O map</title><style>
body{font:16px system-ui,sans-serif;margin:0;color:#18243a;background:#f5f7fb}main{max-width:1300px;margin:auto;padding:28px}
h1{font-size:32px;margin-bottom:8px}p{line-height:1.6}a{color:#246eae}img{width:100%;height:auto;border:1px solid #dae1eb;border-radius:12px;background:white}
input,select{font:inherit;padding:10px;border:1px solid #a8b6c9;border-radius:6px;max-width:100%}input{width:420px}
.filters{display:flex;flex-wrap:wrap;gap:12px;position:sticky;top:0;padding:16px 0;background:#f5f7fb}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;text-align:left;border-bottom:1px solid #e0e6ee;vertical-align:top}th{background:#e4f2ff}code{overflow-wrap:anywhere}#count{align-self:center;color:#52637b}
@media(max-width:650px){main{padding:16px}table{font-size:13px}td,th{padding:8px}}
</style><main><h1>defaultMODE / Interaction I/O</h1>
<p>Shared contracts · 18 October 2026. <a href="interaction_contracts.md">Current contract and closure matrix</a> · <a href="interaction_io_map.md">Original audit</a> · <a href="interaction_io_map.svg">Full-size map</a> · <a href="interaction_io_map.mmd">Mermaid source</a> · <a href="interaction_io_index.json">JSON index</a></p>
<p>Two conversation hosts, plus operator web apps, a snapshot socket, model services, tools and durable state. Availability depends on configuration and the host. This page runs offline and sends no requests to external services.</p>
<img src="interaction_io_map.svg" alt="Interaction map from inputs through hosts and shared hooks to outputs, services and gaps">
<h2>Search declared interfaces</h2><p>Declarations are source evidence, not a guarantee of registration, reachability or service availability. Repeated tool declarations may belong to different request contexts.</p>
<div class="filters"><input id="query" aria-label="Search interfaces" placeholder="Search name, file, handler or signature"><select id="kind" aria-label="Interface kind"><option value="">All interface kinds</option></select><span id="count" aria-live="polite"></span></div>
<table><thead><tr><th>Kind</th><th>Name</th><th>Source</th><th>Binding / details</th></tr></thead><tbody id="rows"></tbody></table>
<script type="application/json" id="data">PAYLOAD</script><script>
const data=JSON.parse(document.getElementById('data').textContent), query=document.getElementById('query'),kind=document.getElementById('kind');
for(const k of Object.keys(data.counts)){const o=document.createElement('option');o.value=k;o.textContent=k+' ('+data.counts[k]+')';kind.append(o)}
function render(){const q=query.value.toLowerCase(),items=data.entries.filter(e=>(!kind.value||kind.value===e.kind)&&JSON.stringify(e).toLowerCase().includes(q));const rows=document.getElementById('rows');rows.replaceChildren();for(const e of items){const tr=document.createElement('tr');for(const v of [e.kind,e.name,e.source+':'+e.line,e.binding||e.signature||e.annotation||[e.owner,e.method,e.implementation].filter(Boolean).join(' · ')]){const td=document.createElement('td');td.textContent=v||'';tr.append(td)}rows.append(tr)}document.getElementById('count').textContent=items.length+' / '+data.entries.length+' declarations'}
query.addEventListener('input',render);kind.addEventListener('change',render);render();
</script></main></html>'''.replace('PAYLOAD',payload)
    (DOCS/'interaction_io_map.html').write_text(page,encoding='utf-8')


if __name__ == '__main__':
    data=source_index()
    (DOCS/'interaction_io_index.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (DOCS/'interaction_io_map.mmd').write_text(MERMAID,encoding='utf-8')
    visual_map()
    offline_page(data)
    print(json.dumps(dict(entries=len(data['entries']),counts=data['counts'],artifacts='docs/interaction_io_*'),indent=2))
