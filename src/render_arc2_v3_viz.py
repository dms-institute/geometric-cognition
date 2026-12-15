"""Render Poincaré-RCD ARC-AGI-2 v3 visualization (Progression + Live Poincaré Disk + 2-Step Solves)."""

import os
import json
from pathlib import Path

SCRATCH = Path(os.environ.get("FFC_OUT", Path(__file__).resolve().parent.parent / "results"))
data = json.loads((SCRATCH / "poincare_arc2_v3_viz.json").read_text())

html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, system-ui, sans-serif);
    color: var(--foreground, #e5e7eb);
  }}
  .banner {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 12px;
  }}
  .stat {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 10px);
    padding: 10px 12px;
  }}
  .sv {{ font-size: 19px; font-weight: 700; font-family: var(--font-mono, monospace); color: var(--success, #34d399); }}
  .sv.accent {{ color: var(--warning, #fbbf24); }}
  .sv.info {{ color: var(--info, #38bdf8); }}
  .sl {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); margin-top: 2px; }}
  .top-grid {{
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 12px;
    margin-bottom: 12px;
  }}
  .panel {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 10px);
    padding: 12px 14px;
  }}
  .ptitle {{
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 10px;
    color: var(--foreground, #e5e7eb);
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 148px 1fr 68px;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 11px;
  }}
  .bar-row:last-child {{ margin-bottom: 0; }}
  .bar-lbl {{ color: var(--muted-foreground, #9ca3af); }}
  .bar-track {{
    height: 15px;
    background: rgba(148,163,184,0.14);
    border-radius: 5px;
    overflow: hidden;
  }}
  .bar-fill {{ height: 100%; border-radius: 5px; }}
  .bar-val {{
    text-align: right;
    font-family: var(--font-mono, monospace);
    font-weight: 600;
    font-size: 11px;
  }}
  #diskCanvas {{
    width: 100%;
    height: 220px;
    display: block;
    margin: 0 auto;
  }}
  .legend {{
    display: flex;
    gap: 12px;
    justify-content: center;
    font-size: 10.5px;
    color: var(--muted-foreground, #9ca3af);
    margin-top: 4px;
  }}
  .dot {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
  }}
  .grid2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  .card {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 10px);
    padding: 12px;
  }}
  .hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--success, #34d399);
    gap: 6px;
  }}
  .tag {{
    font-family: var(--font-mono, monospace);
    font-size: 9.5px;
    color: var(--warning, #fbbf24);
    background: rgba(251,191,36,0.12);
    padding: 2px 6px;
    border-radius: 5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .pair {{
    display: grid;
    grid-template-columns: 1fr 18px 1fr;
    gap: 6px;
    align-items: center;
  }}
  .arrow {{ text-align: center; color: var(--warning, #fbbf24); font-weight: 700; font-size: 14px; }}
  .gcanv {{
    width: 100%;
    max-height: 112px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
    border-radius: 6px;
    border: 1px solid rgba(148,163,184,0.22);
    image-rendering: pixelated;
  }}
  @media (max-width: 560px) {{
    .top-grid, .grid2, .banner {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
  <div class="banner">
    <div class="stat">
      <div class="sv">{data['v3']} / 1000 ({data['v3']/10:.1f}%)</div>
      <div class="sl">Exact ARC-AGI-2 held-out solves</div>
    </div>
    <div class="stat">
      <div class="sv accent">+{data['v3_depth2']} composed chains</div>
      <div class="sl">Depth-2 solves via Poincaré beam</div>
    </div>
    <div class="stat">
      <div class="sv info">{data['tight_poincare']} vs {data['tight_random']} ({data['tight_poincare']-data['tight_random']:+d})</div>
      <div class="sl">Beam=3: Poincaré vs. Random order</div>
    </div>
  </div>

  <div class="top-grid">
    <div class="panel">
      <div class="ptitle">Official ARC-AGI-2 Progression (1,000 tasks · 0 LLM)</div>
      <div class="bar-row">
        <div class="bar-lbl">v0 Pixel only</div>
        <div class="bar-track"><div class="bar-fill" style="width:{min(100, data['v0']*0.8)}%;background:var(--chart-4,#94a3b8)"></div></div>
        <div class="bar-val">{data['v0']} ({data['v0']/10:.1f}%)</div>
      </div>
      <div class="bar-row">
        <div class="bar-lbl">v1 + Basic Objects</div>
        <div class="bar-track"><div class="bar-fill" style="width:{min(100, data['v1']*0.8)}%;background:var(--chart-2,#38bdf8)"></div></div>
        <div class="bar-val">{data['v1']} ({data['v1']/10:.1f}%)</div>
      </div>
      <div class="bar-row">
        <div class="bar-lbl">v2 + Multi-Scale RCD</div>
        <div class="bar-track"><div class="bar-fill" style="width:{min(100, data['v2']*0.8)}%;background:var(--chart-3,#fbbf24)"></div></div>
        <div class="bar-val">{data['v2']} ({data['v2']/10:.1f}%)</div>
      </div>
      <div class="bar-row">
        <div class="bar-lbl" style="color:var(--foreground,#e5e7eb);font-weight:600">v3 Poincaré Multi-Step</div>
        <div class="bar-track"><div class="bar-fill" style="width:{min(100, data['v3']*0.8)}%;background:var(--chart-1,#34d399)"></div></div>
        <div class="bar-val" style="color:var(--success,#34d399)">{data['v3']} ({data['v3']/10:.1f}%)</div>
      </div>
      <div style="margin-top:12px;font-size:11px;color:var(--muted-foreground,#9ca3af);line-height:1.45">
        <strong style="color:var(--foreground,#e5e7eb)">Lifelong Reification:</strong>
        Pass 1 discovered &amp; reified <b>{sum(1 for n in data['disk_nodes'] if n['kind']=='reified')}</b> reusable 2-step concepts into the inner Poincaré core; Pass 2 reused them in 1 step (<b>{data['reified_hits_p1']} → {data['reified_hits_p2']}</b> direct hits).
      </div>
    </div>

    <div class="panel">
      <div class="ptitle">Live Poincaré Concept Disk D² (Core = Reified)</div>
      <canvas id="diskCanvas" width="280" height="220"></canvas>
      <div class="legend">
        <span><i class="dot" style="background:#38bdf8"></i>Atomic ops</span>
        <span><i class="dot" style="background:#34d399"></i>Reified 2-step</span>
      </div>
    </div>
  </div>

  <div class="grid2" id="cases"></div>
<script>
const D = {json.dumps(data)};
const ARC_PAL = [
  '#0f172a', '#2563eb', '#dc2626', '#16a34a', '#eab308',
  '#64748b', '#db2777', '#ea580c', '#06b6d4', '#7f1d1d'
];

// Draw Poincaré Disk
(function() {{
  const c = document.getElementById('diskCanvas');
  const ctx = c.getContext('2d');
  const cx = c.width / 2, cy = c.height / 2, R = 95;
  ctx.clearRect(0, 0, c.width, c.height);
  // Boundary & hyperbolic concentric rings
  [1.0, 0.72, 0.45, 0.22].forEach((f, idx) => {{
    ctx.beginPath();
    ctx.arc(cx, cy, R * f, 0, Math.PI * 2);
    ctx.strokeStyle = idx === 0 ? 'rgba(148,163,184,0.45)' : 'rgba(148,163,184,0.16)';
    ctx.lineWidth = idx === 0 ? 1.4 : 1;
    ctx.stroke();
  }});
  // Nodes
  D.disk_nodes.forEach((n) => {{
    const x = cx + n.x * R, y = cy + n.y * R;
    const isR = n.kind === 'reified';
    ctx.beginPath();
    ctx.arc(x, y, isR ? 4.8 : 3.2, 0, Math.PI * 2);
    ctx.fillStyle = isR ? '#34d399' : '#38bdf8';
    ctx.fill();
    if (isR || n.uses >= 2) {{
      ctx.font = '9px monospace';
      ctx.fillStyle = isR ? '#a7f3d0' : '#bae6fd';
      const lbl = n.name.length > 16 ? n.name.slice(0, 15) + '…' : n.name;
      ctx.fillText(lbl, x + 6, y + 3);
    }}
  }});
}})();

function drawGrid(canvas, mat) {{
  const H = mat.length, W = mat[0].length;
  const scale = Math.max(5, Math.floor(110 / Math.max(H, W)));
  canvas.width = W * scale;
  canvas.height = H * scale;
  const ctx = canvas.getContext('2d');
  for (let r = 0; r < H; r++) {{
    for (let c = 0; c < W; c++) {{
      ctx.fillStyle = ARC_PAL[mat[r][c]] || '#fff';
      ctx.fillRect(c * scale, r * scale, scale, scale);
      ctx.strokeStyle = 'rgba(255,255,255,0.10)';
      ctx.lineWidth = 0.7;
      ctx.strokeRect(c * scale + 0.35, r * scale + 0.35, scale - 0.7, scale - 0.7);
    }}
  }}
}}

const box = document.getElementById('cases');
D.d2_showcases.forEach((sc) => {{
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `<div class="hdr"><span>ARC-AGI-2 · ${{sc.task_id}} ✓</span><span class="tag">${{sc.rule}}</span></div>
    <div class="pair"><canvas class="gcanv"></canvas><div class="arrow">→</div><canvas class="gcanv"></canvas></div>`;
  const [cIn, cOut] = card.querySelectorAll('canvas');
  drawGrid(cIn, sc.test_in);
  drawGrid(cOut, sc.test_pred);
  box.appendChild(card);
}});
</script>
</body>
</html>
"""

(SCRATCH / "poincare_arc2_v3_visual.html").write_text(html)
print("Wrote poincare_arc2_v3_visual.html")
