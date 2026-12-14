#!/usr/bin/env python3
"""Build a self-contained presentation-style HTML report."""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "html" / "weekly_report_2026-12-05_2026-12-11.html"
SHAPE_CASE = (
    ROOT
    / "artifacts"
    / "shape0223_weekly_rerender"
    / "query_mask_comparison_white.png"
)
NETWORK_SVG = ROOT / "scripts" / "weekly_query_network.svg"


def image_data_uri(path: Path, max_width: int, quality: int = 84) -> str:
    image = Image.open(path).convert("RGB")
    if image.width > max_width:
        height = round(image.height * max_width / image.width)
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=quality, method=6)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{payload}"


def svg_data_uri(path: Path) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{payload}"


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="Mermaid 11.17.1; scripts/build_weekly_html_report.py">
<title>FastLayer · Query 位姿推荐</title>
<style>
:root{
  --bg:#eef2f5;
  --paper:#ffffff;
  --ink:#17202a;
  --muted:#74818c;
  --grid:#e5eaee;
  --blue:#2f6bde;
  --blue-soft:#eaf0fc;
  --green:#15956a;
  --green-soft:#e7f6ef;
  --orange:#d98317;
  --orange-soft:#fff2dd;
  --gray:#9aa6b1;
}
*{box-sizing:border-box}
html,body{height:100%}
body{
  margin:0;
  overflow:hidden;
  color:var(--ink);
  background:
    radial-gradient(circle at 12% 6%,rgba(47,107,222,.10),transparent 26rem),
    radial-gradient(circle at 94% 92%,rgba(21,149,106,.08),transparent 28rem),
    var(--bg);
  font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
}
.deck{position:fixed;inset:0;display:grid;place-items:center}
.slide{
  position:absolute;
  width:min(calc(100vw - 56px),1460px);
  height:min(calc(100vh - 90px),calc((100vw - 56px) * .5625));
  min-height:min(650px,calc(100vh - 90px));
  padding:clamp(28px,3.1vw,56px);
  border:1px solid rgba(201,210,218,.72);
  border-radius:clamp(20px,2.1vw,34px);
  background:rgba(255,255,255,.98);
  box-shadow:0 24px 80px rgba(32,47,61,.10);
  opacity:0;
  transform:translateY(20px) scale(.985);
  pointer-events:none;
  transition:opacity .32s ease,transform .38s cubic-bezier(.2,.8,.2,1);
  overflow:hidden;
}
.slide.active{opacity:1;transform:none;pointer-events:auto;z-index:2}
.slide-chrome{position:absolute;top:24px;left:38px;right:38px;display:flex;justify-content:space-between;align-items:center;color:#95a0aa;font-size:11px;letter-spacing:.09em}
.slide-number{font-variant-numeric:tabular-nums}
.eyebrow{font-size:11px;letter-spacing:.18em;font-weight:850;color:var(--blue)}
h1{font-size:clamp(50px,7.2vw,110px);line-height:.94;letter-spacing:-.065em;margin:18px 0 0;max-width:900px}
h2{font-size:clamp(30px,3.4vw,54px);line-height:1.03;letter-spacing:-.045em;margin:12px 0 0}
.cover{
  display:grid;
  grid-template-columns:1.02fr .98fr;
  gap:clamp(24px,4vw,68px);
  align-items:center;
  height:100%;
  padding-top:18px;
}
.cover-copy{min-width:0}
.cover-tag{font-size:clamp(14px,1.4vw,20px);color:var(--muted);margin-top:24px}
.metric-stack{display:grid;gap:14px}
.metric{
  min-height:clamp(112px,13vh,150px);
  display:grid;grid-template-columns:1fr auto;align-items:end;
  padding:clamp(18px,2vw,29px);
  border:1px solid var(--grid);border-radius:22px;background:#fbfcfd;
}
.metric:nth-child(1){border-left:7px solid var(--blue)}
.metric:nth-child(2){border-left:7px solid var(--green)}
.metric:nth-child(3){border-left:7px solid var(--orange)}
.metric-label{font-size:clamp(14px,1.28vw,19px);color:var(--muted);align-self:start}
.metric strong{font-size:clamp(46px,5.3vw,82px);line-height:.85;letter-spacing:-.065em}
.chart-slide{height:100%;display:grid;grid-template-rows:auto 1fr;gap:12px}
.chart-slide.has-note{grid-template-rows:auto minmax(0,1fr) auto}
.chart-head{display:flex;justify-content:space-between;align-items:end;gap:22px}
.legend{display:flex;gap:18px;align-items:center;color:var(--muted);font-size:clamp(12px,1.1vw,15px);padding-bottom:7px}
.legend-item{display:flex;align-items:center;gap:7px}
.legend-dot{width:11px;height:11px;border-radius:3px}
.chart-stage{
  min-height:0;border:1px solid var(--grid);border-radius:20px;
  background:linear-gradient(180deg,#fff,#fbfcfd);
  display:grid;place-items:center;padding:14px 18px 8px;
}
.chart{width:100%;height:100%;min-height:0}
.chart svg{display:block;width:100%;height:100%}
.slide-note{
  min-height:36px;display:flex;align-items:center;justify-content:space-between;gap:18px;
  padding:8px 16px;border-radius:12px;background:#f5f8fa;color:var(--muted);
  font-size:clamp(12px,1.05vw,15px)
}
.slide-note.stacked{display:grid;gap:3px;justify-content:stretch}
.note-line{display:flex;align-items:center;justify-content:space-between;gap:18px}
.slide-note strong{color:var(--ink);font-weight:700}
.network-slide{height:100%;display:grid;grid-template-rows:auto 1fr;gap:14px}
.mermaid-wrap{
  min-height:0;display:grid;place-items:center;
  border:1px solid var(--grid);border-radius:20px;
  background:linear-gradient(180deg,#fff,#fbfcfd);padding:18px
}
.mermaid-wrap img{display:block;max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain}
.image-slide{height:100%;display:grid;grid-template-rows:auto 1fr;gap:14px}
.image-wrap{
  min-height:0;border:1px solid var(--grid);border-radius:20px;background:#fff;
  padding:10px;display:grid;place-items:center;overflow:hidden
}
.image-wrap img{width:100%;height:100%;object-fit:contain;display:block;border-radius:12px;background:#fff}
.formula-slide{height:100%;display:grid;grid-template-rows:auto 1fr;gap:14px}
.formula-grid{
  min-height:0;display:grid;grid-template-columns:1fr 1fr;grid-template-rows:auto auto;
  gap:14px
}
.formula-box{
  border:1px solid var(--grid);border-radius:18px;background:linear-gradient(180deg,#fff,#fbfcfd);
  padding:clamp(16px,1.7vw,24px);min-width:0
}
.formula-box h3{font-size:clamp(16px,1.45vw,22px);margin:0 0 12px;color:var(--blue)}
.formula-box.full{grid-column:1/-1}
.equation{
  font-family:"Cambria Math","STIX Two Math","Times New Roman",serif;
  font-size:clamp(16px,1.55vw,24px);line-height:1.6;color:var(--ink);
  overflow-wrap:anywhere
}
.equation + .equation{margin-top:7px}
.equation sub,.equation sup{font-size:.68em}
.term-note{font-size:clamp(11px,.92vw,13px);color:var(--muted);margin-top:8px}
.controls{
  position:fixed;left:50%;bottom:18px;z-index:20;transform:translateX(-50%);
  display:flex;align-items:center;gap:10px;padding:7px;border-radius:999px;
  background:rgba(255,255,255,.9);border:1px solid rgba(201,210,218,.85);
  box-shadow:0 10px 36px rgba(32,47,61,.09);backdrop-filter:blur(12px)
}
.nav-button{
  width:34px;height:34px;border:0;border-radius:50%;display:grid;place-items:center;
  background:transparent;color:var(--ink);cursor:pointer;font-size:18px
}
.nav-button:hover{background:#edf1f4}
.dots{display:flex;gap:7px}
.dot{width:7px;height:7px;border:0;border-radius:50%;background:#c9d2da;cursor:pointer;padding:0}
.dot.active{width:22px;border-radius:999px;background:var(--blue)}
.fullscreen{
  position:fixed;right:24px;bottom:23px;z-index:20;
  border:1px solid rgba(201,210,218,.85);border-radius:999px;
  background:rgba(255,255,255,.9);padding:8px 12px;color:var(--muted);font-size:11px;cursor:pointer
}
@media (max-width:860px){
  .slide{
    width:calc(100vw - 24px);height:calc(100vh - 78px);min-height:0;
    padding:54px 20px 24px;border-radius:18px
  }
  .slide-chrome{top:18px;left:22px;right:22px}
  .cover{grid-template-columns:1fr;gap:22px;align-items:center}
  h1{font-size:clamp(44px,13vw,70px)}
  .cover-tag{margin-top:10px}
  .metric-stack{grid-template-columns:repeat(3,1fr);gap:8px}
  .metric{display:block;min-height:0;padding:14px 12px;border-radius:15px;border-left-width:4px}
  .metric-label{font-size:10.5px;line-height:1.25}
  .metric strong{display:block;font-size:clamp(30px,8vw,46px);margin-top:13px}
  .chart-head{display:block}
  h2{font-size:clamp(26px,8vw,40px)}
  .legend{margin-top:8px;padding-bottom:0}
  .chart-stage{padding:5px}
  .slide-note{align-items:flex-start;flex-wrap:wrap;gap:4px;padding:7px 10px}
  .note-line{display:grid;justify-items:start;gap:1px}
  .formula-grid{grid-template-columns:1fr;grid-template-rows:auto auto auto}
  .formula-box.full{grid-column:auto}
  .equation{font-size:14px}
  .formula-slide{overflow-y:auto}
  .controls{bottom:10px;padding:5px}
  .fullscreen{right:12px;bottom:13px}
}
@media print{
  body{overflow:visible;background:#fff}
  .deck{position:static;display:block}
  .slide{
    position:relative;display:block;opacity:1;transform:none;
    width:100%;height:100vh;min-height:0;margin:0;border:0;border-radius:0;
    box-shadow:none;break-after:page
  }
  .controls,.fullscreen{display:none}
}
</style>
</head>
<body>
<main class="deck">

<section class="slide active" data-title="总览">
  <div class="slide-chrome"><span>FASTLAYER / WEEKLY</span><span class="slide-number">01 / 09</span></div>
  <div class="cover">
    <div class="cover-copy">
      <div class="eyebrow">2026.12.05—12.11</div>
      <h1>Query<br>位姿推荐</h1>
      <div class="cover-tag">面积最小命中 / Query 违规 / 性能</div>
    </div>
    <div class="metric-stack">
      <article class="metric"><span class="metric-label">Top-1 面积最小</span><strong>29%</strong></article>
      <article class="metric"><span class="metric-label">Top-5 面积最小</span><strong>77%</strong></article>
      <article class="metric"><span class="metric-label">Query 违规</span><strong>2.1%</strong></article>
    </div>
  </div>
</section>

<section class="slide" data-title="面积最小命中率">
  <div class="slide-chrome"><span>AREA RANKING</span><span class="slide-number">02 / 09</span></div>
  <div class="chart-slide has-note">
    <div class="chart-head">
      <h2>面积最小命中率</h2>
      <div class="legend">
        <span class="legend-item"><i class="legend-dot" style="background:#2f6bde"></i>Top-1</span>
        <span class="legend-item"><i class="legend-dot" style="background:#15956a"></i>Top-5</span>
      </div>
    </div>
    <div class="chart-stage"><div id="area-chart" class="chart"></div></div>
    <div class="slide-note stacked">
      <div class="note-line"><span>面积 Head loss</span><strong>L<sub>A</sub> = 0.05·MSE + 0.25·L<sub>pair</sub> + 0.05·L<sub>list</sub> + 2.0·L<sub>TopK</sub></strong></div>
      <div class="note-line"><span>单次 / 三次注入</span><strong>L<sub>joint</sub> = 0.05·MSE + 0.05·L<sub>list</sub> + 2.0·L<sub>TopK</sub> + L<sub>BCE,Q</sub></strong></div>
    </div>
  </div>
</section>

<section class="slide" data-title="联合训练取舍">
  <div class="slide-chrome"><span>JOINT TRAINING</span><span class="slide-number">03 / 09</span></div>
  <div class="chart-slide has-note">
    <div class="chart-head">
      <h2>联合训练取舍</h2>
      <div class="legend">
        <span class="legend-item"><i class="legend-dot" style="background:#2f6bde"></i>Top-1 可行</span>
        <span class="legend-item"><i class="legend-dot" style="background:#15956a"></i>Top-5 可行</span>
        <span class="legend-item"><i class="legend-dot" style="background:#d98317"></i>Top-5 近优10%</span>
      </div>
    </div>
    <div class="chart-stage"><div id="joint-chart" class="chart"></div></div>
    <div class="slide-note">
      <span>面积排序保持稳定</span>
      <strong>Spearman&nbsp; 0.912 / 0.913 / 0.907&nbsp;&nbsp;·&nbsp;&nbsp;NDCG@5&nbsp; 0.983 / 0.983 / 0.986</strong>
    </div>
  </div>
</section>

<section class="slide" data-title="Query 违规率">
  <div class="slide-chrome"><span>QUERY RANKING</span><span class="slide-number">04 / 09</span></div>
  <div class="chart-slide has-note">
    <div class="chart-head">
      <h2>Query 违规率</h2>
    </div>
    <div class="chart-stage"><div id="query-chart" class="chart"></div></div>
    <div class="slide-note stacked">
      <div class="note-line"><span>Query loss</span><strong>L<sub>BCE</sub> = −[y·log σ(z) + (1−y)·log(1−σ(z))]</strong></div>
      <div class="note-line"><span>Pairwise</span><strong>L<sub>Q</sub> = L<sub>BCE</sub> + 2.0·mean<sub>(f,v)</sub>[softplus(0.5 + z<sub>v</sub> − z<sub>f</sub>)]</strong></div>
      <div class="note-line"><span>四模型均值 / 训练范围</span><strong>混合 BCE 与 Pairwise 模型；冻结面积 Head，仅训练 Query Head</strong></div>
    </div>
  </div>
</section>

<section class="slide" data-title="数据流与网络">
  <div class="slide-chrome"><span>MERMAID / DATA FLOW</span><span class="slide-number">05 / 09</span></div>
  <div class="network-slide">
    <h2>数据流 / 网络</h2>
    <div class="mermaid-wrap">
      <img src="%%NETWORK_SVG%%" alt="Mermaid 数据流与网络图">
    </div>
  </div>
</section>

<section class="slide" data-title="Query 推荐对比">
  <div class="slide-chrome"><span>QUERY EXAMPLE</span><span class="slide-number">06 / 09</span></div>
  <div class="image-slide">
    <h2>Query 推荐对比</h2>
    <div class="image-wrap"><img src="%%SHAPE_CASE%%" alt="Query 推荐三联图"></div>
  </div>
</section>

<section class="slide" data-title="端到端耗时">
  <div class="slide-chrome"><span>PERFORMANCE</span><span class="slide-number">07 / 09</span></div>
  <div class="chart-slide">
    <div class="chart-head">
      <h2>端到端耗时</h2>
      <div class="legend">
        <span class="legend-item"><i class="legend-dot" style="background:#9aa6b1"></i>优化前</span>
        <span class="legend-item"><i class="legend-dot" style="background:#2f6bde"></i>优化后 EXE</span>
        <span class="legend-item"><i class="legend-dot" style="background:#15956a"></i>优化后 Python</span>
      </div>
    </div>
    <div class="chart-stage"><div id="performance-chart" class="chart"></div></div>
  </div>
</section>

<section class="slide" data-title="几何复核候选池">
  <div class="slide-chrome"><span>VERIFIED SEARCH</span><span class="slide-number">08 / 09</span></div>
  <div class="chart-slide has-note">
    <div class="chart-head">
      <h2>几何复核候选池</h2>
      <div class="legend">
        <span class="legend-item"><i class="legend-dot" style="background:#2f6bde"></i>池内有可行方向</span>
        <span class="legend-item"><i class="legend-dot" style="background:#15956a"></i>池内有近优方向</span>
      </div>
    </div>
    <div class="chart-stage"><div id="verification-chart" class="chart"></div></div>
    <div class="slide-note">
      <strong>候选池 176：可行 / 近优覆盖均 100%</strong>
      <span>平均验证 79.2 个方向</span>
    </div>
  </div>
</section>

<section class="slide" data-title="损失函数定义">
  <div class="slide-chrome"><span>LOSS DEFINITIONS</span><span class="slide-number">09 / 09</span></div>
  <div class="formula-slide">
    <h2>损失函数定义</h2>
    <div class="formula-grid">
      <article class="formula-box">
        <h3>Query Head</h3>
        <div class="equation">BCE = −[ y·log σ(z) + (1−y)·log(1−σ(z)) ]</div>
        <div class="equation">L<sub>pair,Q</sub> = mean<sub>(f,v)</sub>[ softplus( m + z<sub>v</sub> − z<sub>f</sub> ) ]，m = 0.5</div>
        <div class="equation"><strong>L<sub>Q</sub> = BCE + 2.0·L<sub>pair,Q</sub></strong></div>
        <div class="term-note">y=1：违规；y=0：可行。f∈可行方向，v∈违规方向；z<sub>f</sub>、z<sub>v</sub> 为对应 logit。</div>
      </article>
      <article class="formula-box">
        <h3>面积 Head 单项</h3>
        <div class="equation">MSE = (1/N)·Σ<sub>i</sub>(s<sub>i</sub> − y<sub>i</sub>)<sup>2</sup></div>
        <div class="equation">L<sub>pair,A</sub> = mean[ softplus(−sign(y<sub>i</sub>−y<sub>j</sub>)·(s<sub>i</sub>−s<sub>j</sub>)) ]</div>
        <div class="equation">p<sub>j</sub> = softmax(y<sub>j</sub>/τ)，L<sub>list</sub> = −Σ<sub>j</sub> p<sub>j</sub>·log softmax(s<sub>j</sub>/τ)，τ = 0.1</div>
        <div class="equation">L<sub>TopK</sub> = Σ w<sub>ij</sub>·softplus(s<sub>j</sub>−s<sub>i</sub>) / Σ w<sub>ij</sub>，w<sub>ij</sub>=max(y<sub>i</sub>−y<sub>j</sub>,0)</div>
        <div class="term-note">i 为每个零件目标面积最小的前 10 个方向；j 为采样负方向；无效面积对不参与平均。</div>
      </article>
      <article class="formula-box full">
        <h3>组合目标</h3>
        <div class="equation"><strong>L<sub>A</sub> = 0.05·MSE + 0.25·L<sub>pair,A</sub> + 0.05·L<sub>list</sub> + 2.0·L<sub>TopK</sub></strong></div>
        <div class="equation"><strong>L<sub>joint</sub> = 0.05·MSE + 0.05·L<sub>list</sub> + 2.0·L<sub>TopK</sub> + BCE<sub>Query</sub></strong></div>
      </article>
    </div>
  </div>
</section>

</main>

<nav class="controls" aria-label="报告翻页">
  <button class="nav-button" id="prev" aria-label="上一页">←</button>
  <div class="dots" id="dots"></div>
  <button class="nav-button" id="next" aria-label="下一页">→</button>
</nav>
<button class="fullscreen" id="fullscreen" type="button">全屏</button>

<script>
(() => {
  const NS="http://www.w3.org/2000/svg";
  const COLORS={ink:"#17202a",muted:"#74818c",grid:"#e5eaee",axis:"#c8d1d9",blue:"#2f6bde",green:"#15956a",gray:"#9aa6b1",orange:"#d98317"};
  const make=(tag,attrs={},parent=null)=>{
    const node=document.createElementNS(NS,tag);
    Object.entries(attrs).forEach(([k,v])=>node.setAttribute(k,v));
    if(parent) parent.appendChild(node);
    return node;
  };
  const fmt=(value,digits=1)=>Number(value).toFixed(digits).replace(/\.0+$/,"");

  function chartFrame(container){
    const svg=make("svg",{viewBox:"0 0 1120 570","aria-hidden":"true"},container);
    return {svg,plot:{x0:92,y0:54,x1:1064,y1:492},width:1120,height:570};
  }

  function yAxisRange(svg,plot,yMin,yMax,yLabel){
    const ticks=5;
    for(let i=0;i<=ticks;i++){
      const value=yMin+(yMax-yMin)*i/ticks;
      const y=plot.y1-(plot.y1-plot.y0)*i/ticks;
      make("line",{x1:plot.x0,y1:y,x2:plot.x1,y2:y,stroke:COLORS.grid,"stroke-width":1.5},svg);
      const label=make("text",{x:plot.x0-18,y:y+7,"text-anchor":"end",fill:COLORS.muted,"font-size":19},svg);
      label.textContent=fmt(value,value<10?1:0);
    }
    const axis=make("text",{x:plot.x0,y:24,fill:COLORS.muted,"font-size":18},svg);
    axis.textContent=yLabel;
    make("line",{x1:plot.x0,y1:plot.y0,x2:plot.x0,y2:plot.y1,stroke:COLORS.axis,"stroke-width":1.5},svg);
    make("line",{x1:plot.x0,y1:plot.y1,x2:plot.x1,y2:plot.y1,stroke:COLORS.axis,"stroke-width":1.5},svg);
  }

  function yAxis(svg,plot,yMax,yLabel){
    yAxisRange(svg,plot,0,yMax,yLabel);
  }

  function groupedBar(containerId,labels,series,yMax,yLabel){
    const container=document.getElementById(containerId);
    const {svg,plot}=chartFrame(container);
    yAxis(svg,plot,yMax,yLabel);
    const slot=(plot.x1-plot.x0)/labels.length;
    const groupWidth=series.length*34+(series.length-1)*8;
    labels.forEach((label,index)=>{
      const start=plot.x0+slot*index+(slot-groupWidth)/2;
      series.forEach((item,seriesIndex)=>{
        const value=item.values[index];
        if(value===null) return;
        const width=34;
        const x=start+seriesIndex*42;
        const height=(plot.y1-plot.y0)*value/yMax;
        const rect=make("rect",{x,y:plot.y1-height,width,height,rx:8,fill:item.color},svg);
        const title=make("title",{},rect);
        title.textContent=`${label} ${item.name}: ${value}${item.unit||""}`;
        const valueLabel=make("text",{x:x+width/2,y:plot.y1-height-14,"text-anchor":"middle",fill:COLORS.ink,"font-size":19,"font-weight":750},svg);
        valueLabel.textContent=`${value}${item.unit||""}`;
      });
      const labelText=make("text",{x:plot.x0+slot*index+slot/2,y:plot.y1+42,"text-anchor":"middle",fill:COLORS.ink,"font-size":20,"font-weight":600},svg);
      labelText.textContent=label;
    });
  }

  function singleBar(containerId,labels,values,yMax,yLabel,accentLast=true){
    const container=document.getElementById(containerId);
    const {svg,plot}=chartFrame(container);
    yAxis(svg,plot,yMax,yLabel);
    const slot=(plot.x1-plot.x0)/labels.length;
    labels.forEach((label,index)=>{
      const value=values[index];
      const width=Math.min(92,slot*.42);
      const x=plot.x0+slot*index+(slot-width)/2;
      const height=(plot.y1-plot.y0)*value/yMax;
      const color=accentLast&&index===values.length-1?COLORS.green:COLORS.blue;
      const rect=make("rect",{x,y:plot.y1-height,width,height,rx:10,fill:color},svg);
      const title=make("title",{},rect);
      title.textContent=`${label}: ${value}%`;
      const valueLabel=make("text",{x:x+width/2,y:plot.y1-height-14,"text-anchor":"middle",fill:COLORS.ink,"font-size":20,"font-weight":750},svg);
      valueLabel.textContent=`${value}%`;
      const labelText=make("text",{x:plot.x0+slot*index+slot/2,y:plot.y1+44,"text-anchor":"middle",fill:COLORS.ink,"font-size":20,"font-weight":600},svg);
      labelText.textContent=label;
    });
  }

  function multiLine(containerId,labels,series,yMin,yMax,yLabel,xLabel){
    const container=document.getElementById(containerId);
    const {svg,plot}=chartFrame(container);
    const title=make("title",{},svg);
    title.textContent=`${yLabel}随${xLabel}变化`;
    const description=make("desc",{},svg);
    description.textContent=series.map(item=>`${item.name}: ${item.values.join("%, ")}%`).join("；");
    yAxisRange(svg,plot,yMin,yMax,yLabel);
    const span=plot.x1-plot.x0;
    const xAt=index=>plot.x0+span*index/Math.max(labels.length-1,1);
    labels.forEach((label,index)=>{
      const x=xAt(index);
      const labelText=make("text",{x,y:plot.y1+42,"text-anchor":"middle",fill:COLORS.ink,"font-size":19,"font-weight":600},svg);
      labelText.textContent=label;
    });
    const axisLabel=make("text",{x:(plot.x0+plot.x1)/2,y:plot.y1+82,"text-anchor":"middle",fill:COLORS.muted,"font-size":18},svg);
    axisLabel.textContent=xLabel;
    series.forEach(item=>{
      const points=item.values.map((value,index)=>[
        xAt(index),
        plot.y1-(plot.y1-plot.y0)*(value-yMin)/(yMax-yMin)
      ]);
      const line=make("polyline",{
        points:points.map(point=>point.join(",")).join(" "),
        fill:"none",
        stroke:item.color,
        "stroke-width":4,
        "stroke-linecap":"round",
        "stroke-linejoin":"round"
      },svg);
      const lineTitle=make("title",{},line);
      lineTitle.textContent=item.name;
      points.forEach(([x,y],index)=>{
        const circle=make("circle",{cx:x,cy:y,r:6,fill:item.color,stroke:"#fff","stroke-width":2},svg);
        const dotTitle=make("title",{},circle);
        dotTitle.textContent=`${item.name} · 候选池 ${labels[index]}：${item.values[index]}%`;
      });
      const last=points[points.length-1];
      const label=make("text",{x:last[0]-8,y:last[1]-14,"text-anchor":"end",fill:item.color,"font-size":19,"font-weight":750},svg);
      label.textContent=`${item.values[item.values.length-1]}%`;
    });
  }

  groupedBar(
    "area-chart",
    ["全局池化","PointNet","单次注入","三次注入","PTv3"],
    [
      {name:"Top-1",color:COLORS.blue,values:[1,29,28,30,0],unit:"%"},
      {name:"Top-5",color:COLORS.green,values:[1,77,76,76,6],unit:"%"}
    ],
    100,
    "命中率（%）"
  );

  groupedBar(
    "joint-chart",
    ["冻结面积","单次注入","三次注入"],
    [
      {name:"Top-1 可行",color:COLORS.blue,values:[73.9,49.5,58.2],unit:"%"},
      {name:"Top-5 可行",color:COLORS.green,values:[88.1,78,83],unit:"%"},
      {name:"Top-5 近优10%",color:COLORS.orange,values:[32.1,45.3,44.4],unit:"%"}
    ],
    100,
    "比例（%）"
  );

  singleBar(
    "query-chart",
    ["旧 BCE 4096","Pairwise 4096","Pairwise 8192","四模型均值"],
    [10.3,4.3,4.7,2.1],
    12,
    "违规率（%）"
  );

  groupedBar(
    "performance-chart",
    ["turbine.stl","sample.stl"],
    [
      {name:"优化前 EXE",color:COLORS.gray,values:[15.3,null],unit:" s"},
      {name:"优化后 EXE",color:COLORS.blue,values:[4.1,2.9],unit:" s"},
      {name:"优化后 Python",color:COLORS.green,values:[2.9,1.3],unit:" s"}
    ],
    16,
    "耗时（s）"
  );

  multiLine(
    "verification-chart",
    ["32","48","64","80","96","112","128","160","176"],
    [
      {name:"池内有可行方向",color:COLORS.blue,values:[91.3,94.1,95.6,96.8,97,98.4,99.6,99.8,100]},
      {name:"池内有近优方向",color:COLORS.green,values:[74.9,85.3,90.3,93.3,94.6,96.4,97.8,99.6,100]}
    ],
    60,
    102,
    "覆盖率（%）",
    "候选池大小"
  );

  const slides=[...document.querySelectorAll(".slide")];
  const dots=document.getElementById("dots");
  let current=0;
  slides.forEach((slide,index)=>{
    const dot=document.createElement("button");
    dot.className="dot"+(index===0?" active":"");
    dot.type="button";
    dot.setAttribute("aria-label",`第 ${index+1} 页：${slide.dataset.title}`);
    dot.addEventListener("click",()=>show(index));
    dots.appendChild(dot);
  });

  function show(index){
    current=Math.max(0,Math.min(slides.length-1,index));
    slides.forEach((slide,i)=>slide.classList.toggle("active",i===current));
    [...dots.children].forEach((dot,i)=>dot.classList.toggle("active",i===current));
    document.title=`FastLayer · ${slides[current].dataset.title}`;
  }
  document.getElementById("prev").addEventListener("click",()=>show(current-1));
  document.getElementById("next").addEventListener("click",()=>show(current+1));
  document.getElementById("fullscreen").addEventListener("click",async()=>{
    if(document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  });
  window.addEventListener("keydown",event=>{
    if(["ArrowRight","ArrowDown","PageDown"," "].includes(event.key)){
      event.preventDefault();show(current+1);
    }else if(["ArrowLeft","ArrowUp","PageUp"].includes(event.key)){
      event.preventDefault();show(current-1);
    }else if(event.key==="Home"){
      event.preventDefault();show(0);
    }else if(event.key==="End"){
      event.preventDefault();show(slides.length-1);
    }
  });
  const requestedSlide=Number(new URLSearchParams(location.search).get("slide"));
  if(Number.isInteger(requestedSlide)&&requestedSlide>=1&&requestedSlide<=slides.length){
    show(requestedSlide-1);
  }
})();
</script>
</body>
</html>
"""


def main() -> None:
    replacements = {
        "%%SHAPE_CASE%%": image_data_uri(SHAPE_CASE, max_width=1800),
        "%%NETWORK_SVG%%": svg_data_uri(NETWORK_SVG),
    }
    html_text = HTML_TEMPLATE
    for marker, value in replacements.items():
        html_text = html_text.replace(marker, value)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html_text, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
