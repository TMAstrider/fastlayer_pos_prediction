#!/usr/bin/env python3
"""Build a self-contained HTML report for the FastLayer weekly review."""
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
QUERY_CATALOG = (
    ROOT
    / "reports"
    / "query_v2_selected_blender_2026-12-06"
    / "query_v2_overview_context_white.png"
)


def image_data_uri(path: Path, max_width: int, quality: int = 82) -> str:
    image = Image.open(path).convert("RGB")
    if image.width > max_width:
        height = round(image.height * max_width / image.width)
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=quality, method=6)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{payload}"


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FastLayer 周报 · Query 条件位姿推荐</title>
<style>
:root{
  --bg:#f3f5f7;
  --surface:#ffffff;
  --surface-soft:#f8fafb;
  --line:#dde3e8;
  --line-strong:#c9d2da;
  --text:#17202a;
  --muted:#66737f;
  --blue:#2f6bde;
  --blue-soft:#eaf0fc;
  --green:#149669;
  --green-soft:#e8f6f0;
  --orange:#d98317;
  --orange-soft:#fff4df;
  --red:#c84f55;
  --red-soft:#fdeff0;
  --shadow:0 12px 36px rgba(37,51,64,.06);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;
  color:var(--text);
  background:
    radial-gradient(circle at 8% 0%,rgba(47,107,222,.09),transparent 28rem),
    var(--bg);
  font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
}
a{color:var(--blue);text-decoration:none}
a:hover{text-decoration:underline}
.page{width:min(1180px,calc(100% - 40px));margin:0 auto;padding:46px 0 72px}
.hero{
  position:relative;
  overflow:hidden;
  padding:38px 40px 30px;
  border:1px solid var(--line);
  border-radius:24px;
  background:linear-gradient(135deg,#fff 0%,#fbfcfe 58%,#eef4ff 100%);
  box-shadow:var(--shadow);
}
.hero::after{
  content:"";
  position:absolute;
  width:320px;height:320px;right:-130px;top:-170px;
  border-radius:50%;
  border:56px solid rgba(47,107,222,.07);
}
.eyebrow{font-size:12px;font-weight:800;letter-spacing:.15em;color:var(--blue)}
h1{font-size:clamp(28px,4vw,46px);line-height:1.15;letter-spacing:-.035em;margin:12px 0 12px;max-width:850px}
.hero-copy{max-width:780px;color:var(--muted);font-size:15px;margin:0}
.meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:22px}
.pill{
  display:inline-flex;align-items:center;gap:7px;
  padding:5px 10px;border:1px solid var(--line);
  background:rgba(255,255,255,.8);border-radius:999px;
  font-size:12px;color:#40505e;
}
.pill b{color:var(--text)}
.dot{width:7px;height:7px;border-radius:50%;background:var(--blue)}
.scope{
  margin-top:22px;padding:12px 14px;border-radius:12px;
  background:var(--orange-soft);border:1px solid #f1d49f;
  color:#76501b;font-size:12.5px;
}
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:18px 0 34px}
.kpi{
  padding:18px 17px;border:1px solid var(--line);border-radius:16px;
  background:var(--surface);box-shadow:0 4px 18px rgba(37,51,64,.035)
}
.kpi-value{font-size:25px;line-height:1.2;font-weight:850;letter-spacing:-.04em}
.kpi-label{font-size:12px;color:var(--muted);margin-top:6px}
.kpi-note{font-size:11.5px;margin-top:8px;color:var(--blue)}
.section{margin-top:38px}
.section-head{display:flex;align-items:end;justify-content:space-between;gap:18px;margin-bottom:14px}
.section-kicker{font-size:11px;letter-spacing:.14em;color:var(--blue);font-weight:800;text-transform:uppercase}
h2{font-size:23px;letter-spacing:-.025em;line-height:1.25;margin:5px 0 0}
.section-copy{color:var(--muted);font-size:12.5px;max-width:620px;text-align:right}
.card{
  border:1px solid var(--line);border-radius:18px;background:var(--surface);
  box-shadow:0 6px 24px rgba(37,51,64,.035);padding:22px
}
.two-col{display:grid;grid-template-columns:1.05fr .95fr;gap:16px}
.flow{
  display:grid;grid-template-columns:repeat(5,minmax(0,1fr));
  gap:8px;align-items:stretch;margin-top:18px
}
.flow-step{
  position:relative;display:flex;flex-direction:column;justify-content:center;
  min-height:92px;padding:12px 10px;border:1px solid var(--line);
  border-radius:12px;background:var(--surface-soft);text-align:center
}
.flow-step:not(:last-child)::after{
  content:"›";position:absolute;right:-9px;top:50%;transform:translateY(-54%);
  width:18px;height:18px;line-height:16px;border-radius:50%;
  color:var(--blue);background:var(--blue-soft);font-size:18px;font-weight:700;z-index:2
}
.flow-step strong{font-size:12.5px}
.flow-step span{font-size:11px;color:var(--muted);margin-top:3px}
.network{display:flex;flex-direction:column;gap:8px;margin-top:18px}
.network-row{display:grid;grid-template-columns:1fr 28px 1fr;align-items:center;gap:8px}
.network-box{
  min-height:66px;display:flex;flex-direction:column;justify-content:center;
  padding:10px 13px;border-radius:11px;background:var(--blue-soft);
  border:1px solid #cad8f5
}
.network-box.alt{background:var(--green-soft);border-color:#c9eadc}
.network-box b{font-size:12.5px}
.network-box small{font-size:10.8px;color:var(--muted);margin-top:2px}
.network-arrow{text-align:center;color:#8895a1;font-size:18px}
.heads{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.caption{font-size:11.5px;color:var(--muted);margin-top:12px}
.chart-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.chart-card{min-width:0}
.chart-title{font-size:15px;font-weight:760;margin:0 0 4px}
.chart-sub{font-size:11.5px;color:var(--muted);min-height:18px;margin:0 0 8px}
.chart{width:100%;min-height:280px}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin-top:8px;color:var(--muted);font-size:11px}
.legend-item{display:flex;align-items:center;gap:6px}
.legend-swatch{width:18px;height:3px;border-radius:2px}
.metric-row{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin-top:14px}
.metric-chip{padding:10px 11px;border-radius:10px;background:var(--surface-soft);border:1px solid var(--line)}
.metric-chip b{display:block;font-size:15px}
.metric-chip span{display:block;font-size:10.8px;color:var(--muted);margin-top:2px}
.timeline{
  display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin-top:16px
}
.milestone{
  padding:13px;border-top:3px solid var(--blue);border-radius:10px;
  background:var(--surface-soft);border-left:1px solid var(--line);
  border-right:1px solid var(--line);border-bottom:1px solid var(--line)
}
.milestone small{font-size:10px;font-weight:800;color:var(--blue);letter-spacing:.08em}
.milestone b{display:block;font-size:12.5px;margin:5px 0}
.milestone span{display:block;font-size:11px;color:var(--muted)}
.branch-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.branch{
  padding:18px;border-radius:14px;border:1px solid var(--line);background:var(--surface)
}
.branch.good{border-color:#cae8dc;background:linear-gradient(#fff,#f4fbf8)}
.branch.bad{border-color:#efd2d4;background:linear-gradient(#fff,#fdf7f7)}
.branch h3{font-size:14px;margin:0 0 10px}
.branch ul{margin:0;padding-left:18px;color:#40505e;font-size:12px}
.branch li{margin:5px 0}
.visual-grid{display:grid;grid-template-columns:1.25fr .75fr;gap:16px;align-items:start}
.visual-card{padding:12px;border:1px solid var(--line);border-radius:16px;background:var(--surface)}
.visual-card img{display:block;width:100%;border-radius:10px;background:#fff}
.visual-note{padding:4px 5px 1px;font-size:11.5px;color:var(--muted)}
.callout{
  border-left:4px solid var(--blue);background:var(--blue-soft);
  padding:12px 15px;border-radius:9px;color:#314a75;font-size:12px;margin-top:14px
}
.delivery-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.delivery-item{padding:14px;border-radius:12px;border:1px solid var(--line);background:var(--surface-soft)}
.delivery-item b{display:block;font-size:12.5px}
.status{display:inline-flex;margin-top:8px;padding:2px 8px;border-radius:999px;font-size:10.5px;font-weight:700}
.status.ok{color:#116c4c;background:#dff3ea}
.status.todo{color:#8b5b13;background:#fff0d6}
.summary-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.summary{
  padding:20px;border-radius:16px;border:1px solid var(--line);
  background:var(--surface);box-shadow:0 5px 22px rgba(37,51,64,.03)
}
.summary h3{font-size:14px;margin:0 0 11px;display:flex;align-items:center;gap:8px}
.summary h3::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--blue)}
.summary.problem h3::before{background:var(--orange)}
.summary.plan h3::before{background:var(--green)}
.summary ul{margin:0;padding-left:18px;color:#40505e;font-size:12px}
.summary li{margin:6px 0}
.footer{margin-top:34px;padding-top:18px;border-top:1px solid var(--line);color:#84919c;font-size:10.5px}
code{font:11px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;background:#eef2f5;padding:1px 5px;border-radius:4px}
@media (max-width:960px){
  .kpis{grid-template-columns:repeat(3,1fr)}
  .two-col,.chart-grid,.visual-grid{grid-template-columns:1fr}
  .timeline{grid-template-columns:repeat(3,1fr)}
  .delivery-grid{grid-template-columns:repeat(2,1fr)}
}
@media (max-width:650px){
  .page{width:min(100% - 24px,1180px);padding-top:24px}
  .hero{padding:28px 22px}
  .kpis,.summary-grid,.branch-grid,.delivery-grid{grid-template-columns:1fr}
  .timeline{grid-template-columns:1fr 1fr}
  .flow{grid-template-columns:1fr}
  .flow-step::after{display:none}
  .section-head{display:block}
  .section-copy{text-align:left;margin-top:5px}
}
@media print{
  body{background:#fff}
  .page{width:100%;padding:0}
  .hero,.card,.kpi,.summary{box-shadow:none}
  .section{break-inside:avoid}
}
</style>
</head>
<body>
<main class="page">

<header class="hero">
  <div class="eyebrow">FASTLAYER · WEEKLY REVIEW</div>
  <h1>Query 条件位姿推荐<br>实验演进与交付进展</h1>
  <p class="hero-copy">从“支撑面积最小的位姿”推进到“优先满足用户禁支撑区域，再选择低支撑面积位姿”。本周重点验证了方向交互、Query 排序、候选复核和轻量部署。</p>
  <div class="meta">
    <span class="pill"><i class="dot"></i><b>2026.12.05—12.11</b></span>
    <span class="pill">922 fit / 10 dev / <b>100 test</b></span>
    <span class="pill"><b>598</b> queries · <b>495</b> feasible</span>
    <span class="pill">PointNet + direction-conditioned query head</span>
  </div>
  <div class="scope"><b>指标口径：</b>45° 简化支撑投影面积与 <code>source_only</code> Query 标签，用于模型研发；不等同于 FastLayer/Magics 真实支撑结果。</div>
</header>

<section class="kpis" aria-label="本周关键指标">
  <div class="kpi"><div class="kpi-value">92.7%</div><div class="kpi-label">Top-1 真实可行</div><div class="kpi-note">4 模型均值 · 阈值 0.3</div></div>
  <div class="kpi"><div class="kpi-value">98.2%</div><div class="kpi-label">Top-5 可行覆盖</div><div class="kpi-note">基线 88.5% → +9.7pt</div></div>
  <div class="kpi"><div class="kpi-value">2.1%</div><div class="kpi-label">违规方向误放行</div><div class="kpi-note">基线 10.5% → -8.4pt</div></div>
  <div class="kpi"><div class="kpi-value">27.0 ms</div><div class="kpi-label">256 方向 Query 评分 P50</div><div class="kpi-note">纯模型评分，不含网格采样与复核</div></div>
  <div class="kpi"><div class="kpi-value">47.9%</div><div class="kpi-label">单模型 Top-5 近优率</div><div class="kpi-note">可行率与近优率仍需权衡</div></div>
</section>

<section class="section">
  <div class="section-head">
    <div><div class="section-kicker">PROCESS</div><h2>从网格到推荐结果</h2></div>
    <div class="section-copy">Query 在点云聚合前进入网络；硬约束先决定候选是否可行，再比较支撑面积。</div>
  </div>
  <div class="two-col">
    <div class="card">
      <div class="chart-title">数据流</div>
      <div class="chart-sub">同一套输入同时支持有 Query 与全零 Query 两种推理。</div>
      <div class="flow">
        <div class="flow-step"><strong>零件 Mesh</strong><span>STL/OBJ 与三角面编号</span></div>
        <div class="flow-step"><strong>表面采样</strong><span>4096 × (XYZ+法向)</span></div>
        <div class="flow-step"><strong>条件输入</strong><span>Query mask + 256 方向</span></div>
        <div class="flow-step"><strong>双目标评分</strong><span>面积 score + 违规概率</span></div>
        <div class="flow-step"><strong>可行优先</strong><span>排序 → 几何复核 → Top-K</span></div>
      </div>
      <div class="caption">训练标签离线生成：角度过滤、支撑投影并集、保护面支撑源标签。网格处理不参与反向传播。</div>
    </div>
    <div class="card">
      <div class="chart-title">评分网络</div>
      <div class="chart-sub">方向在逐点特征池化之前参与交互，避免过早损失局部几何。</div>
      <div class="network">
        <div class="network-row">
          <div class="network-box"><b>点特征</b><small>XYZ + normal + query mask</small></div>
          <div class="network-arrow">→</div>
          <div class="network-box"><b>共享 Point Encoder</b><small>逐点局部特征</small></div>
        </div>
        <div class="network-row">
          <div class="network-box alt"><b>候选方向 u</b><small>256 × unit vector</small></div>
          <div class="network-arrow">→</div>
          <div class="network-box"><b>FiLM(u) 逐点调制</b><small>方向相关几何表示</small></div>
        </div>
        <div class="network-row">
          <div class="network-box"><b>Global Max Pool</b><small>方向条件零件表示</small></div>
          <div class="network-arrow">→</div>
          <div class="heads">
            <div class="network-box"><b>Area Head</b><small>支撑面积排序分</small></div>
            <div class="network-box alt"><b>Query Head</b><small>保护面违规概率</small></div>
          </div>
        </div>
      </div>
      <div class="caption">最终分数不是直接面积值；可行性由 Query head 预筛，真实硬约束再由确定性几何检查兜底。</div>
    </div>
  </div>
</section>

<section class="section">
  <div class="section-head">
    <div><div class="section-kicker">MODEL ITERATIONS</div><h2>哪一步真正带来了提升</h2></div>
    <div class="section-copy">本周尝试了多种编码器与条件方式。只有改善头部排序、且成本可接受的方案进入默认链路。</div>
  </div>
  <div class="card">
    <div class="timeline">
      <div class="milestone"><small>BASELINE</small><b>全局池化</b><span>方向参与太晚，Top-10 近优仅 15/100</span></div>
      <div class="milestone"><small>BACKBONE</small><b>逐点方向交互</b><span>方向在池化前 FiLM 调制，Top-5 近优达到 88/100</span></div>
      <div class="milestone"><small>QUERY</small><b>独立违规 Head</b><span>先满足 Query，再比较面积</span></div>
      <div class="milestone"><small>SORT</small><b>Pairwise 损失</b><span>违规方向的误放行明显下降</span></div>
      <div class="milestone"><small>ENSEMBLE</small><b>8192 + 4 模型</b><span>Top-5 可行覆盖达到 98.2%</span></div>
      <div class="milestone"><small>RECHECK</small><b>候选池复核</b><span>网络提名 + 几何验证，提高近优覆盖</span></div>
    </div>
  </div>

  <div class="chart-grid" style="margin-top:16px">
    <div class="card chart-card">
      <h3 class="chart-title">结构演进：面积近优命中</h3>
      <p class="chart-sub">前 K 个方向中，至少一个真实面积不超过 oracle 的 1.10 倍。</p>
      <div id="chart-area-quality" class="chart" aria-label="面积近优命中曲线"></div>
      <div class="legend">
        <span class="legend-item"><i class="legend-swatch" style="background:#93a1ad"></i>全局池化</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#2f6bde"></i>逐点方向交互</span>
      </div>
      <div class="metric-row">
        <div class="metric-chip"><b>3.34× → 1.20×</b><span>Top-1 面积 / oracle 中位数</span></div>
        <div class="metric-chip"><b>5 → 88</b><span>Top-5 近优零件 / 100</span></div>
        <div class="metric-chip"><b>15 → 98</b><span>Top-10 近优零件 / 100</span></div>
      </div>
    </div>

    <div class="card chart-card">
      <h3 class="chart-title">Query 目标权衡</h3>
      <p class="chart-sub">横轴越高越容易找到可行方向；纵轴越高越接近可行条件下的最小面积。</p>
      <div id="chart-tradeoff" class="chart" aria-label="Query 可行率与近优率散点图"></div>
      <div class="caption">4 模型 @0.3 优先保障可行性；Pairwise 8192 @0.5 更偏面积质量。当前没有单一配置同时占优。</div>
    </div>
  </div>

  <div class="chart-grid" style="margin-top:16px">
    <div class="card chart-card">
      <h3 class="chart-title">网络提名 + 几何复核</h3>
      <p class="chart-sub">候选池越大，池内覆盖越高，但需要检查的方向数也快速增加。</p>
      <div id="chart-pool" class="chart" aria-label="候选池覆盖曲线"></div>
      <div class="legend">
        <span class="legend-item"><i class="legend-swatch" style="background:#149669"></i>池内可行覆盖</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#2f6bde"></i>池内含近优方向</span>
      </div>
      <div class="callout">候选池 <b>176</b>：可行覆盖与近优覆盖均为 100%，但平均需要复核 <b>79.2</b> 个方向；必须接入真实支撑接口后验证成本。</div>
    </div>

    <div class="card chart-card">
      <h3 class="chart-title">条件注入的计算代价</h3>
      <p class="chart-sub">4096 点、256 个方向的 Query 评分 P50，单位 ms。</p>
      <div id="chart-latency" class="chart" aria-label="条件注入耗时柱状图"></div>
      <div class="callout">三次注入增加 10.7 ms，但 Top-5 可行覆盖反而低于旧版单次计算；结构复杂不等于结果更好。</div>
    </div>
  </div>
</section>

<section class="section">
  <div class="section-head">
    <div><div class="section-kicker">QUERY EVIDENCE</div><h2>Query 是否真的改变了推荐</h2></div>
    <div class="section-copy">同一模型、同一面积主干，只切换 Query mask。Query 推荐的 Top-1 通过保护面复核，无 Query 的 Top-1 触碰到保护面。</div>
  </div>

  <div class="card">
    <div class="visual-grid">
      <div class="visual-card">
        <img src="%%SHAPE_CASE%%" alt="shape_0223 的 Query 输入、带 Query 推荐和无 Query 推荐三联图">
        <div class="visual-note"><b>代表案例 shape_0223：</b>橙色为保护面；青色为模型预测的支撑源；洋红表示预测支撑源与保护面重叠。带 Query 推荐 0 个违规面，无 Query 推荐有 55 个违规面。</div>
      </div>
      <div>
        <div class="visual-card">
          <img src="%%QUERY_CATALOG%%" alt="6 个零件、4 类 Query 选区总览">
          <div class="visual-note"><b>Query 类型覆盖：</b>单个内部孔/流道、全部孔/流道、最小面积姿态支撑源、256 方向支撑源并集。最后一种用于构造极难或无解 Query。</div>
        </div>
        <div class="callout">Query 输入不是一个抽象文本标签，而是附着在网格面上的点级 mask。零件旋转时，mask 与面索引同步保持。</div>
      </div>
    </div>
  </div>

  <div class="branch-grid" style="margin-top:16px">
    <div class="branch good">
      <h3>本周保留的路线</h3>
      <ul>
        <li>逐点方向交互主干：显著改善头部面积排序。</li>
        <li>独立 Query Head + Pairwise 排序：先满足硬约束。</li>
        <li>4 模型概率均值：提高可行覆盖，降低违规误放行。</li>
        <li>秩融合候选池：为真实支撑引擎复核提供高覆盖提名。</li>
        <li>共享方向编码：多 Query 训练与前向计算减少重复。</li>
      </ul>
    </div>
    <div class="branch bad">
      <h3>本周未胜出的路线</h3>
      <ul>
        <li>本地 Point Transformer：Spearman 0.828，低于 PointNet 0.912。</li>
        <li>官方 PTv3 8192：Spearman 0.736，Top-5 近优仅约 10%。</li>
        <li>三次方向注入：耗时 37.7 ms，可行性未超过默认链路。</li>
        <li>Query-conditioned Area Head：近优覆盖低约 1.2–2.4pt。</li>
        <li>新增 Seed 与二次方向注入：稳定性和速度有改善，但未超过默认集成。</li>
      </ul>
    </div>
  </div>
</section>

<section class="section">
  <div class="section-head">
    <div><div class="section-kicker">DELIVERY</div><h2>轻量部署适配</h2></div>
    <div class="section-copy">模型评分链路已经导出为 ONNX 和 Windows CLI；目标电脑上的安全软件兼容仍需原生验收。</div>
  </div>
  <div class="card">
    <div class="delivery-grid">
      <div class="delivery-item"><b>ONNX 模型</b><span class="status ok">已生成</span><div class="caption">约 4.9 MB，固定归一化与 256 个候选方向。</div></div>
      <div class="delivery-item"><b>CLI 接口</b><span class="status ok">已生成</span><div class="caption">读取 Mesh、Query、模型并写出 <code>result.json</code>。</div></div>
      <div class="delivery-item"><b>冒烟流程</b><span class="status ok">Wine 通过</span><div class="caption">空 Query、有 Query、中文路径和无解状态已覆盖。</div></div>
      <div class="delivery-item"><b>公司电脑</b><span class="status todo">待验证</span><div class="caption">绿盾 DLL 注入与 PyInstaller 存在兼容冲突，需在目标机复测。</div></div>
    </div>
    <div class="callout"><b>交付边界：</b>网络只做候选提名与面积预估；FastLayer 仍需执行碰撞、切层、真实支撑和工艺约束复核。</div>
  </div>
</section>

<section class="section">
  <div class="summary-grid">
    <article class="summary">
      <h3>进展</h3>
      <ul>
        <li>建立 Query 条件推荐训练、评估、可视化和候选复核链路。</li>
        <li>4 模型集成把 Top-1/Top-5 可行率提高到 92.7%/98.2%。</li>
        <li>完成 ONNX 导出、CLI 包装、结果协议和冒烟验证。</li>
      </ul>
    </article>
    <article class="summary problem">
      <h3>问题</h3>
      <ul>
        <li>纯网络 Top-5 面积近优最高约 48%，头部面积质量仍不足。</li>
        <li>候选池提高覆盖率，但平均几何复核 79 个方向，端到端成本未验证。</li>
        <li>标签仍是合成 45° 支撑；真实落点、穿越、碰撞和 Magics 结果尚未接入。</li>
      </ul>
    </article>
    <article class="summary plan">
      <h3>计划</h3>
      <ul>
        <li>接入真实支撑引擎，对候选池批量复核并按真实面积重排。</li>
        <li>校准 Query 可行性与面积质量，减少需要复核的候选数。</li>
        <li>完成原生 Windows 验收、接口兼容检查和完整回归测试。</li>
      </ul>
    </article>
  </div>
</section>

<footer class="footer">
  数据来源：<code>reports/query_*_2026-12-10</code>、<code>reports/pointnet_multistage_query_2026-12-10.md</code>、<code>reports/query_v2_selected_blender_2026-12-06</code>、<code>artifacts/shape0223_weekly_rerender</code>。<br>
  本文件为离线单文件报告；图片已内嵌，图表由本地脚本绘制。
</footer>
</main>

<script>
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const C = {
    text:"#17202a", muted:"#66737f", grid:"#e7ecef", axis:"#c9d2da",
    blue:"#2f6bde", green:"#149669", orange:"#d98317", gray:"#93a1ad"
  };
  const el = (tag, attrs = {}, parent = null) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k,v]) => node.setAttribute(k,v));
    if (parent) parent.appendChild(node);
    return node;
  };
  const fmt = (v, digits = 0) => Number(v).toFixed(digits).replace(/\.0+$/,"");

  function frame(container, height, margins) {
    const width = 760;
    const svg = el("svg", {viewBox:`0 0 ${width} ${height}`, role:"img"}, container);
    const plot = {
      x0:margins.left, y0:margins.top,
      x1:width-margins.right, y1:height-margins.bottom
    };
    return {svg, width, height, plot};
  }

  function axes(svg, plot, config) {
    const {xMin,xMax,yMin,yMax,xTicks,yTicks,yLabel} = config;
    for (let i=0;i<=yTicks;i++) {
      const value = yMin + (yMax-yMin)*i/yTicks;
      const y = plot.y1 - (plot.y1-plot.y0)*i/yTicks;
      el("line",{x1:plot.x0,y1:y,x2:plot.x1,y2:y,stroke:C.grid,"stroke-width":1},svg);
      const t = el("text",{x:plot.x0-10,y:y+4,"text-anchor":"end",fill:C.muted,"font-size":11},svg);
      t.textContent = fmt(value, Number.isInteger(value) ? 0 : 1);
    }
    el("line",{x1:plot.x0,y1:plot.y0,x2:plot.x0,y2:plot.y1,stroke:C.axis},svg);
    el("line",{x1:plot.x0,y1:plot.y1,x2:plot.x1,y2:plot.y1,stroke:C.axis},svg);
    const label = el("text",{x:plot.x0,y:14,fill:C.muted,"font-size":11},svg);
    label.textContent = yLabel || "";
  }

  function xScale(value, xMin, xMax, plot) {
    return plot.x0 + (value-xMin)/(xMax-xMin)*(plot.x1-plot.x0);
  }
  function yScale(value, yMin, yMax, plot) {
    return plot.y1 - (value-yMin)/(yMax-yMin)*(plot.y1-plot.y0);
  }
  function linePath(values, config, plot) {
    return values.map((v,i) => {
      const x = xScale(i,0,values.length-1,plot);
      const y = yScale(v,config.yMin,config.yMax,plot);
      return `${i?"L":"M"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
  }

  function lineChart(id, config) {
    const box = document.getElementById(id);
    const {svg,plot} = frame(box,300,{left:52,right:18,top:30,bottom:40});
    axes(svg,plot,config);
    config.labels.forEach((label,i) => {
      const x = xScale(i,0,config.labels.length-1,plot);
      const t = el("text",{x,y:plot.y1+24,"text-anchor":"middle",fill:C.muted,"font-size":11},svg);
      t.textContent = label;
    });
    config.series.forEach(series => {
      if (series.fill) {
        const base = `${linePath(series.values,config,plot)} L${plot.x1},${plot.y1} L${plot.x0},${plot.y1} Z`;
        el("path",{d:base,fill:series.color,"fill-opacity":.08},svg);
      }
      el("path",{d:linePath(series.values,config,plot),fill:"none",stroke:series.color,"stroke-width":2.5,"stroke-linecap":"round","stroke-linejoin":"round"},svg);
      series.values.forEach((v,i) => {
        const x = xScale(i,0,series.values.length-1,plot);
        const y = yScale(v,config.yMin,config.yMax,plot);
        const circle = el("circle",{cx:x,cy:y,r:4,fill:"#fff",stroke:series.color,"stroke-width":2.5},svg);
        const title = el("title",{},circle);
        title.textContent = `${series.name} · ${config.labels[i]}：${fmt(v,config.digits ?? 1)}${config.unit || ""}`;
      });
    });
  }

  function scatterChart(id, points) {
    const box = document.getElementById(id);
    const {svg,plot} = frame(box,300,{left:52,right:22,top:30,bottom:42});
    const config = {xMin:65,xMax:100,yMin:20,yMax:55,xTicks:5,yTicks:7,yLabel:"Top-5 可行且近优 ≤10%（%）"};
    axes(svg,plot,config);
    const ideal = el("rect",{
      x:xScale(88,65,100,plot), y:yScale(55,20,55,plot),
      width:plot.x1-xScale(88,65,100,plot), height:yScale(38,20,55,plot)-plot.y0,
      fill:C.green,"fill-opacity":.045
    },svg);
    const idealText = el("text",{x:plot.x1-8,y:plot.y0+15,"text-anchor":"end",fill:C.green,"font-size":10,"font-weight":700},svg);
    idealText.textContent = "理想区域 ↗";
    for (const p of points) {
      const x = xScale(p.x,65,100,plot);
      const y = yScale(p.y,20,55,plot);
      const g = el("circle",{cx:x,cy:y,r:p.r || 6,fill:p.color,opacity:.9,stroke:"#fff","stroke-width":2},svg);
      const title = el("title",{},g);
      title.textContent = `${p.label}\nTop-1 可行 ${fmt(p.top1,1)}% · Top-5 可行 ${fmt(p.x,1)}% · Top-5 近优 ${fmt(p.y,1)}%`;
      const label = el("text",{x:x+8,y:y-8,fill:C.text,"font-size":9.3,"font-weight":600},svg);
      label.textContent = p.short;
    }
    const xt = el("text",{x:(plot.x0+plot.x1)/2,y:plot.y1+28,"text-anchor":"middle",fill:C.muted,"font-size":11},svg);
    xt.textContent = "Top-5 可行覆盖（%）";
  }

  function barChart(id, labels, values) {
    const box = document.getElementById(id);
    const {svg,plot} = frame(box,300,{left:52,right:18,top:30,bottom:42});
    const yMin=0,yMax=45;
    axes(svg,plot,{xMin:0,xMax:labels.length-1,yMin,yMax,xTicks:0,yTicks:9,yLabel:"P50（ms）"});
    const slot=(plot.x1-plot.x0)/labels.length;
    labels.forEach((label,i) => {
      const value=values[i];
      const barW=Math.min(96,slot*.52);
      const x=plot.x0+slot*i+(slot-barW)/2;
      const y=yScale(value,yMin,yMax,plot);
      const color=i===values.length-1?C.orange:(i===0?C.gray:C.blue);
      const rect=el("rect",{x,y,width:barW,height:plot.y1-y,rx:7,fill:color,opacity:.9},svg);
      const title=el("title",{},rect);
      title.textContent=`${label}: ${value} ms`;
      const vt=el("text",{x:x+barW/2,y:y-8,"text-anchor":"middle",fill:C.text,"font-size":11,"font-weight":700},svg);
      vt.textContent=`${value}`;
      const lt=el("text",{x:x+barW/2,y:plot.y1+20,"text-anchor":"middle",fill:C.muted,"font-size":10.5},svg);
      lt.textContent=label;
    });
  }

  lineChart("chart-area-quality",{
    labels:["Top-1","Top-5","Top-10"], yMin:0,yMax:100,yTicks:5,yLabel:"面积误差 ≤10% 命中（%）",
    series:[
      {name:"全局池化",color:C.gray,values:[2,5,15]},
      {name:"逐点方向交互",color:C.blue,values:[42,88,98],fill:true}
    ]
  });

  scatterChart("chart-tradeoff",[
    {label:"旧 BCE 4096 @0.5",short:"BCE",x:88.5,y:31.9,top1:74.5,color:C.gray,r:7},
    {label:"Pairwise 4096 @0.3",short:"P4096",x:97.4,y:26.5,top1:89.5,color:C.blue,r:7},
    {label:"Pairwise 8192 @0.5",short:"P8192",x:88.9,y:47.9,top1:69.1,color:C.orange,r:8},
    {label:"4 模型均值 @0.3",short:"ENS .3",x:98.2,y:29.9,top1:92.7,color:C.green,r:9},
    {label:"4 模型均值 @0.5",short:"ENS .5",x:88.9,y:41.6,top1:74.7,color:C.orange,r:7}
  ]);

  lineChart("chart-pool",{
    labels:["32","48","64","80","96","112","128","160","176"], yMin:60,yMax:102,yTicks:6,yLabel:"覆盖（%）",
    series:[
      {name:"池内可行覆盖",color:C.green,values:[91.3,94.1,95.6,96.8,97.0,98.4,99.6,99.8,100],fill:true},
      {name:"池内含近优方向",color:C.blue,values:[74.9,85.3,90.3,93.3,94.6,96.4,97.8,99.6,100],fill:true}
    ]
  });

  barChart("chart-latency",["旧版单次","单次联合","三次注入"],[27.0,28.6,37.7]);
})();
</script>
</body>
</html>
"""


def main() -> None:
    replacements = {
        "%%SHAPE_CASE%%": image_data_uri(SHAPE_CASE, max_width=1800, quality=82),
        "%%QUERY_CATALOG%%": image_data_uri(QUERY_CATALOG, max_width=1250, quality=80),
    }
    html_text = HTML_TEMPLATE
    for marker, value in replacements.items():
        html_text = html_text.replace(marker, value)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html_text, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024 / 1024:.2f} MiB)")


if __name__ == "__main__":
    main()
