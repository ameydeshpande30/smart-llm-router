"""HTML dashboard rendering and LiteLLM proxy route registration."""

from __future__ import annotations

import html
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from llm_router.logs import get_records

_SVG_WIDTH = 720
_SVG_BASE_HEIGHT = 420
_SVG_LEFT_PAD = 220
_SVG_TOP_PAD = 40
_SVG_ROW_HEIGHT = 60
_SVG_BAR_MAX = 420


@dataclass
class ModelStats:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latencies: list[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.latencies is None:
            self.latencies = []

    @property
    def avg_latency_ms(self) -> float:
        return sum(self.latencies) / len(self.latencies) if self.latencies else 0.0


def _bar_svg(
    title: str,
    metric_label: str,
    values: list[tuple[str, float]],
    formatter: Callable[[float], str],
) -> str:
    height = _SVG_BASE_HEIGHT
    max_value = max((value for _, value in values), default=1)

    needed = _SVG_TOP_PAD + len(values) * _SVG_ROW_HEIGHT + 40
    if needed > height:
        height = needed

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_SVG_WIDTH}" height="{height}" viewBox="0 0 {_SVG_WIDTH} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff" />',
        f'<text x="24" y="30" font-family="Arial, sans-serif" font-size="22" fill="#111111">{title}</text>',
    ]

    if not values:
        parts.append('<text x="24" y="80" font-family="Arial, sans-serif" font-size="16" fill="#555555">No request logs found.</text>')
        parts.append("</svg>")
        return "".join(parts)

    for index, (label, value) in enumerate(values):
        y = _SVG_TOP_PAD + index * _SVG_ROW_HEIGHT
        bar_width = int((value / max_value) * _SVG_BAR_MAX) if max_value else 0
        parts.append(f'<text x="24" y="{y + 22}" font-family="Arial, sans-serif" font-size="13" fill="#222222">{html.escape(label)}</text>')
        parts.append(f'<rect x="{_SVG_LEFT_PAD}" y="{y}" width="{bar_width}" height="28" rx="4" fill="#1f77b4" />')
        parts.append(f'<text x="{_SVG_LEFT_PAD + bar_width + 10}" y="{y + 20}" font-family="Arial, sans-serif" font-size="13" fill="#222222">{formatter(value)} {metric_label}</text>')

    parts.append("</svg>")
    return "".join(parts)


def _aggregate(records: list[dict[str, Any]]):
    stats: defaultdict[str, ModelStats] = defaultdict(ModelStats)

    for record in records:
        model = record["model"]
        bucket = stats[model]
        bucket.requests += 1
        bucket.prompt_tokens += int(record.get("prompt_tokens") or 0)
        bucket.completion_tokens += int(record.get("completion_tokens") or 0)
        bucket.total_tokens += int(record.get("total_tokens") or 0)
        cost = record.get("cost_usd")
        if isinstance(cost, (int, float)):
            bucket.cost_usd += float(cost)
        latency = record.get("response_time_ms")
        if isinstance(latency, (int, float)):
            bucket.latencies.append(float(latency))

    recent = list(reversed(records[-20:]))
    return stats, recent


def _fmt_cost(value: float | None) -> str:
    if value is None or value == 0:
        return "—"
    if value < 0.01:
        return f"${value:.6f}"
    return f"${value:.4f}"


def _fmt_int(value: int) -> str:
    return f"{value:,}"


def _render_html(
    stats: dict[str, ModelStats],
    recent: list[dict[str, Any]],
    count_svg: str,
    latency_svg: str,
    token_svg: str,
    cost_svg: str,
) -> str:
    rows: list[str] = []
    for record in recent:
        status = record.get("status", "")
        error = record.get("error") or ""
        status_cell = (
            f'<td style="color:#c0392b;font-weight:bold">{html.escape(status)}</td>'
            if status == "error"
            else f"<td>{html.escape(status)}</td>"
        )
        error_cell = (
            f'<td style="color:#c0392b;font-size:12px">{html.escape(str(error))}</td>'
            if error
            else "<td></td>"
        )
        cost_cell_value = record.get("cost_usd")
        rows.append(
            "<tr>"
            f"<td>{html.escape(record.get('timestamp', ''))}</td>"
            f"<td>{html.escape(record.get('model', ''))}</td>"
            f"<td>{html.escape(record.get('decider_model', ''))}</td>"
            f"<td>{html.escape(record.get('backend', ''))}</td>"
            f"{status_cell}"
            f"<td>{record.get('response_time_ms', '')}</td>"
            f"<td>{_fmt_int(int(record.get('prompt_tokens') or 0))}</td>"
            f"<td>{_fmt_int(int(record.get('completion_tokens') or 0))}</td>"
            f"<td>{_fmt_int(int(record.get('total_tokens') or 0))}</td>"
            f"<td>{_fmt_cost(cost_cell_value if isinstance(cost_cell_value, (int, float)) else None)}</td>"
            f"<td>{html.escape(str(record.get('input_preview', '')))}</td>"
            f"{error_cell}"
            "</tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="12">No requests yet.</td></tr>')

    # Summary table by model
    sorted_models = sorted(stats.items(), key=lambda kv: kv[1].requests, reverse=True)
    summary_rows: list[str] = []
    totals = ModelStats()
    for model, s in sorted_models:
        totals.requests += s.requests
        totals.prompt_tokens += s.prompt_tokens
        totals.completion_tokens += s.completion_tokens
        totals.total_tokens += s.total_tokens
        totals.cost_usd += s.cost_usd
        summary_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(model)}</strong></td>"
            f"<td>{s.requests}</td>"
            f"<td>{_fmt_int(s.prompt_tokens)}</td>"
            f"<td>{_fmt_int(s.completion_tokens)}</td>"
            f"<td>{_fmt_int(s.total_tokens)}</td>"
            f"<td>{_fmt_cost(s.cost_usd if s.cost_usd else None)}</td>"
            f"<td>{s.avg_latency_ms:.2f} ms</td>"
            "</tr>"
        )
    if not summary_rows:
        summary_rows.append('<tr><td colspan="7">No requests yet.</td></tr>')
    else:
        summary_rows.append(
            "<tr style='background:#f3f7ff;font-weight:bold'>"
            "<td>TOTAL</td>"
            f"<td>{totals.requests}</td>"
            f"<td>{_fmt_int(totals.prompt_tokens)}</td>"
            f"<td>{_fmt_int(totals.completion_tokens)}</td>"
            f"<td>{_fmt_int(totals.total_tokens)}</td>"
            f"<td>{_fmt_cost(totals.cost_usd if totals.cost_usd else None)}</td>"
            "<td></td>"
            "</tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Router Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1a1a1a; background: #f7f9fc; }}
    h1, h2 {{ margin-bottom: 12px; }}
    .panel {{ background: #ffffff; border: 1px solid #d9e2f1; border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
    .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
    @media (max-width: 900px) {{ .charts {{ grid-template-columns: 1fr; }} }}
    svg {{ max-width: 100%; border: 1px solid #e4e9f2; border-radius: 8px; background: #ffffff; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #e4e9f2; text-align: left; padding: 10px 8px; vertical-align: top; }}
    th {{ background: #eef4ff; }}
    .refresh {{ font-size: 13px; color: #888; margin-left: 14px; font-weight: normal; }}
    .note {{ font-size: 12px; color: #888; }}
  </style>
  <script>
    let t = 10;
    function tick() {{
      document.getElementById('cd').textContent = t + 's';
      if (t-- <= 0) location.reload();
      setTimeout(tick, 1000);
    }}
    window.onload = tick;
  </script>
</head>
<body>
  <h1>Router Dashboard <span class="refresh">auto-refresh in <span id="cd">10s</span></span></h1>

  <div class="panel">
    <h2>Per-Model Summary</h2>
    <table>
      <thead>
        <tr>
          <th>Model</th><th>Requests</th><th>Prompt tokens</th>
          <th>Completion tokens</th><th>Total tokens</th>
          <th>Cost (USD)</th><th>Avg latency</th>
        </tr>
      </thead>
      <tbody>{''.join(summary_rows)}</tbody>
    </table>
    <p class="note">Cost is computed by LiteLLM's pricing tables. Models without a registered price show "—".</p>
  </div>

  <div class="charts">
    <div class="panel"><h2>Requests by Model</h2>{count_svg}</div>
    <div class="panel"><h2>Avg Response Time by Model</h2>{latency_svg}</div>
    <div class="panel"><h2>Total Tokens by Model</h2>{token_svg}</div>
    <div class="panel"><h2>Total Cost by Model</h2>{cost_svg}</div>
  </div>

  <div class="panel">
    <h2>Recent Requests</h2>
    <table>
      <thead>
        <tr>
          <th>Timestamp</th><th>Model</th><th>Decider</th><th>Backend</th>
          <th>Status</th><th>Resp ms</th>
          <th>Prompt tok</th><th>Compl tok</th><th>Total tok</th>
          <th>Cost</th>
          <th>Input Preview</th><th>Error</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
</body>
</html>
"""


def render_dashboard() -> str:
    """Build the dashboard HTML from the in-memory log store."""
    records = get_records()
    stats, recent = _aggregate(records)

    by_requests = sorted(stats.items(), key=lambda kv: kv[1].requests, reverse=True)
    by_latency = sorted(stats.items(), key=lambda kv: kv[1].avg_latency_ms, reverse=True)
    by_tokens = sorted(stats.items(), key=lambda kv: kv[1].total_tokens, reverse=True)
    by_cost = sorted(stats.items(), key=lambda kv: kv[1].cost_usd, reverse=True)

    count_svg = _bar_svg(
        "Requests by Model",
        "requests",
        [(m, float(s.requests)) for m, s in by_requests],
        lambda v: str(int(v)),
    )
    latency_svg = _bar_svg(
        "Avg Response Time by Model",
        "ms",
        [(m, s.avg_latency_ms) for m, s in by_latency],
        lambda v: f"{v:.2f}",
    )
    token_svg = _bar_svg(
        "Total Tokens by Model",
        "tokens",
        [(m, float(s.total_tokens)) for m, s in by_tokens],
        lambda v: _fmt_int(int(v)),
    )
    cost_svg = _bar_svg(
        "Total Cost by Model",
        "USD",
        [(m, s.cost_usd) for m, s in by_cost if s.cost_usd > 0],
        lambda v: _fmt_cost(v),
    )
    return _render_html(stats, recent, count_svg, latency_svg, token_svg, cost_svg)


_REGISTERED = False


def register_routes() -> None:
    """Attach dashboard routes to the running LiteLLM proxy. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return

    from fastapi.responses import HTMLResponse
    from litellm.proxy.proxy_server import app

    @app.get("/router-dashboard", include_in_schema=False, response_model=None)
    def router_dashboard() -> HTMLResponse:
        return HTMLResponse(render_dashboard())

    @app.get("/router-dashboard/refresh", include_in_schema=False)
    def refresh_router_dashboard() -> dict[str, str]:
        return {"status": "ok", "dashboard": "/router-dashboard"}

    _REGISTERED = True

