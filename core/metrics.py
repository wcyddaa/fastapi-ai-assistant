"""轻量指标采集（Prometheus 文本格式，无第三方依赖）

目的：让"AI 质量与成本"可观测——这是 P0/P1 里最容易漏掉的一环。
指标口径：
  starbase_http_requests_total{route,status}     请求数与状态
  starbase_http_request_duration_ms{route}       延迟（直方图用 sum/count 近似）
  starbase_llm_calls_total{agent,result}         LLM 调用次数与成败
  starbase_retrieval_hits_total{agent}           检索命中/未命中
  starbase_guardrail_blocks_total{type}          护栏拦截次数
"""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from typing import Dict

_lock = threading.Lock()
_http_requests: Counter = Counter()          # (route, status) -> count
_http_duration_sum: Dict[str, float] = defaultdict(float)
_http_duration_count: Counter = Counter()
_llm_calls: Counter = Counter()               # (agent, result) -> count
_retrieval: Counter = Counter()               # agent -> hits
_guardrails: Counter = Counter()
_degraded: Counter = Counter()              # type -> count


def observe_http(route: str, status: int, duration_ms: float) -> None:
    with _lock:
        _http_requests[(route, str(status))] += 1
        _http_duration_sum[route] += duration_ms
        _http_duration_count[route] += 1


def observe_llm(agent: str, ok: bool) -> None:
    with _lock:
        _llm_calls[(agent, "ok" if ok else "error")] += 1


def observe_retrieval(agent: str, hit: bool) -> None:
    with _lock:
        if hit:
            _retrieval[agent] += 1


def observe_guardrail(kind: str) -> None:
    with _lock:
        _guardrails[kind] += 1


def observe_degraded(reason: str) -> None:
    """记录降级/失败原因（R7 观测：检索异常、缺引用、重排降级等）"""
    with _lock:
        _degraded[reason] += 1


def render_prometheus() -> str:
    lines = [
        "# HELP starbase_http_requests_total HTTP requests by route/status",
        "# TYPE starbase_http_requests_total counter",
    ]
    for (route, status), count in sorted(_http_requests.items()):
        lines.append(f'starbase_http_requests_total{{route="{route}",status="{status}"}} {count}')

    lines += ["# HELP starbase_http_request_duration_ms_sum Total duration in ms",
              "# TYPE starbase_http_request_duration_ms_sum counter"]
    for route, total in sorted(_http_duration_sum.items()):
        lines.append(f'starbase_http_request_duration_ms_sum{{route="{route}"}} {round(total, 2)}')

    lines += ["# HELP starbase_http_request_duration_ms_count Request count for duration",
              "# TYPE starbase_http_request_duration_ms_count counter"]
    for route, count in sorted(_http_duration_count.items()):
        lines.append(f'starbase_http_request_duration_ms_count{{route="{route}"}} {count}')

    lines += ["# HELP starbase_llm_calls_total LLM calls by agent/result",
              "# TYPE starbase_llm_calls_total counter"]
    for (agent, result), count in sorted(_llm_calls.items()):
        lines.append(f'starbase_llm_calls_total{{agent="{agent}",result="{result}"}} {count}')

    lines += ["# HELP starbase_retrieval_hits_total Retrieval hits by agent",
              "# TYPE starbase_retrieval_hits_total counter"]
    for agent, count in sorted(_retrieval.items()):
        lines.append(f'starbase_retrieval_hits_total{{agent="{agent}"}} {count}')

    lines += ["# HELP starbase_guardrail_blocks_total Guardrail blocks by type",
              "# TYPE starbase_guardrail_blocks_total counter"]
    for kind, count in sorted(_guardrails.items()):
        lines.append(f'starbase_guardrail_blocks_total{{type="{kind}"}} {count}')

    lines += ["# HELP starbase_degraded_total Degraded reasons",
              "# TYPE starbase_degraded_total counter"]
    for reason, count in sorted(_degraded.items()):
        lines.append(f'starbase_degraded_total{{reason="{reason}"}} {count}')

    return "\n".join(lines) + "\n"
