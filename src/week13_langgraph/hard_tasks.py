"""
hard_tasks.py - 13e / 13f 共用的 8 道多步变更影响题(httpx 0.29.0)

12a 的 12 道题在 13a 的 10 个模型配置上都是 12/12, 分不出设计的好坏。这里每道题都要多步、多处证据:
三跳影响、两处改动合并、调用链、确认 vs 推测的差、代码 + 文档、动态调用、推测边里的误报。
标准答案从调用图实时算出来(和工具结果一致)。

判分: keywords 里每一项都要出现在回答里; 一项是 tuple 时, 出现其中任意一个即可; ordered=True 时还要求按顺序出现;
和 12a 一样, 一次工具都没调用的回答直接判错。
"""

from week12_agent_mcp import codebase_tools as ct


def _short(q: str) -> str:
    """httpx._client.Client.request -> request; a constructor -> its class name (models often write "X 的构造函数")."""
    parts = q.split(".")
    return parts[-2] if parts[-1] == "__init__" else parts[-1]


def _impact(q, depth=2, inferred=False) -> set[str]:
    hops = ct.get_impact(q, depth=depth, include_inferred=inferred)["affected_by_hop"]
    return {name for names in hops.values() for name in names}


def build_hard_tasks() -> list[dict]:
    redirect = _impact("httpx._client.BaseClient._redirect_url", depth=3)
    union = _impact("httpx._client.BaseClient._merge_headers") | _impact(
        "httpx._client.BaseClient._build_redirect_request"
    )
    auth_conf = _impact("httpx._client.Client._send_handling_auth")
    auth_inf = _impact("httpx._client.Client._send_handling_auth", inferred=True)
    ssl = _impact("httpx._config.create_ssl_context")
    transport = _impact("httpx._transports.default.HTTPTransport.__init__")
    return [
        {
            "id": "h01",
            "kind": "impact_3hop",
            "question": "如果修改 BaseClient._redirect_url, 三跳以内哪些方法会受影响(只算静态分析确认的调用)? 按跳数列出, 同步和异步都要。",
            "keywords": sorted({_short(q) for q in redirect}) + ["AsyncClient"],
        },
        {
            "id": "h02",
            "kind": "impact_union",
            "question": "我要同时修改 BaseClient._merge_headers 和 BaseClient._build_redirect_request。两跳以内(只算确认的), 合起来会影响哪些方法? 去重后列出。",
            "keywords": sorted({_short(q) for q in union}) + ["AsyncClient"],
        },
        {
            "id": "h03",
            "kind": "call_chain",
            "question": "同步的 Client.get 发出请求时, 一路调用到 Client._send_single_request, 中间依次经过哪些方法? 按调用顺序列出完整的链。",
            "keywords": [
                "request",
                "send",
                "_send_handling_auth",
                "_send_handling_redirects",
                "_send_single_request",
            ],
            "ordered": True,
        },
        {
            "id": "h04",
            "kind": "confirmed_vs_inferred",
            "question": "修改 Client._send_handling_auth: 两跳以内只算确认的调用会影响哪些方法? 把推测的(inferred)调用也算上, 又多出哪些?",
            "keywords": sorted({_short(q) for q in auth_conf})
            + sorted({_short(q) for q in auth_inf - auth_conf}),
            "extra": sorted(auth_inf - auth_conf),
        },
        {
            "id": "h05",
            "kind": "impact+docs",
            "question": "修改 httpx 的 create_ssl_context 后, 两跳以内(只算确认的)哪些方法受影响? 另外, 文档里 Client 的 verify 参数除了 True 还可以传什么?",
            "keywords": sorted({_short(q) for q in ssl})
            + [("SSLContext", "ssl_context", "ssl.create_default_context"), "False"],
        },
        {
            "id": "h06",
            "kind": "dynamic",
            "question": "Client._send_single_request 里有哪些调用是推测的(inferred), 不是静态分析确认的? 分别说明为什么静态分析确定不了目标。",
            "keywords": ["handle_request", "extract_cookies"],
        },
        {
            "id": "h07",
            "kind": "false_positive",
            "question": "URL.join 被哪些地方调用? 调用图里推测的调用者很多, 哪些是真的在调用 httpx 的 URL.join, 哪些是误报?",
            "keywords": ["_redirect_url", ("str", "字符串", "bytes")],
        },
        {
            "id": "h08",
            "kind": "impact+docs",
            "question": "HTTPTransport 的构造函数被改了, 两跳以内(只算确认的)哪些方法会受影响? 文档里怎么通过自己创建 transport 来开启连接重试?",
            "keywords": sorted({_short(q) for q in transport})
            + [("__init__", "构造"), "retries"],
        },
    ]


def grade_hard(task: dict, answer: str, n_tool_calls: int) -> bool:
    if n_tool_calls == 0:
        return False
    text = answer.lower()
    positions = []
    for k in task["keywords"]:
        options = k if isinstance(k, tuple) else (k,)
        found = [text.find(o.lower()) for o in options if o.lower() in text]
        if not found:
            return False
        positions.append(min(found))
    if task.get("ordered"):
        last = -1
        for k in task["keywords"]:
            # the first occurrence after the previous keyword, so "send" inside "_send_handling_auth" does not count twice
            idx = text.find(k.lower(), last + 1)
            if idx < 0:
                return False
            last = idx
    return True


def missing_keywords(task: dict, answer: str) -> list:
    text = answer.lower()
    return [
        k
        for k in task["keywords"]
        if not any(o.lower() in text for o in (k if isinstance(k, tuple) else (k,)))
    ]
