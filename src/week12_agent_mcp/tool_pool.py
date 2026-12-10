"""
tool_pool.py - 12g 用的大工具池: 代码库的 6 个真工具 + 一批"公司里其他系统"的干扰工具(只有定义, 不执行)

干扰工具按 系统 x 动作 组合生成(Jira / Confluence / Gerrit / Jenkins / Kubernetes ...), 其中几个和代码库工具名字、用途相近
(search_confluence_pages vs search_docs, search_gerrit_code vs find_symbol), 专门制造混淆。
build_pool(size, seed) 返回固定顺序的 size 个工具, 题目需要的工具一定在里面。
"""

import random

from pydantic import BaseModel, ConfigDict, Field, create_model

from week12_agent_mcp.codebase_tools import TOOLS

SYSTEMS = {
    "jira": ("Jira", "issue"),
    "confluence": ("Confluence", "page"),
    "gerrit": ("Gerrit", "change"),
    "jenkins": ("Jenkins", "build"),
    "kubernetes": ("Kubernetes", "pod"),
    "grafana": ("Grafana", "dashboard"),
    "sentry": ("Sentry", "error event"),
    "slack": ("Slack", "message"),
    "calendar": ("the team calendar", "meeting"),
    "email": ("Outlook", "email"),
    "hr": ("the HR system", "leave request"),
    "finance": ("the finance system", "expense claim"),
    "crm": ("the CRM", "customer account"),
    "artifactory": ("Artifactory", "artifact"),
    "sonar": ("SonarQube", "code quality issue"),
    "pagerduty": ("PagerDuty", "incident"),
    "s3": ("the S3 bucket", "object"),
    "postgres": ("the reporting database", "table row"),
    "redis": ("the cache cluster", "cache key"),
    "vault": ("Vault", "secret"),
    "github": ("GitHub", "pull request"),
    "datadog": ("Datadog", "monitor"),
}
ACTIONS = {
    "search": ("search_{sys}_{obj}s", "Search {obj}s in {name} by keyword."),
    "get": ("get_{sys}_{obj}", "Get one {obj} from {name} by its id."),
    "list": ("list_{sys}_{obj}s", "List recent {obj}s in {name}."),
    "create": ("create_{sys}_{obj}", "Create a new {obj} in {name}."),
    "update": ("update_{sys}_{obj}", "Update fields of an existing {obj} in {name}."),
    "delete": ("delete_{sys}_{obj}", "Delete an {obj} from {name}."),
}
CONFUSERS = {
    "search_gerrit_code": "Full-text search over source code in Gerrit repositories (returns file paths and matching lines).",
    "search_wiki_docs": "Search the internal engineering wiki for how-to articles and design notes.",
    "get_service_dependencies": "List which internal services depend on a given service (service-level dependency map).",
    "find_code_owner": "Find the owning team and reviewers for a file path.",
    "get_build_log": "Get the console log of a Jenkins build by job name and build number.",
}


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _generic_args(name: str) -> type[BaseModel]:
    if name.startswith(("search_", "find_")):
        return create_model(
            f"{name}_args",
            __base__=_Args,
            query=(str, Field(description="search keywords")),
        )
    if name.startswith("list_"):
        return create_model(
            f"{name}_args",
            __base__=_Args,
            limit=(int, Field(10, description="max items")),
        )
    if name.startswith("create_"):
        return create_model(
            f"{name}_args",
            __base__=_Args,
            title=(str, Field(description="title")),
            body=(str, Field("", description="details")),
        )
    return create_model(
        f"{name}_args", __base__=_Args, id=(str, Field(description="item id or name"))
    )


def distractors() -> dict[str, tuple[type[BaseModel], str]]:
    pool = {}
    for sys_key, (name, obj) in SYSTEMS.items():
        slug = obj.replace(" ", "_")
        for template, desc in ACTIONS.values():
            tool = template.format(sys=sys_key, obj=slug)
            pool[tool] = (_generic_args(tool), desc.format(obj=obj, name=name))
    for tool, desc in CONFUSERS.items():
        pool[tool] = (_generic_args(tool), desc)
    return pool


def all_tools() -> dict[str, tuple[type[BaseModel], str]]:
    return {**{n: (args, d) for n, (_, args, d) in TOOLS.items()}, **distractors()}


def build_pool(size: int, required: list[str], seed: int = 12) -> list[str]:
    """`size` tool names in a fixed shuffled order; all codebase tools and every required tool are included."""
    tools = all_tools()
    must = list(dict.fromkeys([*TOOLS, *required]))
    rest = [n for n in tools if n not in must]
    rng = random.Random(seed)
    rng.shuffle(rest)
    names = must + rest[: max(0, size - len(must))]
    rng.shuffle(names)
    return names
