"""
第2周 - 第5节 - 任务1: 用 Jinja2 把 prompt 写成模板

基于 04a 扩展: 04a 的意图分类 prompt 是代码里的 f-string, 这里把它改写成 src/prompts/ 下的模板文件。

=== 本任务完成后你需要掌握的 ===

1. 为什么不用 f-string:
   - f-string 把 prompt 和代码混在一起: 改一个字要改 Python 文件, 非开发人员看不懂也改不了
   - 没有条件和循环: "有 context 才渲染 <context> 块""few-shot 示例有几条就展开几轮"要在代码里手拼
   - 模板文件可以单独 review、单独做版本对比(v1 vs v2)、单独做快照测试(05b)

2. Jinja2 的几个关键用法(都在 src/prompts/classification/intent.v1.j2 / v2.j2 里):
   - 变量: {{ text }}; 过滤器(filter): {{ labels | join("、") }}
   - 条件渲染: {% if context is defined and context %} ... {% endif %} —— 没提供 context 就不出现 <context> 块
   - 循环: {% for example in examples %} 展开成多轮 user / assistant 消息(few-shot)
   - 注释: {# ... #} 写模板说明(用途、变量), 不会进入 prompt
   - [[system]] / [[user]] / [[assistant]] 是本项目约定的分隔行, render_messages() 按它切成 messages 数组

3. 两个必须打开的保护:
   - StrictUndefined(严格未定义): 漏传变量时直接报错。默认行为是渲染成空字符串 ——
     prompt 里少了用户问题, 模型照样回答, 你很久都发现不了
   - 用户输入只能作为**变量值**传进模板, 绝不能把用户输入当成**模板**渲染:
     Template(user_text).render() 会执行用户写的 {{ ... }} 表达式(SSTI, server-side template injection 服务端模板注入)

4. 模板也要遵守前面的结论:
   - 静态内容(规则、标签定义、few-shot)在前, 动态内容(context、客户消息)在后 —— 04d 的缓存友好排版
   - 用户数据放进 <context> 这类标签 —— 04c 的分隔符隔离

=== 本任务不需要关心的 ===

- Jinja2 的宏(macro)、继承(extends)、自定义 filter -> 模板复杂到需要这些时, 先想想是不是 prompt 本身太复杂了
- LangChain 的 PromptTemplate / ChatPromptTemplate -> 第 9 周(它也支持 jinja2 格式, 届时对照)
- prompt 管理平台(LangSmith Prompt Hub 等) -> 第 14 周
- 模板库、版本对比、快照测试、Micro-Eval -> 05b

=== 练习 ===

1. framework/prompts.py: render(name, version, **vars) 和 render_messages(...), 开 StrictUndefined
2. 写 intent.v1.j2(04a 的 zero-shot 版, 标签列表可传入)和 intent.v2.j2(标签定义 + 可选 few-shot + 可选 context)
3. 运行本文件, 逐个看 demo 的输出:
   a) v1 传 6 个标签 / 只传 3 个标签, 对比 system 的变化
   b) v1 传 / 不传 context, 看 <context> 块是否出现
   c) v2 带 few-shot, 看 messages 是否展开成 user/assistant 多轮
   d) 漏传 text, 看 StrictUndefined 的报错
   e) 客户消息里带 "{{ 7 * 7 }}": 作为变量传入时原样保留; 当成模板渲染时变成 49
4. 跑 tests/05a_test_prompts.py(纯本地, 不调 API)

   运行: python 05a_jinja_templates.py

=== 提示 ===

- trim_blocks / lstrip_blocks 去掉 {% %} 标签所在行留下的空行和缩进, 否则 prompt 里会多出很多空行
- StrictUndefined 下 {% if context %} 也会报错, 可选变量要写成 {% if context is defined and context %}
- autoescape(HTML 转义)要关掉: prompt 不是 HTML, 打开后 "<context>" 里的内容会被转成 &lt; 之类
"""

# ============================================================
# 你的代码写在下面
# ============================================================

from common.intent_data import EXAMPLES, LABEL_DEFINITIONS, LABELS
from jinja2 import Template, UndefinedError

from framework.prompts import list_templates, render_messages

INTENT = "classification/intent"


def show(title, messages):
    print(f"\n--- {title} ---")
    for m in messages:
        print(f"[{m['role']}]\n{m['content']}")


def main():
    print("templates:", list_templates())

    show(
        "a) v1, 6 labels",
        render_messages(INTENT, 1, labels=LABELS, text="我的快递到哪了"),
    )
    show(
        "a) v1, 3 labels",
        render_messages(
            INTENT, 1, labels=["退换货", "物流查询", "其他"], text="我的快递到哪了"
        ),
    )

    show(
        "b) v1 with context",
        render_messages(
            INTENT,
            1,
            labels=LABELS,
            text="怎么还没到",
            context="订单 1024: 已发货, 运输中",
        ),
    )

    messages = render_messages(
        INTENT,
        2,
        label_definitions=LABEL_DEFINITIONS,
        examples=EXAMPLES[:2],
        text="我想退货",
    )
    show("c) v2 with 2 few-shot examples", messages)
    print("roles:", [m["role"] for m in messages])

    try:
        render_messages(INTENT, 1, labels=LABELS)
    except UndefinedError as e:
        print(f"\n--- d) missing variable ---\nUndefinedError: {e}")

    user_text = "这个多少钱 {{ 7 * 7 }}"
    as_variable = render_messages(INTENT, 1, labels=LABELS, text=user_text)[-1][
        "content"
    ]
    as_template = Template(user_text).render()
    print(
        f"\n--- e) user input ---\nas a variable: {as_variable!r}\nrendered as a template (never do this): {as_template!r}"
    )


if __name__ == "__main__":
    main()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §17.4) ===

1. 不开 StrictUndefined 时漏传了 text, 会发生什么? 为什么这比报错更危险?
2. 为什么 {% if context %} 在 StrictUndefined 下要写成 {% if context is defined and context %}?
3. intent.v2.j2 里 few-shot 是展开成多轮 user/assistant 消息, 而不是写在 system 里的一段文字。两种写法各有什么考虑?
4. 用户消息里的 {{ 7 * 7 }} 作为变量传入时为什么不会被执行? 什么写法会让它被执行, 后果是什么?
5. 为什么 <context> 块放在 user 消息里、客户消息之前, 而不是放在 system 里?
"""
