# Naive RAG 失败案例集(自动生成)

> 由 `08b_failure_cases.py` 生成, 单次运行。生成模型 qwen-plus, embedding qwen3.7-text-embedding-flash, 语料是第 6 周的虚构公司文档。
> 归因规则: parse_or_chunk = 答案片段不在任何一个 chunk 里; retrieval = 在库里但没召回; generation = 召回了(或问题无答案)但回答错。
> Triad 是 LLM 裁判给的 0/1 分(context relevance / groundedness / answer relevance), 裁判也可能出错。人工分析见 notes.md §3。

## 案例 1: 哪些费用报销的时候不需要发票?

- 配置: baseline | 问题类型: negation | 归因: **retrieval** | evidence 排名: None
- 期望答案包含: ['餐补']
- Triad: context=1 grounded=1 answer=1
- 召回: [1] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 三、发票与报销时限 | 2024 年; [2] employee_handbook_2024.pdf | 第四章 费用审批 | 第 3 页 | 2024 年; [3] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 四、交通 | 2024 年
- 回答: 所有报销都必须提供合规的增值税发票，电子发票需上传PDF原件[1]。  
资料中没有提到任何无需发票的费用类型。

## 案例 2: 研发部的同事报销 8000 元, 具体要找谁审批?

- 配置: k=1 | 问题类型: multi_hop | 归因: **retrieval** | evidence 排名: None
- 期望答案包含: ['周明']
- Triad: context=1 grounded=1 answer=1
- 召回: [1] employee_handbook_2024.pdf | 第四章 费用审批 | 第 3 页 | 2024 年
- 回答: 需要部门总监审批 [1]。

## 案例 3: 出差去上海, 住宿每晚最多能报多少钱?

- 配置: k=1 | 问题类型: conflict | 归因: **retrieval** | evidence 排名: None
- 期望答案包含: ['600']
- Triad: context=1 grounded=1 answer=1
- 召回: [1] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 二、住宿标准 | 2024 年
- 回答: 出差去上海，住宿每晚最多能报500元[1]。

## 案例 4: 哪些费用报销的时候不需要发票?

- 配置: k=1 | 问题类型: negation | 归因: **retrieval** | evidence 排名: None
- 期望答案包含: ['餐补']
- Triad: context=0 grounded=1 answer=1
- 召回: [1] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 三、发票与报销时限 | 2024 年
- 回答: 资料中没有找到相关信息。

## 案例 5: 去深圳出差, 一晚 550 元的酒店能全额报销吗?

- 配置: k=1 | 问题类型: conflict | 归因: **retrieval** | evidence 排名: None
- 期望答案包含: ['600']
- Triad: context=1 grounded=1 answer=1
- 召回: [1] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 二、住宿标准 | 2024 年
- 回答: 不能全额报销，超出部分由个人承担。深圳属于一线城市，每晚住宿限额为500元，550元超出50元[1]。

## 案例 6: 研发部报销 6 万元, 需要哪几位领导审批? 请说出名字。

- 配置: k=1 | 问题类型: multi_hop | 归因: **retrieval** | evidence 排名: None
- 期望答案包含: ['周明', '陈静']
- Triad: context=0 grounded=1 answer=1
- 召回: [1] employee_handbook_2024.pdf | 第四章 费用审批 | 第 3 页 | 2024 年
- 回答: 资料中没有找到相关信息。

## 案例 7: 哪些费用报销的时候不需要发票?

- 配置: basic prompt | 问题类型: negation | 归因: **retrieval** | evidence 排名: None
- 期望答案包含: ['餐补']
- Triad: context=1 grounded=1 answer=1
- 召回: [1] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 三、发票与报销时限 | 2024 年; [2] employee_handbook_2024.pdf | 第四章 费用审批 | 第 3 页 | 2024 年; [3] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 四、交通 | 2024 年
- 回答: 根据提供的参考资料，所有报销都必须提供合规的增值税发票：

- 参考资料[1]明确指出：“所有报销必须提供合规的增值税发票，电子发票需要上传 PDF 原件。”

其他条款（如交通、住宿、餐饮等）均未提及任何豁免发票的情形；相反，[5]提到青鸾系统要求“拍照或上传电子发票”，进一步印证发票是强制性材料。

因此，**没有费用在报销时不需要发票**。  
答案：**没有。所有报销均需提供合规发票。**

## 案例 8: 当年没休完的年假怎么处理?

- 配置: naive pipeline | 问题类型: single | 归因: **parse_or_chunk** | evidence 排名: None
- 期望答案包含: ['3 月 31 日']
- Triad: context=1 grounded=1 answer=1
- 召回: [1] employee_handbook_2024.pdf | 第 2 页; [2] employee_handbook_2024.pdf | 第 1 页; [3] employee_handbook_2024.pdf | 第 3 页
- 回答: 根据参考资料[1]，当年未休完的年假可以顺延至（后续内容在提供的资料中被截断，未明确说明顺延至何时）。资料中仅提到“当年未休完的年假, 可以顺延至”，但未给出完整信息（如顺延至次年几月或是否清零等）。

因此，基于现有资料，只能确认：**当年未休完的年假可以顺延**，但具体顺延期限或规则在所提供的参考资料中不完整，无法确定。

答案：资料中未明确说明顺延至何时，只知道可以顺延。

## 案例 9: 发现着火了要打什么电话?

- 配置: naive pipeline | 问题类型: ocr | 归因: **parse_or_chunk** | evidence 排名: None
- 期望答案包含: ['8899']
- Triad: context=0 grounded=1 answer=1
- 召回: [1] it_support_faq.md | IT 支持知识库 > 密码重置; [2] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 二、住宿标准; [3] it_support_faq.md | IT 支持知识库 > 组织架构
- 回答: 不知道。

## 案例 10: 消防演练一般安排在什么时候?

- 配置: naive pipeline | 问题类型: ocr | 归因: **parse_or_chunk** | evidence 排名: None
- 期望答案包含: ['周五']
- Triad: context=0 grounded=1 answer=1
- 召回: [1] employee_handbook_2024.pdf | 第 2 页; [2] employee_handbook_2024.pdf | 第 3 页; [3] employee_handbook_2024.pdf | 第 1 页
- 回答: 不知道。

## 案例 11: 实验室里可以吃东西吗?

- 配置: naive pipeline | 问题类型: ocr | 归因: **parse_or_chunk** | evidence 排名: None
- 期望答案包含: ['禁止']
- Triad: context=0 grounded=1 answer=1
- 召回: [1] remote_work_notice_2025.html | 关于调整远程办公政策的通知 > 三、不适用范围; [2] travel_policy_2024.docx | 示例科技 差旅报销制度(2024 版) > 一、适用范围; [3] it_support_faq.md | IT 支持知识库 > 申请新电脑
- 回答: 不知道。
