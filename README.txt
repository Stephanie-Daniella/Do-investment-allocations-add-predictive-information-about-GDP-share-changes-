STAT562 整合版
=============

从这里开始
----------
直接打开 START_HERE.html：一页阅读研究设计、模型、不确定性与博弈结果。
正文仅保留核心比较；方法、稳健性、诊断与来源集中在可展开的附录中。
页首“中文 / English”可切换正文、表头、附录及图表语言，支持离线阅读。
浏览器允许本地存储时会记住上次选择。切换不会关闭已展开的附录。
Open START_HERE.html in a browser and select 中文 or English at the top.
Text, tables, appendices and embedded figures switch together, without internet access.

Project.ipynb：按相同主线整理的 notebook。默认读取已核验的实际运行结果。
将 RECOMPUTE 改为 True 后，可从两份原始 CSV 完整重新拟合。

文件结构
--------
START_HERE.html    中英文阅读入口，两种语言的图表已内嵌
Project.ipynb      分析主线与运行入口
run_project.py    唯一命令行入口
data/             两份原始 CSV 的精确副本
code/             模型、博弈、数值检查与展示代码
appendix/         已合并的详细证据表，按模型、博弈、数据、检查分组

本次整合
--------
原有 73 个结果表／元数据文件，整理为 23 个同类文件。
删除了重复呈现，没有删除其独有记录；原表到新表的映射和数据一致性检查
保存在 appendix/provenance.json。算法及核心数值不变。

安装与运行
----------
测试环境：Python 3.12.14。完整解压后，在本目录运行：

  python -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt

重新生成整合阅读页（不重新拟合）：

  .venv/bin/python run_project.py

重新生成中文图表需要系统中文字体（例如黑体、微软雅黑或 Noto Sans CJK）。
缺少中文字体时，重新生成的阅读页仍可切换正文，图表使用当前英文版本。

从原始数据完整重跑：

  .venv/bin/python run_project.py --recompute

Windows 将 .venv/bin/python 换成 .venv\Scripts\python。
Colab 需上传并解压完整文件包，再切换到 STAT562_integrated 文件夹运行。
单独上传 notebook 不包含 data/ 与 code/。

重跑过程中的日志和模型检查点保存在 work/；最终合并表仍写到 appendix/。
原始输入不会被覆盖。默认阅读模式会核对输入 SHA256，避免更改数据后仍
把旧结果当作对应的新结果。

阅读结果时
----------
主分析是同期、回顾性的预测与关联分析。缺失值估计均明确标记，并另有
不填补的行业分组对照。条件 bootstrap 区间只有四个测试年份，不支持强
显著性结论。变量选择频率不是显著性概率，数值均衡候选也不是唯一最优
配置或因果政策收益。

仍需向数据整理者确认 Statistics Canada 原表编号、下载／修订日期、GDP
价格及单位口径、投资状态定义。这些信息没有被猜测补写。
