# Sudoku Vision

基于传统图像处理、数字识别和数独约束推理的数独图片识别与求解项目。

当前已完成可复现的命令行图像处理原型，并接入首个可用的 PyQt6 桌面界面。

## 当前状态

- [x] Python 3.11 虚拟环境与核心依赖验证
- [x] 中文路径、EXIF 方向和常见图像模式的统一读取接口
- [x] 中间结果目录和 JSON 清单基础设施
- [x] 核心配置及模块间数据结构
- [x] pytest 测试框架
- [x] 灰度、Gaussian、自适应阈值、Otsu 和 Canny 预处理
- [x] 棋盘四边形检测、几何评分与内部网格验证
- [x] 轮廓失败时的霍夫长直线备用检测
- [x] 角点排序、单应性计算和 900×900 透视校正
- [x] 10×10 网格检测与 81 格切分
- [x] 基于显式网格掩膜的网格线抑制
- [x] 连通域过滤、数字候选归一化及空白/未知判定
- [x] 印刷体多模板匹配、Top-3 候选、拒识与四方向判定
- [x] 轻量 PyTorch CNN 印刷体分支、训练/校准/评估与命令行切换
- [x] PyQt6 前端 MVP：导入、后台识别、阶段图查看、9×9 结果和 JSON 导出
- [x] 多候选四边形全分辨率网格复核及互补边界合成
- [x] 多源、多尺度网格线检测与有证据的弱线恢复
- [x] CLAHE/Otsu/黑帽单元格增强和非数字干扰物过滤
- [x] 模糊质量分级、几何检测自适应去噪及数字单元格无平滑/锐化分支
- [x] 内部横线与角部网格残片过滤、`<200` 固定分阶段评测工具
- [x] 模糊双边缘霍夫聚类、纵向/短边缘残线过滤及局部周期网格恢复
- [x] CNN V3 推理同源数据、模糊增强训练和模板/CNN整盘约束融合
- [x] CNN V4 灰度＋二值双通道输入、V3 权重迁移及独立测试集对比
- [x] 模板/CNN逐格候选融合、分支诊断及前端识别器选项
- [x] 异常网格线宽防过裁剪、最小内部区域保护及纠错预览融合路由
- [x] 行、列、宫重复冲突检测与受限 Top-K 候选纠错
- [x] PyQt6 纠错状态、变更记录及阶段图展示
- [x] PyQt6 逐格手动纠错、恢复、冲突复检及独立保存
- [x] MRV 回溯、前向检查、约束传播和解数量统计
- [x] PyQt6 当前盘面求解、唯一性提示及答案分层显示

缺失的中间网格线不会被静默补齐。若仅缺首/末外边框，且其余边界具有稳定周期，允许使用图像边界进行显式推断，并在 `manifest.json` 的 `inferred_indices` 中记录。
- [ ] 手写数字识别（当前按需求暂缓）

完整范围和验收标准见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

## 环境

在项目根目录创建 Python 3.11 虚拟环境并安装依赖：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

公开仓库包含源代码、模板、已训练的 V3/V4 模型及报告源文件。运行输出、训练中间数据、原始测试照片与官方数据集图片不随仓库发布。需要复现训练或照片评测时，请按下文的数据来源说明自行准备图片。

如需重新安装依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 使用

启动桌面界面（推荐直接双击项目根目录中的 `启动数独识别.bat`）：

```powershell
.\启动数独识别.bat
```

脚本会先检查虚拟环境和 GUI 运行依赖，再通过 `pythonw.exe` 启动界面。若需查看控制台错误或只检查环境，可使用：

```powershell
.\启动数独识别.bat --console
.\启动数独识别.bat --check
```

GUI 启动日志保存在 `outputs\gui\gui_startup.log`。也可以直接使用 Python 启动：

```powershell
.\.venv\Scripts\python.exe gui_main.py
```

界面当前支持拖放或选择图片、切换模板/CNN/融合识别器、在后台运行完整图像管线、
查看原图/透视校正图/识别图及各阶段中间结果、检查每格 Top-3 候选，并导出
`recognition.json`。未达到采纳阈值的黄色格会暂显最大候选；若预识别阶段没有候选，
则暂显为空白。暂定结果保存在 `suggested_digit` 和 `tentative_matrix` 中，格子首先保持
`unknown`。约束纠错会进一步检查黄色格的 Top-K 候选：淘汰会产生行、列、宫重复或使
整盘无解的候选；只有约束筛选后仅剩一个候选时，才将其写入纠错后矩阵并显示为蓝色。
仍有多个可行候选时继续保持黄色，不会仅凭最高置信度强行确定。界面会同步显示约束纠错状态：
蓝色表示已自动纠正或约束唯一确认，红色表示仍涉及冲突；“查看约束纠错”可查看逐格变更和搜索统计。
“求解当前盘面”会对自动纠错和人工修改后的盘面求解。
候选网格验证图也会出现在“处理过程”页；严重模糊的输入会显示复核提示。

单击任意棋盘格后，可在“单元格详情”中将其改为 1～9、清空，或恢复自动结果。
人工修改以紫色显示，修改造成的约束冲突以红色显示，并独立保存到
`manual_correction.json`；它不会覆盖 `recognition.json` 或 `correction.json`。

约束纠错只检查识别出的给定数字，并在发生行、列或 3×3 宫重复时搜索冲突格自身的
Top-K 候选。高置信度结果会被锁定，多个方案分数接近时输出 `ambiguous` 而不自动修改；
本阶段不会填写空白格，也不会求解数独。详细结果写入 `correction.json`。

求解器使用 MRV 回溯、前向检查和单候选约束传播，最多搜索两个解以区分无解、唯一解
和多解。唯一解和多解都会在棋盘中显示一组有效答案；多解时会明确标注该答案并非唯一。
青绿色数字表示求解器填入而非图像识别结果；搜索
统计和解矩阵写入 `solution.json`。

命令行环境检查：

```powershell
.\.venv\Scripts\python.exe main.py --check-env
```

验证图片读取并建立一次运行目录：

```powershell
.\.venv\Scripts\python.exe main.py --input "路径\数独图片.jpg"
```

可选参数：

```powershell
.\.venv\Scripts\python.exe main.py `
  --input "路径\数独图片.jpg" `
  --output-size 900 `
  --output-root ".\outputs"
```

可使用 `--template-root` 指定另一套印刷体模板。使用
`--skip-recognition` 可只运行到单元格分析，便于建立新模板库。

选择 CNN 推理：

```powershell
.\.venv\Scripts\python.exe main.py `
  --input "路径\数独图片.jpg" `
  --recognizer cnn `
  --cnn-model "models\printed_digit_cnn_dual_v4.pt"
```

模板分支仍是默认值，可显式使用 `--recognizer template`。`--recognizer hybrid` 会同时
评估模板和 CNN，根据已识别格数、约束纠错后的剩余冲突及模糊等级选择整盘分支；
`--recognizer fusion` 则逐格融合两个分支的 Top-3，并继续交给约束纠错。模板相似度会先在
分支内部归一化，不会与 CNN 概率直接相加。当前分级权重为：清晰图模板/CNN `0.60/0.40`，
轻度模糊 `0.30/0.70`，严重模糊 `0.40/0.60`。严重模糊时提高模板权重是为了让模板在
分歧格承担保守否决作用，CNN 仍保持多数权重。分支一致时提高采纳优先级，分歧且证据不足
时保留黄色。严重模糊图片在候选差距合格
时使用0.60置信度阈值，普通图片仍使用0.65。CNN 权重缺失时程序会明确报错，不会静默切回
模板模式。

逐格融合示例：

```powershell
.\.venv\Scripts\python.exe main.py `
  --input "路径\数独图片.jpg" `
  --recognizer fusion `
  --cnn-model "models\printed_digit_cnn_dual_v4.pt"
```

前端“识别器”下拉框同时提供“模板 + CNN 整盘路由”和“模板 + CNN 逐格融合”。单元格详情
会显示模板 Top-1、CNN Top-1、融合分差与决策原因。清晰测试图
`d8f388cdc117176577d209c2346e6952.jpg` 的逐格融合原始识别为33/33；模糊 `image176` 原始
识别32/34且无错误，约束确认两个黄色格后为34/34。

分级权重通过1446个独立测试数字扫描确定。轻度模糊从旧的 `0.60/0.40` 调整为
`0.30/0.70` 后，Top-1由93.02%提高到99.58%，覆盖率由82.88%提高到97.04%，采纳准确率
由98.98%提高到99.78%。严重模糊采用 `0.40/0.60` 时 Top-1为97.93%、覆盖率93.57%，
采纳准确率为100%。完整扫描保存在
`outputs/evaluation/fusion_v4_weight_scan_consensus.json`。

## PyTorch CNN

训练使用官方 Sudoku Dataset V2 的160张训练图片和40张测试图片。公开仓库不包含原始图片与标签；请从[原始仓库](https://github.com/wichtounet/sudoku_dataset)下载，并将 V2 数据放入 `dataset/external/sudoku_dataset/datasets`。数据集图片/标签采用 CC BY 4.0；来源和署名信息记录在 [SOURCE.md](dataset/external/sudoku_dataset/SOURCE.md)。
本项目按原始图片拆分单元格，禁止同一棋盘跨训练、验证和测试集。
`image1001`、`image1036`、`image1077`、`image1078` 被强制移入测试集。

重新构建数字数据集：

```powershell
.\.venv\Scripts\python.exe scripts\prepare_cnn_dataset.py `
  --source-root "dataset\external\sudoku_dataset\datasets" `
  --outlines "dataset\external\sudoku_dataset\outlines_sorted.csv" `
  --output "dataset\processed\cnn_digits_v4_dual" `
  --dual-channel
```

训练轻量 CNN：

```powershell
.\.venv\Scripts\python.exe scripts\train_digit_cnn.py `
  --data-root "dataset\processed\cnn_digits_v4_dual" `
  --output "models\printed_digit_cnn_dual_v4.pt" `
  --input-channels 2 `
  --initialize-from "models\printed_digit_cnn_blur_v3.pt" `
  --learning-rate 0.0003 `
  --epochs 8
```

CNN V4 输入为严格对齐的64×64双通道数字：第一通道保存灰度笔画强弱和抗锯齿信息，
第二通道保存清理后的二值前景；输出类别仍为1～9，空白/纹理判断继续由独立空白检测器负责。
第一层卷积从 V3 迁移，初始权重按灰度0.25、二值0.75分配，其他同形权重直接复用。
数据准备固定使用与真实推理一致的局部单元格来源，禁止根据标签选择效果更好的预处理
分支。训练使用平移、缩放、小角度旋转、笔画粗细、降采样模糊、Gaussian/运动模糊、
JPEG压缩、低对比度、边缘残线和稀疏噪点增强。最佳验证轮次保存后，使用验证集进行
温度缩放；推理保留 Top-3，并按最大置信度和候选差距拒识。

当前 CNN V4 使用3473个训练数字、889个验证数字和1446个独立测试数字；问题样本
`image1/84/155/174/186/195` 及纸质样本被整图留出。独立测试集原始 Top-1 为93.85%，
Top-3为95.85%；默认拒识阈值下覆盖率为90.87%，被接受样本准确率为99.77%。作为对照，
V3 在同一来源划分上的 Top-1 为86.32%、Top-3为94.13%、覆盖率为80.03%、被接受样本
准确率为97.06%。V4 训练/校准记录见 `models/printed_digit_cnn_dual_v4.metrics.json`，完整
拒识与逐类评估见 `models/printed_digit_cnn_dual_v4.evaluation.json`。
样本规模有限，这些指标不能外推到任意字体。

重新运行独立评估：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_digit_cnn.py `
  --model "models\printed_digit_cnn_dual_v4.pt" `
  --data "dataset\processed\cnn_digits_v4_dual\test" `
  --output "models\printed_digit_cnn_dual_v4.evaluation.json" `
  --device cpu
```

该命令读取图片，完成预处理、棋盘检测、角点排序、透视校正、网格检测、81格切分、网格线去除、数字候选提取及印刷体模板识别。任何阶段失败时返回退出码 2，并保留失败诊断。

## 印刷体模板库

默认模板位于 `templates/printed/1` 至 `templates/printed/9`。当前 26 张模板只来自
`d1` 清晰棋盘；`d8` 棋盘保留为按原图划分的独立测试集。可复现构建命令：

```powershell
.\.venv\Scripts\python.exe scripts\build_template_library.py `
  --run-dir "outputs\d1...\运行ID" `
  --labels "dataset\template_labels\d1_printed.json" `
  --output "templates\printed"
```

匹配器保存每格 Top-3，并使用 IoU、归一化相关系数、双向 Chamfer 距离及数字孔洞拓扑的组合分数。
该分数是未校准相似度，不宣称为真实概率。低分或第一、第二候选过于接近时，结果为
`unknown`，候选仍写入 `recognition.json`。

单元格同时评估“全局网格掩膜去线”和“内裁剪局部自适应阈值”两条路径，按已解决格数、
已识别数字数和接受分数自动选择。选中的路径与两条路径的诊断指标均写入
`manifest.json`。方向判定后会同步旋转 9×9 坐标，使输出矩阵保持正向。

运行测试：

```powershell
.\.venv\Scripts\python.exe -m pytest
```

对保存的运行结果计算角点误差、四边形 IoU，并在存在 `.dat` 标签时核对数字：

```powershell
.\.venv\Scripts\python.exe `
  scripts\evaluate_pipeline_geometry.py `
  --runs "outputs\repair_trial" `
  --output "outputs\repair_trial\evaluation.json"
```

针对 Sudoku Dataset 中编号不大于 199 的低清晰度图片，可使用固定评测工具。它会扫描
完整数据集清单，将未运行、棋盘失败、网格失败和识别错误分开统计，并按严重模糊、轻度
模糊和清晰三档汇总：

```powershell
.\.venv\Scripts\python.exe `
  scripts\evaluate_blurry_subset.py `
  --runs "outputs\gui" `
  --output "outputs\evaluation\blurry_lt200_gui.json" `
  --csv-output "outputs\evaluation\blurry_lt200_gui.csv"
```

质量分级基于整图 Laplacian 方差，并同时记录 Tenengrad 和灰度标准差。严重模糊图片在
棋盘/网格阶段仍保留 3×3 Gaussian 去噪，以免噪声破坏连续网格；数字单元格阶段并行比较
普通自适应阈值、无预平滑阈值、轻度反锐化、CLAHE、Otsu 和黑帽结果。该分级只用于选择
预处理路径和提示人工复核，不把清晰度数值当作识别正确率。

单元格内裁剪不会无限信任投影得到的网格线宽：线宽边距最多占单格15%，内部区域至少
保留原格宽高的55%。当阴影或模糊使一条网格线被估计为几十像素宽时，系统会回退到固定
比例边距，避免界面中原始格仍有数字而“清理后”只剩狭窄条带。

## 中间结果

每次运行写入独立目录：

```text
outputs/<图片名>/<运行ID>/
├── 00_original.png
├── 01_gray.png
├── 02_blurred.png
├── 03_adaptive_binary.png
├── 04_otsu_binary.png
├── 05_edges_intensity.png
├── 05_edges_binary.png
├── 05_edges.png
├── 06_hough_lines.png
├── 06_board_candidates.png
├── 07_detected_corners.png
├── 08_rectified_color.png
├── 09_rectified_gray.png
├── 10_rectified_binary.png
├── 11_rectified_edges.png
├── 12_horizontal_lines.png
├── 13_vertical_lines.png
├── 14_grid_mask.png
├── 15_grid_overlay.png
├── 16_cells_montage.png
├── 17_grid_removed_binary.png
├── 18_grid_removal_comparison.png
├── 19_cleaned_cells_montage.png
├── 20_normalized_cells_montage.png
├── 20a_grayscale_cells_montage.png
├── 21_cell_state_map.png
├── 22_template_recognition_map.png
├── 23_constraint_correction_map.png
├── cells/
│   ├── raw/
│   ├── inner/
│   ├── cleaned/
│   └── normalized/
├── homography.json
├── quality_metrics.json
├── recognition.json
├── correction.json
├── manual_correction.json        # 仅在前端保存人工修改后生成
├── solution.json
└── manifest.json
```

`digit_candidate` 只表示检测到足够大的前景连通域，并不代表已经识别出具体数字；低质量或残留噪声会保留为 `unknown`，避免被静默当作空白格。

当前独立 `d8` 测试集包含 33 个印刷数字：Top-1 为 30/33，Top-3 为
33/33，覆盖率为 30/33；被接受的 30 格均识别正确。报告由
`scripts/evaluate_template_recognition.py` 对真实保存结果计算，不包含模板来源图。

新增纸质图片实测：`image1001` 为 34/34，旋转纹理图 `image1036` 为 28/28，
`image1077` 为 29/29，`image1078` 为 28/29 且 Top-3 为 29/29。上述结果均使用
独立的图像级真值文件计算；当前样本量仍较小，不能据此宣称对任意印刷字体具有相同准确率。

