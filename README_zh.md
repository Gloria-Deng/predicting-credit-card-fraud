<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# 信用卡交易欺诈预测（多模型集成与结构性低风险校准）

**Kaggle Playground Series S6E11（Predicting Credit Card Fraud）** 的独立解决方案，围绕高类别不平衡风控表征构建特征工程、多架构 5 折交叉验证集成与低风险子群局部排序精调管线，评测指标为 **ROC-AUC**。

---

## 竞赛结果与验证表现

| 阶段 / 提交配置 | 本地 5 折 OOF AUC | 公开榜（Public LB） | 私有榜（Private LB） | 最终排名 |
|---|---|---|---|---|
| 5 折交叉验证主框架（Sub `59096855`） | **0.95287072** | **0.95320** | **0.94959** | — |
| 全量高阶优化组合峰值 | — | **0.95819** | **0.94263** | **65 / 3,769（前 1.7%）** |

---

## 核心技术与工程设计

1. **交互行为特征与配对目标编码（`src/train_fraud.py`）**：
   - 基于风控领域统计构建交易速率与金额行为比率特征：时均距离（`distance_from_home_km / hours_since_last_txn`）、单笔余额占比（`amount_usd / account_balance_usd`）、商户风险动量交叉项（`merchant_risk_score * velocity_score`）及风险标志位累积计数；
   - 对高频单列与高阶两两组合键使用折叠内防泄漏目标编码（Out-of-Fold Target Encoding），兼顾基数膨胀抑制与交互信号保留；
   - 同套划分协同训练 **LightGBM（FE / Raw）**、**XGBoost**、**CatBoost** 与 **HistGradientBoosting** 五类异构学习器，导出对齐的 OOF 与测试集预测向量。
2. **结构性极低风险空间定位与保序微调（`src/adjust_low_risk.py`）**：
   - 在严格无任何异常风险标记（`cvv_retry_count == 0`、`prior_disputes == 0` 且 8 项安全标记全为假）的交集中分离高置信安全子群与扩展低风险分区；
   - 在 logit 域实施受限保序下调，显著净化极低风险段排序尾部。
3. **百分位秩稳健融合（`src/make_submission.py`）**：
   - 对不同梯度提升树架构输出先做百分位秩标准化后再加权平均，规避树模型原始概率标度差异。
4. **序列化 ID 漂移审计与配对 DeLong 检验（`src/audit_fraud_id_signal.py`、`src/evaluate_fraud_repeated_cv.py`）**：
   - 核查交易 ID 时序自相关与周期频谱，杜绝泄漏伪信号；使用 **Paired DeLong ROC-AUC 检验** 严格检验多随机种子改进的 90% 置信下界。

---

## 仓库结构

```text
predicting-credit-card-fraud/
├── src/
│   ├── train_fraud.py                # 5 折特征工程、成对目标编码与多架构训练导出
│   ├── adjust_low_risk.py            # 零/低风险子群结构识别与保序校准
│   ├── make_submission.py            # 百分位秩多模型融合提交脚本
│   ├── audit_fraud_id_signal.py      # 时序自相关、FFT 频谱与前向切分泄漏审计
│   └── evaluate_fraud_repeated_cv.py # 重复交叉验证与 Paired DeLong 显著性评估
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 分别训练各类基模型（导出 OOF 与测试概率至 outputs/）
python src/train_fraud.py --model lgbm_fe --data data --out outputs --threads 16
python src/train_fraud.py --model cat_fe  --data data --out outputs --threads 16
python src/train_fraud.py --model xgb_fe  --data data --out outputs --threads 16

# 2. 百分位秩加权融合生成基准提交
python src/make_submission.py --data data --output outputs/submission.csv     outputs/lgbm_fe_test.npy outputs/cat_fe_test.npy outputs/xgb_fe_test.npy

# 3. 执行结构性低风险区间局部校准
python src/adjust_low_risk.py --data data --submission outputs/submission.csv     --output outputs/submission_calibrated.csv
```
