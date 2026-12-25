# AlphaForge Skill Memory Playbook (v2)

> Context-as-Code skill library retrieved dynamically by the multi-turn agent and evolved via validation-gated H-Steps.

## `skill_low_to_reversal` — 低换手平滑反转（抗 A 股高成本）
- **Task**: `forge_factor` | **Origin**: `seed` | **Reliability**: `0.67` (`0/0`)
- **Trigger**: 探索短线反转因子但直接用 1~5 日收益率导致日换手过高、扣费后夏普转负时
- **Guidance**: 用 decay_linear 或 ts_mean 对短线反转信号做 5~10 日平滑，并结合换手率降温或波动率倒数加权，把日换手压低至 0.35 以下后再看扣费后多空夏普和 RankIC。
- **Pattern**: `rank(-decay_linear(returns, 8)) * rank(-ts_std(returns, 20))`

## `skill_ind_val_pv` — 行业内估值与量价共振
- **Task**: `forge_factor` | **Origin**: `seed` | **Reliability**: `0.67` (`0/0`)
- **Trigger**: 需要挖掘与纯量价动量/反转低相关的新正交因子族时
- **Guidance**: 利用数据库内置的估值与股息字段（pe_ttm, pb, dv_ttm）做 group_rank 行业内中性化排序，再与 10~20 日量价背离 ts_corr(close, volume, d) 合成，天然与纯价量因子保持低相关。
- **Pattern**: `0.6 * group_rank(1.0 / clip(pe_ttm, 3.0, 200.0)) + 0.4 * rank(-ts_corr(close, volume, 15))`

## `skill_corr_partial_hedge` — 相关性墙秩空间部分残差修复（w-sweep）
- **Task**: `repair_factor` | **Origin**: `seed` | **Reliability**: `0.67` (`0/0`)
- **Trigger**: 因子 RankIC/夏普达标，但 6 态漏斗诊断为 correlation_repair（撞 >= 0.70 相关性墙）时
- **Guidance**: 不要丢弃高分撞墙因子，也不要用 w=1.0 完全对冲（会导致信号坍缩）。优先调用 residual_repair 工具在 w in [0.2, 0.35, 0.5, 0.65, 0.8] 扫描秩空间残差 rank(cand) - w * rank(peer)，或切换底层特征维度（如引入 turnover / dv_ttm / group_neutralize）生成低相关变体。
- **Pattern**: `rank(cand) - 0.5 * rank(peer)`

## `skill_grounded_stock_audit` — 个股零幻觉证据打分与 ID 填数协议
- **Task**: `ask_stock` | **Origin**: `seed` | **Reliability**: `0.67` (`0/0`)
- **Trigger**: 用户询问任意 A 股当前或历史日期打几分、为什么看多/看空时
- **Guidance**: 严禁凭空编造股价或分数！必须先调用 score_stock 工具获取 0-100 真实量化分与证据表；最终 JSON 输出应通过 {{E1}} 引用证据 ID（并写入 evidence_ids），由确定性渲染器回填真实数字；若 risk_flags 含 ST/停牌/涨跌停/高离散度须醒目标注，且严禁出现稳赚/保本/保证收益承诺。

## `skill_active_recsys_pitch` — 主动荐股 6 路动态配额 + CGIR 扬长补短 + 证据 ID 话术
- **Task**: `recommend_stocks` | **Origin**: `seed` | **Reliability**: `0.67` (`0/0`)
- **Trigger**: 用户要求主动推荐股票、按锚点股票扬长补短（CGIR）或输出推荐话术时
- **Guidance**: 先解析风格（balanced / defensive_value / short_reversal / low_vol / momentum）及可选锚点 anchor_symbol / improve_dim，调用 recommend_stocks 获取 6 路动态配额 + 交易拥挤度惩罚 + MMR 结果与证据表 E1..En；最终 JSON 话术优先引用 {{E1}}..{{En}} 占位符（写入 evidence_ids）并附带风险提示（非投资建议、禁止保证收益）。

## `skill_grpo_distilled_alpha` — GRPO 进化验证高 ICIR 模板
- **Task**: `forge_factor` | **Origin**: `distilled_h_step` | **Reliability**: `0.75` (`1/1`)
- **Trigger**: 探索新的低相关 A 股量价/估值因子时
- **Guidance**: 参考 RL 在线探索验证通过的低相关模式，控制换手率与复杂度并核验 max_corr < 0.70。
- **Pattern**: `rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001))`
