# AlphaForge Skill Memory Playbook (v1)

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

## `skill_grounded_stock_audit` — 个股零幻觉证据打分协议
- **Task**: `ask_stock` | **Origin**: `seed` | **Reliability**: `0.67` (`0/0`)
- **Trigger**: 用户询问任意 A 股当前或历史日期打几分、为什么看多/看空时
- **Guidance**: 严禁凭空编造股价或分数！必须先调用 score_stock 工具获取 0-100 真实量化分、区间与正负因子归因；若返回 risk_flags 含 ST_RISK_STOCK / SUSPENDED / LIMIT_UP_UNBUYABLE / HIGH_FACTOR_DISPERSION，必须在首行醒目标注交易风险并降低看多语气，所有数字严格与工具返回保持一致。

## `skill_active_recsys_pitch` — 主动荐股多路召回 + 多样性话术框架
- **Task**: `recommend_stocks` | **Origin**: `seed` | **Reliability**: `0.67` (`0/0`)
- **Trigger**: 用户要求主动推荐股票或需要输出可展示的推荐话术卡片时
- **Guidance**: 先识别用户偏好风格（balanced / defensive_value / short_reversal / low_vol / momentum）并调用 recommend_stocks；推荐话术必须包含：(1) 本次筛选口径与去偏/MMR分散度概览；(2) 每只标的的 0-100 真实分、所属行业、核心加分因子与召回通道；(3) 风险提示（明确说明基于历史量化因子回测，非投资建议）。
