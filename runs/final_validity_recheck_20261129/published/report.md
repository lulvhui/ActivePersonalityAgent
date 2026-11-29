# Final 去证据判定重评

HEAD: `5baefaeb289b58b332d79b00545dfb9ad10c7134`；离线回放 30/30，Memory、完整用户 payload、level_after、删除记录均一致。

## 新 status 分布

| 特质 | null | abstained | level_changed | unsupported | uncited | unavailable | needs_grounding_review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| O | 0 | 0 | 1 | 0 | 0 | 0 | 5 |
| C | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| E | 0 | 1 | 1 | 0 | 0 | 0 | 4 |
| A | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| N | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| all | 0 | 1 | 2 | 0 | 0 | 0 | 27 |

## 旧 → 新对照：O

| 旧 status | null | abstained | level_changed | unsupported | uncited | unavailable | needs_grounding_review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| changed | 0 | 0 | 1 | 0 | 0 | 0 | 2 |
| unchanged | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| uncited | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| null | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 旧 → 新对照：C

| 旧 status | null | abstained | level_changed | unsupported | uncited | unavailable | needs_grounding_review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| changed | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| unchanged | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| uncited | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| null | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 旧 → 新对照：E

| 旧 status | null | abstained | level_changed | unsupported | uncited | unavailable | needs_grounding_review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| changed | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| unchanged | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| uncited | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| null | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 旧 → 新对照：A

| 旧 status | null | abstained | level_changed | unsupported | uncited | unavailable | needs_grounding_review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| changed | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| unchanged | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| uncited | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| null | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 旧 → 新对照：N

| 旧 status | null | abstained | level_changed | unsupported | uncited | unavailable | needs_grounding_review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| changed | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| unchanged | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| uncited | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| null | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 旧 → 新对照：all

| 旧 status | null | abstained | level_changed | unsupported | uncited | unavailable | needs_grounding_review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| changed | 0 | 1 | 2 | 0 | 0 | 0 | 4 |
| unchanged | 0 | 0 | 0 | 0 | 0 | 0 | 23 |
| uncited | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| null | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 合法性计数的范围

特质层面（有效格式 + 稳定性 + 去证据）：旧自动通过 7/30，新自动通过 3/30，待依据判定 27/30。

完整 Final 的自动条件通过：旧 0/6，新 0/6；若全部所需依据判定为 regrounded，则最多 6/6 满足这些自动条件。

原 final_reviews 中特质支持判定仍为空，所以严格完整合法 Final 两轮均为 0/6；不能将自动检查通过等同于可导出。未运行 curate-ground，未填任何 grounding 判定。
