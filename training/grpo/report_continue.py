"""Report real continuation checkpoints, with validation selection disclosed."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    run = root / 'results'
    comparison = read(run / 'continuation_summary.json')
    selected = read(run / 'selected_model.json')
    checks = selected['checkpoints']
    verification = read(run / 'selected/independent_reload_verification.json')
    assert verification['predictions_match'] and verification['states'] == 113
    teachers = {}
    for line in (root / 'data/sft_validation_reference.jsonl').read_text().splitlines():
        row = json.loads(line)
        teachers[row['state_id']] = json.loads(row['messages'][-1]['content'])['candidate_id']
    models = [read(run / 'baseline_sft.json'), read(run / 'baseline_grpo100.json'),
              read(run / 'selected/val_results.json')]
    teacher_counts = []
    for model in models:
        predictions = {p['state_id']: p['candidate_id'] for p in model['predictions']}
        assert set(teachers) <= set(predictions)
        teacher_counts.append(sum(predictions[s] == c for s, c in teachers.items()))
    comparison['original_sft_111_teacher_hits'] = dict(zip(('sft_remeasured', 'grpo100', 'selected'), teacher_counts))
    comparison['validation_used_for_checkpoint_selection'] = True
    (run / 'delivery_summary.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (run / 'checkpoint_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['additional_steps', 'cumulative_steps', 'best_hits', 'states', 'tied_best_match_rate', 'mean_simulated_return', 'legal_output_rate'])
        for item in checks:
            s = item['summary']
            writer.writerow([item['step'], item['step'] + 100, round(s['tied_best_match_rate'] * s['states']), s['states'], s['tied_best_match_rate'], s['mean_simulated_return'], s['legal_output_rate']])
    lines = ['# 吴博 GRPO 续训实际结果', '',
             '日期：2026-12-13。基础模型、数据、提示词及预计算奖励协议与上一轮一致。',
             '使用4张 RTX A2000 12GB，从已完成100步的GRPO权重继续更新；学习率3e-6、种子43，每50步验证，计划最多新增150步。优化器和学习率调度器重新初始化，属于接续权重的新一轮训练。', '',
             f"交付模型累计优化步数：{comparison['cumulative_optimizer_steps']}。", '',
             '| 同一批113条验证状态 | SFT（本环境重测） | 上一轮GRPO | 本次交付模型 |',
             '|---|---:|---:|---:|']
    for title, key, pct in [('最优动作命中率（含并列）', 'tied_best_match_rate', True), ('平均预计算仿真收益', 'mean_simulated_return', False), ('合法输出率', 'legal_output_rate', True), ('相对最佳候选平均收益差', 'mean_regret', False)]:
        values = [m['summary'][key] for m in models]
        rendered = [f'{v:.2%}' if pct else f'{v:.6f}' for v in values]
        lines.append('| ' + title + ' | ' + ' | '.join(rendered) + ' |')
    lines += ['', '## 阶段检查', '', '| 新增步数 | 累计步数 | 命中最优动作 | 命中率 | 平均收益 |', '|---:|---:|---:|---:|---:|']
    for item in checks:
        s = item['summary']
        lines.append(f"| {item['step']} | {100 + item['step']} | {round(s['tied_best_match_rate'] * s['states'])}/{s['states']} | {s['tied_best_match_rate']:.2%} | {s['mean_simulated_return']:.6f} |")
    lines += ['', '选择规则预先固定：合法率、最优动作命中率、平均收益均不低于上一轮；在符合条件的版本中优先选择最优动作命中率最高者，随后比较平均收益，相同时选更早版本。若无提升，则保留上一轮模型。',
              '这里的validation用于阶段选模，因此最终数值属于选模验证结果，不能当作独立test泛化成绩。未使用封存test；真实连续击球的清台率和胜率仍需评估组统一测试。', '',
              '## 原始SFT的111条教师动作匹配', '',
              '本环境重测SFT、上一轮GRPO、本次交付模型的命中数分别为：' + '、'.join(str(n) + '/111' for n in teacher_counts) + '。苏果原报告为34/111；本环境重测SFT为33/111，两者有1条差异。该口径与含并列最优动作命中率不同。', '',
              '## 权重验证与使用', '',
              '所选模型已由独立进程重新加载，113条预测与阶段验证全部一致。',
              f"Adapter SHA256：{verification['sha256']}。",
              '权重位于 results/selected/grpo_adapter/。加载固定版本Qwen基础模型后加载此adapter，无需叠加SFT或上一轮GRPO adapter。',
              '基础模型：Qwen/Qwen2.5-1.5B-Instruct；revision：989aa7980e4cf806f80c7fef2b1adb7bc71aa306。', '',
              '```python', 'from training.grpo.agent_v2 import GRPOAgent', "agent = GRPOAgent('results/selected/grpo_adapter')", 'candidate_id = agent.select_action(balls, candidates)', '```', '',
              '训练记录见 continued_training.log、results/trainer_log.json 和 results/reward_log.jsonl；阶段逐条预测见 results/validated_step_*/val_results.json；实际代码见 training/grpo/train_continue.py。']
    (root / '续训结果与使用说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
