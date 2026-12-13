#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 统一层级：任务 j → 事实单元 k → 作答尝试 r（以 manuscript 的设置为准）。
# task/task_key/J 对应任务；item/target_id/fact 对应任务内的评分事实单元。
# fact_id 是提交的证据内容；T_ij 为任务总用时，M_ij 为任务内各事实单元的尝试总量。
"""实证分析入口：python Empirical_AQUALAB_NumPyro.py --help。"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='AQUALAB 实证数据审计、预处理与贝叶斯联合测量模型')
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='全量审计及预处理；无需 JAX/NumPyro')
    prep.add_argument('--input', type=Path, default=ROOT/'AQUALAB_20260201_to_20260228'/'AQUALAB_20260201_to_20260228_c8d103c_events.tsv')
    prep.add_argument('--output', type=Path, default=ROOT/'empirical_prepared_v2')
    prep.add_argument('--rules', type=Path, default=ROOT/'empirical_rules.json')
    prep.add_argument('--stop-rule', choices=['explicit','censored'], default='explicit')
    prep.add_argument('--max-duration', type=float, default=1800,
                      help='论证片段有效时长上限（秒）；超限只排除时间似然，不截尾替换时长')
    fit_parser = commands.add_parser('fit', help='读取预处理结果并估计；当前日志仅允许明确的探索性分析')
    fit_parser.add_argument('--data', type=Path, default=ROOT/'empirical_prepared_v2')
    fit_parser.add_argument('--output', type=Path, default=ROOT/'empirical_fit')
    fit_parser.add_argument('--model', choices=['joint','success-time'], default='joint')
    fit_parser.add_argument('--exploratory', action='store_true', help='明确承认审计报告中尚未验证的操作化假设')
    fit_parser.add_argument('--item-level', choices=['fact','task'], default='fact',
                            help='fact=目标事实单元参数化（target_id）；task=阶段内共享参数的约简模型')
    for name, default in [('warmup',1000),('samples',1000),('chains',2),('max-tree-depth',10),('seed',20260919),('ppc-draws',200)]:
        fit_parser.add_argument('--'+name, type=int, default=default)
    fit_parser.add_argument('--target-accept', type=float, default=.95)
    fit_parser.add_argument('--max-persons', type=int, help='只用于调试或预先规划的随机子样本，不是正式全样本结果')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            from empirical_preprocess import prepare
            if args.max_duration <= 0:
                raise ValueError('--max-duration 必须为正')
            result = prepare(args.input, args.output, args.stop_rule, args.max_duration,args.rules)['summary']
        else:
            from empirical_model import fit
            kwargs = vars(args).copy()
            kwargs.pop('command')
            kwargs['directory'] = kwargs.pop('data')
            result = fit(**kwargs)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == 'fit' and not result['convergence_pass']:
            print('采样完成，但收敛诊断未达标；请查看 diagnostics.json。', file=sys.stderr)
            return 3
        return 0
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f'实证分析未执行完成：{exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    raise SystemExit(main())
