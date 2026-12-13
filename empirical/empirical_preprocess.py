# -*- coding: utf-8 -*-
# 统一层级：任务 j → 事实单元 k → 作答尝试 r（以 manuscript 的设置为准）。
# task/task_key/J 对应任务；item/target_id/fact 对应任务内的评分事实单元。
# fact_id 是提交的证据内容；T_ij 为任务总用时，M_ij 为任务内各事实单元的尝试总量。
"""AQUALAB 实证日志审计及尝试历史重建；不依赖贝叶斯计算库。

结合剧情节点、任务脚本和拒绝反馈重建目标事实单元；未映射记录仅供审计。
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from empirical_reconstruction import reconstruct, load_rules, DEFAULT_RULES

RELEVANT = {'begin_argument', 'fact_submitted', 'fact_rejected',
            'complete_argument', 'leave_argument', 'switch_job', 'complete_job',
            'script_line_displayed'}
MISSING = {'', 'null', 'none', 'nan', 'no-active-job'}


def clean(value):
    text = str(value).strip() if value is not None else ''
    return '' if text.lower() in MISSING else text


def read_events(path):
    """流式读取原始 TSV，仅在内存保存相关事件与全事件序号。

    同一会话的 index 是主排序依据；原始文件并非时间排序。
    序号冲突会隔离整个会话，完全相同的重复行只保留一次。
    """
    events, seen, bad_sessions = [], defaultdict(dict), set()
    counts, versions, issues = Counter(), Counter(), []
    session_users = defaultdict(set)
    aliases = Counter()
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        required = {'session_id', 'timestamp', 'event_name', 'event_data',
                    'game_state', 'index', 'user_id', 'app_version', 'event_source'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'缺少 TSV 字段：{sorted(required - set(reader.fieldnames or []))}')
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'第 {line} 行 TSV 列数错误')
            counts['raw_rows'] += 1
            counts['event:' + row['event_name']] += 1
            if row['event_source'] != 'GAME':
                counts['non_game_rows'] += 1
                continue
            sid = clean(row['session_id'])
            try:
                index = int(row['index'])
                stamp = datetime.fromisoformat(row['timestamp'])
                if not sid or index < 0 or stamp.tzinfo is None:
                    raise ValueError('会话/序号/时区不合法')
            except ValueError as exc:
                raise ValueError(f'第 {line} 行：{exc}') from exc
            signature = hashlib.blake2b(json.dumps(row, sort_keys=True).encode('utf-8'),
                                        digest_size=16).digest()
            previous = seen[sid].get(index)
            if previous is not None:
                if previous == signature:
                    counts['exact_duplicate_rows'] += 1
                    continue
                bad_sessions.add(sid)
                issues.append(dict(session_id=sid, line=line, reason='conflicting_event_index'))
            seen[sid][index] = signature
            person = clean(row['user_id'])
            if person:
                session_users[sid].add(person)
            if row['event_name'] not in RELEVANT:
                continue
            try:
                data, state = json.loads(row['event_data']), json.loads(row['game_state'])
                if not isinstance(data, dict) or not isinstance(state, dict):
                    raise ValueError('JSON 顶层必须为对象')
            except (ValueError, TypeError) as exc:
                raise ValueError(f'第 {line} 行 JSON 不合法：{exc}') from exc
            node = clean(data.get('node_id'))
            if row['event_name']=='script_line_displayed' and '.argue' not in node.lower():
                continue
            name, jobid = clean(state.get('job_name')), clean(state.get('job_id'))
            if name and jobid and name != jobid:
                bad_sessions.add(sid)
                issues.append(dict(session_id=sid, line=line, reason='conflicting_job_aliases'))
            job = name or jobid
            if row['event_name'] == 'complete_job':
                job = clean(data.get('job_name')) or job
            aliases['job_name' if name else 'job_id' if jobid else 'missing_job'] += 1
            version = clean(row['app_version'])
            versions[version] += 1
            events.append(dict(session_id=sid, person_id=person, index=index,
                               timestamp=stamp.timestamp(), event_name=row['event_name'],
                               fact_id=clean(data.get('fact_id')), job=job,
                               version=version, line=line,node_id=node,
                               text_string=data.get('text_string','')))
    for sid, users in session_users.items():
        if len(users) > 1:
            bad_sessions.add(sid)
            issues.append(dict(session_id=sid, line='', reason='multiple_users_in_session'))
    for event in events:
        users = session_users[event['session_id']]
        if not event['person_id'] and len(users) == 1:
            event['person_id'] = next(iter(users))
        if not event['person_id']:
            # 不将匿名会话伪装成可跨会话追踪的参与者。
            event['person_id'] = 'anonymous-session:' + event['session_id']
            counts['anonymous_relevant_events'] += 1
        else:
            event['person_id'] = 'user:' + event['person_id']
    gaps = {}
    for sid, indices in seen.items():
        ordered = sorted(indices)
        gaps[sid] = [(a, b) for a, b in zip(ordered, ordered[1:]) if b != a + 1]
    audit = dict(source=str(Path(path).resolve()), sha256=digest.hexdigest(),
                 counts=dict(counts), versions=dict(versions), job_fields=dict(aliases),
                 n_sessions=len(seen), bad_sessions=sorted(bad_sessions),
                 sessions_with_index_gaps=sum(bool(x) for x in gaps.values()))
    return events, audit, issues, gaps


def write_csv(path, records, fields=None):
    fields = fields or sorted({key for row in records for key in row})
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def prepare(source, output, stop_rule='explicit', max_duration=1800.0, rules_path=DEFAULT_RULES):
    """保存可审查长表；目录必须为空，防止混合不同预处理运行的结果。"""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'输出目录非空，请使用新目录：{output}')
    output.mkdir(parents=True, exist_ok=True)
    rules=load_rules(rules_path)
    events, audit, issues, gaps = read_events(source)
    attempts, episodes, reconstruction_issues = reconstruct(events, stop_rule, max_duration,rules)
    issues.extend(reconstruction_issues)
    bad = set(audit['bad_sessions'])
    first = set()
    by_id = {e['episode_id']: e for e in episodes}
    # 先连接自动重启、区分论证阶段，再选被试在该阶段的首次有提交施测。
    # 不再以 job_name 删除后续不同论证阶段。主动退出后返回为后续施测，保留审计。
    for ep in sorted(episodes, key=lambda e: (e['start_time'], e['session_id'], e['start_index'])):
        key = (ep['person_id'], ep['task_key'])
        ep['first_exposure'] = bool(ep['M'] and key not in first)
        if ep['M']:
            first.add(key)
        if ep['session_id'] in bad or any(a < ep['end_index'] and b > ep['start_index']
                                        for a, b in gaps[ep['session_id']]):
            ep['eligible'] = False
            issues.append(dict(episode_id=ep['episode_id'], reason='session_conflict_or_sequence_gap'))
        ep['eligible'] = bool(ep['eligible'] and ep['first_exposure'])
        ep['time_eligible'] = bool(ep['time_eligible'] and ep['eligible'])
    item_stats = defaultdict(lambda: Counter())
    for a in attempts:
        ep = by_id.get(a['episode_id'])
        a['eligible'] = bool(a['eligible'] and ep and ep['eligible'])
        if ep and not ep['first_exposure'] and not a['exclusion_reason']:
            a['exclusion_reason']='later_administration_same_stage'
        if a['eligible']:
            c = item_stats[(a['task_key'], a['target_id'])]
            c['n'] += 1
            c['successes'] += a['y']
            c['failures'] += 1 - a['y']
            c['retries'] += a['r'] > 1
            c['d0'] += a['d'] == 0
            c['d1'] += a['d'] == 1
    items = [dict(task_key=t, target_id=f, **dict(c), success_variation=bool(c['successes'] and c['failures']))
             for (t, f), c in sorted(item_stats.items())]
    selected = [a for a in attempts if a['eligible']]
    summary = dict(n_administrations=len(episodes), n_attempts=len(attempts),
        n_eligible_episodes=sum(e['eligible'] and e['M'] > 0 for e in episodes),
        n_eligible_attempts=len(selected), n_persons=len({a['person_id'] for a in selected}),
        n_tasks=len({a['task_key'] for a in selected}), n_items=len(items),
        n_items_with_success_variation=sum(x['success_variation'] for x in items),
        n_success=sum(a['y'] == 1 for a in selected), n_failure=sum(a['y'] == 0 for a in selected),
        n_d0=sum(a['d'] == 0 for a in selected), n_d1=sum(a['d'] == 1 for a in selected),
        n_unknown_all=sum(a['y'] is None for a in attempts),
        n_valid_times=sum(e['time_eligible'] for e in episodes),
        n_automatic_restarts_merged=sum(e['automatic_restarts'] for e in episodes),
        n_explicit_exits_all=sum(e['end_reason']=='voluntary_exit' for e in episodes),
        n_script_resolved_outcomes=sum(a['outcome_source'] in {'script_feedback','script_success'} for a in attempts),
        n_unmapped_or_ambiguous_attempts=sum(not a['target_id'] for a in attempts),
        n_eligible_changed_evidence_continuations=sum(
            x['fact_id']!=y['fact_id'] for h in _histories(selected).values()
            for x,y in zip(h,h[1:]) if x['d']==1),
        max_r=max((a['r'] for a in selected), default=0))
    audit.update(schema_version=2,summary=summary, rules_sha256=hashlib.sha256(Path(rules_path).read_bytes()).hexdigest(),
        source_commit=rules['source_commit'],release_build_equivalence_verified=rules['release_build_equivalence_verified'],
        settings=dict(stop_rule=stop_rule, max_duration=max_duration,
        success_rule='reviewed_script_feedback_or_documented_evidence_at_stage_completion',
        exposure_rule='first_administration_per_person_version_job_stage_after_merging_automatic_restarts',
        task_rule='app_version::job::stage_id', item_rule='target_id_not_submitted_fact_id',time_unit='seconds'),
        assumptions=[
            '按已审查规则将所选证据 fact_id 映射至目标 target_id；未映射或多义记录不进入原模型。',
            '剧情节点补充接受/拒绝结果；未知结果、未记录撤回和不完整前史仍可能导致选择性缺失。',
            '仅合并脚本明确规定的自动重启；不同论证阶段分别编码，不以同一 job_name 去重。',
            '默认 D=0 为本次施测内经核实的主动退出，不声称为永久放弃；不明离开/行政终止为删失。',
            '已知程序强制进入 giveUp 的路径不作为主动退出。',
            '一次退出涉及多个尚未成功的已尝试目标时，不将其复制为多个独立 D=0，保留为阶段级退出。',
            '采用首次有提交的目标阶段施测；月度窗口仍可能左截断，被试跨会话身份仍依赖存档 ID。',
            '规则只覆盖已核实的任务子集，不能外推为全任务校准；不估计启动过程或完整任务 Q。',
            '时间仅用明确完成或主动退出的完整重建施测，含自动重启间的对话；不明离开不进入时间似然。',
            '源码固定提交及实际节点已核对，但与 110/120 发布包的一一对应尚未独立验证。'],
        joint_model_structural_blockers=
            (['继续决策缺少 0/1 变异，不能充分识别坚持倾向'] if not summary['n_d0'] or not summary['n_d1'] else []))
    write_csv(output / 'attempts.csv', attempts)
    write_csv(output / 'episodes.csv', episodes)
    write_csv(output / 'item_audit.csv', items)
    write_csv(output / 'issues.csv', issues, fields=sorted({'session_id','episode_id','line','reason'} |
                                                        {k for x in issues for k in x}))
    write_json(output / 'audit.json', audit)
    write_json(output / 'rules_snapshot.json',rules)
    coverage=[]
    for job in sorted({e['job'] for e in episodes}):
        ej=[e for e in episodes if e['job']==job]
        coverage.append(dict(job=job,in_reviewed_catalog=job in rules['jobs'],
            administrations=len(ej),mapped_administrations=sum(e['stage_mapped'] for e in ej),
            eligible_administrations=sum(e['eligible'] and e['M']>0 for e in ej),
            submissions=sum(e['M'] for e in ej)))
    write_csv(output/'task_coverage.csv',coverage)
    report = ['# 实证数据—模型假设审计', '', '## 数据摘要', '']
    report.extend(f'- {key}: {value}' for key, value in summary.items())
    report.extend(['', '## 尚需研究设计支持的假设', ''] + ['- ' + x for x in audit['assumptions']])
    report.extend(['', '## 原三维模型的结构性限制', ''] + ['- ' + x for x in audit['joint_model_structural_blockers']])
    report.extend(['', '此审计不构成模型假设已经成立的证明。统计估计成功也不等于测量效度得到支持。'])
    (output / 'audit.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    return audit


def _histories(attempts):
    histories=defaultdict(list)
    for a in attempts:
        histories[(a['episode_id'],a['target_id'])].append(a)
    for h in histories.values():
        h.sort(key=lambda a:a['index'])
    return histories
