# -*- coding: utf-8 -*-
# 统一层级：任务 j → 事实单元 k → 作答尝试 r（以 manuscript 的设置为准）。
# task/task_key/J 对应任务；item/target_id/fact 对应任务内的评分事实单元。
# fact_id 是提交的证据内容；T_ij 为任务总用时，M_ij 为任务内各事实单元的尝试总量。
"""依据已核实任务脚本重建目标事实单元，而不是按被试选择的证据分题。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

DEFAULT_RULES = Path(__file__).with_name('empirical_rules.json')


def load_rules(path=DEFAULT_RULES):
    rules = json.loads(Path(path).read_text(encoding='utf-8'))
    if rules.get('schema_version') != 2:
        raise ValueError('任务规则须为 schema_version=2')
    for job, rule in rules['jobs'].items():
        for stage, spec in rule['stages'].items():
            targets = spec['targets']
            if not targets or len(targets) != len(set(targets)):
                raise ValueError(f'{job}/{stage} 目标定义不合法')
            for field in ('accepted_evidence','target_by_suffix','target_by_prefix'):
                if not set(spec[field].values()).issubset(targets):
                    raise ValueError(f'{job}/{stage}/{field} 映射越界')
        if not set(rule['stage_nodes'].values()).issubset(rule['stages']):
            raise ValueError(f'{job} 阶段节点越界')
    return rules


def target_of(evidence, spec):
    if spec is None:
        return '', 'unmapped_stage'
    if evidence in spec['accepted_evidence']:
        return spec['accepted_evidence'][evidence], 'documented_evidence'
    if len(spec['targets']) == 1:
        return spec['targets'][0], 'single_target_stage'
    targets = {t for suffix,t in spec['target_by_suffix'].items() if evidence.endswith(suffix)}
    targets |= {t for prefix,t in spec['target_by_prefix'].items() if evidence.startswith(prefix)}
    if len(targets) == 1:
        return targets.pop(), 'reviewed_content_correspondence'
    return '', 'ambiguous_target'


def reconstruct(events, stop_rule='explicit', max_duration=1800.0, rules=None):
    """重建一次论证施测；自动重启不终止，明确退出终止本次施测。

    停止规则 explicit 使用经源码核查的主动退出节点；censored 用于敏感性分析。
    不同证据只要指向相同目标就共用 r。多目标归属不明时隔离整个施测，
    避免对真实目标遗漏失败次数。所有原始提交仍返回到审计长表。
    """
    if stop_rule not in {'explicit','censored'}:
        raise ValueError('停止规则须为 explicit 或 censored；不能将所有 leave_argument 当作停止')
    rules = rules or load_rules()
    attempts, episodes, issues = [], [], []
    sessions = defaultdict(list)
    for event in events:
        sessions[event['session_id']].append(event)
    for sid, rows in sorted(sessions.items()):
        rows.sort(key=lambda e:(e['index'],e['line']))
        active = None
        context = {}

        def rule_for(e):
            if e['version'] not in rules['allowed_app_versions']:
                return None
            return rules['jobs'].get(e['job'])

        def start(e, stage=None):
            rule = rule_for(e)
            if stage is None:
                # 多阶段任务必须由节点明确定位，不沿用前一论证的阶段。
                stage = rule['stage_nodes'].get(context.get(e['job'],''),rule['default_stage']) if rule else ''
            return dict(episode_id=f'{sid}:{e["index"]}',session_id=sid,person_id=e['person_id'],
                job=e['job'],version=e['version'],stage_id=stage or 'unmapped',
                task_key=f'{e["version"]}::{e["job"]}::{stage or "unmapped"}',
                start_index=e['index'],start_time=e['timestamp'],eligible=True,
                automatic_restarts=0,explicit_exit=False,forced_exit=False,
                _rule=rule,_attempts=[],_pending={},_waiting_reset=False,_restart=False,
                _last_time=e['timestamp'],_last_event=e)

        def spec_of(ep):
            return ep['_rule']['stages'].get(ep['stage_id']) if ep['_rule'] else None

        def issue(reason, e=None):
            issues.append(dict(episode_id=active['episode_id'] if active else '',
                               session_id=sid,line=e['line'] if e else '',reason=reason))

        def resolve(a, outcome, e, source):
            if a['y'] is not None and a['y'] != outcome:
                active['eligible'] = False
                issue('conflicting_outcome_feedback', e)
                return
            if a['y'] is None:
                a.update(y=outcome,feedback_index=e['index'],feedback_node=e.get('node_id',''),outcome_source=source)

        def script_feedback(e, spec):
            node = e.get('node_id','')
            # 同一节点可显示多行文本；每次反馈不能作用于更早的另一轮失败。
            pending = list(active['_pending'].values())
            if node in spec['feedback_nodes']:
                for a in pending:
                    good = a['fact_id'] in spec['accepted_evidence']
                    resolve(a, int(good), e, 'script_feedback')
                    active['_pending'].pop(a['fact_id'],None)
            if node in spec['success_nodes']:
                accepted = set(spec['success_nodes'][node])
                for a in pending:
                    if a['target_id'] in accepted and a['fact_id'] in spec['accepted_evidence']:
                        resolve(a, 1, e, 'script_success')
                        active['_pending'].pop(a['fact_id'],None)

        def close(e, reason):
            nonlocal active
            if active is None:
                return
            ep = active
            spec = spec_of(ep)
            if reason == 'complete_argument' and spec:
                for a in ep['_pending'].values():
                    if a['fact_id'] in spec['accepted_evidence']:
                        resolve(a,1,e,'stage_completion_with_documented_evidence')
                    else:
                        ep['eligible'] = False
                        issue('completion_with_undocumented_evidence',e)
            ep.update(end_index=e['index'],end_time=e['timestamp'],end_reason=reason,
                      completed=int(reason=='complete_argument'),M=len(ep['_attempts']))
            ep['stage_mapped'] = bool(spec)
            ep['ambiguous_targets'] = sum(not a['target_id'] for a in ep['_attempts'])
            ep['eligible'] = bool(ep['eligible'] and spec and not ep['ambiguous_targets'])
            by_target = defaultdict(list)
            for a in ep['_attempts']:
                if a['target_id']:
                    by_target[a['target_id']].append(a)
            # 一次阶段退出不是多个相互独立的事实单元停止决策。
            unfinished_targets=sum(not any(a['y']==1 for a in h) for h in by_target.values())
            for history in by_target.values():
                success_seen, unknown_seen = False, False
                for r,a in enumerate(history,1):
                    a['r'] = r
                    a['risk_eligible'] = not (success_seen or unknown_seen)
                    if success_seen:
                        a['exclusion_reason'] = 'after_first_success'
                    elif unknown_seen:
                        a['exclusion_reason'] = 'preceding_outcome_unknown'
                    if a['y'] == 0 and a['risk_eligible']:
                        later = history[r:]
                        if later and later[0]['index'] > a['feedback_index']:
                            a.update(d=1,decision_source='next_attempt_same_target')
                        elif later:
                            ep['eligible'] = False
                            issue('target_retry_before_feedback',e)
                        elif ep['explicit_exit'] and not ep['forced_exit'] and stop_rule=='explicit' and unfinished_targets==1:
                            a.update(d=0,decision_source='documented_voluntary_exit')
                        elif ep['explicit_exit'] and unfinished_targets>1:
                            a['decision_source']='stage_exit_not_fact_specific'
                        else:
                            a['decision_source']='right_censored'
                    success_seen |= a['y'] == 1
                    unknown_seen |= a['y'] is None
            ep['unknown_outcomes'] = sum(a['y'] is None for a in ep['_attempts'])
            ep['S_observed'] = len({a['target_id'] for a in ep['_attempts'] if a['target_id'] and a['y']==1})
            ep['S'] = ep['S_observed'] if ep['eligible'] and ep['unknown_outcomes']==0 else None
            ep['T_seconds'] = ep['end_time'] - ep['start_time']
            for a in ep['_attempts']:
                a['eligible'] = bool(ep['eligible'] and a['risk_eligible'] and a['y'] is not None)
                if not a['eligible'] and not a['exclusion_reason']:
                    a['exclusion_reason'] = ('unmapped_or_ambiguous_stage' if not ep['stage_mapped'] or ep['ambiguous_targets'] else
                                             'unresolved_outcome' if a['y'] is None else 'invalid_administration')
            ep['time_eligible'] = bool(ep['M'] and ep['eligible'] and
                all(a['eligible'] for a in ep['_attempts']) and
                reason in {'complete_argument','voluntary_exit'} and
                0 < ep['T_seconds'] <= max_duration)
            if ep['T_seconds'] <= 0 or ep['T_seconds'] > max_duration:
                issue('duration_out_of_range',e)
            for key in list(ep):
                if key.startswith('_'):
                    del ep[key]
            episodes.append(ep)
            active = None

        for e in rows:
            name, node = e['event_name'], e.get('node_id','')
            if name=='script_line_displayed':
                context[e['job']] = node
            if active and (e['person_id']!=active['person_id'] or e['version']!=active['version']):
                active['eligible']=False
                close(e,'identity_or_version_changed')
            if active:
                if e['timestamp'] < active['_last_time']:
                    active['eligible']=False
                    issue('timestamp_reversal',e)
                active['_last_time']=e['timestamp']
                active['_last_event']=e
            if name=='begin_argument':
                if active and active['_waiting_reset'] and e['job']==active['job']:
                    active['_waiting_reset']=False
                    active['_restart']=False
                    active['automatic_restarts']+=1
                    continue
                close(e,'new_begin')
                if e['job']:
                    active=start(e)
                else:
                    issue('begin_without_job',e)
                continue
            if active and name=='switch_job' and e['job']!=active['job']:
                close(e,'switch_job')
            if active and name in {'fact_submitted','fact_rejected','complete_argument'} and e['job']!=active['job']:
                active['eligible']=False
                close(e,'job_mismatch')
            if active is None:
                if name in {'fact_submitted','fact_rejected'}:
                    # 仍输出缺少开始事件的提交，避免审计时静默丢失原始行为。
                    issue('fact_without_observed_begin',e)
                    if name=='fact_submitted':
                        attempts.append(dict(session_id=sid,person_id=e['person_id'],index=e['index'],
                            timestamp=e['timestamp'],fact_id=e['fact_id'],line=e['line'],episode_id='',
                            task_key='',target_id='',mapping_source='missing_begin',y=None,d=None,r=0,
                            feedback_index=None,feedback_node='',outcome_source='unresolved',
                            decision_source='not_applicable',risk_eligible=False,eligible=False,
                            exclusion_reason='missing_begin'))
                continue
            if name=='script_line_displayed' and active['_rule']:
                rule=active['_rule']
                stage=rule['stage_nodes'].get(node)
                if stage and stage!=active['stage_id']:
                    if not active['_attempts'] and active['stage_id']=='unmapped':
                        active['stage_id']=stage
                        active['task_key']=f'{active["version"]}::{active["job"]}::{stage}'
                    else:
                        close(e,'stage_transition')
                        active=start(e,stage)
                spec=spec_of(active)
                if node in rule['forced_exit_nodes']:
                    active['forced_exit']=True
                if node in rule['restart_nodes']:
                    active['_restart']=True
                if spec:
                    script_feedback(e,spec)
                if node in rule['giveup_nodes']:
                    # 某些 giveUp 也由程序强制跳转；有 forced_exit 证据时不记为主动退出。
                    active['explicit_exit']=not active['forced_exit']
                continue
            if name=='fact_submitted':
                spec=spec_of(active)
                target,source=target_of(e['fact_id'],spec)
                if not e['fact_id'] or e['fact_id'] in active['_pending']:
                    active['eligible']=False
                    issue('unresolved_resubmission_or_missing_evidence',e)
                a={key:e[key] for key in ('session_id','person_id','index','timestamp','fact_id','line')}
                a.update(episode_id=active['episode_id'],task_key=active['task_key'],target_id=target,
                    mapping_source=source,y=None,d=None,r=0,feedback_index=None,feedback_node='',
                    outcome_source='unresolved',decision_source='not_applicable',risk_eligible=False,
                    eligible=False,exclusion_reason='')
                attempts.append(a)
                active['_attempts'].append(a)
                active['_pending'][e['fact_id']]=a
            elif name=='fact_rejected':
                a=active['_pending'].pop(e['fact_id'],None)
                if a is None:
                    # 剧情已明确拒绝后，日志还可能发送同一拒绝事件；不是第二次尝试。
                    previous=next((x for x in reversed(active['_attempts']) if x['fact_id']==e['fact_id']),None)
                    if previous and previous['y']==0:
                        continue
                    active['eligible']=False
                    issue('unmatched_or_conflicting_rejection',e)
                else:
                    resolve(a,0,e,'fact_rejected')
            elif name=='leave_argument':
                if active['_restart'] and not active['explicit_exit'] and not active['forced_exit']:
                    active['_waiting_reset']=True
                else:
                    reason='voluntary_exit' if active['explicit_exit'] else 'forced_exit' if active['forced_exit'] else 'leave_argument'
                    close(e,reason)
            elif name in {'complete_argument','complete_job'}:
                close(e,name)
        if active:
            close(active['_last_event'],'session_end')
    return attempts,episodes,issues
